# SPDX-License-Identifier: GPL-3.0-only
"""Clone-local joint text/image attention routing for FLUX, Krea 2 and MOSS.

Separate text encodes stay isolated through the model's text refiners. Joint
blocks let image queries see common + owning character text; character text
queries see only their own text and image region. Negative evaluations keep
native text, positions and attention.
"""
import math
from contextlib import nullcontext

import torch
from .joint_text_cache import reuse_text
from .resolution_control import separation_for_grid
from .token_lora import routing_scope

from .routing import (token_groups, BoxGroups, sigma_progress, stepped_common_weight,
                      character_value_gain, hold_decay_spatial_separation)


MAX_CACHED_BIAS_BYTES = 64 * 1024**2


def _checked_row_attention(runtime, original, q, k, v, heads, bias, kwargs):
    """Verify a stride-zero mask against the dense SDPA layout once per sample."""
    from .anima_attention import sdpa_configuration
    from .universal_boost import count

    layout = (q.device, heads, tuple((t.dtype, t.shape, t.stride()) for t in (q, k, v, bias)),
              kwargs.get('scale'), kwargs.get('enable_gqa'), kwargs.get('skip_output_reshape'),
              sdpa_configuration() if q.is_cuda else (), torch.are_deterministic_algorithms_enabled())
    accepted = runtime.joint_layouts.get(layout)
    if accepted:
        count('joint_row_hits')
        return original(q, k, v, heads, mask=bias, **kwargs)
    expected = original(q, k, v, heads, mask=bias.contiguous(), **kwargs)
    if accepted is False:
        return expected
    try:
        candidate = original(q, k, v, heads, mask=bias, **kwargs)
        accepted = (candidate.dtype == expected.dtype and candidate.shape == expected.shape
                    and torch.equal(candidate.contiguous().view(torch.uint8),
                                    expected.contiguous().view(torch.uint8)))
    except RuntimeError:
        accepted = False
    runtime.joint_layouts[layout] = accepted
    count('joint_row_verified' if accepted else 'joint_row_rejected')
    return expected


def _moss_caption_tables(device, dim, lengths):
    remaining = sum(lengths)
    omega = 10000. ** (-torch.arange(0, dim//4, 2, device=device, dtype=torch.float64)/(dim//4))
    tables = {}
    for length in lengths:
        remaining -= length
        if remaining:
            angle = remaining * omega
            tables[remaining] = angle.cos().to(torch.float32), angle.sin().to(torch.float32)
    return tables


def moss_caption_positions(tensor, heads, lengths, image_tokens, pre_shaped=False, *,
                           table_cache=None, pause_malloc_graph=nullcontext, batch=False):
    """Tail-align each isolated caption before the image on MOSS's f axis.

    Native concatenation would put early captions much farther from the image
    than their independent encodes. Translate each caption as a whole; this
    preserves its internal positions and its native distance to image tokens.
    MOSS applies split-half RoPE, with equal (r,f,h,w) frequency groups.
    """
    x = tensor.transpose(1, 2) if pre_shaped else tensor.unflatten(-1, (heads, -1))
    dim = x.shape[-1]
    if dim % 8:
        raise ValueError('Unsupported MOSS rotary head size.')
    out = x.clone()
    start, stop = dim//8, dim//4
    if table_cache is None:
        tables = _moss_caption_tables(x.device, dim, lengths)
    else:
        key = (x.device, dim, tuple(lengths))
        if key not in table_cache:
            with pause_malloc_graph():
                table_cache[key] = _moss_caption_tables(x.device, dim, lengths)
        tables = table_cache[key]
    if batch and table_cache is not None and len(lengths) > 2 and min(lengths) > 0 and sum(lengths) <= 4096:
        # Each segment translates its own caption. The last one needs no rotation.
        expanded_key = ("moss_batched", key)
        if expanded_key not in table_cache:
            with pause_malloc_graph():
                rows = []
                remaining = sum(lengths)
                for length in lengths[:-1]:
                    remaining -= length
                    rows.append(tuple(t.expand(length, -1) for t in tables[remaining]))
                table_cache[expanded_key] = tuple(torch.cat(items)[:, None, :] for items in zip(*rows))
        cos, sin = table_cache[expanded_key]
        region = slice(image_tokens, image_tokens + sum(lengths[:-1]))
        a = x[:, region, :, start:stop].float()
        b = x[:, region, :, dim//2+start:dim//2+stop].float()
        out[:, region, :, start:stop] = (a*cos-b*sin).to(x.dtype)
        out[:, region, :, dim//2+start:dim//2+stop] = (b*cos+a*sin).to(x.dtype)
        return out.transpose(1, 2) if pre_shaped else out.flatten(2)
    offset, remaining = image_tokens, sum(lengths)
    for length in lengths:
        remaining -= length
        if remaining:
            cos, sin = tables[remaining]
            a = x[:, offset:offset+length, :, start:stop].float()
            b = x[:, offset:offset+length, :, dim//2+start:dim//2+stop].float()
            out[:, offset:offset+length, :, start:stop] = (a*cos-b*sin).to(x.dtype)
            out[:, offset:offset+length, :, dim//2+start:dim//2+stop] = (b*cos+a*sin).to(x.dtype)
        offset += length
    return out.transpose(1, 2) if pre_shaped else out.flatten(2)


class JointRouting:
    def __init__(self, family, conditions, masks, settings, audit, boxes=False):
        self.family, self.conditions, self.masks = family, conditions, masks
        self.reference_lengths = []
        self.reference_latents = []
        self.reference_audit = {}
        self.boxes = boxes
        self.settings, self.audit = settings, audit
        self.pose_kv = {}
        self.pose_runtime = None
        self.sigmas = self.state = None
        self.grid_groups = self.text_cache = None
        self.pause_malloc_graph = nullcontext
        self.moss_boost = self.moss_snapref = None
        self.krea_boost = None

    def install(self, work):
        from comfy.patcher_extension import WrappersMP
        from .native_reference import attach_native_references
        attach_native_references(self, work)
        self.base_model = work.model
        try:
            from comfy.model_prefetch import pause_malloc_graph
        except ImportError:
            pass  # Older ComfyUI releases do not use the allocation graph.
        else:
            self.pause_malloc_graph = pause_malloc_graph
        self.pose_runtime = work.model_options.get('rs_pose_runtime')
        self.reference_dm = work.get_model_object('diffusion_model')
        if self.pose_runtime is not None:
            sampling = work.get_model_object('model_sampling')
            self.pose_start_sigma = sampling.percent_to_sigma(self.pose_runtime['start'])
            self.pose_end_sigma = sampling.percent_to_sigma(self.pose_runtime['end'])
        options = work.model_options['transformer_options']
        if options.get('optimized_attention_override'):
            raise ValueError('Disconnect other attention overrides before regional sampling.')
        options['optimized_attention_override'] = self.attention
        work.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, 'rs_multicharacter', self.sample)
        work.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, 'rs_multicharacter',
                                  self.krea_forward if self.family == 'Krea2' else self.moss_forward)

    def sample(self, executor, *args, **kwargs):
        self.sigmas = args[1].detach().cpu().tolist()[:-1]
        if self.family in ('Krea2', 'MOSS'):
            self.grid_groups, self.text_cache = {}, {}
            self.audit['text_cache_hits'] = 0
        self.audit.update(evaluation_sigmas=self.sigmas, forwards=[], cross_calls=0,
                          self_calls=0, text_refiner_calls=0, restored_forwards=0,
                          spatial_slots=len(self.masks), family=self.family,
                          negative_attention='native', joint_routing=True)
        try:
            return executor(*args, **kwargs)
        finally:
            self.state = self.sigmas = None
            self.pose_kv.clear()
            if self.moss_boost is not None:
                self.moss_boost.layouts.clear()
            if self.krea_boost is not None:
                self.krea_boost.geometry.clear()
            if self.family in ('Krea2', 'MOSS'):
                self.grid_groups = self.text_cache = None

    def native_text_scope(self, executor, options):
        native_module = 'krea2' if self.family == 'Krea2' else 'moss_image'
        snap = (self.moss_snapref is not None and self.moss_boost is not None
                and self.moss_snapref.owns_draw_hooks(options))
        if (self.text_cache is None or executor.class_obj is not self.reference_dm
                or type(executor.class_obj).__module__ != f'comfy.ldm.{native_module}.model'
                or not torch.is_inference_mode_enabled() or self.pose_runtime is not None
                or self.reference_latents or options.get('patches') or (options.get('patches_replace') and not snap)
                or options.get('callbacks') or options.get('block_index') is not None):
            return nullcontext()
        wrappers = options.get('wrappers', {})
        allowed = ('rs_multicharacter', 'rs_moss_snapref') if snap else ('rs_multicharacter',)
        if (wrappers.get('apply_model') or any(key not in allowed or len(items) != 1
                for key, items in wrappers.get('diffusion_model', {}).items())):
            return nullcontext()
        patcher = getattr(self.base_model, 'current_patcher', None)
        if (patcher is None or patcher.current_hooks is not None or patcher.forced_hooks is not None
                or getattr(patcher, 'weight_wrapper_patches', None)
                or patcher.model_options.get('model_function_wrapper')):
            return nullcontext()
        kind, = options['cond_or_uncond']
        lengths = tuple(self.state['lengths']) if self.state is not None else ()
        branch = (kind, lengths, patcher.patches_uuid)
        boost = snap or (self.moss_boost is not None and self.moss_boost.active)
        return reuse_text(executor.class_obj, self.family, self.text_cache, branch, self.audit,
                          relax_moss_pe_layout=boost, cache_moss_rope=boost)

    def krea_forward(self, executor, x, timesteps, context, attention_mask=None,
                     ref_latents=None, transformer_options=None, **kwargs):
        if ref_latents is not None or attention_mask is not None:
            raise ValueError('Krea2 regional sampling currently accepts text-to-image only, without reference latents or attention masks.')
        patch = executor.class_obj.patch
        def invoke(xb, tb, cb, options):
            if self.pose_runtime is not None:
                from .krea_pose_backend import _precompute_ref_kv, _forward_with_cached_refs
                plan = self.pose_runtime
                # Use native percent-to-sigma conversion, matching ComfyUI conditioning ranges.
                sigma = float(options['sigmas'][0])
                if self.pose_end_sigma <= sigma <= self.pose_start_sigma:
                    batch = xb.shape[0]*(xb.shape[2] if xb.ndim == 5 else 1)
                    key = (batch, str(xb.device), xb.dtype)
                    if key not in self.pose_kv:
                        token_lora = getattr(self, 'token_lora', None)
                        with token_lora.suspended() if token_lora is not None else nullcontext():
                            self.pose_kv[key] = _precompute_ref_kv(self.reference_dm, xb, tb, [plan['latent']], {k:v for k,v in options.items() if k != 'optimized_attention_override'})
                    return _forward_with_cached_refs(self.reference_dm, xb, tb, cb, self.pose_kv[key], options)
            refs = [r.to(xb) for r in self.reference_latents] if options['cond_or_uncond'] == [0] else []
            self.reference_lengths = [((r.shape[-2]+patch-1)//patch)*((r.shape[-1]+patch-1)//patch) for r in refs]
            self.reference_audit['reference_lengths'] = self.reference_lengths
            if refs:
                from .krea_reference_backend import krea2_edit_forward
                return krea2_edit_forward(self.reference_dm, xb, tb, cb, refs, options,
                    ref_native=True, pos_mode='stride1', ref_position='beside (right of target)',
                    ref_position_a='beside (right of target)')
            boost = self.krea_boost
            scope = nullcontext() if boost is None else boost.forward_scope(self, executor.class_obj, xb, options)
            with scope, self.native_text_scope(executor, options):
                return executor(xb, tb, cb, None, None, options, **kwargs)
        return self.forward(invoke, x, timesteps, context, transformer_options,
                            ((x.shape[-2]+patch-1)//patch, (x.shape[-1]+patch-1)//patch), executor.class_obj)

    def moss_forward(self, executor, x, timesteps, context, transformer_options=None, **kwargs):
        if self.moss_snapref is not None:
            # Upstream sees the text length before regional prompt expansion.
            transformer_options = dict(transformer_options or {}, rs_snapref_text_length=context.shape[1])
        def invoke(xb, tb, cb, options):
            refs = [r.to(xb) for r in self.reference_latents] if options['cond_or_uncond'] == [0] else []
            self.reference_lengths = [r.shape[-2]*r.shape[-1] for r in refs]
            self.reference_audit['reference_lengths'] = self.reference_lengths
            if refs:
                hh,ww=xb.shape[-2:]
                options['rs_mc_ref_centers']=[(float((self.state['groups'][r['slot']]%ww).float().mean()),float((self.state['groups'][r['slot']]//ww).float().mean())) for r in self.reference_plan]
                from .native_reference import moss_reference_forward
                return moss_reference_forward(self.reference_dm, xb, tb, cb, refs, options)
            ref_latents = kwargs.get('ref_latents')
            if (ref_latents is not None and len(ref_latents)) or kwargs.get('ref_kv') is not None:
                return executor(xb, tb, cb, options, **kwargs)
            boost = self.moss_boost
            scope = nullcontext() if boost is None else boost.forward_scope(
                self, executor.class_obj, xb, options)
            with scope, self.native_text_scope(executor, options):
                return executor(xb, tb, cb, options, **kwargs)
        return self.forward(invoke, x, timesteps, context, transformer_options, x.shape[-2:], executor.class_obj)

    def forward(self, invoke, x, timesteps, context, options, grid, model=None):
        options = options or {}
        kinds = options.get('cond_or_uncond')
        if not kinds or len(kinds) != x.shape[0] or any(k not in (0, 1) for k in kinds):
            raise ValueError('Joint regional sampling supports one image per execution.')
        if x.ndim not in (4, 5) or (x.ndim == 5 and x.shape[2] != 1):
            raise ValueError('Use single-frame image latents for regional sampling.')
        if self.sigmas is None:
            raise RuntimeError('Regional routing was not initialized by the sampler.')
        sigma = float(options['sigmas'][0])
        progress = sigma_progress(sigma, self.sigmas)
        s = self.settings
        # Match the existing physical-step schedules; 8-step examples use a
        # higher initial common prior so the shared scene has time to develop.
        common = stepped_common_weight(progress, len(self.sigmas), s['initial_common_prior'],
                                       .2, s['common_after_step3_boost'])
        gain = character_value_gain(progress, s['initial_character_gain'])
        separation = hold_decay_spatial_separation(progress, len(self.sigmas),
            s['initial_spatial_separation'], min(s['boundary_hold_steps'],len(self.sigmas)), s['boundary_decrement'])
        config = options.get('rs_resolution_separation')
        exclusive, control = None, None
        if config is not None:
            config = {**config, 'final_grid': config['final_latent_grid']}
            exclusive, control = separation_for_grid(config, x.shape[-2:],
                s['initial_spatial_separation'], separation, None)
        from .routing import _regional_cache
        runtime = _regional_cache(x)
        group_key = (*grid, x.device)
        groups = self.grid_groups.get(group_key) if self.grid_groups is not None else None
        if groups is None:
            def build_groups():
                return token_groups(self.masks, *grid, x.device, boxes=self.boxes)
            if runtime is not None and self.grid_groups is None:
                groups = runtime.groups(self.masks, group_key, self.boxes, build_groups)
            else:
                groups = build_groups()
            if self.grid_groups is not None:
                self.grid_groups[group_key] = groups
        self.audit.update(token_grid=list(grid), tokens_per_slot=[len(g) for g in groups])
        record = dict(sigma=sigma, progress=progress, kinds=list(kinds), common_prior=common,
                      character_value_gain=gain, spatial_separation=separation,
                      joint_calls=0, text_refiner_calls=0, exclusive_spatial_separation=exclusive,
                      resolution_separation=control, token_grid=list(grid), latent_grid=list(x.shape[-2:]))
        self.audit['forwards'].append(record)
        previous = self.state
        outputs = []
        try:
            for batch, kind in enumerate(kinds):
                cb = context[batch:batch+1]
                branch_options = {**options, 'cond_or_uncond': [kind], 'rs_mc_batch': batch}
                tb = timesteps[batch:batch+1] if timesteps.shape[0] == len(kinds) else timesteps
                if kind == 1:
                    self.state = None
                    lengths = [cb.shape[1]]
                else:
                    pieces = [cb]
                    for c, _ in self.conditions:
                        if c.ndim != 3 or c.shape[0] != 1 or c.shape[2] != cb.shape[2]:
                            raise ValueError(f'Connect the matching {self.family} text encoder.')
                        pieces.append(c.to(cb))
                    lengths = [c.shape[1] for c in pieces]
                    cb = torch.cat(pieces, 1)
                    record['text_lengths'] = lengths
                    self.state = dict(lengths=lengths, groups=groups, image_tokens=grid[0]*grid[1],
                                      common=common, gain=gain, separation=separation, exclusive=exclusive, record=record)
                    if runtime is not None and runtime.region_device is not None:
                        # Keep the stock RoPE arithmetic and never install a CUDA packer.
                        self.state.update(attention_plans={}, torch_regions=runtime)
                        if self.grid_groups is not None:
                            self.state['rotary_tables'] = {}
                    elif self.grid_groups is not None or runtime is not None:
                        self.state.update(attention_plans={}, rotary_tables={}, shared=runtime)
                actual = getattr(self, 'unpadded_caption_lengths', None) if kind == 0 else None
                with routing_scope(self, model, grid, [kind], lengths, actual, tail=self.family == 'FLUX2'):
                    outputs.append(invoke(x[batch:batch+1], tb, cb, branch_options))
            return torch.cat(outputs, 0)
        finally:
            self.state = previous
            self.audit['restored_forwards'] += 1

    def dense_bias_exceeds_cache(self, element_size):
        if self.state is None:
            return False
        image_tokens = self.state['image_tokens']
        return image_tokens * (image_tokens + sum(self.state['lengths'])) * element_size > MAX_CACHED_BIAS_BYTES

    def attention(self, original, q, k, v, heads, mask=None, **kwargs):
        state = self.state
        if state is None:
            boost = self.moss_boost
            if boost is not None and boost.active and mask is None and boost.supports(original, q):
                candidate = boost.kernel_attention(original, q, k, v, heads, None, **kwargs)
                if candidate is not None:
                    return candidate
            return original(q, k, v, heads, mask=mask, **kwargs)
        options = kwargs.get('transformer_options', {})
        pre_shaped = kwargs.get('skip_reshape', False)
        seq_dim = 2 if pre_shaped else 1
        total_text = sum(state['lengths'])
        total_image = state['image_tokens']
        joint = 'block_index' in options
        n = q.shape[seq_dim]
        if not joint and self.family == 'Krea2' and q.shape[0] != 1:
            # The first Krea adapter attends over tapped encoder layers for
            # EACH token (B*text_length, heads, 12, dim), not over prompt text.
            return original(q, k, v, heads, mask=mask, **kwargs)
        if joint and self.reference_lengths:
            from .native_reference import reference_joint
            return reference_joint(self, original, q, k, v, heads, mask=mask, **kwargs)
        if joint and self.pose_runtime is not None and k.shape[seq_dim] > n:
            # Ostris cached pose K/V are global structural keys, not appearance references.
            rk, rv = k.narrow(seq_dim, n, k.shape[seq_dim]-n), v.narrow(seq_dim, n, v.shape[seq_dim]-n)
            k, v = k.narrow(seq_dim, 0, n), v.narrow(seq_dim, 0, n)
            backend = original
            def original(qi, ki, vi, heads, mask=None, **kw):
                if mask is not None:
                    mask = torch.nn.functional.pad(mask, (0, rk.shape[seq_dim]))
                return backend(qi, torch.cat((ki,rk),seq_dim), torch.cat((vi,rv),seq_dim), heads, mask=mask, **kw)
        expected = total_text + total_image if joint else total_text
        if q.shape[0] != 1 or n != expected or k.shape[seq_dim] != n or v.shape[seq_dim] != n:
            raise ValueError(f'{self.family} attention layout changed; update the extension before using this ComfyUI version.')
        if mask is not None:
            raise ValueError('An additional attention mask cannot be combined with joint regional routing.')
        if joint and self.family == "MOSS":
            already_rotated = state.pop("moss_rotated_qk", None)
            if already_rotated is None or (q is not already_rotated[0] or k is not already_rotated[1]):
                q, k = [moss_caption_positions(t, heads, state['lengths'], total_image, pre_shaped,
                            table_cache=state.get('rotary_tables'), pause_malloc_graph=self.pause_malloc_graph,
                            batch=state.get('shared') is not None)
                        for t in (q, k)]
            state["record"]["moss_text_positions"] = "independent_caption_tail_aligned"
        text_start = total_image if joint and self.family in ('MOSS', 'FLUX3') else 0
        image_start = 0 if self.family in ('MOSS', 'FLUX3') else total_text
        krea_boost = self.krea_boost
        grouped = krea_boost is not None and pre_shaped and k.shape[1] != heads
        token_lora = getattr(self, 'token_lora', None)
        if joint and token_lora is not None:
            q_img = q.narrow(seq_dim, image_start, total_image)
            k_txt = k.narrow(seq_dim, text_start, total_text)
            qh, kh = (t.transpose(1, 2) if pre_shaped else t.unflatten(-1, (heads, -1))
                      for t in (q_img, k_txt))
            if grouped:
                from .krea2_boost import capture_grouped

                capture_grouped(token_lora, qh, kh, state['record']['token_grid'])
            else:
                token_lora.capture(qh, kh, state['record']['token_grid'])
        redux = getattr(self, 'redux_references', ())
        if redux:
            text = self.caption_indices(q.device, text_start, state['lengths'])
        # All groups use ComfyUI's selected attention backend. Query/key
        # slicing avoids a dense (all_text + all_image)^2 routing allocation.
        output_shaped = kwargs.get('skip_output_reshape', False)
        out = torch.empty_like(q) if pre_shaped == output_shaped else (
            q.new_empty((1, heads, n, q.shape[-1]//heads)) if output_shaped
            else q.new_empty((1, n, heads*q.shape[-1])))
        out_dim = 2 if output_shaped else 1

        plans = state.get('attention_plans')
        regions = state.get('torch_regions')
        if plans is not None:
            # External backends may write through the mask. Give each block
            # fresh inputs even when the regional boost is turned off.
            try:
                from comfy.ldm.modules.attention import attention_pytorch
            except ImportError:
                plans = None
            else:
                if original is not getattr(attention_pytorch, '__wrapped__', attention_pytorch):
                    plans = None
        calls = None
        boost = self.moss_boost
        compact_moss = joint and not redux and boost is not None and boost.supports(original, q)
        compact_krea = (joint and not redux and krea_boost is not None and pre_shaped
                        and krea_boost.supports_compact_bias(original, q))
        compact = compact_moss or compact_krea
        # Each MOSS routing cell has identical key priors for all its queries.
        # Broadcast them directly to PyTorch SDPA. Keep third-party backends
        # and the captured regional plans on their original paths.
        if (not compact and joint and self.family == 'MOSS' and regions is None
                and not redux and q.is_cuda and not torch.version.hip
                and (getattr(self, "moss_snapref", None) is not None or
                     total_image * n * q.element_size() > torch.cuda.get_device_properties(q.device).total_memory // 8)):
            from comfy.ldm.modules.attention import attention_pytorch
            compact = original is getattr(attention_pytorch, '__wrapped__', attention_pytorch)
        groups = state['groups']
        bias_rows = (len(groups.cells) if isinstance(groups, BoxGroups) else len(groups)) if compact else total_image
        bias_bytes = bias_rows * (total_image + total_text) * q.element_size() if joint else 0
        limit = MAX_CACHED_BIAS_BYTES
        if regions is not None:
            limit = min(limit, regions.budget - regions.reserved)
        # If the dense mask exceeds the cache, keep just one bias row per cell.
        # Never bypass the model-specific compact or grouped attention paths.
        stream_rows = False
        if plans is not None and joint and not compact and not grouped and not redux and bias_bytes > limit:
            runtime = state.get('shared') or regions
            if runtime is not None:
                cells = len(groups.cells) if isinstance(groups, BoxGroups) else len(groups)
                # Bound the retained long indices, gain vectors and bias rows.
                plan_bytes = (1 + len(groups) + cells) * n * (16 + 2 * q.element_size())
                stream_rows = plan_bytes <= min(limit, runtime.budget - runtime.reserved)
        if plans is not None and (bias_bytes <= limit or stream_rows):
            layout = (q.device, q.dtype, compact, stream_rows)
            if joint not in plans or plans[joint][0] != layout:
                with self.pause_malloc_graph():
                    plans[joint] = layout, tuple(self.attention_calls(
                        state, q, joint, image_start, text_start, compact or stream_rows))
            elif state.get('shared') is not None or regions is not None:
                from .universal_boost import count
                count('joint_plan_hits')
            calls = plans[joint][1]
        if calls is None:
            calls = self.attention_calls(state, q, joint, image_start, text_start, compact)

        pack = None
        if joint and state.get('shared') is not None and not redux and self.pose_runtime is None:
            from .joint_gather import select
            pack = select(state['shared'], q, k, v, seq_dim)
        share = compact_moss and boost.active and isinstance(groups, BoxGroups)
        if (regions is not None and plans is not None and bias_bytes <= limit and joint
                and not redux and self.pose_runtime is None
                and isinstance(groups, BoxGroups) and groups.background.numel()
                and bias_bytes + k.nbytes + v.nbytes <= regions.budget - regions.reserved):
            # Only the unmodified PyTorch attention above may see a reused K/V pair.
            share = True
        if not share and pack and isinstance(groups, BoxGroups) and groups.background.numel():
            from comfy.ldm.modules.attention import attention_pytorch
            share = (original is getattr(attention_pytorch, '__wrapped__', attention_pytorch)
                     and (k.numel() * k.element_size() * 2
                          <= state["shared"].budget - state["shared"].reserved))
        shared_keys = shared_kv = None
        for queries, keys, bias, values_gain in calls:
            for ref in redux:
                caption=text[ref['slot']+1]
                nr=ref['conditioning'].shape[1]
                refkeys=caption[-nr:]
                selected=(keys>=refkeys[0]) & (keys<=refkeys[-1])
                if bias is None:bias=q.new_zeros((1,len(keys)))
                else:bias=bias.clone()
                bias[:,selected]+=math.log(ref['strength']*max(1,len(caption)-nr)/nr)
            reuse = keys is shared_keys and values_gain is None
            packed = pack(queries, keys, values_gain) if pack and not reuse else None
            if packed is not None:
                route_q, route_k, values = packed
                del packed
            else:
                route_q = q.index_select(seq_dim, queries)
                if reuse:
                    route_k, values = shared_kv
                    if compact_moss:
                        boost.count("shared_kv_calls")
                    else:
                        from .universal_boost import count
                        count("background_kv_hits")
                else:
                    route_k = k.index_select(seq_dim, keys)
                    values = v.index_select(seq_dim, keys)
                    if values_gain is not None:
                        shape = [1]*values.ndim
                        shape[seq_dim] = len(keys)
                        gain = values_gain.reshape(shape)
                        if plans is not None and values.dtype == gain.dtype and (regions is None or self.grid_groups is not None):
                            # index_select owns the entire buffer.
                            values.mul_(gain)
                        else:
                            values = values * gain
            if share and shared_keys is None and values_gain is None:
                shared_keys, shared_kv = keys, (route_k, values)
            result = (boost.kernel_attention(original, route_q, route_k, values, heads, bias, **kwargs)
                      if compact_moss else None)
            if result is None:
                if compact_moss and bias is not None and bias.stride(0) == 0:
                    result = boost.attention(original, route_q, route_k, values, heads, bias, **kwargs)
                elif stream_rows and bias is not None and not bias.is_contiguous():
                    if regions is not None or (q.is_cuda and torch.cuda.is_current_stream_capturing()):
                        result = original(route_q, route_k, values, heads, mask=bias.contiguous(), **kwargs)
                    else:
                        result = _checked_row_attention(runtime, original, route_q, route_k, values, heads, bias, kwargs)
                elif grouped or (compact_krea and bias is not None):
                    result = krea_boost.regional_attention(original, route_q, route_k, values, heads, bias,
                                                           grouped=grouped, compact_bias=compact_krea, **kwargs)
                else:
                    result = original(route_q, route_k, values, heads, mask=bias, **kwargs)
            out.index_copy_(out_dim, queries, result)
            # Drop the previous cell before allocating the next packed Q/K/V.
            del result, route_q, route_k, values
            if reuse:
                shared_keys = shared_kv = None
        if joint:
            state['record']['joint_calls'] += 1
            self.audit['cross_calls'] += 1
            self.audit['self_calls'] += 1
        else:
            state['record']['text_refiner_calls'] += 1
            self.audit['text_refiner_calls'] += 1
        return out

    @staticmethod
    def caption_indices(device, text_start, lengths):
        indices = []
        offset = text_start
        for length in lengths:
            indices.append(torch.arange(offset, offset+length, device=device))
            offset += length
        return indices

    def attention_calls(self, state, q, joint, image_start, text_start, compact=False):
        text = self.caption_indices(q.device, text_start, state['lengths'])
        if not joint:
            for tokens in text:
                yield tokens, tokens, None, None
            return

        total_image = state['image_tokens']
        images = torch.arange(image_start, image_start+total_image, device=q.device)
        image_groups = [g+image_start for g in state['groups']]
        common_keys = torch.cat((text[0], images))
        yield text[0], common_keys, None, None
        if isinstance(state['groups'], BoxGroups):
            groups = state['groups']
            for slot, own_images in enumerate(image_groups):
                yield text[slot+1], torch.cat((text[slot+1], own_images)), None, None
            for members, queries in groups.cells:
                if not members:
                    yield queries+image_start, common_keys, None, None
                    continue
                captions = [text[i+1] for i in members]
                keys = torch.cat((text[0], *captions, images))
                common_len = len(text[0])
                text_len = common_len + sum(len(t) for t in captions)
                mass = common_len / (1 + state['common'])
                bias = q.new_zeros((1 if compact else len(queries), len(keys)))
                bias[:, :common_len] = -torch.inf if state['common'] == 0 else math.log(state['common']*mass/common_len)
                offset = common_len
                for tokens in captions:
                    bias[:, offset:offset+len(tokens)] = math.log(mass / (len(members)*len(tokens)))
                    offset += len(tokens)
                if state['separation']:
                    bias[:, text_len:] = math.log1p(-state['separation'])
                    for slot in members:
                        bias[:, text_len+groups[slot]] = 0
                    bias[:, text_len+groups.background] = 0
                if state.get('exclusive') is not None and len(members) == 1:
                    for other, indices in groups.cells:
                        if len(other) == 1 and other != members:
                            bias[:, text_len+indices] = math.log1p(-state['exclusive'])
                gain = q.new_ones(len(keys))
                gain[common_len:text_len] = state['gain']
                yield queries+image_start, keys, bias.expand(len(queries), -1) if compact else bias, gain
            return
        for slot, own_images in enumerate(image_groups):
            own_text = text[slot+1]
            yield own_text, torch.cat((own_text, own_images)), None, None
            keys = torch.cat((text[0], own_text, images))
            common_len, char_len = len(text[0]), len(own_text)
            # Preserve total text prior relative to the native image keys.
            # Length-normalization only apportions it between the two captions.
            mass = common_len/(1+state['common'])
            bias = q.new_zeros((1 if compact else len(own_images), len(keys)))
            bias[:, :common_len] = -torch.inf if state['common'] == 0 else math.log(state['common']*mass/common_len)
            bias[:, common_len:common_len+char_len] = math.log(mass/char_len)
            if state['separation']:
                bias[:, common_len+char_len:] = math.log1p(-state['separation'])
                bias[:, common_len+char_len+state['groups'][slot]] = 0
            gain = q.new_ones(len(keys))
            gain[common_len:common_len+char_len] = state['gain']
            yield own_images, keys, bias.expand(len(own_images), -1) if compact else bias, gain
