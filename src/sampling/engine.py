# SPDX-License-Identifier: GPL-3.0-only
"""Anima attention routing extracted from the validated local research engine.

Requires ComfyUI's Anima implementation; no sibling custom nodes are imported.
Forward replacements are restored in finally blocks. See docs/architecture.md.
"""

import torch
from comfy.sampler_helpers import convert_cond
from comfy.samplers import process_conds
from comfy.patcher_extension import WrappersMP, get_wrappers_with_key

from .anima_attention import RegionalKitchen, regional_backend
from .reference_spatial import CompactBias
from .anima_korean_text import KOREAN_BYPASS
from .interaction import protected_self_bias, exclusive_schedule
from .resolution_control import separation_for_grid
from .token_lora import routing_scope
from .routing import (installed_ops, route_cross, route_self, token_groups,
                      common_weight, stepped_common_weight, character_value_gain, staged_character_gain, spatial_separation, stepped_spatial_separation, hold2_decay_spatial_separation, hold_decay_spatial_separation, release_step2_spatial_separation, sigma_progress, weak_self_bias, sdpa)

WEIGHTED = ("weighted_static", "character_first", "character_first_open")
MODES = ("identity", "cross", "cross_self", "cross_compact", "cross_exclusive") + WEIGHTED



class AnimaRouting:
    family = "Anima"

    def __init__(self, conditions, masks, mode, audit, common_tokens, initial_common_prior=0.05, initial_character_gain=1., character_gain_schedule="early_decay", middle_character_gain=1.5, late_character_gain=1.7, initial_spatial_separation=.2, late_spatial_separation=.2, common_weight_schedule="smooth", spatial_separation_schedule="smooth", boundary_hold_steps=3, boundary_decrement=.2, common_after_step3_boost=0., boxes=False):
        self.pose = None
        self.part_cells = None
        self.conditions, self.masks, self.mode = conditions, masks, mode
        self.boxes = boxes
        self.audit = audit
        self.process = None
        self.contexts = None
        self.groups = None
        self.common_tokens = common_tokens
        self.initial_common_prior = initial_common_prior
        self.common_weight_schedule = common_weight_schedule
        self.initial_character_gain = initial_character_gain
        self.character_gain_schedule = character_gain_schedule
        self.middle_character_gain = middle_character_gain
        self.late_character_gain = late_character_gain
        self.initial_spatial_separation = initial_spatial_separation
        self.late_spatial_separation = late_spatial_separation
        self.spatial_separation_schedule = spatial_separation_schedule
        self.boundary_hold_steps = boundary_hold_steps
        self.boundary_decrement = boundary_decrement
        self.common_after_step3_boost = common_after_step3_boost
        self.sigmas = None
        self.spatial_bias = None
        self.spatial_bias_separation = None
        self.regional_kitchen = RegionalKitchen()
        self.attention_boost = None
        self.token_boost = None
        self.role_kv_runtime = None
        self.snapref_runtime = None
        self.cosmos = False
        self.korean_text = None
        self.korean_conditions = {}
        self.korean_contexts = None

    def sample(self, executor, *args, **kwargs):
        guider, sigmas, extra, _, noise, latent, denoise_mask, *_ = args
        actual_sigmas = sigmas.detach().cpu().tolist()
        reference = guider.model_options.get("rs_diag_reference_sigmas")
        if reference is not None:
            if len(reference) < len(actual_sigmas) or reference[:len(actual_sigmas)] != actual_sigmas:
                raise ValueError("Diagnostic stop must preserve the full schedule prefix")
            self.sigmas = list(reference[:-1])
            self.audit["schedule_reference_sigmas"] = self.sigmas
        else:
            self.sigmas = actual_sigmas[:-1]
        self.audit["evaluation_sigmas"] = actual_sigmas[:-1]
        self.spatial_bias = None
        self.spatial_bias_separation = None
        self.regional_kitchen = RegionalKitchen()
        self.contexts = self.groups = self.part_cells = None
        self.korean_contexts = None
        self.audit.update(cross_calls=0, self_calls=0, forwards=[], restored_forwards=0)

        def process(conditions):
            converted = [convert_cond([c])[0] for c in conditions]
            cooked = process_conds(guider.inner_model, noise, {"positive": converted},
                noise.device, latent, denoise_mask, extra["seed"], latent_shapes=[latent.shape])
            contexts = [c["model_conds"]["c_crossattn"].cond for c in cooked["positive"]]
            if self.mode == "cross_compact":
                # Native adapter pads EACH isolated prompt to 512. Do not add
                # an extra zero-key bank for each character in one softmax.
                contexts = [c[:, :len(source[1]["t5xxl_ids"])] for c, source in zip(contexts, conditions)]
            return contexts

        self.process = process
        self.audit["character_text_tokens"] = [len(c[1]["t5xxl_ids"]) for c in self.conditions]
        try:
            reference_runtime = self.role_kv_runtime or self.snapref_runtime
            if reference_runtime is not None:
                with reference_runtime.sampling():
                    return executor(*args, **kwargs)
            return executor(*args, **kwargs)
        finally:
            if self.attention_boost is not None:
                self.attention_boost.clear()
                if self.attention_boost.text_attention is not None:
                    self.attention_boost.text_attention.clear()
            if self.token_boost is not None:
                self.token_boost.clear()
            self.contexts = self.groups = self.process = self.part_cells = None
            self.korean_contexts = None
            self.spatial_bias = self.snapref_dense = self.sigmas = None
            self.spatial_bias_separation = None

    def forward(self, executor, x, timesteps, context, *args, **kwargs):
        options = kwargs.get("transformer_options", {})
        kinds = options.get("cond_or_uncond")
        if not kinds or x.shape[0] != len(kinds):
            raise ValueError("Spatial experiment supports image batch size 1 only")
        # Match SnapRef's CFG batch shape. A joint GEMM can change the
        # result even when the two attention rows are subsequently split.
        if (self.snapref_runtime is not None and self.snapref_runtime.full_canvas
                and not self.snapref_runtime.negative_scale
                and 0 in kinds and any(kinds) and not options.get('rs_no_snapref')):
            from .snapref_attention import _chunk_kwargs, _chunk_tensor
            outputs = []
            for i in range(len(kinds)):
                sl = slice(i, i + 1)
                kw = _chunk_kwargs(kwargs, sl, len(kinds), i, len(kinds))
                extra = [_chunk_tensor(arg, sl, len(kinds)) for arg in args]
                outputs.append(self.forward(executor, x[sl], timesteps[sl], context[sl], *extra, **kw))
            return torch.cat(outputs)
        if self.cosmos:
            # The upstream Cosmos wrapper already appended one clean frame.
            # Retain its joint self-attention and reserve regional prompts for the target.
            if x.ndim != 5 or x.shape[2] != 2 or options.get('rs_reference_frame'):
                raise ValueError("Connect exactly one Cosmos page for RS sampling.")
            options = dict(options, rs_reference_frame=True, rs_reference_count=1,
                           rs_reference_compact_spatial=True)
            for key in ('rs_reference_slots', 'rs_reference_token_count', 'rs_reference_asymmetric'):
                options.pop(key, None)
            kwargs['transformer_options'] = options
        elif x.shape[-3] != 1:
            raise ValueError("Spatial experiment supports image batch size 1 only")
        if self.mode == "identity":
            self.audit["forwards"].append({"kinds": list(kinds), "identity": True})
            return executor(x, timesteps, context, *args, **kwargs)
        model = executor.class_obj
        if self.contexts is None:
            if self.process is None:
                raise RuntimeError("Spatial adapter was not initialized by the sampler")
            self.contexts = self.process(self.conditions)
        contexts = self.contexts
        korean_pass = self.korean_text is not None and bool(
            get_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, KOREAN_BYPASS, options))
        if korean_pass:
            if self.korean_contexts is None:
                with self.korean_text.text_context(model):
                    prepared = self.process(list(self.korean_conditions.values()))
                self.korean_contexts = contexts.copy()
                for slot, context_for_slot in zip(self.korean_conditions, prepared, strict=True):
                    self.korean_contexts[slot] = context_for_slot
            contexts = self.korean_contexts
        if self.role_kv_runtime is not None:
            self.role_kv_runtime.prepare_grid(model, x)
        snapref = self.snapref_runtime
        no_ref = options.get('rs_no_snapref', False)
        if snapref is not None and not no_ref:
            snapref.prepare_grid(model, x, kinds)
        actual_grid = [s // model.patch_spatial for s in x.shape[-2:]]
        token_boost = None if self.cosmos else self.token_boost
        if (token_boost is not None and (options.get('patches') or options.get('patches_replace')
                or options.get('optimized_attention_override') or korean_pass
                or (snapref is not None and not token_boost.regional))):
            token_boost = None
        if token_boost is not None:
            from .anima_boost_token import TOKEN_BOOST_KEY

            kwargs['transformer_options'] = options = {**options, TOKEN_BOOST_KEY: token_boost}
        if self.groups is None or self.audit.get("token_grid") != actual_grid:
            self.groups = self.part_cells = self.spatial_bias = self.snapref_dense = None
            self.spatial_bias_separation = None
            self.audit.setdefault("grid_changes", []).append(dict(sigma=float(options["sigmas"][0]), grid=actual_grid))
            if any(s % model.patch_spatial for s in x.shape[-2:]):
                raise ValueError("Image latent must align with Anima spatial patches")
            h, w = (s // model.patch_spatial for s in x.shape[-2:])
            self.groups = token_groups(self.masks, h, w, x.device, boxes=self.boxes)
            if self.pose is not None:
                from .pose_parts import part_cells
                self.part_cells = part_cells(self.groups, self.pose['parts'], h, w, x.device)
                self.audit['pose_parts']['token_cells'] = [
                    {'owners': list(owners), 'parts': list(parts), 'tokens': len(indices)}
                    for owners, parts, indices in self.part_cells]
            cells = getattr(self.groups, 'cells', None)
            total_cells = h*w
            self.audit['grid_changes'][-1].update(
                canvas_tokens=total_cells,
                tokens_per_slot=[len(g) for g in self.groups],
                cells=[dict(owners=list(owners), tokens=len(ids), fraction=len(ids)/total_cells)
                       for owners, ids in cells] if cells is not None else None)
            self.audit.update(token_grid=[h, w], spatial_slots=len(self.groups),
                              tokens_per_slot=[len(g) for g in self.groups])
        lengths = [context.shape[1]] + [c.shape[1] for c in contexts]
        pieces = [context]
        for c in contexts:
            c = c.to(context)
            pieces.append(torch.cat([c if kind == 0 else torch.zeros_like(c) for kind in kinds], 0))
        joined = torch.cat(pieces, 1)
        record = {"sigma": float(options["sigmas"][0]), "kinds": list(kinds),
                  "text_lengths": lengths, "cross_blocks": [], "self_blocks": []}
        if self.korean_text is not None:
            record["korean_text_pack"] = korean_pass
        weights = None
        gain = 1.
        weighted = self.mode in WEIGHTED
        weak_spatial = self.mode in ("weighted_static", "character_first")
        separation = 0.
        progress = sigma_progress(record["sigma"], self.sigmas)
        if weighted:
            if weak_spatial:
                if self.spatial_separation_schedule == "step_3x0.1":
                    separation = stepped_spatial_separation(progress, len(self.sigmas), self.initial_spatial_separation)
                elif self.spatial_separation_schedule == "step_3x0.2":
                    separation = stepped_spatial_separation(progress, len(self.sigmas), self.initial_spatial_separation, .2)
                elif self.spatial_separation_schedule == "step_3x0.3":
                    separation = stepped_spatial_separation(progress, len(self.sigmas), self.initial_spatial_separation, .3)
                elif self.spatial_separation_schedule == "hold2_step1x0.4":
                    separation = hold2_decay_spatial_separation(progress, len(self.sigmas), self.initial_spatial_separation)
                elif self.spatial_separation_schedule == "hold_decay":
                    # Schedulers may coalesce repeated steps (e.g. beta).
                    separation = hold_decay_spatial_separation(
                        progress, len(self.sigmas), self.initial_spatial_separation,
                        min(self.boundary_hold_steps, len(self.sigmas)), self.boundary_decrement)
                elif self.spatial_separation_schedule == "release_step2":
                    separation = release_step2_spatial_separation(progress, len(self.sigmas), self.initial_spatial_separation)
                else:
                    separation = spatial_separation(progress, self.initial_spatial_separation, self.late_spatial_separation)
            if self.mode == "weighted_static":
                common_prior = 1.
            elif self.common_weight_schedule == "step_3x0.1":
                common_prior = stepped_common_weight(progress, len(self.sigmas), self.initial_common_prior)
            elif self.common_weight_schedule == "step_3x0.2":
                common_prior = stepped_common_weight(progress, len(self.sigmas), self.initial_common_prior, .2, self.common_after_step3_boost)
            else:
                common_prior = common_weight(progress, self.initial_common_prior)
            weights = (common_prior, 1.)
            if self.character_gain_schedule == "staged_rise":
                gain = staged_character_gain(progress, self.initial_character_gain,
                                            self.middle_character_gain, self.late_character_gain)
            else:
                gain = character_value_gain(progress, self.initial_character_gain)
            record.update(progress=progress, common_prior=weights[0], character_prior=weights[1],
                          positive_common_blocked=weights[0] == 0,
                          character_value_gain=gain,
                          common_tokens=self.common_tokens, preserve_native_padding=True,
                          spatial_separation=separation)
        interaction = self.audit.get("interaction")
        exclusive_separation = exclusive_schedule(interaction, progress, len(self.sigmas),
            self.initial_spatial_separation, self.boundary_hold_steps, self.boundary_decrement)
        exclusive_separation, resolution_record = separation_for_grid(
            options.get('rs_resolution_separation'), actual_grid,
            self.initial_spatial_separation, separation, exclusive_separation)
        if resolution_record is not None:
            record['resolution_separation'] = resolution_record
        record['token_grid'] = actual_grid
        record["exclusive_spatial_separation"] = exclusive_separation
        self.audit["forwards"].append(record)

        def cross(q, k, v, transformer_options=None, preferred_attention=None):
            q, k, v = (t if isinstance(t, torch.Tensor) else t.take() for t in (q, k, v))
            reference_q = None
            if options.get('rs_reference_frame'):
                size = actual_grid[0]*actual_grid[1]
                ref_size=options.get('rs_reference_token_count',options.get('rs_reference_count',1)*size)
                if q.shape[1] != size+ref_size:
                    raise ValueError('Reference-frame token layout does not match the target grid.')
                q, reference_q = q[:, :size], q[:, size:]
            token_lora = getattr(self, 'token_lora', None)
            if token_lora is not None:
                if token_boost is None:
                    token_lora.capture(q, k, actual_grid)
                else:
                    token_lora.capture(q, k, actual_grid, affinity=token_boost.affinity)
            if self.pose is not None:
                from .pose_parts import route_parts
                result = route_parts(q, k, v, self.groups, lengths, kinds, self.part_cells,
                                     len(self.groups), self.pose['strength'], weights, gain, self.pose.get('bank_ids'))
            else:
                text_boost = self.attention_boost.text_attention if (
                    self.attention_boost is not None and (token_boost is None or token_boost.regional)
                    and self.role_kv_runtime is None
                    and not any(options.get(key) for key in ('patches', 'patches_replace', 'optimized_attention_override'))
                ) else None
                result = (text_boost.route(q, k, v, self.groups, lengths, kinds, weights, gain)
                          if text_boost is not None and not self.cosmos and reference_q is None else None)
                if result is None:
                    result = route_cross(q, k, v, self.groups, lengths, kinds,
                                         include_common=self.mode != "cross_exclusive", weights=weights, character_gain=gain,
                                         attend=text_boost.attend if text_boost is not None else None)
            self.audit["cross_calls"] += 1
            record["cross_blocks"].append(transformer_options["block_index"])
            if reference_q is not None:
                # The reference reads the original common caption. Regional
                # target prompts must not rewrite the reference's identity.
                result = torch.cat((result, sdpa(reference_q, k[:, :lengths[0]], v[:, :lengths[0]])), 1)
            return result

        def spatial(q, k, v, transformer_options=None, preferred_attention=None):
            q, k, v = (t if isinstance(t, torch.Tensor) else t.take() for t in (q, k, v))
            if options.get('rs_reference_asymmetric'):
                from .reference_spatial import compact_bias, rectangular_attention
                size = actual_grid[0]*actual_grid[1]
                key = ('asymmetric', separation, exclusive_separation, q.shape[1], k.shape[1])
                if self.spatial_bias is None or self.spatial_bias_separation != key:
                    self.spatial_bias = compact_bias(self.groups, size, k.shape[1], q,
                        separation if weak_spatial else 0., exclusive_separation if weak_spatial else None)
                    self.spatial_bias_separation = key
                self.audit['self_calls'] += 1
                record['self_blocks'].append(transformer_options['block_index'])
                return rectangular_attention(q, k, v, self.spatial_bias)
            if (weak_spatial and options.get('rs_reference_compact_spatial')
                    and options.get('rs_reference_frame') and not options.get('rs_reference_slots')):
                from .reference_spatial import compact_bias, compact_attention, cosmos_bias
                size = actual_grid[0]*actual_grid[1]
                self.audit['self_calls'] += 1
                record['self_blocks'].append(transformer_options['block_index'])
                if self.cosmos and (len(self.groups) == 1 or (separation == 0 and exclusive_separation in (None, 0))):
                    # Once separation expires, no bias or per-cell gathers are needed.
                    if q.shape[1] != 2 * size or k.shape != q.shape or v.shape != q.shape:
                        raise ValueError('Cosmos requires two equally sized token grids.')
                    record['cosmos_unmasked_calls'] = record.get('cosmos_unmasked_calls', 0) + 1
                    return sdpa(q, k, v)
                bias_key = ('compact_reference', separation, exclusive_separation, q.shape[1])
                if self.spatial_bias is None or self.spatial_bias_separation != bias_key:
                    build_bias = cosmos_bias if self.cosmos else compact_bias
                    self.spatial_bias = build_bias(self.groups, size, q.shape[1], q,
                                                   separation, exclusive_separation)
                    self.spatial_bias_separation = bias_key
                if 'self_bias_foreign' not in record and len(self.groups) > 1:
                    record['self_bias_foreign'] = self.spatial_bias.at(self.groups[0][0], self.groups[1][0])
                    record['self_bias_own'] = self.spatial_bias.at(self.groups[0][0], self.groups[0][0])
                self.audit['compact_reference_spatial'] = True
                self.audit['peak_spatial_bias_bytes'] = max(self.audit.get('peak_spatial_bias_bytes', 0),
                    self.spatial_bias.rows.numel()*self.spatial_bias.rows.element_size())
                if (self.cosmos and self.attention_boost is not None and not any(options.get(key)
                        for key in ('patches', 'patches_replace', 'optimized_attention_override'))):
                    boosted = self.attention_boost.attend(q, k, v, self.groups, separation, exclusive_separation,
                                                         record, cosmos_bias=self.spatial_bias)
                    if boosted is not None:
                        return boosted
                return compact_attention(q, k, v, self.spatial_bias)
            if weak_spatial:
                reference_slots = options.get('rs_reference_slots', ())
                plain = (snapref is None and not reference_slots
                         and not options.get('rs_reference_frame') and not options.get('patches')
                         and not options.get('patches_replace') and not options.get('optimized_attention_override'))
                zero_bias = separation == 0 and exclusive_separation in (None, 0)
                backend = None
                if (plain and preferred_attention is not None and self.pose is None
                        and self.role_kv_runtime is None and not getattr(self, 'token_lora', None)
                        and torch.is_inference_mode_enabled() and q.is_cuda and not torch.version.hip
                        and q.shape == k.shape == v.shape and q.shape[0] in (1, 2)
                        and q.device == k.device == v.device and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
                        and q.shape[1:] == (4096, 16, 128) and q.dtype == k.dtype == v.dtype == torch.bfloat16):
                    backend = regional_backend(preferred_attention, zero_bias)
                if backend == 'sol':
                    result = preferred_attention.function(q.transpose(1, 2), k.transpose(1, 2),
                                                          v.transpose(1, 2), q.shape[2], skip_reshape=True)
                    record['zero_bias_sol_calls'] = record.get('zero_bias_sol_calls', 0) + 1
                    self.audit['self_calls'] += 1
                    record['self_blocks'].append(transformer_options['block_index'])
                    return result
                if backend is None and self.attention_boost is not None and plain and q.shape == k.shape:
                    boosted = self.attention_boost.attend(q, k, v, self.groups, separation, exclusive_separation, record)
                    if boosted is not None:
                        self.audit['self_calls'] += 1
                        record['self_blocks'].append(transformer_options['block_index'])
                        return boosted
                from .universal_boost import regional_cache
                if (snapref is not None and len(self.groups) == 1 and len(self.groups[0]) == q.shape[1]
                        and not reference_slots and not options.get('rs_reference_frame')):
                    # Every query owns every key. Preserve the masked SDPA path
                    # without allocating a quadratic all-zero tensor.
                    key = ('snapref_full', q.shape[1], q.device, q.dtype)
                    if self.spatial_bias_separation != key:
                        self.spatial_bias = q.new_zeros((1, q.shape[1])).expand(q.shape[1], -1)
                        self.spatial_bias_separation = key
                        self.snapref_dense = None
                elif ((snapref is not None or reference_slots) and q.dtype == torch.bfloat16
                        and regional_cache(q) is not None):
                    # All generated queries with the same owners have identical
                    # key priors. The negative branch retains its original SDPA.
                    from .reference_spatial import compact_bias
                    size = actual_grid[0]*actual_grid[1] if reference_slots else q.shape[1]
                    key = ('cell', separation, exclusive_separation, size, q.device, q.dtype)
                    if self.spatial_bias_separation != key:
                        self.spatial_bias = compact_bias(self.groups, size, size, q,
                                                         separation, exclusive_separation)
                        self.spatial_bias_separation = key
                        self.snapref_dense = None
                    record['reference_mask_bytes'] = self.spatial_bias.rows.nbytes
                else:
                    key = (separation, exclusive_separation, bool(options.get('rs_reference_frame')), bool(reference_slots), q.shape[1])
                bias_key = key
                if self.spatial_bias is None or self.spatial_bias_separation != bias_key:
                    size = actual_grid[0]*actual_grid[1] if options.get('rs_reference_frame') else q.shape[1]
                    self.spatial_bias = protected_self_bias(self.groups, size, q, separation, exclusive_separation)
                    if options.get('rs_reference_frame') and not reference_slots:
                        # Preserve target/reference communication. Only target
                        # character regions receive the existing separation.
                        extra=q.shape[1]-size
                        self.spatial_bias = torch.nn.functional.pad(self.spatial_bias, (0, extra, 0, extra))
                    self.spatial_bias_separation = bias_key
                if "self_bias_foreign" not in record and len(self.groups) > 1:
                    def value(index):
                        if isinstance(self.spatial_bias, CompactBias):
                            return self.spatial_bias.at(self.groups[0][0], index)
                        return float(self.spatial_bias[self.groups[0][0], index])
                    record["self_bias_foreign"] = value(self.groups[1][0])
                    record["self_bias_own"] = value(self.groups[0][0])
                if backend == 'int8':
                    result = self.regional_kitchen.attend(
                        preferred_attention, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                        self.spatial_bias, self.attention_boost is not None, zero_bias, record)
                elif snapref is not None:
                    def negative(qi, ki, vi):
                        if (self.attention_boost is not None and not reference_slots and
                                not any(options.get(key) for key in ('rs_reference_frame', 'patches',
                                        'patches_replace', 'optimized_attention_override'))):
                            fast = self.attention_boost.attend(qi, ki, vi, self.groups, separation,
                                                               exclusive_separation, record)
                            if fast is not None:
                                return fast
                        if isinstance(self.spatial_bias, CompactBias):
                            if self.snapref_dense is None:
                                self.snapref_dense = protected_self_bias(self.groups, qi.shape[1], qi, separation, exclusive_separation)
                            return sdpa(qi, ki, vi, self.snapref_dense)
                        return sdpa(qi, ki, vi, self.spatial_bias)

                    result = snapref.attention(q, k, v, self.groups, self.spatial_bias,
                                               kinds, transformer_options['block_index'], negative=negative, disabled=no_ref)
                elif reference_slots:
                    from .anima_ref_frame import route_character_references
                    result = route_character_references(q, k, v, self.groups,
                        actual_grid[0]*actual_grid[1], self.spatial_bias, reference_slots,
                        options['rs_reference_strengths'])
                else:
                    # External SnapRef prepends its own reference K/V.
                    bias = self.spatial_bias
                    if k.shape[1] > q.shape[1]:
                        bias = torch.nn.functional.pad(bias, (k.shape[1] - q.shape[1], 0))
                    result = sdpa(q, k, v, bias)
            else:
                result = route_self(q, k, v, self.groups)
            self.audit["self_calls"] += 1
            record["self_blocks"].append(transformer_options["block_index"])
            return result

        actual_lengths = [self.common_tokens, *self.audit.get('character_text_tokens', lengths[1:])]
        with installed_ops(model.blocks, cross, spatial if self.mode == "cross_self" or weak_spatial else None), \
                routing_scope(self, model, actual_grid, kinds, lengths, actual_lengths):
            if token_boost is not None and token_boost.router.active is not None:
                token_boost.router.active['slot_boost'] = token_boost
            if snapref is None:
                result = executor(x, timesteps, joined, *args, **kwargs)
            else:
                # The base target LoRA stays active even on guidance's reference-free pass.
                reads = () if no_ref else ([0] * len(kinds) if snapref.negative_scale else kinds)
                with snapref.lora('tgt', kinds=reads):
                    result = executor(x, timesteps, joined, *args, **kwargs)
        self.audit["restored_forwards"] += 1
        return result
