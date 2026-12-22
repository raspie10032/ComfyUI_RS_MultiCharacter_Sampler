# SPDX-License-Identifier: GPL-3.0-only
"""Regional read of the Apache-2.0 SnapRef Moss PRE1 adapter (TA wiring)."""

from dataclasses import dataclass, replace
from functools import partial

import logging
import math
import numpy as np
from PIL import Image
import torch
from contextlib import nullcontext
import torch.nn.functional as F

from .routing import token_groups

RUN = 'rs_moss_snapref_run'
READ_TARGETS = ('q', 'k', 'v', 'o', 'ffn_up_gate', 'ffn_down')
DRAW_TARGETS = ('q', 'o')


def delta(weights, x):
    a, b = weights
    return F.linear(F.linear(x, a), b)


def head_view(tensor, heads):
    return tensor.unflatten(-1, (heads, -1)).transpose(1, 2)


_scale_unavailable = False


def scale_read(result, gain, scale):
    global _scale_unavailable
    if (not _scale_unavailable and result.is_cuda and not torch.version.hip and not torch.is_grad_enabled()
            and result.dtype in (torch.bfloat16, torch.float16) and result.numel() >= 1048576):
        try:
            from .snapref_merge import scale_heads
            merged = scale_heads(result, gain, scale)
            if merged is not None:
                return merged
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            logging.getLogger(__name__).warning("SnapRef scale unavailable, using Torch", exc_info=True)
            _scale_unavailable = True
    result = result * gain[None, :, None, None]
    if scale is not None:
        result = result * scale[:, None, None, None]
    return result.transpose(1, 2).flatten(2)


def project_qkv(block, x):
    if block.fused_qkv:
        return block.proj['qkv'](x).chunk(3, dim=-1)
    return tuple(block.proj[name](x) for name in ('q', 'k', 'v'))


@dataclass
class Reference:
    slot: int
    latent: torch.Tensor
    keep: torch.Tensor | None
    strength: float
    fidelity: float
    weight: float = 1.

    @staticmethod
    def foreground(rgb, ref, geom):
        from . import snapref_imaging as im
        if ref.background == 'keep':
            return None
        if ref.foreground is not None:
            alpha = np.frombuffer(ref.foreground, dtype=np.uint8).reshape(ref.size[::-1])
            mask = im.fit_mask(alpha, geom[:2], geom[2:])
        else:
            import folder_paths
            from pathlib import Path
            from . import snapref_matting as matting
            matting.search_dirs = [str(Path(folder_paths.models_dir) / d) for d in ('snapref_moss', 'onnx')]
            try:
                mask = matting.isnetis_mask(rgb)
            except matting.Unavailable as exc:
                if ref.background == 'remove':
                    raise ValueError(str(exc)) from exc
                logging.warning('SnapRef Moss: keeping background. %s', exc)
                return None
        ids = np.flatnonzero(im.token_mask_from_pixels(mask))
        return torch.from_numpy(ids) if len(ids) else None

    @classmethod
    def encode_groups(cls, groups, vae, process):
        cache, result = {}, []
        for slot, group in groups:
            for pic in (group, *group.additional):
                key = pic.source, pic.size, pic.foreground, pic.background
                if key not in cache:
                    cache[key] = cls.encode(slot, pic, vae, process)
                ref = cache[key]
                if ref is not None:
                    result.append(replace(ref, slot=slot, weight=pic.weight,
                                          strength=pic.strength, fidelity=pic.fidelity))
        return result

    @classmethod
    def encode(cls, slot, ref, vae, process):
        if ref.background != 'legacy':
            from . import snapref_imaging as im
            rgb, geom = im.fit_ref(ref.image())
            grid = im.grid(*rgb.size)
            keep = cls.foreground(rgb, ref, geom)
        else:
            w, h = ref.size
            scale = min(1., (524288 / (w * h)) ** .5)
            size = max(16, int(w * scale) // 16 * 16), max(16, int(h * scale) // 16 * 16)
            rgb = ref.image().resize(size, Image.Resampling.LANCZOS)
            width, height = size
            grid = height // 16, width // 16
            keep = None
            if ref.foreground is not None:
                mask = Image.frombytes('L', ref.size, ref.foreground).resize(size, Image.Resampling.LANCZOS)
                rgb = Image.composite(rgb, Image.new('RGB', size, 'white'), mask)
                coverage = np.asarray(mask).reshape(grid[0], 16, grid[1], 16).mean((1, 3))
                keep = torch.from_numpy(np.flatnonzero(coverage >= 127.5))
            if keep is not None and not len(keep):
                return None
        pixels = torch.from_numpy(np.array(rgb)).float().div_(255)[None]
        from .snapref_vae import encode_reference
        latent = process(encode_reference(vae, pixels)).detach().cpu()
        if latent.shape != (1, 128, *grid):
            raise ValueError('SnapRef Moss requires a MOSS-compatible Flux2 VAE.')
        return cls(slot, latent, keep, ref.strength, ref.fidelity, ref.weight)


class MossSnapRefRuntime:
    fused_query = True

    def query_rope(self, block, query, pe):
        import comfy.model_management
        import comfy.ops
        import comfy.quant_ops
        from comfy.ldm.moss_image import model as moss

        query = query.unflatten(-1, (block.num_heads, -1))
        kernel = getattr(getattr(comfy.quant_ops, 'ck', None), 'rms_rope_split_half1', None)
        if self.fused_query and kernel is not None and not comfy.model_management.in_training:
            norm = block.q_norm
            weight, _, stream = comfy.ops.cast_bias_weight(norm, query, offloadable=True)
            try:
                return kernel(query, pe, weight, norm.eps)
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, AttributeError, TypeError, ValueError, AssertionError, NotImplementedError):
                self.fused_query = False
            finally:
                comfy.ops.uncast_bias_weight(norm, weight, None, stream)
        return moss.rope_split_half(block.q_norm(query), pe)

    def __init__(self, dm, refs, path, masks, boxes, audit, token_lora=None):
        from .anima_snapref import _adapter_data

        self.dm, self.refs, self.masks, self.boxes = dm, refs, masks, boxes
        # Regional RS uses the expanded text grid and separate RMS/RoPE rounding.
        self.fused_query = len(masks) == 1
        self.token_lora = token_lora
        self.audit = audit['moss_snapref'] = {
            'adapter': 'SnapRef Moss PRE1', 'slots': list(dict.fromkeys(ref.slot + 1 for ref in refs)),
            'reference_encodes': 0, 'blocks': 0, 'tokens_per_reference': [],
        }
        self.device_weights = self.banks = self.shift = None
        self.groups_by_grid = {}
        self.draw_scales = {}
        if not (len(dm.layers) == 42 and dm.layers[0].num_heads == 24 and dm.latent_channels == 128):
            raise ValueError('SnapRef Moss PRE1 requires the 42-block MOSS-Image architecture.')
        self.weights, _ = _adapter_data(path, self.audit)

    def install(self, work):
        from comfy.patcher_extension import WrappersMP

        if work.get_wrappers(WrappersMP.DIFFUSION_MODEL, 'snapref_moss'):
            raise ValueError('Disconnect the standalone SnapRef Moss MODEL node to use numbered references.')
        options = work.model_options['transformer_options']
        original = options.get('patches_replace', {}).get('dit', {}).copy()
        for i in range(len(self.dm.layers)):
            patch = partial(self.draw_block, i, original.get(('single_block', i)))
            work.set_model_patch_replace(patch, 'dit', 'single_block', i)
        work.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, 'rs_moss_snapref', self.forward)
        work.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, 'rs_moss_snapref_cleanup', self.sample)

    def owns_draw_hooks(self, options):
        """Only RS draw hooks leave MOSS text embedding independent of the step."""
        if self.token_lora is not None:
            return False
        wrappers = options.get('wrappers', {}).get('diffusion_model', {})
        patches = options.get('patches_replace') or {}
        if (set(wrappers) != {'rs_multicharacter', 'rs_moss_snapref'}
                or wrappers['rs_moss_snapref'] != [self.forward] or set(patches) != {'dit'}
                or len(patches['dit']) != len(self.dm.layers)):
            return False
        for i in range(len(self.dm.layers)):
            hook = patches['dit'].get(('single_block', i))
            if (not isinstance(hook, partial) or hook.func != self.draw_block
                    or hook.args != (i, None) or hook.keywords):
                return False
        return True

    def sample(self, executor, *args, **kwargs):
        try:
            return executor(*args, **kwargs)
        finally:
            self.device_weights = self.banks = self.shift = None
            self.groups_by_grid.clear()
            self.draw_scales.clear()

    @staticmethod
    def factors(weights, stream, index, targets, device, dtype):
        return {name: tuple(weights[f'{stream}.layers.{index}.{name}.{side}'].to(device, dtype, non_blocking=True)
                            for side in 'AB') for name in targets}

    def prepare(self, x, options):
        import comfy.model_management
        import comfy.model_prefetch
        from comfy.ldm.flux.layers import timestep_embedding

        device, dtype = x.device, x.dtype
        dm = self.dm
        draw = [self.factors(self.weights, 'draw', i, DRAW_TARGETS, device, dtype)
                for i in range(len(dm.layers))]
        lam = self.weights['lam'].to(device, torch.float32)
        role = self.weights['role'].to(device, dtype)
        vec = dm.time_embedding(timestep_embedding(x.new_zeros(1, dtype=torch.float32), 256).to(dtype)) + role
        mod = dm.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        encode_options = {key: value for key, value in options.items()
                          if key not in ('optimized_attention_override', 'cond_or_uncond', 'uuids',
                                         'patches_replace', 'block_index', 'rope_options')}
        banks, jobs, copies = [], {}, []
        grouped = {}
        for ref in self.refs:
            grouped.setdefault(ref.slot, []).append(ref)
        for refs in grouped.values():
            sizes = [len(r.keep) if r.keep is not None else math.prod(r.latent.shape[-2:]) for r in refs]
            bank = x.new_empty((len(dm.layers), 1, 2, sum(sizes), vec.shape[-1]))
            offset = 0
            for ref, count in zip(refs, sizes):
                dest = bank[:, :, :, offset:offset+count]
                key = id(ref.latent), id(ref.keep)
                if key in jobs:
                    copies.append((dest, jobs[key][1]))
                else:
                    jobs[key] = ref, dest
                offset += count
            bias = self.key_bias(refs, sizes, device, dtype)
            banks.append((refs[0], bank, bias))
        self.encode_banks(jobs.values(), x, mod, encode_options)
        for dest, source in copies:
            dest.copy_(source)
        self.audit['reference_encodes'] += len(jobs)
        self.audit['tokens_per_reference'] = [len(r.keep) if r.keep is not None else math.prod(r.latent.shape[-2:]) for r in self.refs]
        self.draw_scales.clear()
        self.device_weights = (device, dtype, draw, lam)
        self.banks = [(ref, bank, self.key_slices(bank), bias) for ref, bank, bias in banks]
        self.shift = None

    @staticmethod
    def key_bias(refs, sizes, device, dtype):
        if all(r.weight == refs[0].weight for r in refs):
            return None
        return torch.cat([torch.full((n,), math.log(r.weight), dtype=torch.float32)
                          for r, n in zip(refs, sizes)]).to(device, dtype)[None, None, None, :]

    def encode_banks(self, jobs, x, mod, encode_options):
        import comfy.model_management
        import comfy.model_prefetch
        dm, device, dtype = self.dm, x.device, x.dtype
        # Layer-major order reuses offloaded model blocks and adapter transfers.
        states = []
        for ref, bank in jobs:
            comfy.model_management.throw_exception_if_processing_interrupted()
            latent = ref.latent.to(device, dtype)
            # The color/depth pose adapter widens the image projection. Reference
            # images use the same zero-valued control channels as native MOSS refs.
            if x.shape[1] > latent.shape[1]:
                latent = F.pad(latent, (0, 0, 0, 0, 0, x.shape[1] - latent.shape[1]))
            pe = dm.rope(0, 0, 0, device, encode_options, [latent.shape[-2:]])
            tokens = dm.video_embedder(latent.flatten(2).transpose(1, 2))
            keep = ref.keep.to(device) if ref.keep is not None else None
            states.append((tokens, pe, keep, bank))
        queue = comfy.model_prefetch.make_prefetch_queue(list(dm.layers), device, encode_options)
        try:
            for i, block in enumerate(dm.layers):
                comfy.model_prefetch.prefetch_queue_pop(queue, device, block, dtype)
                weights = self.factors(self.weights, 'read', i, READ_TARGETS, device, dtype)
                for j, (tokens, pe, keep, bank) in enumerate(states):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    dst = bank[i] if keep is None else tokens.new_empty((1, 2, *tokens.shape[1:]))
                    tokens = self.encode_block(block, tokens, mod, pe, encode_options, weights, dst,
                                               last=i == len(dm.layers) - 1)
                    if keep is not None:
                        torch.index_select(dst, 2, keep, out=bank[i])
                    states[j] = tokens, pe, keep, bank
        finally:
            comfy.model_prefetch.prefetch_queue_pop(queue, device, None)

    def key_slices(self, bank):
        keys = bank[:, :, 0].unflatten(-1, (self.dm.layers[0].num_heads, -1))
        dim = keys.shape[-1]
        f = dim // 8
        return keys[..., f:2*f].clone(), keys[..., dim//2+f:dim//2+2*f].clone()

    def rotate_keys(self, shift):
        if shift == self.shift:
            return
        from .universal_boost import regional_cache
        heads = self.dm.layers[0].num_heads
        for _, bank, (a, b), _ in self.banks:
            keys = bank[:, :, 0].unflatten(-1, (heads, -1))
            half, f = keys.shape[-1] // 2, a.shape[-1]
            angle = shift * 10000. ** (-torch.arange(f, dtype=torch.float64, device='cpu') / f)
            cos, sin = (trig(angle).to(device=keys.device, dtype=torch.float32) for trig in (torch.cos, torch.sin))
            # Operate on independent layers together without changing the
            # order of the two FP32 products. Bound scratch space per chunk.
            runtime = regional_cache(keys)
            budget = min(64 * 1024**2, runtime.budget - runtime.reserved) if runtime else 0
            chunk = min(len(keys), max(1, budget // max(1, 5 * 4 * a[0].numel())))
            for start in range(0, len(keys), chunk):
                span = slice(start, start + chunk)
                af, bf = a[span].float(), b[span].float()
                keys[span, ..., f:2*f] = af * cos - bf * sin
                keys[span, ..., half+f:half+2*f] = bf * cos + af * sin
        self.shift = shift

    def forward(self, executor, x, timestep, context, transformer_options=None, **kwargs):
        options = transformer_options or {}
        kinds = options.get('cond_or_uncond') or [0]
        if kwargs.get('ref_kv') is not None or kwargs.get('ref_latents'):
            raise ValueError('SnapRef Moss cannot share a sampler with native MOSS reference latents.')
        if 0 not in kinds and all(ref.fidelity == 1. for ref in self.refs):
            return executor(x, timestep, context, options, **kwargs)
        if len(kinds) > x.shape[0] or x.shape[0] % len(kinds):
            raise ValueError('SnapRef Moss received an unsupported CFG batch layout.')
        if self.device_weights is None or self.device_weights[:2] != (x.device, x.dtype):
            with self.token_lora.suspended() if self.token_lora is not None else nullcontext():
                self.prepare(x, options)
        shift = options.get('rs_snapref_text_length', context.shape[1])
        if len(self.masks) > 1:
            shift = context.shape[1] + options.get("rope_options", {}).get("shift_t", 0.)
        self.rotate_keys(shift)
        h, w = x.shape[-2:]
        key = (h, w, x.device, x.dtype)
        if key not in self.groups_by_grid:
            groups = token_groups(self.masks, h, w, x.device, boxes=self.boxes)
            # Overlapping boxes average the residuals of their owners. Background reads no bank.
            counts = x.new_zeros(h * w)
            for slot in {ref.slot for ref in self.refs}:
                counts[groups[slot]] += 1
            self.groups_by_grid[key] = groups, counts.clamp_min_(1)
        text_bias = kwargs.get('context_attention_bias')
        if text_bias is not None:
            text_bias = F.pad(text_bias, (h*w, 0))[:, None, None]
        return executor(x, timestep, context,
                        {**options, RUN: (h*w, kinds, self.groups_by_grid[key], text_bias)}, **kwargs)

    @staticmethod
    def encode_block(block, x, mod, pe, options, weights, dst, *, last=False):
        import comfy.ops
        from comfy.ldm.moss_image import model as moss

        y = moss.modulate(x, block.norm1, mod, 0, None)
        q, k, v = [value + delta(weights[name], y)
                   for name, value in zip(('q', 'k', 'v'), project_qkv(block, y))]
        del y
        out = moss.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads,
                             block.comfy_attention, options, kv_out=dst)
        if last:  # Only the K/V written to dst survive reference encoding.
            return None
        del q, k, v
        x = moss.residual(x, block.proj['o'](out) + delta(weights['o'], out), mod, 2, None)
        del out
        y = moss.modulate(x, block.norm2, mod, 3, None)
        up = block.proj['ffn_up_gate'](y) + delta(weights['ffn_up_gate'], y)
        del y
        activated = moss.situ(*up.chunk(2, dim=-1))
        ffn = comfy.ops.linear_input_act(block.proj['ffn_down'], up, 'situ')
        return moss.residual(x, ffn + delta(weights['ffn_down'], activated), mod, 5, None)

    def draw_block(self, index, previous, args, extra):
        original = extra['original_block']

        def block_forward(inputs):
            run = inputs['transformer_options'].get(RUN)
            if run is None:
                return original(inputs)
            return {'img': self.draw(index, inputs, *run)}

        if previous is not None:
            return previous(args, {**extra, 'original_block': block_forward})
        return block_forward(args)

    def draw(self, index, args, image_tokens, kinds, ownership, text_bias):
        import comfy.ops
        from comfy.ldm.moss_image import model as moss

        x, mod, pe, options = (args[name] for name in ('img', 'mod', 'pe', 'transformer_options'))
        block = self.dm.layers[index]
        groups, counts = ownership
        _, _, draw, lam = self.device_weights
        weights = draw[index]
        y = moss.modulate(x, block.norm1, mod, 0, None)
        q, k, v = project_qkv(block, y)
        read_q = q[:, :image_tokens] + delta(weights['q'], y[:, :image_tokens])
        del y
        read_q = self.query_rope(block, read_q, pe[:, :image_tokens]).transpose(1, 2)
        out = moss.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads,
                             block.comfy_attention, options, mask=text_bias)
        del q, k, v
        # token_groups returns sorted, unique indices. A single full bank
        # owns every image token once, with no overlap to normalize.
        full = len(self.banks) == 1 and len(groups[self.banks[0][0].slot]) == image_tokens
        residual = None if full else torch.zeros_like(out[:, :image_tokens])
        for ref, bank, _, bias in self.banks:
            group = groups[ref.slot]
            if not len(group) or (0 not in kinds and ref.fidelity == 1.):
                continue
            keys, values = (head_view(t, block.num_heads) for t in bank[index].unbind(1))
            result = F.scaled_dot_product_attention(read_q if full else read_q.index_select(2, group),
                                                    keys.expand(read_q.shape[0], -1, -1, -1),
                                                    values.expand(read_q.shape[0], -1, -1, -1), attn_mask=bias)
            def cfg_scale():
                scales = [1. if kind == 0 else 1. - ref.fidelity for kind in kinds]
                return result.new_tensor(scales).repeat_interleave(result.shape[0] // len(kinds))

            # Reuse layer-independent scales and grid-dependent divisors
            # across blocks, even without Universal Boost.
            key = (ref.slot, result.dtype, tuple(kinds), result.shape[0], group)
            if key not in self.draw_scales:
                self.draw_scales[key] = ((lam * ref.strength).to(result.dtype),
                                         cfg_scale() if 1 in kinds else None, None if full else counts[group, None])
            gains, scale, divisor = self.draw_scales[key]
            result = scale_read(result, gains[index], scale)
            if full:
                residual = result
            else:
                residual.index_add_(1, group, result / divisor)
        out[:, :image_tokens] += residual
        projected = block.proj['o'](out)
        projected[:, :image_tokens] += delta(weights['o'], residual)
        del out, residual
        self.audit['blocks'] += 1
        x = moss.residual(x, projected, mod, 2, None)
        y = block.proj['ffn_up_gate'](moss.modulate(x, block.norm2, mod, 3, None))
        return moss.residual(x, comfy.ops.linear_input_act(block.proj['ffn_down'], y, 'situ'), mod, 5, None)
