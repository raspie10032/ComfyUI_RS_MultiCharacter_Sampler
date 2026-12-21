# SPDX-License-Identifier: GPL-3.0-only
"""Route character adapter deltas within RS masks using model attention."""
from contextlib import contextmanager, nullcontext
from copy import copy
from functools import partial
import math
import re

import torch
import torch.nn.functional as F

from .lora_bypass import linear_layer
from .regional_lora import grouped_masks
from .shared_lora import SharedLoraUnsupported, layer_role


def caption_constants(device, head_count, spans):
    count = min(4, head_count)
    heads = torch.arange(count, device=device) * head_count // count
    groups = []
    for index, (start, stop) in enumerate(spans):
        row = torch.zeros((stop-start, len(spans)), device=device)
        row[:, index] = 1 / (stop-start)
        groups.append(row)
    return heads, torch.cat(groups)


def caption_affinity(q, k, lengths, spans, constants=None):
    """Length-normalized caption mass, before RS restricts attention keys."""
    if sum(lengths) != k.shape[1]:
        raise ValueError("Token LoRA caption layout has changed.")
    heads, groups = caption_constants(q.device, q.shape[2], spans) if constants is None else constants
    keys = torch.cat([k[:, start:stop] for start, stop in spans], dim=1)
    return selected_caption_affinity(q.index_select(2, heads), keys.index_select(2, heads), groups)


def selected_caption_affinity(q, k, groups, *, out=None):
    keys = k.transpose(1, 2).float().transpose(-1, -2)
    scores = []
    for chunk in q.transpose(1, 2).split(256, dim=2):
        logits = (chunk.float() @ keys) * (1 / math.sqrt(q.shape[-1]))
        mass = (logits - logits.amax(dim=-1, keepdim=True)).exp() @ groups
        scores.append((mass / mass.sum(-1, keepdim=True).clamp_min(1e-12)).mean(1))
    return torch.cat(scores, dim=1, out=out)


def caption_spans(lengths, actual=None, *, tail=False):
    spans, cursor = [], 0
    for length, real in zip(lengths, lengths if actual is None else actual, strict=True):
        used = min(length, max(1, real))
        start = cursor + (length-used if tail else 0)
        spans.append((start, start+used))
        cursor += length
    return spans


def lokr_shape(values):
    w1, w2, _, w1a, w1b, w2a, w2b, t2, dora = values
    if t2 is not None or dora is not None:
        return None
    shapes = []
    for direct, left, right in ((w1, w1a, w1b), (w2, w2a, w2b)):
        matrices = (direct,) if direct is not None else (left, right)
        if any(not isinstance(v, torch.Tensor) or v.ndim != 2 or not v.is_floating_point()
               or 0 in v.shape for v in matrices):
            return None
        if direct is None and left.shape[1] != right.shape[0]:
            return None
        shapes.append((matrices[0].shape[0], matrices[-1].shape[1]))
    return shapes[0][0] * shapes[1][0], shapes[0][1] * shapes[1][1]


def prepare_factors(adapter, x):
    prepared = copy(adapter)
    if not getattr(adapter, 'rs_mc_is_lokr', False):
        up, down, *rest = adapter.weights
        prepared.weights = (up.to(x), down.to(x), *rest)
        return prepared
    w1, w2, alpha, w1a, w1b, w2a, w2b, _, _ = adapter.weights
    # Match calculate_weight's rank and full/full alpha rules.
    rank = w2b.shape[0] if w2 is None else w1b.shape[0] if w1 is None else None
    first = (w1.to(x),) if w1 is not None else (w1b.to(x), w1a.to(x))
    second = (w2.to(x),) if w2 is not None else (w2b.to(x), w2a.to(x))
    prepared.weights = (first, second, alpha / rank if alpha is not None and rank else 1.)
    return prepared


def token_delta(adapter, x, base, weights):
    """Apply coefficients to the low-rank tensor before the up projection."""
    offset = getattr(adapter, 'rs_mc_offset', None)
    if offset is not None and offset[0] == 1:
        x = x.narrow(-1, offset[1], offset[2])
    up, down, alpha = adapter.weights[:3]
    if getattr(adapter, 'rs_mc_is_lokr', False):
        if len(up) == 1 and up[0].shape == (1, 1):
            hidden = F.linear(x, down[0])
            delta = hidden * (weights * (alpha * up[0]))
            if len(down) == 2:
                delta = F.linear(delta, down[1])
        else:
            grouped = x.unflatten(-1, (up[0].shape[1], down[0].shape[1]))
            for factor in down:
                grouped = F.linear(grouped, factor)
            hidden = grouped.transpose(-1, -2) * (weights.unsqueeze(-1) * alpha)
            for factor in up:
                hidden = F.linear(hidden, factor)
            delta = hidden.transpose(-1, -2).flatten(-2)
    else:
        scale = 1. if alpha is None else alpha / down.shape[0]
        low_rank = F.linear(x, down)
        delta = F.linear(low_rank * (weights * scale), up)
    delta = delta.to(base.dtype)
    if offset is not None and offset[0] == 0:
        delta = F.pad(delta, (offset[1], base.shape[-1] - offset[1] - offset[2]))
    return delta


def token_layer_role(family, path):
    if family in ('Anima', 'SDXL'):
        role = layer_role(path)
        if family == 'SDXL':
            parent = path.split('.transformer_blocks.')[0]
            # Each spatial transformer owns its projection and attention grid.
            return role, parent
        return role, None
    if family == 'Krea2':
        if path == 'txtfusion.projector':
            return 'text_taps', None
        if path.startswith('txtfusion.layerwise_blocks.'):
            return 'text_layerwise', None
        if re.fullmatch(r'(?:txtfusion\.refiner_blocks\.\d+|txtmlp)\..+', path):
            return 'text', None
        if re.fullmatch(r'blocks\.\d+\.(?:attn|mlp)\..+', path) or path == 'last.linear':
            return 'joint', None
        if path == 'first':
            return 'image', None
    if family == 'MOSS':
        if re.fullmatch(r'layers\.\d+\.proj\.(?:qkv|q|k|v|o|ffn_up_gate|ffn_down)', path):
            return 'joint', None
        if path.startswith('text_embedder.'):
            return 'text', None
        if path in ('video_embedder', 'final_linear_video'):
            return 'image', None
    if family in ('FLUX1', 'FLUX2'):
        if re.fullmatch(r'double_blocks\.\d+\.(?:img_attn|img_mlp)\..+', path) or path == 'img_in':
            return 'image', None
        if re.fullmatch(r'double_blocks\.\d+\.(?:txt_attn|txt_mlp)\..+', path) or path == 'txt_in':
            return 'text', None
        if re.fullmatch(r'single_blocks\.\d+\.(?:linear1|linear2)', path):
            return 'joint', None
    raise SharedLoraUnsupported(f"Token LoRA does not support {family} layer {path!r}.")


class TokenRegionalLora:
    def __init__(self, loras, model, router, masks, regions):
        if router is None or router.family not in ('Krea2', 'MOSS', 'Anima', 'SDXL', 'FLUX1', 'FLUX2'):
            raise SharedLoraUnsupported("Token LoRA requires a supported model with RS regional layout.")
        if getattr(router, 'reference_latents', ()) or getattr(router, 'role_kv_runtime', None):
            raise SharedLoraUnsupported("Token LoRA does not support native image references or Role K/V.")
        self.family = router.family
        self.loras = loras
        self.plan_by_name = {}
        self.layers = {}
        self.slots = []
        self.active = None
        self.replaced = []
        self.spatial_cache = {}
        self.prepared = {}
        records = {record['character'] - 1: record for record in loras.audit if 'character' in record}
        # Keep geometry independent of LoRA strengths and filenames.
        grouped = dict(grouped_masks(list(range(len(regions))), masks, regions))
        grouped = {i: grouped.get(i, torch.zeros_like(masks[0])) for i in range(len(regions))}
        self.masks = torch.stack([grouped[i] for i in range(len(regions))])
        from .lora_bypass import _prepare_factor_bypass
        for index, hook in enumerate(loras.hooks):
            if hook is None:
                continue
            if index not in records:
                raise SharedLoraUnsupported("Korean text boxes require precision LoRA.")
            record = records[index]
            name = record['name']
            if name not in self.plan_by_name:
                plan, reason = loras.bypasses[name]
                if plan is None or not plan.supports_shared:
                    plan, reason = _prepare_factor_bypass(model, loras.model_weights[name], token_routing=True)
                if plan is None or not plan.supports_shared:
                    raise SharedLoraUnsupported(f"Token mode requires additive linear LoRA or LoKr: {name}: {reason}.")
                for path, (_, adapter, _) in zip(plan.layer_paths, plan.layers, strict=True):
                    role, parent = token_layer_role(self.family, path)
                    if path not in self.layers:
                        self.layers[path] = (role, parent, [])
                    self.layers[path][2].append((name, adapter))
                self.plan_by_name[name] = plan
            self.slots.append((index, name, record['strength_model']))
        self.audit = dict(backend='attention_tokens', diffusion_forwards=0, attention_calls=0,
                          adapter_calls=0, target_layers=len(self.layers),
                          text_policy='own_caption', negative_policy='base',
                          image_policy='spatial_mask_times_caption_affinity')

    def install(self, model, router):
        from comfy.patcher_extension import WrappersMP
        model.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, 'rs_mc_token_lora_cleanup', self.sample)
        router.token_lora = self
        self.pause_malloc_graph = getattr(router, 'pause_malloc_graph', nullcontext)
        router.audit['token_lora'] = self.audit
        for record in self.loras.audit:
            if record['strength_model'] and record['name'] in self.plan_by_name:
                record.update(model_backend=self.audit['backend'], backend_reason='token_routing')

    def sample(self, executor, *args, **kwargs):
        try:
            return executor(*args, **kwargs)
        finally:
            self.spatial_cache.clear()
            for plan in self.plan_by_name.values():
                plan.release()
            self.prepared.clear()

    @contextmanager
    def suspended(self):
        previous = self.active
        self.active = None
        installed = []
        try:
            for module, original in self.replaced:
                installed.append((module, self.module_state(module)))
                self.restore_module(module, original)
            yield
        finally:
            for module, state in installed:
                self.restore_module(module, state)
            self.active = previous

    @staticmethod
    def module_state(module):
        return {key: module.__dict__[key] for key in ('forward', 'comfy_force_forward') if key in module.__dict__}

    @staticmethod
    def restore_module(module, state):
        for key in ('forward', 'comfy_force_forward'):
            if key in state:
                setattr(module, key, state[key])
            else:
                module.__dict__.pop(key, None)

    @contextmanager
    def forward(self, model, grid, kinds, lengths, actual=None, *, tail=False):
        positive = tuple(i for i, kind in enumerate(kinds) if kind == 0)
        self.audit['diffusion_forwards'] += 1
        if not positive:
            yield
            return
        previous, previous_modules = self.active, self.replaced
        self.active = dict(grid=tuple(grid), kinds=tuple(kinds), positive=positive,
                           lengths=lengths, spans=caption_spans(lengths, actual, tail=tail),
                           scores={}, coefficients={})
        if self.family in ('Krea2', 'MOSS'):
            self.active['affinity_constants'] = {}
        self.replaced = []
        try:
            for path, (role, parent, adapters) in self.layers.items():
                module = model.get_submodule(path)
                if not linear_layer(module) or any(tuple(module.weight.shape) != a.rs_mc_full_shape for _, a in adapters):
                    raise ValueError(f"Token LoRA: incompatible runtime layer {path!r}.")
                self.replaced.append((module, self.module_state(module)))
                module.forward = partial(self.linear, module.forward, adapters, role, parent)
                module.comfy_force_forward = True
            yield
        finally:
            for module, state in reversed(self.replaced):
                self.restore_module(module, state)
            self.active, self.replaced = previous, previous_modules

    def capture(self, q, k, grid, parent=None, *, affinity=caption_affinity):
        state = self.active
        if state is None:
            return
        if q.shape[1] != math.prod(grid):
            raise ValueError("Token LoRA image grid does not match attention.")
        positive = state['positive']
        if len(positive) == 1 and self.family == "Anima" and affinity is not caption_affinity:
            row = slice(positive[0], positive[0] + 1)
            q, k = q[row], k[row]
        elif len(positive) != q.shape[0]:
            q, k = q[list(positive)], k[list(positive)]
        cache = state.get('affinity_constants')
        constants = None
        if cache is not None:
            layout = (q.device, q.shape[2], torch.get_default_dtype())
            if layout not in cache:
                with self.pause_malloc_graph():
                    cache[layout] = caption_constants(q.device, q.shape[2], state['spans'])
            constants = cache[layout]
        scores = affinity(q, k, state['lengths'], state['spans'], constants)
        key = (parent, tuple(grid))
        if key in state['scores']:
            scores = state['scores'][key].lerp(scores, .5)
        state['scores'][key] = scores
        if cache is None:
            state['coefficients'].clear()
        else:
            for coefficient in tuple(state['coefficients']):
                if coefficient[1] != 'text':
                    del state['coefficients'][coefficient]
        self.audit['attention_calls'] += 1

    def spatial_weights(self, name, grid, parent, device):
        state = self.active
        key = (tuple(grid), device)
        if key not in self.spatial_cache:
            masks = self.masks[:, None].to(device)
            self.spatial_cache[key] = F.interpolate(masks, grid, mode='area')[:, 0].flatten(1)
        fixed = self.spatial_cache[key]
        count = len(state['positive'])
        scores = state['scores'].get((parent, tuple(grid)))
        coeff = fixed.new_zeros((count, math.prod(grid)))
        for index, adapter_name, strength in self.slots:
            if adapter_name != name:
                continue
            # Retain a floor where the caption is weak to preserve adapter
            # detail. Equal affinity across captions gives 75% of the strength.
            gain = 1. if scores is None else (.25 + .5 * scores[..., index+1] * scores.shape[-1]).clamp(max=1.)
            coeff.add_(fixed[index] * (gain * strength))
        return coeff

    def coefficients(self, name, role, parent, x):
        from .sdxl_engine import attention_grid

        state = self.active
        grid, lengths = state['grid'], state['lengths']
        count, text_count = len(state['positive']), sum(lengths)
        token_count = math.prod(x.shape[1:-1])
        key = (name, role, parent, tuple(x.shape[:-1]), x.device, x.dtype)
        if key in state['coefficients']:
            return state['coefficients'][key]
        if role != 'text' and self.family == 'SDXL':
            grid = attention_grid(grid, token_count)
        image_count = math.prod(grid)
        image = self.spatial_weights(name, grid, parent, x.device) if role != 'text' else None
        text = None
        if role != 'image':
            text = x.new_zeros((count, text_count))
            cursor = 0
            for slot, length in enumerate(lengths):
                for index, adapter_name, strength in self.slots:
                    if slot == index+1 and adapter_name == name:
                        text[:, cursor:cursor+length] = strength
                cursor += length
        expected = {'text': text_count, 'image': image_count, 'joint': text_count+image_count}[role]
        if token_count < expected or (role == 'text' and token_count != expected):
            raise ValueError(f"Token LoRA {self.family} {role} layout changed: {tuple(x.shape)}; expected {expected} tokens.")
        if role == 'text':
            weights = text
        elif role == 'image':
            weights = image
        elif self.family == 'MOSS':
            weights = torch.cat((image, text), dim=1)
        else:
            weights = torch.cat((text, image), dim=1)
        if token_count != expected or self.family not in ('Krea2', 'MOSS'):
            weights = F.pad(weights, (0, token_count-expected))
        weights = weights.to(x)
        weights = weights.reshape(*x.shape[:-1], 1)
        state['coefficients'][key] = weights
        return weights

    def layerwise_coefficients(self, name, x):
        length = sum(self.active['lengths'])
        if x.ndim != 3 or x.shape[0] != length or self.active['kinds'] != (0,):
            raise ValueError("Krea 2 layerwise text fusion layout changed.")
        # Each caption token is a separate batch row while encoder taps
        # occupy the sequence axis. Share the caption coefficient across taps.
        caption_view = x[:, 0].unsqueeze(0)
        return self.coefficients(name, 'text', None, caption_view).reshape(length, 1, 1)

    def linear(self, original, adapters, role, parent, x, *args, **kwargs):
        state = self.active
        if state is not None and role == 'image' and not args and not kwargs:
            pending = state.get('hooked_projection')
            if pending is not None and getattr(original, '__self__', None) is pending[0]:
                layer, boost, kind = pending
                output = boost.project(layer, x, kind, inside_forward=True)
                if output is not None:
                    return output
        base = original(x, *args, **kwargs)
        if state is None:
            return base
        rows = None
        if role != 'text_layerwise':
            if x.shape[0] != len(state['kinds']):
                raise ValueError(f"Token LoRA {self.family} batch layout changed.")
            if len(state['positive']) != x.shape[0]:
                rows = state['positive']
        full = base
        if rows is not None:
            # Normal CFG runs one positive and one negative row. Slice the
            # positive row so neither adapter projection runs on the negative.
            if len(rows) == 1:
                index = rows[0]
                x, base = x[index:index+1], base[index:index+1]
            else:
                x, base = x[list(rows)], base[list(rows)]
        boost = state.get('slot_boost')
        if boost is not None and len(adapters) > 2 and not args and not kwargs:
            updated = boost.slot_delta(adapters, role, parent, x, base)
            if updated is not None:
                self.audit['adapter_calls'] += len(adapters)
                base = updated
                adapters = ()
        for name, adapter in adapters:
            if role == 'text_taps':
                weights = self.coefficients(name, 'text', parent, x[:, :, 0]).unsqueeze(2)
            elif role == 'text_layerwise':
                weights = self.layerwise_coefficients(name, x)
            else:
                weights = self.coefficients(name, role, parent, x)
            key = (id(adapter), x.device, x.dtype)
            if key not in self.prepared:
                self.prepared[key] = prepare_factors(adapter, x)
            base = base + token_delta(self.prepared[key], x, base, weights)
            self.audit['adapter_calls'] += 1
        if rows is not None:
            if len(rows) == 1:
                return torch.cat((full[:index], base, full[index+1:]))
            full = full.clone()
            full[list(rows)] = base
            return full
        return base


def routing_scope(router, *args, **kwargs):
    runtime = getattr(router, 'token_lora', None)
    return runtime.forward(*args, **kwargs) if runtime is not None else nullcontext()
