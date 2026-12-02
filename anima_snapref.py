# SPDX-License-Identifier: GPL-3.0-only
"""Numbered SnapRef banks and shared v2s style on native Anima.

Reference prefill and adapter format follow ArcAnima's Apache-2.0 implementation.
See THIRD_PARTY_NOTICES.md and ANIMA-REF-ADAPTER-LICENSE.
"""
from contextlib import contextmanager
import json

from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from .anima_ref_frame import base_block_indices
from .anima_role_engine import regional_cached_attention
from .routing import installed_ops, sdpa
from .runtime_control import check_interrupted


class SnapRefRuntime:
    def __init__(self, refs, latents, condition, path, slot_count, audit):
        self.refs, self.latents, self.condition, self.path = refs, latents, condition, path
        self.style = dict(refs).get(None)
        self.style_start = 0
        self.weights = None
        self.mode_embeddings = None
        self.grid = None
        self.banks = {}
        self.strengths = [0.] * slot_count
        for slot, ref in refs:
            if slot is not None:
                self.strengths[slot] = ref.strength
        self.audit = audit['anima_snapref'] = dict(
            adapter=path.name, slots={str(ref.character_id): ref.mode for slot, ref in refs if slot is not None},
            cache_builds=0, grid_changes=[], cache_bytes=0, cache_released=False)
        if self.style is not None:
            self.audit.update(style_scope='canvas', style_strength=self.style.strength,
                              mode='mix' if len(refs) > 1 else 'style')

    def load(self, net):
        mapping = base_block_indices(len(net.blocks))
        weights = load_file(str(self.path))
        with safe_open(self.path, framework='pt') as handle:
            meta = json.loads(handle.metadata()['anima_ref_kv'])
        if meta['format'] != 'anima_ref_kv/1' or not all(ref.mode in meta['modes'] for _, ref in self.refs):
            raise ValueError('The SnapRef adapter does not support the requested reference modes.')
        if self.style is not None:
            branch = meta.get('branches', {}).get('style', {})
            if branch.get('stream') != 'ref' or branch.get('combine') != 'add' or 'style' not in branch.get('modes', ()):
                raise ValueError('Style reference requires the SnapRef v2s PRE1 reference branch.')
            # Upstream Mix reads style from 10/28 of model depth. Style-only
            # follows the upstream single-mode behavior and reads every block.
            if len(self.refs) > 1:
                self.style_start = (10 * len(net.blocks) + 14) // 28
            self.audit['style_first_block'] = self.style_start
        self.mode_embeddings = dict(zip(meta['modes'], weights['anima_ref_kv.mode_embed'], strict=True))
        self.ref_frame = int(meta['ref_t'])
        self.weights = streams = {'ref': [], 'tgt': []}
        for stream, layers in streams.items():
            for index, target in enumerate(mapping):
                for part in meta['lora'][stream]['targets']:
                    root = f'anima_ref_kv.{stream}.blocks.{index}.{part}.'
                    module = net.blocks[target].get_submodule(part)
                    base = self.layer(weights, root, 'lora_', module)
                    style = None
                    if self.style is not None and stream == 'ref' and part in branch['targets']:
                        style = self.layer(weights, f'anima_ref_kv.branch.style.blocks.{index}.{part}.', '', module)
                    layers.append((module, base, style))
        self.audit.update(model_blocks=len(net.blocks), adapter_blocks=len(mapping))

    @staticmethod
    def layer(weights, root, prefix, module):
        down, up = weights[root + prefix + 'down'], weights[root + prefix + 'up']
        if down.shape[1] != module.in_features or up.shape != (module.out_features, down.shape[0]):
            raise ValueError(f'SnapRef weight shape does not match {root}')
        return [down, up, float(weights[root + 'alpha']) / down.shape[0]]

    @contextmanager
    def lora(self, stream, *, mode=None):
        hooks = []
        try:
            for module, base, style in self.weights[stream]:
                active = (base, style) if mode == 'style' and style is not None else (base,)
                def delta(_, args, out, active=active):
                    x = args[0]
                    for weights in active:
                        if weights[0].device != x.device or weights[0].dtype != x.dtype:
                            weights[:2] = [value.to(x) for value in weights[:2]]
                        out = out + F.linear(F.linear(x, weights[0]), weights[1]) * weights[2]
                    return out
                hooks.append(module.register_forward_hook(delta))
            yield
        finally:
            for hook in hooks:
                hook.remove()

    def prefill(self, net, latent, context, grid, mode):
        value, _, extra = net.prepare_embedded_sequence(latent, fps=None, padding_mask=None)
        _, _, h, w, _ = value.shape
        rows, cols = torch.meshgrid(
            torch.arange(h, device=latent.device) + round((grid[0] - h) / 2),
            torch.arange(w, device=latent.device) + round((grid[1] - w) / 2), indexing='ij')
        encoder = net.pos_embedder
        pieces = []
        for positions, factor, span in (
            (torch.full_like(rows, self.ref_frame), encoder.t_ntk_factor, encoder.dim_temporal_range),
            (rows, encoder.h_ntk_factor, encoder.dim_spatial_range),
            (cols, encoder.w_ntk_factor, encoder.dim_spatial_range),
        ):
            angle = torch.outer(positions.flatten().float(), (10000. * factor) ** -span.to(latent.device))
            pieces.append(torch.stack((angle.cos(), -angle.sin(), angle.sin(), angle.cos()), -1))
        rope = torch.cat(pieces, -2).reshape(h * w, -1, 2, 2)[None, :, None]
        sinusoid = net.t_embedder[0](value.new_zeros(1, 1, dtype=torch.float32))
        emb, adaln = net.t_embedder[1](sinusoid.to(value.dtype))
        emb = net.t_embedding_norm(emb) + self.mode_embeddings[mode].to(emb)
        if value.dtype == torch.float16:
            value = value.float()
        bank = []
        first_block = self.style_start if mode == 'style' else 0

        def capture(q, k, v, **kwargs):
            q, k, v = (t if isinstance(t, torch.Tensor) else t.take() for t in (q, k, v))
            bank.append(None if len(bank) < first_block else (k.transpose(1, 2), v.transpose(1, 2)))
            return sdpa(q, k, v)

        # No target routing, LLLite options, or target LoRA in the clean stream.
        with self.lora('ref', mode=mode), installed_ops(net.blocks, None, capture):
            for block in net.blocks:
                check_interrupted()
                value = block.forward(value, emb, context, rope_emb_L_1_1_D=rope,
                    adaln_lora_B_T_3D=adaln, extra_per_block_pos_emb=extra, transformer_options={})
        return bank

    def prepare_grid(self, net, x, kinds):
        if self.weights is None:
            self.load(net)
        if 0 not in kinds:
            return
        grid = tuple(n // net.patch_spatial for n in x.shape[-2:])
        key = (grid, x.device, x.dtype)
        if self.grid == key:
            return
        self.banks.clear()
        cross, meta = self.condition
        context = net.preprocess_text_embeds(cross.to(x), meta['t5xxl_ids'].unsqueeze(0).to(x.device),
            meta['t5xxl_weights'].unsqueeze(0).unsqueeze(-1).to(x))
        for slot, ref in self.refs:
            self.banks[slot] = self.prefill(net, self.latents[slot].to(x), context, grid, ref.mode)
            self.audit['cache_builds'] += 1
        self.audit['grid_changes'].append(list(grid))
        self.audit['cache_bytes'] = sum(t.numel() * t.element_size() for bank in self.banks.values()
                                        for pair in bank if pair is not None for t in pair)
        self.grid = key

    def attention(self, q, k, v, groups, target_bias, kinds, block):
        banks = [None] * len(groups)
        shared = None
        for slot, bank in self.banks.items():
            if slot is not None:
                banks[slot] = tuple(t.to(q) for t in bank[block])
            elif block >= self.style_start:
                shared = (tuple(t.to(q) for t in bank[block]), self.style.strength)
        return torch.cat([
            regional_cached_attention(q[i:i+1], k[i:i+1], v[i:i+1], groups, target_bias, banks, self.strengths, shared=shared)
            if kind == 0 else sdpa(q[i:i+1], k[i:i+1], v[i:i+1], target_bias)
            for i, kind in enumerate(kinds)
        ])

    @contextmanager
    def sampling(self):
        try:
            yield
        finally:
            self.weights = self.grid = self.mode_embeddings = None
            self.banks.clear()
            self.latents.clear()
            self.audit['cache_released'] = True
