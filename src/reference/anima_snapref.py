# SPDX-License-Identifier: GPL-3.0-only
"""Numbered SnapRef banks, shared style and v3 two-character branches on Anima.

Reference prefill and adapter format follow ArcAnima's Apache-2.0 implementation.
See THIRD_PARTY_NOTICES.md and ANIMA-REF-ADAPTER-LICENSE.
"""
from contextlib import contextmanager, suppress
from dataclasses import replace
import math
import hashlib
from threading import Lock
import json

from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from .anima_ref_frame import base_block_indices
from .anima_role_engine import regional_cached_attention
from .routing import installed_ops, sdpa
from .runtime_control import check_interrupted


_DUO_MODES = {'cs': 'duo', 'char': 'char_duo'}


def select_snapref(adapter, two_characters, refs, style):
    """Resolve one adapter for the entire sampler before doing any file I/O."""
    if adapter not in ('auto', 'v3', 'v3_fp8'):
        raise ValueError('Choose auto, v3 or v3_fp8 for the SnapRef adapter.')
    if type(two_characters) is not bool:
        raise ValueError('SnapRef Two characters must be on or off.')
    if two_characters:
        if any(ref.additional or ref.stitched for _, ref in refs):
            raise ValueError('SnapRef Two characters needs one separate picture per character.')
        if len(refs) not in (1, 2):
            raise ValueError('SnapRef Two characters needs one or two active snapref or snapref_char images. / '
                             'SnapRef 2인 모드에는 활성화된 캐릭터 참조 이미지 1~2장이 필요합니다.')
        refs = [(slot, replace(ref, mode=_DUO_MODES[ref.mode])) for slot, ref in refs]
        if adapter == 'auto':
            adapter = 'v3'
    if adapter == 'auto':
        return ('anima_snapref_v2s' if style is not None else 'anima_snapref'), refs
    return 'anima_snapref_' + adapter, refs


def _matrix(weights, key):
    value = weights[key]
    scale = weights.get(key + '_scale')
    if scale is not None:
        if scale.shape != (value.shape[0], 1):
            raise ValueError(f'Invalid SnapRef row scales for {key}')
        return (value.float() * scale).to(torch.bfloat16)
    if value.element_size() == 1:
        raise ValueError(f'Missing SnapRef row scales for {key}')
    return value


# Read-only CPU adapter tensors only. Never keep the reference image, reference
# banks, derived GPU layers, model handles or conditioning from a previous run.
_adapter_lock = Lock()
_adapter_entry = None


def _file_key(path):
    info = path.stat()
    return (path.resolve(), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _adapter_data(path, audit, *, regional=False):
    from .reference_assets import CATALOG
    spec = next((s for name, s in CATALOG.items()
                 if (name.startswith('anima_snapref') or name.startswith('moss_snapref'))
                 and path.name == s['file']), None)
    if spec is not None:
        result = _snapshot(path, spec['sha256'], audit)
        if result is not None:
            return result
    weights = load_file(str(path))
    with safe_open(path, framework='pt') as handle:
        return weights, handle.metadata() or {}


def _snapshot(path, digest, audit):
    """Keep at most one verified adapter. The asset resolver still runs on every request."""
    global _adapter_entry
    import psutil
    from safetensors.torch import load
    with _adapter_lock:
        key = _file_key(path), digest
        size = key[0][3]
        # MOSS v4 FP8 packs three adapters. Its expanded rows need ~1.4 GiB.
        # FP32 needs space for both the verified input and decoded tensors.
        available = psutil.virtual_memory().available
        limit = 768 * 1024**2
        if path.name == 'snapref_moss_v4_fp8.safetensors' and available >= 12 * 1024**3:
            limit *= 2
        elif path.name == "snapref_moss_v4.safetensors" and available >= 20 * 1024**3:
            limit *= 4
        if size > limit or available < 8 * 1024**3:
            _adapter_entry = None
            return None
        if _adapter_entry is not None and _adapter_entry[0] == key:
            audit['adapter_cpu_hit'] = True
            return _adapter_entry[1]
        _adapter_entry = None
        check_interrupted()
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest or key[0] != _file_key(path):
            raise RuntimeError('SnapRef adapter changed during load. Verify the file and retry.')
        check_interrupted()
        # Decode both metadata and tensors from the same verified byte sequence.
        weights = load(raw)
        length = int.from_bytes(raw[:8], 'little')
        metadata = json.loads(raw[8:8 + length]).get('__metadata__') or {}
        # Restore FP8 rows once per verified CPU snapshot, in the original
        # FP32 -> BF16 order. Keep only one representation under the same cap.
        scaled = [k[:-6] for k in weights if k.endswith('_scale') and k[:-6] in weights]
        if scaled and sum(t.nbytes for t in weights.values()) + sum(weights[k].numel() for k in scaled) <= limit:
            for index, name in enumerate(scaled):
                if index % 32 == 0:
                    check_interrupted()
                weights[name] = _matrix(weights, name)
                del weights[name + '_scale']
            audit['fp8_restored_matrices'] = len(scaled)
        result = weights, metadata
        audit['adapter_cpu_hit'] = False
        _adapter_entry = key, result
        return result


class _BankComplete(Exception):
    """Stop the clean stream once its final K/V have been captured."""


class SnapRefRuntime:
    negative_scale = 0.
    fidelity_rows = False
    full_canvas = True

    def __init__(self, refs, latents, condition, path, slot_count, audit):
        self.refs, self.latents, self.condition, self.path = refs, latents, condition, path
        self.by_slot = dict(refs)
        self.style = self.by_slot.get(None)
        self.duo = any(ref.mode in _DUO_MODES.values() for _, ref in refs)
        self.style_start = 0
        self.weights = None
        self.regional = False
        self.mode_embeddings = None
        self.grid = None
        self.banks = {}
        self.row_biases = {}
        self.full_canvas = slot_count == 1
        self.strengths = [0.] * slot_count
        for slot, ref in refs:
            if slot is not None:
                self.strengths[slot] = ref.strength
        self.audit = audit['anima_snapref'] = dict(
            adapter=path.name, slots={str(ref.character_id): ref.mode for slot, ref in refs if slot is not None},
            two_characters=self.duo, cache_builds=0, grid_changes=[], cache_bytes=0, cache_released=False)
        if self.style is not None:
            self.audit.update(style_scope='canvas', style_strength=self.style.strength,
                              mode='mix' if len(refs) > 1 else 'style')

    def load(self, net):
        mapping = base_block_indices(len(net.blocks))
        weights, metadata = _adapter_data(self.path, self.audit, regional=self.regional)
        meta = json.loads(metadata.get('snapref') or metadata.get('anima_ref_kv') or '{}')
        if meta.get('format') != 'anima_ref_kv/1':
            raise ValueError('Unsupported SnapRef adapter format.')
        self.mode_embeddings = dict(zip(meta['modes'], weights['anima_ref_kv.mode_embed'], strict=True))
        if self.duo and 'duo' in self.mode_embeddings and 'char' in self.mode_embeddings:
            # Character-only uses the char embedding with both trained duo branches.
            self.mode_embeddings['char_duo'] = self.mode_embeddings['char']
        if not all(ref.mode in self.mode_embeddings for _, ref in self.refs):
            raise ValueError('The SnapRef adapter does not support the requested reference modes.')
        branches = {'ref': {}, 'tgt': {}}
        def require_branch(name, stream, mode):
            spec = meta.get('branches', {}).get(name, {})
            if (spec.get('stream') != stream or spec.get('combine') != 'add'
                    or mode not in spec.get('modes', ()) or not spec.get('targets')
                    or not set(spec['targets']).issubset(meta['lora'][stream]['targets'])):
                raise ValueError(f'The requested SnapRef mode requires a compatible {name} branch.')
            branches[stream][mode] = (name, spec['targets'])

        if self.duo:
            require_branch('duo_ref', 'ref', 'duo')
            require_branch('duo_tgt', 'tgt', 'duo')
        if self.style is not None:
            require_branch('style', 'ref', 'style')
            # Upstream Mix reads style from 10/28 of model depth. Style-only
            # follows the upstream single-mode behavior and reads every block.
            if len(self.refs) > 1:
                self.style_start = (10 * len(net.blocks) + 14) // 28
            self.audit['style_first_block'] = self.style_start
        self.ref_frame = int(meta['ref_t'])
        self.weights = streams = {'ref': [], 'tgt': []}
        for stream, layers in streams.items():
            for index, target in enumerate(mapping):
                check_interrupted()
                for part in meta['lora'][stream]['targets']:
                    root = f'anima_ref_kv.{stream}.blocks.{index}.{part}.'
                    module = net.blocks[target].get_submodule(part)
                    base = self.layer(weights, root, 'lora_', module)
                    extras = {mode: self.layer(weights, f'anima_ref_kv.branch.{name}.blocks.{index}.{part}.', '', module)
                              for mode, (name, targets) in branches[stream].items() if part in targets}
                    layers.append((module, base, extras))
        self.audit.update(model_blocks=len(net.blocks), adapter_blocks=len(mapping))

    @staticmethod
    def layer(weights, root, prefix, module):
        down, up = (_matrix(weights, root + prefix + key) for key in ('down', 'up'))
        if down.shape[1] != module.in_features or up.shape != (module.out_features, down.shape[0]):
            raise ValueError(f'SnapRef weight shape does not match {root}')
        return [down, up, float(weights[root + 'alpha']) / down.shape[0]]

    @contextmanager
    def lora(self, stream, *, mode=None, kinds=()):
        hooks = []
        rows = None
        if stream == 'tgt' and self.duo and 0 in kinds:
            mode = 'duo'
            if any(kinds):
                rows = tuple(i for i, kind in enumerate(kinds) if kind == 0)
        elif mode == 'char_duo':
            mode = 'duo'

        from .universal_boost import current, count
        shared = current() is not None or getattr(self, 'regional', False)

        def project(x, weights):
            if weights[0].device != x.device or weights[0].dtype != x.dtype:
                weights[:2] = [value.to(x, non_blocking=True) for value in weights[:2]]
            projected = F.linear(F.linear(x, weights[0]), weights[1])
            if weights[2] == 1.0 and shared and projected.dtype == torch.bfloat16:
                count('snapref_unit_scale')
                return projected
            return projected * weights[2]

        try:
            for module, base, extras in self.weights[stream]:
                def delta(_, args, out, base=base, branch=extras.get(mode)):
                    x = args[0]
                    out = out + project(x, base)
                    if branch is None:
                        return out
                    if rows is None:
                        return out + project(x, branch)
                    # The base target LoRA runs on all rows. Only positive CFG
                    # rows read the banks, regardless of the order Comfy chose.
                    if x.shape[0] != len(kinds):
                        raise ValueError('Unexpected SnapRef target batch layout.')
                    for i in rows:
                        out[i:i+1].add_(project(x[i:i+1], branch))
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
            # Preserve RS regional RoPE rounding. Upstream uses reciprocal powers.
            exponent = span.to(latent.device)
            freq = (1.0 / ((10000. * factor) ** exponent) if self.full_canvas
                    else (10000. * factor) ** -exponent)
            angle = torch.outer(positions.flatten().float(), freq)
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
            if len(bank) == len(net.blocks):
                raise _BankComplete
            return sdpa(q, k, v)

        # No target routing, LLLite options, or target LoRA in the clean stream.
        with self.lora('ref', mode=mode), installed_ops(net.blocks, None, capture), suppress(_BankComplete):
            for block in net.blocks:
                check_interrupted()
                value = block.forward(value, emb, context, rope_emb_L_1_1_D=rope,
                    adaln_lora_B_T_3D=adaln, extra_per_block_pos_emb=extra, transformer_options={})
        return bank

    def prepare_grid(self, net, x, kinds):
        if self.weights is None:
            from .universal_boost import regional_cache
            self.regional = regional_cache(x) is not None
            self.load(net)
        if 0 not in kinds and not self.negative_scale:
            return
        grid = tuple(n // net.patch_spatial for n in x.shape[-2:])
        grid_key = (id(net), grid, x.device, x.dtype)
        if self.grid == grid_key:
            return
        self.grid = None
        self.banks.clear()
        cross, meta = self.condition
        context = net.preprocess_text_embeds(cross.to(x), meta['t5xxl_ids'].unsqueeze(0).to(x.device),
            meta['t5xxl_weights'].unsqueeze(0).unsqueeze(-1).to(x))
        # encode_role_references shares the latent object for identical pictures.
        # Distinct adapter modes still require separate reference passes.
        unique = {}
        for slot, ref in self.refs:
            for i, pic in enumerate((ref, *ref.additional)):
                key = slot if i == 0 else (slot, i - 1)
                latent = self.latents[key]
                identity = id(latent), pic.mode
                if identity not in unique:
                    unique[identity] = self.prefill(net, latent.to(x), context, grid, pic.mode)
                    self.audit['cache_builds'] += 1
                self.banks[key] = unique[identity]
        self.audit['grid_changes'].append(list(grid))
        self.audit['cache_bytes'] = sum(t.numel() * t.element_size() for bank in unique.values()
                                        for pair in bank if pair is not None for t in pair)
        self.grid = grid_key

    def attention(self, q, k, v, groups, target_bias, kinds, block, *, negative=None, disabled=False):
        banks = [None] * len(groups)
        shared = None
        extras = {}
        active = not disabled and (0 in kinds or self.negative_scale)
        for slot, bank in self.banks.items() if active else ():
            if isinstance(slot, tuple):
                owner, index = slot
                if owner is None and block < self.style_start:
                    continue
                pic = self.by_slot[owner].additional[index]
                extras.setdefault(owner, []).append((tuple(t.to(q) for t in bank[block]), pic.strength))
            elif slot is not None:
                banks[slot] = tuple(t.to(q) for t in bank[block])
            elif block >= self.style_start:
                shared = (tuple(t.to(q) for t in bank[block]), self.style.strength)
        # With a single full-canvas owner there is no spatial penalty.
        # Preserve the original fused log-sum-exp reduction for weighted
        # references, including the separate Fidelity row bias.
        if active and len(groups) == 1 and len(groups[0]) == q.shape[1]:
            reads = [(banks[0], self.strengths[0]), *extras.get(0, ())]
            if shared:
                reads.append(shared)
            reads.extend(extras.get(None, ()))
            reads = [(pair, weight) for pair, weight in reads if pair is not None and weight]
            if reads:
                if not (self.fidelity_rows and any(kinds)) and all(w == 1. for _, w in reads):
                    # Keep the broadcast zero bias to preserve SDPA kernel selection.
                    def join(j, target):
                        parts = [pair[j].transpose(1, 2).expand(len(kinds), -1, -1, -1)
                                 for pair, _ in reads]
                        return torch.cat([*parts, target], dim=1)
                    key = join(0, k)
                    return sdpa(q, key, join(1, v), q.new_zeros((1, key.shape[1])))
                from .snapref_attention import _rows_attention, _weighted_attention
                sizes = [pair[0].shape[2] for pair, _ in reads]
                biases = [math.log(w) for _, w in reads]
                kv = tuple(torch.cat([pair[j].transpose(1, 2) for pair, _ in reads], 1) for j in range(2))
                if self.fidelity_rows and any(kinds):
                    key = (tuple(kinds), q.device, self.negative_scale)
                    if key not in self.row_biases:
                        offset = math.log(max(self.negative_scale, 1e-6))
                        offsets = [offset if kind else 0. for kind in kinds]
                        self.row_biases[key] = (torch.arange(len(kinds), device=q.device),
                                                torch.tensor(offsets, device=q.device, dtype=torch.float32)
                                                .view(-1, 1, 1, 1), offsets)
                    rows, offsets_t, offsets = self.row_biases[key]
                    return _rows_attention(q, k, v, kv, sizes, biases, list(range(len(kinds))),
                                           offsets, sel=rows, row_biases_t=offsets_t)
                return _weighted_attention(q, k, v, kv, sizes, biases)
        if negative is None:
            def negative(qi, ki, vi):
                return sdpa(qi, ki, vi, target_bias)
        return torch.cat([
            regional_cached_attention(q[i:i+1], k[i:i+1], v[i:i+1], groups, target_bias, banks, self.strengths,
                                      shared=shared, extras=extras, reference_first=self.full_canvas,
                                      scale=self.negative_scale if kind else 1.)
            if not disabled and (kind == 0 or self.negative_scale) else negative(q[i:i+1], k[i:i+1], v[i:i+1])
            for i, kind in enumerate(kinds)
        ])

    @contextmanager
    def sampling(self):
        try:
            yield
        finally:
            self.weights = self.grid = self.mode_embeddings = None
            self.regional = False
            self.row_biases.clear()
            self.banks.clear()
            self.latents.clear()
            self.audit['cache_released'] = True
