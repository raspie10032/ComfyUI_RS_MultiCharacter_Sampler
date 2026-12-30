# SPDX-License-Identifier: GPL-3.0-only
"""Sampling-local reuse of Anima's unchanged BF16 text projections."""

from functools import partial

import torch

from .anima_boost_log import SAMPLE_LOG, cfg_skip
from .anima_boost_cfg import _lora_state, int8_fast_ops
from .token_lora import TokenRegionalLora


TEXT_KV_KEY = 'rs_anima_boost_text_kv'
COMPACT_REFERENCE = 'rs_anima_compact_reference_kv'
TEXT_KV_AUDIT = 'rs_anima_boost_text_kv_audit'
_MAX_BYTES = 768 * 1024 * 1024
_COMPACT_BYTES = 384 * 1024 * 1024
_BATCH_HEADROOM = 256 * 1024 * 1024


def sample_text_kv(executor, guider, sigmas, extra_args, callback, noise, *args, block_count=28,
                   short_text=False, **kwargs):
    from comfy.patcher_extension import CallbacksMP
    from .gate_patterns import _has_hooks

    model_options = extra_args['model_options']
    options = model_options['transformer_options']
    patcher = guider.model_patcher
    conditions = guider.conds.values()
    net = getattr(guider.inner_model, 'diffusion_model', None)
    reason = None
    if not callable(getattr(patcher, 'get_free_memory', None)):
        reason = 'memory API unavailable'
    elif options.get(TEXT_KV_KEY) is False:
        reason = 'text cache disabled'
    elif len(sigmas) < 3:
        reason = 'single step'
    elif not noise.is_cuda or not torch.is_inference_mode_enabled():
        reason = 'requires CUDA inference'
    elif model_options.get('model_function_wrapper') or model_options.get('context_handler'):
        reason = 'model wrapper or context handler'
    elif 'multigpu_clones' in model_options:
        reason = 'multi-GPU clones'
    elif any(cond.get('hooks') or cond.get('control') for group in conditions for cond in group):
        reason = 'conditioning hooks or control'
    elif (getattr(patcher, 'forced_hooks', None)
          or patcher.get_all_callbacks(CallbacksMP.ON_PREPARE_STATE)
          or patcher.get_all_callbacks(CallbacksMP.ON_APPLY_HOOKS)
          # A hook on a sibling layer can write through .data without
          # changing the projection weight's version counter.
          or (net is not None and any(_has_hooks(layer) for layer in net.modules()))):
        reason = 'model hooks'
    if reason:
        cfg_skip(options, reason)
        return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)

    # Comfy packs compatible conditions according to available VRAM. Leave space
    # for its largest batch at the input resolution, including Progressive's last stage.
    from .anima_cosmos import denoiser_shape
    batch_shape = denoiser_shape((noise.shape[0] * sum(map(len, conditions)), *noise.shape[1:]), options)
    packed_memory = guider.inner_model.memory_required(batch_shape)
    available = patcher.get_free_memory(noise.device) - _BATCH_HEADROOM
    budget = min(_MAX_BYTES, available - 1.5 * packed_memory)
    # SnapRef also keeps reference banks and spatial masks resident. Use the
    # validated padding compression path before keeping a large dense cache.
    if options.get(COMPACT_REFERENCE):
        budget = min(budget, _COMPACT_BYTES)
    # A two-row Cosmos probe only needs temporary space for the extra row.
    # Keep the larger reserve for projections that survive across steps.
    from .anima_boost_cfg import CosmosCFG, stock_cosmos
    pair = len(batch_shape) == 5 and batch_shape[:3] == (2, 16, 2) and noise.shape[0] == 1
    probe = budget > 0 or (pair and available > 1.15 * packed_memory)
    if not probe and SAMPLE_LOG in options:
        free = (available + _BATCH_HEADROOM) / 2**20
        threshold = ((1.15 if pair else 1.5) * packed_memory + _BATCH_HEADROOM) / 2**20
        cfg_skip(options, f'low VRAM, free {free:.1f} MiB, need >{threshold:.1f} MiB')
    share = probe and stock_cosmos(net, options)
    if budget <= 0 and not short_text and not share:
        return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)
    audit = options.get(TEXT_KV_AUDIT)
    if audit is not None:
        audit = audit()
    report = options.get(SAMPLE_LOG)
    if report is not None:
        audit = report.observe(audit)
    cache = TextKV(audit, max(0, budget), block_count)
    if share:
        cache.cosmos_cfg = CosmosCFG(audit, last_block=net.blocks[-1], blocks=net.blocks)
    elif budget > 0:
        cache.text_only = stock_cosmos(net, options, text_only=True)
    options[TEXT_KV_KEY] = cache
    try:
        return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)
    finally:
        options.pop(TEXT_KV_KEY, None)
        if report is not None:
            report.reserved = cache.reserved
        cache.entries.clear()


class TextKV:
    def __init__(self, audit, budget, block_count):
        self.cosmos_cfg = None
        self.text_only = False
        self.block_count = block_count
        self.audit = audit
        self.budget = budget
        self.entries = {}
        self.reserved = 0

    def select(self, x, options, *, compact=False):
        """Compare actual text bits once per denoiser call, including CFG order."""
        if (x.ndim != 3 or x.shape[-1] != 1024 or x.dtype != torch.bfloat16 or not x.is_cuda
                or not x.is_contiguous() or torch.cuda.current_device() != x.device.index
                or torch.cuda.is_current_stream_capturing()):
            return None
        if self.audit is not None:
            self.audit['text_kv_contexts'] = self.audit.get('text_kv_contexts', 0) + 1
        signature = (x.shape, x.device, torch.cuda.current_stream(x.device),
                     tuple(options.get('cond_or_uncond', ())), tuple(options.get('uuids', ())),
                     torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                     getattr(torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction_split_k', None))
        bits = x.view(torch.int16)
        entry = self.entries.get(signature)
        if entry is not None:
            if torch.equal(entry.bits, bits):
                return entry
            # A stable CFG layout can carry scheduled or externally changed text.
            if entry.keep is None:
                entry.reset(bits)
                return entry
            # Changed text can require a different set of padding rows.
            self.reserved -= entry.size
            del self.entries[signature], entry
            if self.audit is not None:
                self.audit['text_kv_reserved_bytes'] = self.reserved

        remaining = self.budget - self.reserved
        if not x.nbytes or x.nbytes >= remaining:
            return None
        from comfy.model_management import get_free_memory

        available = min(remaining, get_free_memory(x.device) // 4)
        size = x.nbytes * (1 + self.block_count * 2 * 2)
        keep = restore = None
        if size > available or compact:
            # Multi-character batches can include hundreds of zero rows per
            # caption. Store one padding row, and restore the original layout.
            packed = sum(e.size for e in self.entries.values() if e.keep is not None)
            available = min(available, _COMPACT_BYTES - packed)
            if x.nbytes >= available:
                return None
            active = x.any(-1).flatten()
            rows = active.nonzero().flatten()
            # Two BF16 projections of width 2048 per block, two int64 maps
            # and a pending validation flag for each projection.
            count = rows.numel() + 1
            size = (x.nbytes + 8 * (count + active.numel())
                    + 2 * self.block_count * (count * 2048 * x.element_size() + 1))
            if size > available:
                return None
            keep = torch.cat((active.int().argmin().view(1), rows))
            restore = active.cumsum(0).masked_fill_(~active, 0)
            if self.audit is not None:
                self.audit['text_kv_compact_rows'] = count
                self.audit['text_kv_total_rows'] = active.numel()
        self.reserved += size
        if self.audit is not None:
            self.audit['text_kv_reserved_bytes'] = self.reserved
        entry = self.entries[signature] = _TextEntry(bits, self.audit, size, keep, restore,
                                                      allow_lora=self.cosmos_cfg is not None or self.text_only)
        return entry


def _projection_state(layer):
    """Only stock Cosmos LoRAs with a stable, identifiable resident weight."""
    if (getattr(layer, '_combined_linear', None) is not None or getattr(layer, 'comfy_force_forward', False)
            or getattr(layer, 'comfy_force_cast_weights', False) or getattr(layer, 'lora_patches', None)
            or any(name in vars(layer) for name in ('forward', 'cast_weight', '_forward', '_get_weight_scale'))):
        return None
    state = _lora_state((layer,), text_only=True)
    if state is None:
        return None
    fast = int8_fast_ops(type(layer))
    return (state, getattr(layer, '_full_precision_mm', None), getattr(layer, 'layout_type', None),
            id(getattr(layer, 'input_scale', None)), getattr(fast, 'compute_dtype', None),
            getattr(fast, 'use_triton', None))


def _still_resident(layer, ops):
    # _v_signature can remain stale until the next cast. A cache hit skips
    # that cast, so compare against a freshly pinned page, then release it.
    # A live prefetch already holds the pin checked by _lora_state.
    if getattr(layer, '_prefetch', None) is not None:
        return True
    vbar = getattr(getattr(ops, 'comfy_aimdo', None), 'model_vbar', None)
    if not all(callable(getattr(vbar, key, None)) for key in ('vbar_fault', 'vbar_unpin')):
        return False
    allocation = layer._v
    signature = vbar.vbar_fault(allocation)
    if signature is None:
        return False
    try:
        return memoryview(signature).tobytes() == memoryview(layer._v_signature).tobytes()
    finally:
        vbar.vbar_unpin(allocation)


class UncachedText:
    """Project live text without retaining any tensors across blocks."""
    keep = None
    skip_short_attention = False

    @staticmethod
    def project(layer, x, project, ops, *, key_norm=None):
        result = project(layer, x)
        return result if key_norm is None else key_norm(result.unflatten(-1, (16, 128)))


class _TextEntry:
    def __init__(self, bits, audit, size=0, keep=None, restore=None, *, allow_lora=False):
        self.allow_lora = allow_lora
        self.audit = audit
        self.size, self.keep, self.restore = size, keep, restore
        self.reset(bits)

    def reset(self, bits):
        self.bits = bits.clone()
        self.skip_short_attention = False
        self.outputs = {}
        self.pending = {}

    def _expand(self, packed):
        return packed.index_select(0, self.restore).view(*self.bits.shape[:2], *packed.shape[1:])

    def _normalized_keys(self, norm, packed):
        # Preserve the full input rank, head layout and native RMSNorm dispatch.
        keys = packed.view(1, -1, 16, 128)
        try:
            result = norm(keys)
        except RuntimeError:
            return None
        if (result.dtype != keys.dtype or result.device != keys.device
                or result.shape != keys.shape or not result.is_contiguous()):
            return None
        return self._expand(result[0])

    def _validate(self):
        # One device sync for all projections awaiting their first reuse.
        valid = torch.stack(tuple(self.pending.values())).tolist()
        for layer, ok in zip(self.pending, valid):
            if not ok:
                self.outputs[layer] = False
                if self.audit is not None:
                    self.audit['text_kv_compact_rejects'] = self.audit.get('text_kv_compact_rejects', 0) + 1
        self.pending.clear()

    def project(self, layer, x, project, ops, *, key_norm=None):
        def compute():
            return UncachedText.project(layer, x, project, ops, key_norm=key_norm)

        scale = key_norm.weight if key_norm is not None else None
        if key_norm is not None and (
                scale is None or getattr(key_norm, 'weight_function', None)
                or getattr(key_norm, 'bias_function', None) or getattr(key_norm, 'weight_lowvram_function', None)
                or getattr(key_norm, 'comfy_force_forward', False) or 'forward_comfy_cast_weights' in vars(key_norm)):
            return compute()
        # Inference scales have no version counter. Keep raw projected keys
        # and apply the current scale to the packed rows on every reuse.
        live = scale is not None and scale.is_inference()
        if live:
            if (self.keep is None or not torch.is_inference_mode_enabled()
                    or type(key_norm) not in (ops.disable_weight_init.RMSNorm, ops.manual_cast.RMSNorm)
                    or key_norm.normalized_shape != (128,) or scale.shape != (128,)
                    or scale.dtype != x.dtype or not scale.is_contiguous()
                    or key_norm._forward_hooks or key_norm._forward_pre_hooks
                    or 'forward' in vars(key_norm) or 'cast_weight' in vars(key_norm)):
                return compute()
            norm_version = (scale.device, scale.dtype, getattr(key_norm, 'comfy_cast_weights', False))
        else:
            norm_version = None if scale is None else scale._version
        norm_key = (key_norm, norm_version, None if key_norm is None else key_norm.eps)

        dynamic = getattr(layer, 'weight_lowvram_function', None) is not None
        adapter_key = None
        if dynamic:
            if self.allow_lora:
                adapter_key = _projection_state(layer)
            if adapter_key is None:
                self.outputs.pop(layer, None)
                self.pending.pop(layer, None)
                if self.audit is not None:
                    self.audit['text_kv_lora_skips'] = self.audit.get('text_kv_lora_skips', 0) + 1
                return compute()
        elif type(layer) not in (ops.disable_weight_init.Linear, ops.manual_cast.Linear):
            return compute()
        weight = layer.weight
        if (layer.bias is not None or weight is None
                or (weight.device != x.device and not (weight.device.type == 'cpu' and layer.comfy_cast_weights))
                or (not dynamic and weight.dtype != x.dtype) or layer.weight_function or layer.bias_function
                or 'forward_comfy_cast_weights' in vars(layer)
                or layer._forward_hooks or layer._forward_pre_hooks):
            return compute()

        binding = vars(layer).get('forward')
        if binding is not None:
            if not isinstance(binding, partial) or len(binding.args) != 4 or binding.keywords:
                return compute()
            router = getattr(binding.func, '__self__', None)
            original, adapters, role, parent = binding.args
            if (type(router) is not TokenRegionalLora or binding.func.__func__ is not TokenRegionalLora.linear
                    or role != 'text' or getattr(original, '__func__', None) is not type(layer).forward
                    or router.active is None):
                return compute()
            state = router.active
            # Text LoRA coefficients depend on caption ownership and strength.
            # Image coefficients use the fresh query and are outside this cache.
            adapter_key = (id(router), tuple((name, id(adapter)) for name, adapter in adapters), parent,
                           state['positive'], tuple(state['lengths']), tuple(router.slots))
        elif getattr(layer, 'comfy_force_forward', False):
            return compute()

        version = None if weight.is_inference() else weight._version
        if layer in self.pending:
            self._validate()
        cached = self.outputs.get(layer)
        if cached is False:
            return compute()
        if (cached is not None and cached[0] is weight and cached[1:4] == (version, adapter_key, norm_key)
                and cached[4] is scale and (not dynamic or _still_resident(layer, ops))):
            if live:
                normalized = self._normalized_keys(key_norm, cached[5])
                if normalized is None:
                    self.outputs[layer] = False
                    return key_norm(self._expand(cached[5]).unflatten(-1, (16, 128)))
            if self.audit is not None:
                self.audit['text_kv_hits'] = self.audit.get('text_kv_hits', 0) + 1
                if dynamic:
                    self.audit['text_kv_lora_hits'] = self.audit.get('text_kv_lora_hits', 0) + 1
                if key_norm is not None:
                    counter = 'text_k_live_norm_hits' if live else 'text_k_norm_hits'
                    self.audit[counter] = self.audit.get(counter, 0) + 1
                if self.keep is not None:
                    self.audit['text_kv_compact_hits'] = self.audit.get('text_kv_compact_hits', 0) + 1
            if live:
                return normalized
            return cached[5] if self.keep is None else self._expand(cached[5])
        stored = result = project(layer, x) if live else compute()
        if dynamic and adapter_key != _projection_state(layer):
            self.outputs.pop(layer, None)
            return key_norm(result.unflatten(-1, (16, 128))) if live else result
        if self.keep is not None:
            if (result.dtype != x.dtype or result.device != x.device or result.shape[:2] != x.shape[:2]
                    or result.nbytes != 2 * x.nbytes or not result.is_contiguous()):
                return key_norm(result.unflatten(-1, (16, 128))) if live else result
            stored = result.flatten(0, 1).index_select(0, self.keep)
            # Accept only bitwise equality, including signed zero and NaN payloads.
            valid = self._expand(stored).view(torch.int16).eq(result.view(torch.int16)).all()
            if live:
                # Return the original dense result first. Both the raw projection
                # and the packed normalization must pass before the next hit.
                result = key_norm(result.unflatten(-1, (16, 128)))
                normalized = self._normalized_keys(key_norm, stored)
                if (normalized is None or result.dtype != normalized.dtype or result.device != normalized.device
                        or result.shape != normalized.shape or not result.is_contiguous()):
                    self.outputs[layer] = False
                    return result
                valid &= normalized.view(torch.int16).eq(result.view(torch.int16)).all()
            self.pending[layer] = valid
        self.outputs[layer] = (weight, version, adapter_key, norm_key, scale, stored)
        if self.audit is not None:
            self.audit['text_kv_projections'] = self.audit.get('text_kv_projections', 0) + 1
        return result
