# SPDX-License-Identifier: GPL-3.0-only
"""Sampling-local reuse of Anima's unchanged BF16 text projections."""

from functools import partial

import torch

from .token_lora import TokenRegionalLora


TEXT_KV_KEY = 'rs_anima_boost_text_kv'
TEXT_KV_AUDIT = 'rs_anima_boost_text_kv_audit'
_MAX_BYTES = 768 * 1024 * 1024
_BATCH_HEADROOM = 256 * 1024 * 1024


def sample_text_kv(executor, guider, sigmas, extra_args, callback, noise, *args, block_count=28, **kwargs):
    from comfy.patcher_extension import CallbacksMP

    model_options = extra_args['model_options']
    options = model_options['transformer_options']
    patcher = guider.model_patcher
    conditions = guider.conds.values()
    if (options.get(TEXT_KV_KEY) is False or len(sigmas) < 3
            or not noise.is_cuda or not torch.is_inference_mode_enabled()
            or model_options.get('model_function_wrapper') or model_options.get('context_handler')
            or 'multigpu_clones' in model_options
            or any(cond.get('hooks') or cond.get('control') for group in conditions for cond in group)
            or getattr(patcher, 'forced_hooks', None)
            or patcher.get_all_callbacks(CallbacksMP.ON_PREPARE_STATE)
            or patcher.get_all_callbacks(CallbacksMP.ON_APPLY_HOOKS)):
        return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)

    # Comfy packs compatible conditions according to available VRAM. Leave space
    # for its largest batch at the input resolution, including Progressive's last stage.
    batch_shape = (noise.shape[0] * sum(map(len, conditions)), *noise.shape[1:])
    packed_memory = 1.5 * guider.inner_model.memory_required(batch_shape)
    budget = min(_MAX_BYTES, patcher.get_free_memory(noise.device) - packed_memory - _BATCH_HEADROOM)
    if budget <= 0:
        return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)
    audit = options.get(TEXT_KV_AUDIT)
    if audit is not None:
        audit = audit()
    options[TEXT_KV_KEY] = cache = TextKV(audit, budget, block_count)
    try:
        return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)
    finally:
        options.pop(TEXT_KV_KEY, None)
        cache.entries.clear()


class TextKV:
    def __init__(self, audit, budget, block_count):
        self.block_count = block_count
        self.audit = audit
        self.budget = budget
        self.entries = {}
        self.reserved = 0

    def select(self, x, options):
        """Compare actual text bits once per denoiser call, including CFG order."""
        if (x.ndim != 3 or x.shape[-1] != 1024 or x.dtype != torch.bfloat16 or not x.is_cuda
                or not x.is_contiguous() or torch.cuda.current_device() != x.device.index
                or torch.cuda.is_current_stream_capturing()):
            return None
        if self.audit is not None:
            self.audit['text_kv_contexts'] = self.audit.get('text_kv_contexts', 0) + 1
        signature = (x.shape, x.device, torch.cuda.current_stream(x.device),
                     tuple(options.get('cond_or_uncond', ())), tuple(options.get('uuids', ())),
                     torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        bits = x.view(torch.int16)
        entry = self.entries.get(signature)
        if entry is not None:
            if torch.equal(entry.bits, bits):
                return entry
            # A stable CFG layout can carry scheduled or externally changed text.
            entry.reset(bits)
            return entry
        size = x.nbytes * (1 + self.block_count * 2 * 2)
        if self.reserved + size > self.budget:
            return None
        from comfy.model_management import get_free_memory

        if size > get_free_memory(x.device) // 4:
            return None
        self.reserved += size
        entry = self.entries[signature] = _TextEntry(bits, self.audit)
        return entry


class _TextEntry:
    def __init__(self, bits, audit):
        self.audit = audit
        self.reset(bits)

    def reset(self, bits):
        self.bits = bits.clone()
        self.outputs = {}

    def project(self, layer, x, project, ops, *, key_norm=None):
        def compute():
            result = project(layer, x)
            return result if key_norm is None else key_norm(result.unflatten(-1, (16, 128)))

        scale = key_norm.weight if key_norm is not None else None
        if key_norm is not None and (
                scale is None or getattr(key_norm, 'weight_function', None)
                or getattr(key_norm, 'bias_function', None) or getattr(key_norm, 'weight_lowvram_function', None)
                or getattr(key_norm, 'comfy_force_forward', False) or 'forward_comfy_cast_weights' in vars(key_norm)):
            return compute()
        norm_version = None if scale is None else scale._version
        norm_key = (key_norm, norm_version, None if key_norm is None else key_norm.eps)

        if type(layer) not in (ops.disable_weight_init.Linear, ops.manual_cast.Linear):
            return compute()
        weight = layer.weight
        if (layer.bias is not None or weight is None
                or (weight.device != x.device and not (weight.device.type == 'cpu' and layer.comfy_cast_weights))
                or weight.dtype != x.dtype or layer.weight_function or layer.bias_function
                or getattr(layer, 'weight_lowvram_function', None) or 'forward_comfy_cast_weights' in vars(layer)
                or layer._forward_hooks or layer._forward_pre_hooks):
            return compute()

        binding = vars(layer).get('forward')
        adapter_key = None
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
        cached = self.outputs.get(layer)
        if (cached is not None and cached[0] is weight and cached[1:4] == (version, adapter_key, norm_key)
                and cached[4] is scale):
            if self.audit is not None:
                self.audit['text_kv_hits'] = self.audit.get('text_kv_hits', 0) + 1
                if key_norm is not None:
                    self.audit['text_k_norm_hits'] = self.audit.get('text_k_norm_hits', 0) + 1
            return cached[5]
        result = compute()
        self.outputs[layer] = (weight, version, adapter_key, norm_key, scale, result)
        if self.audit is not None:
            self.audit['text_kv_projections'] = self.audit.get('text_kv_projections', 0) + 1
        return result
