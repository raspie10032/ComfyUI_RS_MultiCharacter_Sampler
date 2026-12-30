# SPDX-License-Identifier: GPL-3.0-only
"""Share the expensive part of duplicate Cosmos CFG rows within one block."""

import sys

import torch

from .anima_attention import sdpa_configuration
from .anima_boost_blackwell import _dynamic_lora
from .anima_boost_log import cfg_skip
from .anima_cosmos import COSMOS, EXTERNAL

_CONDITION = 'rs_cosmos_cfg_condition'


def int8_fast_ops(cls):
    """Identify an already loaded INT8 Fast extension without importing custom nodes."""
    if (cls.__module__ or '').endswith('.int8_quant'):
        return getattr(sys.modules.get(cls.__module__), 'Int8TensorwiseOps', None)


def _native_convrot(weight):
    params = getattr(weight, '_params', None)
    data = getattr(weight, '_qdata', None)
    return (isinstance(data, torch.Tensor) and data.dtype == torch.int8
            and getattr(params, 'convrot', False) and isinstance(getattr(params, 'scale', None), torch.Tensor)
            and isinstance(getattr(params, 'convrot_groupsize', None), int) and params.convrot_groupsize > 0)


def _convrot_lora(layer, patch, ops, *, text_only=False):
    # Only the original projection may interpret or repack quantized weights.
    # The same checkpoint can contain ordinary BF16 projections as well.
    cls = type(layer)
    fast = int8_fast_ops(cls)
    if fast is not None and cls is getattr(fast, 'Linear', None):
        # INT8 Fast bakes stochastic rounding into the resident weight. Only
        # reuse its text projection, never probe it with a different CFG batch.
        mode = getattr(fast, 'lora_mode', None)
        if (not (mode == 'None' or (text_only and mode == 'Stochastic'))
                or getattr(fast, 'dynamic_lora', True) or getattr(layer, 'lora_patches', None)):
            return False
        if not hasattr(layer, '_is_quantized'):
            return False
        if not layer._is_quantized:
            return _dynamic_lora(layer)
        return (type(patch) is getattr(sys.modules.get(cls.__module__), 'INT8LowVramPatch', None)
                and getattr(patch, 'module', None) is layer and getattr(patch, 'lora_mode', None) == mode
                and getattr(layer, '_is_per_row', False) and getattr(layer, '_use_convrot', False)
                and getattr(layer, 'comfy_cast_weights', False) and getattr(layer, '_v', None) is not None
                and not getattr(layer, 'bias_lowvram_function', None) and layer.bias is None
                and type(layer.weight) in (torch.Tensor, torch.nn.Parameter)
                and layer.weight.device.type == 'cpu' and layer.weight.dtype == torch.int8
                and isinstance(getattr(layer, 'weight_scale', None), torch.Tensor))

    # ComfyUI creates a distinct MixedPrecisionOps.Linear class for each loader.
    if (cls.__module__ != 'comfy.ops' or cls.__qualname__ != 'mixed_precision_ops.<locals>.MixedPrecisionOps.Linear'
            or cls.__bases__ != (torch.nn.Module, getattr(ops, 'MixedPrecisionOp', None))
            or getattr(layer, '_combined_linear', None) is not None or getattr(layer, 'pre_quant_scale', None) is not None):
        return False
    if not hasattr(layer, 'quant_format'):
        return False
    if layer.quant_format is None:
        return _dynamic_lora(layer)
    try:
        from comfy.model_patcher import LowVramPatch
    except ImportError:
        return False
    return (layer.quant_format == 'int8_tensorwise' and type(patch) is LowVramPatch
            and type(layer.weight) is getattr(ops, 'QuantizedTensor', None) and _native_convrot(layer.weight)
            and getattr(layer, 'comfy_cast_weights', False) and getattr(layer, '_v', None) is not None
            and not getattr(layer, 'bias_lowvram_function', None) and layer.bias is None
            and layer.weight.device.type == 'cpu' and layer.weight.dtype == torch.bfloat16)


def _stock_lora(layer, *, text_only=False):
    # A stock LoRA modifies the weight for both rows alike. The projection
    # still runs through ComfyUI with the live weight, including on the probe.
    try:
        from comfy import ops
        from comfy.weight_adapter import LoRAAdapter
    except ImportError:
        return False
    patch = getattr(layer, 'weight_lowvram_function', None)
    if patch is None:
        return False
    if type(layer) in (ops.disable_weight_init.Linear, ops.manual_cast.Linear):
        if not _dynamic_lora(layer):
            return False
    elif not _convrot_lora(layer, patch, ops, text_only=text_only):
        return False
    if getattr(patch, 'convert_func', None) is not None or getattr(patch, 'set_func', None) is not None:
        return False
    patches = getattr(patch, 'patches', None)
    entries = patches.get(getattr(patch, 'key', None)) if isinstance(patches, dict) else None
    return isinstance(entries, (tuple, list)) and bool(entries) and all(
        isinstance(entry, tuple) and len(entry) == 5 and type(entry[1]) is LoRAAdapter
        and type(entry[0]) in (int, float) and type(entry[2]) in (int, float)
        and 'calculate_weight' not in vars(entry[1])
        and entry[3] is None and entry[4] is None for entry in entries)


def _lora_state(layers, *, text_only=False):
    """Track resident weights by their ComfyUI signatures without holding tensors."""
    state = []
    for layer in layers:
        prefetch = getattr(layer, '_prefetch', None)
        signature = getattr(layer, '_v_signature', None)
        weight = getattr(layer, '_v_weight', None)
        # A transfer buffer without a signature can still hold an in-place
        # patch. Never call that linear a second time on the same prefetch.
        dtype = torch.int8 if getattr(layer, '_is_quantized', False) else torch.bfloat16
        if (signature is None or not isinstance(weight, torch.Tensor) or weight.dtype != dtype
                or not _stock_lora(layer, text_only=text_only) or getattr(layer, 'weight_function', None)
                or getattr(layer, 'bias_function', None)
                or (prefetch is not None and (not isinstance(prefetch, dict) or not prefetch.get('resident')
                                              or prefetch.get('signature') is None))):
            return None
        try:
            stamp = memoryview(signature).tobytes()
            if prefetch is not None and memoryview(prefetch['signature']).tobytes() != stamp:
                return None
        except (ValueError, TypeError):
            return None
        patch = layer.weight_lowvram_function
        entries = tuple((a, id(adapter), b) for a, adapter, b, _, _ in patch.patches[patch.key])
        quant = None
        if weight.dtype == torch.int8:
            quant = (id(layer.weight_scale), getattr(layer, '_convrot_groupsize', None), patch.lora_mode)
        elif getattr(layer, 'quant_format', None) == 'int8_tensorwise':
            if type(weight) is not type(layer.weight) or not _native_convrot(weight):
                return None
            quant = (id(weight._qdata), id(weight._params.scale), weight._params.convrot_groupsize)
        state.append((id(patch), patch.key, entries, stamp, id(weight), quant))
    return tuple(state)


def stock_cosmos(net, options, *, text_only=False):
    """Called under sample_text_kv's hook and sampler guards, once per sample."""
    wrappers = options.get('wrappers', {}).get('diffusion_model', {})
    if (net is None or not hasattr(net, 'blocks')
            or set(wrappers) not in ({COSMOS, 'rs_anima_boost'}, {EXTERNAL, 'rs_anima_boost'})
            or any(len(w) != 1 for w in wrappers.values())):
        return cfg_skip(options, 'incompatible diffusion wrappers or model')
    from comfy.ldm.cosmos import predict2
    from comfy.ldm.modules import attention

    backend = getattr(predict2, 'optimized_attention', None)
    if backend is not attention.attention_pytorch:
        # Cosmos passes Q/K/V containers. A patched container handler can
        # change the computation without changing the registered wrapper.
        kitchen = getattr(attention, 'attention_comfy_kitchen_int8', None)
        containers = getattr(attention, '_attention_comfy_kitchen_int8_containers', None)
        registry = getattr(attention, 'REGISTERED_ATTENTION_FUNCTIONS', {})
        if (backend is not kitchen or containers is None or registry.get('comfy_kitchen_int8') is not kitchen
                or getattr(backend, 'container_function', None) is not containers):
            return cfg_skip(options, 'unsupported default attention')
    for block in net.blocks:
        if not getattr(block.forward, 'rs_anima_boost', False):
            return cfg_skip(options, 'unpatched block')
        for attn in (block.self_attn, block.cross_attn):
            if (type(attn) is not predict2.Attention or attn.attn_op is not predict2.torch_attention_op
                    or not hasattr(attn, 'comfy_attention') or getattr(attn.comfy_attention, 'function', None) is not None
                    or 'compute_qkv' in vars(attn) or 'compute_attention' in vars(attn)):
                return cfg_skip(options, 'custom attention module')
        for layer in block.modules():
            if layer is block:
                continue
            if (any(k in vars(layer) for k in ('forward', 'forward_comfy_cast_weights', 'cast_weight'))
                    or getattr(layer, 'comfy_force_forward', False) or getattr(layer, 'weight_function', None)
                    or getattr(layer, 'bias_function', None) or getattr(layer, 'bias_lowvram_function', None)):
                return cfg_skip(options, 'custom layer or weight function')
            if (getattr(layer, 'lora_patches', None)
                    or (getattr(layer, 'weight_lowvram_function', None) is not None and not _stock_lora(layer, text_only=text_only))):
                return cfg_skip(options, 'unsupported dynamic weight patch')
    return True


def same_rows(*tensors):
    # BF16 comparison must preserve signed zero and NaN payloads.
    return bool(torch.stack([t[0].view(torch.int16).eq(t[1].view(torch.int16)).all()
                             for t in tensors]).all())


class CosmosCFG:
    """Validate a one-row block against the unmodified two-row ComfyUI block."""

    def __init__(self, audit=None, *, last_block=None, blocks=()):
        self.verified = {}
        self.padded = set()
        self.audit = audit
        self.last_block = last_block
        self.dynamic = {block: tuple(layer for layer in block.modules()
                                     if getattr(layer, 'weight_lowvram_function', None) is not None)
                        for block in blocks}
        self.lora_states = {}

    @staticmethod
    def shared_view(x):
        # A zero batch stride means both rows address the same bytes.
        return x.ndim == 5 and x.shape[:2] == (2, 2) and x.stride(0) == 0 and x[:1].is_contiguous()

    def _count(self, event):
        if self.audit is not None:
            self.audit[event] = self.audit.get(event, 0) + 1

    def run(self, compute, native, block, x, emb, context, offset, options, bundled):
        if (x.shape[:2] != (2, 2) or emb.shape != (2, 1, 2048)
                or tuple(options.get('cond_or_uncond', ())) not in ((0, 1), (1, 0))):
            cfg_skip(options, 'no two-row CFG pair')
            return compute(x, context)
        if options.get('rs_reference_frame') or options.get('optimized_attention_override') is not None:
            cfg_skip(options, 'reference frame patch' if options.get('rs_reference_frame') else 'attention override')
            return compute(x, context)
        if (not isinstance(context, torch.Tensor) or context.ndim != 3 or context.shape[0] != 2
                or offset is None or offset.shape != (2, 1, 6144)
                or x.dtype != torch.bfloat16 or x.is_neg() or not (x.is_contiguous() or self.shared_view(x))
                or any(t.dtype != torch.bfloat16 or t.device != x.device or not t.is_contiguous() or t.is_neg()
                       for t in (context, emb, offset))
                or (x.is_cuda and (torch.cuda.current_device() != x.device.index
                                   or torch.cuda.is_current_stream_capturing()))):
            cfg_skip(options, 'incompatible tensor layout or CUDA state')
            return compute(x, context)

        # The unpatched block stack reads the same three conditioning tensors
        # throughout one forward. _mark_diffusion_call creates fresh options
        # for every call, including changes to scheduled prompts. Reuse the
        # view itself so TextKV.select also runs just once per forward.
        condition = options.get(_CONDITION)
        if (condition is None or condition[0] is not context
                or condition[1] is not emb or condition[2] is not offset):
            caption = context[:1] if same_rows(context, emb, offset) else None
            options[_CONDITION] = (context, emb, offset, caption)
        else:
            caption = condition[3]
        if caption is None:
            cfg_skip(options, 'conditioning differs')
            return compute(x, context)

        key = (block, x.device, x.shape, context.shape, bundled, sdpa_configuration(),
               torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
               getattr(torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction_split_k', None))
        checked = self.verified.get(key)
        if checked is False:
            return native()
        if checked != 'paired' and x.stride(0) and not torch.equal(x[0].view(torch.int16), x[1].view(torch.int16)):
            cfg_skip(options, 'image rows differ')
            return compute(x, context)

        # Both frames stay together. On the first call return the unmodified
        # block even if the trial passed. No reference activations are cached.
        def trial(padded):
            if checked == 'paired':
                return compute(x.contiguous(), context)
            if padded:
                return compute(x[:1], caption, padded=True).expand_as(x)
            return compute(x[:1], caption).expand_as(x)

        rows = x[0].numel() // x.shape[-1]
        layout = key[1:]
        padded = checked == "padded" or (checked is None and layout in self.padded)
        layers = self.dynamic.get(block)
        if checked is None:
            expected = native()
            if layers:
                state = _lora_state(layers)
                if state is None:
                    self._count('cosmos_cfg_lora_unavailable')
                    return expected
            paired = False
            try:
                result = trial(padded)
                matches = torch.equal(result.view(torch.int16), expected.view(torch.int16))
                if (not matches and not padded and x.is_cuda and rows >= 2048 and rows % 1024
                        and (not layers or state == _lora_state(layers))):
                    del result
                    result = trial(True)
                    matches = torch.equal(result.view(torch.int16), expected.view(torch.int16))
                    if matches:
                        padded = True
                        self.padded.add(layout)
                        self._count('cosmos_cfg_padded')
                # A different GEMM batch can change the last bit. Verify the
                # regular two-row Boost separately before using it again.
                if not matches and bundled and (not layers or state == _lora_state(layers)):
                    del result
                    result = compute(x.contiguous(), context)
                    paired = matches = torch.equal(result.view(torch.int16), expected.view(torch.int16))
            except torch.OutOfMemoryError:
                # Only the probe needs both outputs at once. Keep the completed
                # native result and skip further probes for this block/layout.
                self.verified[key] = False
                self._count('cosmos_cfg_probe_oom')
                return expected
            if layers and matches:
                matches = state == _lora_state(layers)
                if matches:
                    self.lora_states[key] = state
                else:
                    cfg_skip(options, 'LoRA changed during probe')
            if paired and matches:
                self.verified[key] = 'paired'
                self._count('cosmos_cfg_paired_verified')
            else:
                self.verified[key] = "padded" if matches and padded else matches
            self._count('cosmos_cfg_verified' if matches and not paired else 'cosmos_cfg_rejected')
            return expected
        if layers:
            # A page can be evicted between steps without updating the layer's
            # signature until its next projection. Check again before exposing
            # a one-row result, even when the pre-call signature still matched.
            state = self.lora_states[key]
            result = trial(padded) if state == _lora_state(layers) else None
            if result is None or state != _lora_state(layers):
                del result
                self.verified[key] = False
                self._count('cosmos_cfg_lora_changed')
                return native()
        else:
            result = trial(padded)
        if checked == 'paired':
            self._count('cosmos_cfg_paired')
            return result
        self._count('cosmos_cfg_shared')
        # Only the guarded block stack sees a read-only expanded view. Restore
        # the original batch layout before the output head or any native block.
        if self.last_block is not None and block is not self.last_block:
            return result
        return result.contiguous()
