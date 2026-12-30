# SPDX-License-Identifier: GPL-3.0-only
"""Reuse one native INT8 ConvRot activation only within an adjacent projection pair."""
from functools import wraps

import torch

from .gate_patterns import _has_hooks, _is_native_binding, _has_method_override
from .krea2_boost import _native_linears, _plain, _same_bits, _source_signature
from .moss_boost_projection import _linear_weight, _native_gemm, _plain_linear

_ERRORS = (AttributeError, ImportError, KeyError, NotImplementedError, OSError, RuntimeError, TypeError, ValueError)


def _backend():
    try:
        from comfy import ops
        from comfy_kitchen import registry
        from comfy_kitchen.backends import cuda as ck
        from comfy_kitchen.exceptions import NoCapableBackendError
        if (ops.QUANT_ALGOS["int8_tensorwise"]["quantize_input"] is False
                and _source_signature(ck.int8_linear) == 'a9c8feacefc697e55428af76'
                and _source_signature(ck.quantize_int8_rowwise_convrot64) == '97b6bbb2c8285cca24ec95ca'
                and not ck._DISABLE_CUTLASS_INT8 and ck._CONVROT_FUSED_MAX_K >= 3072):
            try:
                if registry.get_capable_backend("int8_linear") == "cuda":
                    return ck
            except NoCapableBackendError:
                pass
    except torch.cuda.OutOfMemoryError:
        raise
    except _ERRORS:
        pass
    return None


def _compatible(layer, width):
    # Never bypass mixed-precision hooks or weight overrides, including ones
    # installed after the sampler wrapper selected these blocks.
    return (isinstance(layer, torch.nn.Module) and _plain(layer) and not _has_hooks(layer)
            and not _has_method_override(layer, "forward_comfy_cast_weights")
            and not _has_method_override(layer, "_forward")
            and getattr(layer, "in_features", None) == 3072 and getattr(layer, "out_features", None) == width
            and hasattr(layer, "bias") and hasattr(layer, "weight_function") and hasattr(layer, "bias_function")
            and _plain_linear(layer)
            and getattr(layer, 'layout_type', None) is not None and not hasattr(layer, '_v')
            and not getattr(layer, 'weight_lowvram_function', None)
            and not getattr(layer, 'bias_lowvram_function', None))


def _pair(block):
    if not getattr(block, 'fused_qkv', False):
        return False
    a, b = getattr(block, 'qkv', None), getattr(block, 'mlp_in', None)
    return (_compatible(a, 9216) and _compatible(b, 18432) and _native_linears(a, b)
            and type(a) is type(b) and _source_signature(type(a).forward) == 'c96c6dfa6a0e300ef18f474d'
            and _source_signature(type(a).forward_comfy_cast_weights) == '84c24ec9353b29facda9454d'
            and _source_signature(type(a)._forward) == 'd8ae13d2cbb06b33cd2c4aa7')


def _project(ops, x, op, pair):
    if not isinstance(op.weight, ops.QuantizedTensor):
        return None
    with ops.CastBiasWeightContext(op, input=None, dtype=op.weight.dtype, device=x.device,
                                   bias_dtype=x.dtype, offloadable=True, compute_dtype=x.dtype,
                                   want_requant=True) as (weight, bias):
        if bias is not None or getattr(weight, '_layout_cls', None) != 'TensorWiseINT8Layout':
            return None
        weights = _linear_weight(weight.to(dtype=x.dtype), x.device)
        if weights is None:
            return None
        w, scale = weights
        if (w.shape != (op.out_features, 3072) or w.dtype != torch.int8
                or scale.numel() not in (1, w.size(0)) or scale.dtype != torch.float32
                or w.device != x.device or scale.device != x.device or w.data_ptr() % 16):
            return None
        return _native_gemm(*pair, *weights, x)


class _Call:
    """Run the stock block. The two linears see exactly the same x, consecutively."""
    def __init__(self, block, ck, checked, audit):
        self.block, self.ck, self.checked, self.audit = block, ck, checked, audit
        self.inputs = None

    def __getattr__(self, name):
        return getattr(self.block, name)

    def qkv(self, x):
        from comfy import ops

        self.inputs = None
        a, b = self.block.qkv, self.block.mlp_in
        if (type(x) is not torch.Tensor or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 3072 or not 1024 <= x.shape[1] <= 16384
                or x.data_ptr() % 16 or x.is_neg() or x.device.index != torch.cuda.current_device()
                or not _compatible(a, 9216) or not _compatible(b, 18432)):
            return a(x)
        key = (x.device, x.shape[1])
        enabled = self.checked.get(key)
        if enabled is False:
            return a(x)
        ops.run_every_op()
        ck = self.ck
        try:
            dense = x.view(-1, 3072)
            if enabled is None and (
                    not ck._cuda_device_supports_cutlass_int8_dequant(x)
                    or not ck._convrot_fused_shared_memory_fits(dense, 3072, 256)
                    or any(ck._prefer_cublas_int8_fallback(x.size(1), n, 3072, x.get_device())
                           for n in (9216, 18432))):
                out = None
            else:
                pair = ck.quantize_int8_rowwise_convrot64(dense, 256)
                out = _project(ops, x, a, pair)
        except torch.cuda.OutOfMemoryError:
            raise
        except _ERRORS:
            out = None
        if out is None:
            self.checked[key] = False
            return a(x)
        if enabled is None:
            ref = a(x)
            if not _same_bits(ref, out):
                self.checked[key] = False
                self.audit('pair_mismatch')
                return ref
        self.inputs = (x, pair, key)
        return out

    def mlp_in(self, x):
        from comfy import ops

        op = self.block.mlp_in
        saved, self.inputs = self.inputs, None
        if saved is None or saved[0] is not x:
            return op(x)
        _, pair, key = saved
        ops.run_every_op()
        try:
            out = _project(ops, x, op, pair)
        except torch.cuda.OutOfMemoryError:
            raise
        except _ERRORS:
            out = None
        if out is None:
            self.checked[key] = False
            return op(x)
        if key not in self.checked:
            ref = op(x)
            self.checked[key] = _same_bits(ref, out)
            if not self.checked[key]:
                self.audit('pair_mismatch')
                return ref
        self.audit('pair_reuse')
        return out


def build_pair(block, original, checked, audit):
    if type(block).__module__ != 'comfy.ldm.flux3.model' or type(block).__name__ != 'Block':
        return None
    try:
        from comfy import model_management
        from comfy.ldm.flux3.model import Block
    except ImportError:
        return None
    if (type(block) is not Block or not _is_native_binding(original, block, Block.forward)
            or _source_signature(Block.forward) != 'fd591de7d54d70abe59721a4'
            or not _plain(block) or _has_hooks(block) or not _pair(block)):
        return None
    ck = _backend()
    if ck is None:
        return None

    a, b = block.qkv, block.mlp_in

    @wraps(original)
    def forward(*args, **kwargs):
        if (model_management.in_training or block.training or not torch.is_inference_mode_enabled()
                or torch.compiler.is_compiling() or torch.is_autocast_enabled("cuda")
                or _has_hooks(block) or block.qkv is not a or block.mlp_in is not b
                or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing()):
            return original(*args, **kwargs)
        return original.__func__(_Call(block, ck, checked, audit), *args, **kwargs)

    return forward
