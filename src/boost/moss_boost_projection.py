# SPDX-License-Identifier: GPL-3.0-only
"""Exact INT8 ConvRot projections for the native MOSS Image block."""

from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
from functools import lru_cache, wraps
import json
from pathlib import Path
from struct import Struct, pack
from zipfile import BadZipFile, ZipFile

import torch

from . import portable_cuda
from .anima_boost_cuda import _context_cache, _module_from_image, _stream
from .anima_boost_cuda import _Kernel, _check, _driver, _encode_tensor_map


_BUNDLE = Path(__file__).with_name("moss_boost_projection_kernels.zip")
_ACTIVE = ContextVar("rs_moss_projection", default=None)
_ADALN = Struct("@5Qf")
_DESCRIPTOR = Struct("<128sIIQQ")


@lru_cache(maxsize=1)
def _manifest():
    with ZipFile(_BUNDLE) as bundle:
        return json.loads(bundle.read("manifest.json"))


@_context_cache
def _kernel(device, name):
    major, minor = torch.cuda.get_device_capability(device)
    arch = str(major * 10 + minor)
    driver = _driver()
    if portable_cuda.use_ptx(arch):
        image, metadata = portable_cuda.image(f"moss/{name}")
    else:
        with ZipFile(_BUNDLE) as bundle:
            image = bundle.read(f"{arch}/{name}.cubin")
        metadata = _manifest()[arch][name]
    with _module_from_image(driver, image) as module:
        return _Kernel(driver, module, **metadata)


@lru_cache(maxsize=512)
def _int8_tensor_map(pointer, rows, cols, tile_rows, tile_cols, swizzle):
    storage = ct.create_string_buffer(128 + 63)
    address = (ct.addressof(storage) + 63) & ~63
    _check(_encode_tensor_map(), address, 0, 2, pointer,
           (ct.c_uint64 * 2)(cols, rows), (ct.c_uint64 * 1)(cols),
           (ct.c_uint * 2)(tile_cols, tile_rows), (ct.c_uint * 2)(1, 1),
           0, swizzle, 2, 0)
    return _DESCRIPTOR.pack(ct.string_at(address, 128), rows, cols, cols, 1)


def _quantize(x, scale, shift, eps):
    rows = x.shape[1]
    quantized = torch.empty((rows, 3072), dtype=torch.int8, device=x.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    with torch.cuda.device(x.device):
        kernel = _kernel(x.device, "adaln")
        args = _ADALN.pack(x.data_ptr(), scale.data_ptr(), shift.data_ptr(),
                           quantized.data_ptr(), scales.data_ptr(), eps)
        kernel((rows, 1, 1), _stream(x.device, x, scale, shift), args)
    return quantized, scales


def _qkv(quantized, scales, weight, weight_scales, q_weight, k_weight, pe, angles, dimensions):
    rows = quantized.shape[0]
    q, k, v = (torch.empty((1, rows, 3072), dtype=torch.bfloat16, device=quantized.device)
               for _ in range(3))
    with torch.cuda.device(quantized.device):
        kernel = _kernel(quantized.device, "qkv" if angles is None else "qkv-captions")
        if kernel.tensor_maps:
            a, w = kernel.tensor_maps
            args = (_int8_tensor_map(quantized.data_ptr(), rows, 3072, *a["tile"], a["swizzle"])
                    + bytes(40)
                    + _int8_tensor_map(weight.data_ptr(), 9216, 3072, *w["tile"], w["swizzle"]))
        else:
            args = pack("@2Q", quantized.data_ptr(), weight.data_ptr())
        args += pack("@8Q", *(t.data_ptr() for t in (scales, weight_scales, q_weight, k_weight, pe, q, k, v)))
        if angles is not None:
            args += pack("@Q", angles.data_ptr())
        args += pack("@4i2Q", rows, *dimensions, 0, 0)  # Triton scratch pointers
        kernel(((rows + 127) // 128 * 72, 1, 1),
               _stream(quantized.device, quantized, scales, weight, weight_scales,
                       q_weight, k_weight, pe, angles), args)
    return q, k, v


def _plain_linear(linear):
    hooks = torch.nn.modules.module
    return (getattr(linear, "quant_format", None) == "int8_tensorwise"
            and not (hooks._global_forward_hooks or hooks._global_forward_pre_hooks
                     or linear._forward_hooks or linear._forward_pre_hooks or "forward" in vars(linear))
            and linear.bias is None and getattr(linear, "pre_quant_scale", None) is None
            and not getattr(linear, "_full_precision_mm", True)
            and not getattr(linear, "comfy_force_cast_weights", False)
            and not getattr(linear, "comfy_force_forward", False)
            and not linear.weight_function and not linear.bias_function)


def _linear_weight(weight, device):
    from comfy_kitchen.backends import cuda as kitchen
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    params = getattr(weight, "_params", None)
    if (params is None or params.transposed or not params.convrot
            or params.convrot_groupsize != 256):
        return None
    w, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
    return w.contiguous(), kitchen._int8_weight_scale_arg(scale, device)


def _native_gemm(quantized, scales, weight, weight_scales, x):
    from comfy_kitchen.backends import cuda as kitchen

    if weight_scales.numel() not in (1, weight.shape[0]):
        return None
    weight_scales = weight_scales.reshape(-1).expand(weight.shape[0]).contiguous()
    out = x.new_empty((quantized.shape[0], weight.shape[0]))
    empty = kitchen._empty_cuda_tensor(x.device, x.dtype)
    operands = (quantized, weight, scales, weight_scales, empty, out)
    if kitchen._C.cutlass_int8_dequant(*(kitchen._wrap_for_dlpack(t) for t in operands),
                                       kitchen.DTYPE_TO_CODE[x.dtype],
                                       _stream(x.device, *operands)):
        return out.unsqueeze(0)
    return None


def _caption_rotation(x, routing):
    state = routing.state
    if state is None or len(state["lengths"]) != 3:
        return None, (0, 0, 0)
    from .joint_engine import _moss_caption_tables

    image = state["image_tokens"]
    common, first, _ = state["lengths"]
    key = ("moss_caption_angles", tuple(state["lengths"]), x.device)
    cache = routing.grid_groups
    with routing.pause_malloc_graph():
        angles = cache.get(key)
        if angles is None:
            tables = _moss_caption_tables(x.device, 128, state["lengths"])
            angles = torch.stack([torch.cat(pair) for pair in tables.values()])
            cache[key] = angles
    return angles, (image + common, image + common + first, image)


def _try_qkv(operands, weight, weight_scales, x, boost, routing, rope):
    import comfy.ops
    from comfy_kitchen.backends import cuda as kitchen

    q_norm, k_norm, pe = rope
    rows = x.shape[1]
    if (not 1800 <= rows <= 6400 or weight.shape != (9216, 3072)
            or weight.dtype != torch.int8 or weight.is_neg() or weight.device != x.device or weight.data_ptr() % 16
            or weight_scales.numel() not in (1, 9216) or weight_scales.dtype != torch.float32
            or pe.shape != (1, rows, 1, 64, 2, 2)
            or pe.dtype != torch.float32 or pe.device != x.device or not pe.is_contiguous()
            or q_norm.eps != 1e-6 or k_norm.eps != q_norm.eps
            or q_norm.weight_function or k_norm.weight_function):
        return None
    angles, dimensions = _caption_rotation(x, routing)
    key = ("qkv", rows, dimensions, weight_scales.shape, weight_scales.stride())
    if boost.exact.get(key) is False:
        return None
    weight_scales = weight_scales.reshape(-1).expand(9216).contiguous()
    with (comfy.ops.CastBiasWeightContext(q_norm, x, offloadable=True) as (wq, bq),
          comfy.ops.CastBiasWeightContext(k_norm, x, offloadable=True) as (wk, bk)):
        if (bq is not None or bk is not None
                or any(t is None or t.shape != (128,) or t.dtype != x.dtype or not t.is_contiguous()
                       for t in (wq, wk))):
            return None
        if any(t.device != x.device or t.is_neg() or t.data_ptr() % 16
               for t in (weight_scales, wq, wk, pe, angles) if t is not None):
            return None
        try:
            actual = _qkv(*operands, weight, weight_scales, wq, wk, pe, angles, dimensions)
        except torch.cuda.OutOfMemoryError:
            raise
        except (BadZipFile, KeyError, OSError, RuntimeError) as error:
            # A driver may accept AdaLN but reject a particular QKV kernel.
            boost.exact[key] = False
            boost.audit.setdefault("qkv_fallback_reason", str(error))
            boost.count("qkv_fallbacks")
            return None
        if key not in boost.exact:
            dense = _native_gemm(*operands, weight, weight_scales, x)
            if dense is None:
                boost.exact[key] = False
                return None
            q, k, v = dense.split(3072, dim=-1)
            q, k = kitchen.rms_rope_split_half(q.unflatten(-1, (24, 128)),
                                              k.unflatten(-1, (24, 128)),
                                              pe, wq, wk, q_norm.eps)
            q, k = q.flatten(2), k.flatten(2)
            if angles is not None:
                from .joint_engine import moss_caption_positions
                state = routing.state
                q, k = (moss_caption_positions(t, 24, state["lengths"], state["image_tokens"])
                        for t in (q, k))
            if not boost.verify(key, (q, k, v), actual):
                return None
    if angles is not None:
        routing.state["moss_rotated_qk"] = actual[:2]
    boost.count("qkv_rope_calls")
    return actual


def _project_input(x, norm, mod, index, linear, boost, routing, rope=None):
    if not _plain_linear(linear):
        return None
    import comfy.ops
    from comfy_kitchen.backends import cuda as kitchen

    if (getattr(kitchen, "_DISABLE_CUTLASS_INT8", True)
            or x.is_neg() or x.data_ptr() % 16 or linear.in_features != 3072
            or any(t.numel() != 3072 or t.dtype != x.dtype or t.device != x.device or t.is_neg()
                   or not t.is_contiguous()
                   for t in (mod[index], mod[index + 1]))):
        return None
    key = ("adaln", index, x.shape, x.stride(), norm.eps)
    if boost.exact.get(key) is False:
        return None
    try:
        if (not kitchen._cuda_device_supports_cutlass_int8_dequant(x)
                or kitchen._prefer_cublas_int8_fallback(x.shape[1], linear.out_features, 3072, x.get_device())
                or not kitchen._convrot_fused_shared_memory_fits(x.view(-1, 3072), 3072, 256)):
            return None
        with comfy.ops.CastBiasWeightContext(norm, x, offloadable=True) as (weight, bias):
            if weight is None or weight.dtype != x.dtype or bias is not None:
                return None
            scale = weight * (1 + mod[index + 1]) - 1
            shift = mod[index]
            operands = _quantize(x, scale, shift, norm.eps)
            if key not in boost.exact:
                normal = kitchen.rms_adaln(x, scale, shift, norm.eps)
                reference = kitchen.quantize_int8_rowwise_convrot64(normal.reshape(-1, 3072), 256)
                if not boost.verify(key, reference, operands):
                    return None

        comfy.ops.run_every_op()
        with comfy.ops.CastBiasWeightContext(
            linear, input=None, dtype=linear.weight.dtype, device=x.device, bias_dtype=x.dtype,
            offloadable=True, compute_dtype=x.dtype, want_requant=True,
        ) as (weight, bias):
            weights = _linear_weight(weight.to(dtype=x.dtype), x.device)
            if weights is None or bias is not None:
                return None
            actual = _try_qkv(operands, *weights, x, boost, routing, rope) if rope is not None else None
            if actual is None:
                actual = _native_gemm(*operands, *weights, x)
            if actual is not None:
                boost.count("fused_ada_calls")
            return actual
    except torch.cuda.OutOfMemoryError:
        raise
    except (AttributeError, BadZipFile, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        boost.exact[key] = False
        boost.audit.setdefault("projection_fallback_reason", str(error))
        boost.count("projection_fallbacks")
        return None


def _block(original, block, residual_projection, *, native_routing=None):
    @wraps(original)
    def forward(x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None):
        routing = _ACTIVE.get() if native_routing is None else native_routing
        if (routing is None or ref is not None or ref_kv is not None or kv_out is not None
                or mask is not None or not block.fused_qkv or block.num_heads != 24
                or x.ndim != 3 or x.shape[0] != 1 or not 1024 < x.shape[1] <= 6400 or x.shape[-1] != 3072
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            return original(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask)

        from comfy import ops
        from comfy.ldm.moss_image import model
        from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
        boost = routing.moss_boost
        options = transformer_options if transformer_options is not None else {}
        if routing.state is not None:
            routing.state.pop("moss_rotated_qk", None)
        if (native_routing is None and boost.active
                and type(block.proj["ffn_down"].weight) in (torch.Tensor, torch.nn.Parameter)
                and block.proj["ffn_down"].weight.dtype == torch.bfloat16):
            from .moss_blackwell import dense_forward
            result = dense_forward(None, model, block, x, mod, pe, options, regional=boost)
            if result is not None:
                return result
        qkv = _project_input(x, block.norm1, mod, 0, block.proj["qkv"], boost, routing,
                             (block.q_norm, block.k_norm, pe))
        if qkv is None:
            qkv = block.proj["qkv"](model.modulate(x, block.norm1, mod, 0, None))
        if isinstance(qkv, tuple):
            out = optimized_attention(*(AttentionTensorContainer(t) for t in qkv), block.num_heads,
                                      mask=None, transformer_options=options,
                                      preferred_attention=block.comfy_attention)
        else:
            q, k, v = qkv.chunk(3, dim=-1)
            out = model.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads,
                                  block.comfy_attention, options)
            del q, k, v
        del qkv
        # Return the final result in the caller-owned residual. The temporary
        # first projection is consumed entirely inside this allocation region.
        destination = x
        projected = residual_projection(boost, x, block.proj["o"], out, mod[2])
        if projected is None:
            x = model.residual(x, block.proj["o"](out), mod, 2, None)
        else:
            x = projected
        del out, projected
        y = _project_input(x, block.norm2, mod, 3, block.proj["ffn_up_gate"], boost, routing)
        if y is None:
            y = block.proj["ffn_up_gate"](model.modulate(x, block.norm2, mod, 3, None))
        down = block.proj["ffn_down"]
        projected = residual_projection(boost, x, down, y, mod[5], "situ")
        if projected is None:
            projected = model.residual(x, ops.linear_input_act(down, y, "situ"), mod, 5, None)
        if projected is not destination:
            destination.copy_(projected)
        return destination

    return forward


@contextmanager
def projection_scope(routing, model):
    from comfy import model_management
    from comfy.ldm.moss_image import model as core
    from .moss_generic import _native_core, _cuda_backend
    from .moss_boost_residual import residual_projection

    if (model_management.in_training or type(model) is not core.MOSSImage
            or not _cuda_backend() or not _native_core(core) or not hasattr(model, "layers")
            or not all(type(block) is core.Block and "forward" not in vars(block)
                       and not block._forward_pre_hooks and not block._forward_hooks
                       for block in model.layers)):
        yield
        return
    installed = []
    token = _ACTIVE.set(routing)
    try:
        for block in model.layers:
            replacement = _block(block.forward, block, residual_projection)
            installed.append((block, replacement))
            block.forward = replacement
        yield
    finally:
        for block, replacement in reversed(installed):
            if vars(block).get("forward") is replacement:
                vars(block).pop("forward", None)
        _ACTIVE.reset(token)
