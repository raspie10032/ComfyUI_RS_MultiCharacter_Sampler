# SPDX-License-Identifier: GPL-3.0-only
"""Fuse MOSS ConvRot INT8 projection and its BF16 gated residual."""

from contextlib import nullcontext
from struct import pack
from zipfile import BadZipFile

import torch


def _quantize_situ(boost, dense, kitchen):
    from .moss_boost_projection import _kernel

    rows = dense.shape[0]
    if (rows < 1800 or dense.data_ptr() % 8
            or torch.cuda.get_device_capability(dense.device) != (12, 0)):
        return None
    threads = 512 if rows >= 3800 else 256
    key = ("situ", dense.device, rows, threads)
    check = boost.exact.get(key)
    if check is False:
        return None
    stream = torch.cuda.current_stream(dense.device)
    tables = boost.__dict__.setdefault("_situ_tables", {})
    table = tables.get(stream)
    if (table is None or check is None) and torch.cuda.is_current_stream_capturing():
        return None
    try:
        kernel = _kernel(dense.device, f"situ-{threads}")
        if table is None:
            # Build and consume on the same stream. Keeping a separate table per
            # stream gives every consumer an ordered initialization and lifetime.
            try:
                from comfy.model_prefetch import pause_malloc_graph
            except ImportError:
                pause_malloc_graph = nullcontext
            # The table belongs to the patcher and survives sampling invocations.
            with pause_malloc_graph():
                table = torch.empty(2 * 65536, dtype=torch.float32, device=dense.device)
                build_table = _kernel(dense.device, "situ-table")
                build_table((256, 1, 1), stream.cuda_stream, pack("@Q", table.data_ptr()))
            tables[stream] = table
        quantized = torch.empty((rows, 8192), dtype=torch.int8, device=dense.device)
        scales = torch.empty((rows, 1), dtype=torch.float32, device=dense.device)
        args = pack("@4Q", *(t.data_ptr() for t in (dense, quantized, scales, table)))
        kernel((rows, 1, 1), stream.cuda_stream, args)
        result = (quantized, scales)
        if check is None:
            reference = kitchen.quantize_int8_rowwise_convrot64(dense, 256, input_act="situ")
            if not boost.verify(key, reference, result):
                return reference
    except (BadZipFile, KeyError, OSError, RuntimeError, TypeError, ValueError):
        boost.exact[key] = False
        return None
    boost.count("vector_situ_calls")
    return result


def residual_projection(boost, x, linear, inputs, mod, activation=None):
    """Return the fused residual or leave x intact for the ordinary projection."""
    from .moss_boost_projection import _linear_weight, _plain_linear

    if (activation not in (None, "situ") or not _plain_linear(linear)
            or not torch.is_inference_mode_enabled() or not x.is_cuda or x.dtype != torch.bfloat16
            or not x.is_contiguous() or x.ndim != 3 or x.shape[0] != 1 or x.shape[1] <= 2
            or x.shape[-1] != 3072 or x.data_ptr() % 16
            or mod.shape not in ((3072,), (1, 3072), (1, 1, 3072))
            or mod.device != x.device or mod.dtype != x.dtype
            or inputs.device != x.device or inputs.dtype != x.dtype or inputs.ndim != 3
            or inputs.shape[:2] != x.shape[:2]):
        return None

    from comfy import ops

    rows, channels = x.shape[1:]
    width = 8192 if activation == "situ" else 3072
    if inputs.shape[-1] != width * (2 if activation == "situ" else 1):
        return None
    key = ("residual", x.device, rows, activation, inputs.stride())
    if boost.exact.get(key) is False:
        return None
    try:
        from comfy_kitchen.backends import cuda as kitchen

        if (kitchen._DISABLE_CUTLASS_INT8
                or not kitchen._cuda_device_supports_cutlass_int8_dequant(x)
                or kitchen._prefer_cublas_int8_fallback(rows, channels, width, x.get_device())):
            return None
        launch = kitchen._C.cutlass_int8_dequant_residual
        with torch.cuda.device(x.device):
            check = key not in boost.exact
            if check and torch.cuda.is_current_stream_capturing():
                return None
            ops.run_every_op()
            cast = dict(offloadable=True, compute_dtype=x.dtype, want_requant=True)
            if activation is None:
                cast.update(dtype=linear.weight.dtype, device=x.device, bias_dtype=x.dtype)
            else:
                cast.update(input=inputs)
            with ops.CastBiasWeightContext(linear, **cast) as (weight, bias):
                if activation is None:
                    weight = weight.to(dtype=x.dtype)
                weights = _linear_weight(weight, x.device)
                if weights is None or bias is not None:
                    return None
                quantized_weight, weight_scale = weights
                if (quantized_weight.shape != (channels, width) or quantized_weight.device != x.device
                        or quantized_weight.dtype != torch.int8 or weight_scale.numel() not in (1, channels)):
                    return None
                dense = inputs.reshape(rows, -1).contiguous()
                if not kitchen._convrot_fused_shared_memory_fits(dense, width, 256):
                    return None
                operands = _quantize_situ(boost, dense, kitchen) if activation == "situ" else None
                if operands is None:
                    operands = kitchen.quantize_int8_rowwise_convrot64(dense, 256, input_act=activation)
                quantized, scales = operands
                weight_scale = weight_scale.reshape(-1).expand(channels).contiguous()
                empty = kitchen._empty_cuda_tensor(x.device, x.dtype)
                gate = kitchen._gemm_vector_arg(mod.reshape(channels), x.device, x.dtype)
                residual = x.view(rows, channels)
                # The native dispatcher can report failure after enqueuing the
                # kernel, so keep its destination independent of the residual.
                result = torch.empty_like(residual)
                tensors = (quantized, quantized_weight, scales, weight_scale, empty, gate, residual, result)
                launched = launch(
                    *(kitchen._wrap_for_dlpack(t) for t in tensors),
                    kitchen.DTYPE_TO_CODE[x.dtype],
                    torch.cuda.current_stream(x.device).cuda_stream,
                )
            if not launched:
                boost.exact[key] = False
                return None
            result = result.view_as(x)
            if check:
                projected = linear(inputs) if activation is None else ops.linear_input_act(linear, inputs, activation)
                reference = torch.addcmul(x, projected, mod)
                if not boost.verify(key, reference, result):
                    return None
    except (AttributeError, ImportError, KeyError, RuntimeError, TypeError, ValueError):
        boost.exact[key] = False
        return None

    boost.count("residual_calls")
    return result
