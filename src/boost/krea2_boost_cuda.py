# SPDX-License-Identifier: GPL-3.0-only
"""Bundled BF16 kernels for Krea 2 inference."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from struct import Struct
from threading import Lock
from zipfile import ZipFile

import torch
from torch.nn import functional as F

from . import portable_cuda
from .anima_boost_cuda import _arch, _check, _driver, _Kernel, _pointer, supports_bundled_cuda_platform


BUNDLE = Path(__file__).with_name("krea2_boost_kernels.zip")
_THREADS = 128
_POINTWISE_TILE = _THREADS * 8
_INT_LIMIT = 2**31 - 1
_AFFINE = Struct("@5Q3if")
_ROTARY = Struct("@4Q8if")
_ACTIVATION = Struct("@4Q2I")
_RESIDUAL = Struct("@4Q4I")
_GROUPS = {
    "norm": ("norm_affine_6144", "norm_rope_128"),
    "pointwise": ("swiglu", "attention_gate", "gated_residual"),
}
_activation_tables = {}
_activation_lock = Lock()


@lru_cache(maxsize=None)
def _kernels(device, arch, group):
    driver = _driver()
    if portable_cuda.use_ptx(arch):
        image, _ = portable_cuda.image(f"krea/{group}")
    else:
        with ZipFile(BUNDLE) as bundle:
            image = bundle.read(f"{arch}/{group}.cubin")
    module = _pointer()
    _check(driver.cuModuleLoadData, ct.byref(module), ct.cast(ct.c_char_p(image), _pointer))
    try:
        return {symbol: _Kernel(driver, module, symbol, _THREADS, 0) for symbol in _GROUPS[group]}
    except Exception:
        driver.cuModuleUnload(module)
        raise


def _launch(x, group, symbol, grid, arguments):
    with torch.cuda.device(x.device):
        kernel = _kernels(x.device, _arch(x.device), group)[symbol]
        kernel(grid, torch.cuda.current_stream(x.device).cuda_stream, arguments)


def _eligible(x, *others):
    return (
        x.is_cuda and x.dtype == torch.bfloat16 and 0 < x.numel() <= _INT_LIMIT
        and torch.is_inference_mode_enabled()
        and not x.is_neg() and all(other.device == x.device and other.dtype == x.dtype
                                   and not other.is_neg() for other in others)
        and supports_bundled_cuda_platform() and not torch.version.hip
        and torch.cuda.get_device_capability(x.device)[0] >= 8
    )


def _norm_eligible(norm, x, width):
    weight = norm.scale
    return (
        _eligible(x, weight)
        and x.size(-1) == width and x.stride(-1) == 1 and x.data_ptr() % 8 == 0
        and all(stride % 4 == 0 and 0 <= stride <= _INT_LIMIT for stride in x.stride()[:-1])
        and sum((size - 1) * stride for size, stride in zip(x.shape, x.stride())) <= _INT_LIMIT
        and weight.shape == (width,) and weight.is_contiguous() and weight.data_ptr() % 8 == 0
        and "forward" not in vars(norm) and not norm._forward_hooks and not norm._forward_pre_hooks
    )


def _batch_stride(tensor, x):
    if tensor.shape[-1:] != x.shape[-1:] or tensor.stride(-1) != 1:
        return None
    if tensor.ndim == 1 or (tensor.ndim == 2 and tensor.size(0) == 1):
        return 0
    if tensor.ndim == 3 and tensor.size(1) == 1:
        if tensor.size(0) == 1:
            return 0
        if tensor.size(0) == x.size(0) and tensor.stride(0) <= _INT_LIMIT:
            return tensor.stride(0)
    return None


def norm_affine(norm, x, scale, shift):
    if x.ndim != 3 or not x.is_contiguous() or not _norm_eligible(norm, x, 6144):
        return None
    if any(t.device != x.device or t.dtype != x.dtype or t.is_neg() or t.data_ptr() % 8 for t in (scale, shift)):
        return None
    scale_stride = _batch_stride(scale, x)
    shift_stride = _batch_stride(shift, x)
    if scale_stride is None or shift_stride is None or scale_stride % 4 or shift_stride % 4:
        return None
    if (x.size(0) - 1) * max(scale_stride, shift_stride) > _INT_LIMIT:
        return None
    out = torch.empty_like(x)
    arguments = _AFFINE.pack(x.data_ptr(), norm.scale.data_ptr(), scale.data_ptr(), shift.data_ptr(),
                             out.data_ptr(), x.size(1), scale_stride, shift_stride, norm.eps)
    _launch(x, "norm", "norm_affine_6144", (x.numel() // 6144, 1, 1), arguments)
    return out


def norm_rotary(norm, x, freqs):
    if (x.ndim != 4 or not _norm_eligible(norm, x, 128)
            or freqs.device != x.device or freqs.dtype != torch.float32
            or freqs.ndim != 6 or freqs.shape[1:] != (1, x.size(2), 64, 2, 2)
            or freqs.size(0) not in (1, x.size(0)) or freqs.numel() > _INT_LIMIT
            or freqs.is_neg() or not freqs.is_contiguous() or freqs.data_ptr() % 16):
        return None
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    rows = x.numel() // 128
    freq_stride = 0 if freqs.size(0) == 1 else freqs.stride(0) // 4
    # Match the fused multiply/add operand order of Comfy's CUDA RoPE path.
    arguments = _ROTARY.pack(x.data_ptr(), norm.scale.data_ptr(), freqs.data_ptr(), out.data_ptr(),
                             rows, x.size(1), x.size(2), *x.stride()[:3], freq_stride, 1, norm.eps)
    _launch(x, "norm", "norm_rope_128", ((rows + 3) // 4, 1, 1), arguments)
    return out


def _activation_table(device, operation):
    # Build from this installation's eager CUDA operators for all BF16 encodings.
    key = device, operation
    stream = torch.cuda.current_stream(device)
    cached = _activation_tables.get(key)
    if cached is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        with _activation_lock:
            cached = _activation_tables.get(key)
            if cached is None:
                codes = torch.arange(1 << 16, dtype=torch.int32, device=device).to(torch.int16)
                table = operation(codes.view(torch.bfloat16))
                ready = torch.cuda.Event()
                ready.record(stream)
                cached = _activation_tables[key] = table, ready, stream
    table, ready, origin = cached
    if origin != stream:
        stream.wait_event(ready)
    return table


def _activation_mul(x, gate, symbol, operation):
    if not _eligible(x, gate) or x.shape != gate.shape or not x.is_contiguous() or not gate.is_contiguous():
        return None
    with torch.cuda.device(x.device):
        table = _activation_table(x.device, operation)
        if table is None:
            return None
        out = torch.empty_like(x)
        count = x.numel()
        aligned = (x.data_ptr() | gate.data_ptr()) % 16 == 0
        arguments = _ACTIVATION.pack(x.data_ptr(), gate.data_ptr(), table.data_ptr(), out.data_ptr(),
                                     count, aligned)
        _launch(x, "pointwise", symbol, ((count + _POINTWISE_TILE - 1) // _POINTWISE_TILE, 1, 1), arguments)
    return out


def swiglu(gate, up):
    return _activation_mul(up, gate, "swiglu", F.silu)


def attention_gate(out, gate):
    return _activation_mul(out, gate, "attention_gate", torch.sigmoid)


def gated_residual(x, gate, raw):
    if (x.ndim != 3 or x.size(0) > 65535 or x.shape != raw.shape or not _eligible(x, gate, raw)
            or not x.is_contiguous() or not raw.is_contiguous()):
        return None
    stride = _batch_stride(gate, x)
    if stride is None:
        return None
    out = torch.empty_like(x)
    elements = x.numel() // x.size(0)
    aligned = ((x.data_ptr() | gate.data_ptr() | raw.data_ptr()) % 16 == 0
               and x.size(2) % 8 == 0 and stride % 8 == 0)
    arguments = _RESIDUAL.pack(x.data_ptr(), gate.data_ptr(), raw.data_ptr(), out.data_ptr(),
                               elements, x.size(2), stride, aligned)
    _launch(x, "pointwise", "gated_residual",
            ((elements + _POINTWISE_TILE - 1) // _POINTWISE_TILE, x.size(0), 1), arguments)
    return out
