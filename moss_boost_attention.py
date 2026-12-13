# SPDX-License-Identifier: GPL-3.0-only
"""Launch packaged MOSS masked attention on PyTorch's current CUDA stream."""

import ctypes as ct
import json
from functools import lru_cache
from pathlib import Path
from struct import Struct
from zipfile import BadZipFile, ZipFile

import torch

from . import portable_cuda
from .anima_boost_cuda import _Kernel, _check, _driver, _encode_tensor_map, _pointer, _tensor_map


_BUNDLE = Path(__file__).with_name("moss_boost_attention_kernels.zip")
_ADA_ARGS = Struct("@5Q8i2Q")
_TMA_Q = Struct("@Q")
_TMA_TAIL = Struct("@2Q4i2Q")
_HEAD_WIDTH = 128
_HEADS = 24
_CHANNELS = _HEADS * _HEAD_WIDTH
_QUERY_TILE = 64
_DESCRIPTOR = Struct("<128sIIQQ")


@lru_cache(maxsize=16)
def _load_kernel(device, arch, name):
    try:
        if portable_cuda.use_ptx(str(arch)):
            image, metadata = portable_cuda.image(f"moss/{name}")
        else:
            with ZipFile(_BUNDLE) as bundle:
                metadata = json.loads(bundle.read("manifest.json"))[f"{arch}/{name}"]
                image = bundle.read(f"{arch}/{name}.cubin")
    except (BadZipFile, KeyError, ValueError) as error:
        raise RuntimeError(f"Invalid packaged MOSS Boost kernel for sm_{arch}") from error

    driver = _driver()
    module = _pointer()
    _check(driver.cuModuleLoadData, ct.byref(module), ct.cast(ct.c_char_p(image), _pointer))
    try:
        return _Kernel(driver, module, **metadata)
    except Exception:
        driver.cuModuleUnload(module)
        raise


def _supports_qkv(q, k, v, heads):
    return (heads == _HEADS and q.ndim == k.ndim == 3 and v.shape == k.shape
            and q.size(0) == k.size(0) == 1 and q.size(2) == k.size(2) == _CHANNELS
            and q.device.type == "cuda" and not torch.version.hip
            and all(t.device == q.device and not t.is_neg() and t.dtype == torch.bfloat16 and t.data_ptr() % 16 == 0
                    and t.stride(2) == 1 and t.stride(1) % 16 == 0
                    and _CHANNELS <= t.stride(1) < 32768 for t in (q, k, v)))


@lru_cache(maxsize=2048)
def _kv_map(pointer, rows, stride):
    if stride == _CHANNELS:
        return _tensor_map(pointer, rows, _CHANNELS, 64, 64, 3)
    storage = ct.create_string_buffer(128 + 63)
    address = (ct.addressof(storage) + 63) & ~63
    _check(_encode_tensor_map(), address, 9, 2, pointer,
           (ct.c_uint64 * 2)(_CHANNELS, rows), (ct.c_uint64 * 1)(2 * stride),
           (ct.c_uint * 2)(64, 64), (ct.c_uint * 2)(1, 1), 0, 3, 2, 0)
    return _DESCRIPTOR.pack(ct.string_at(address, 128), rows, _CHANNELS, stride, 1)


def _launch(q, k, v, arch, name, mask_ptr, *, out=None):
    queries, keys = q.size(1), k.size(1)
    device = q.device
    with torch.cuda.device(device):
        kernel = _load_kernel(device, arch, name)
        if out is None:
            out = q.new_empty(q.shape)
        if arch != 120 or portable_cuda.prefer_ptx():
            arguments = _ADA_ARGS.pack(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                                       mask_ptr, queries, keys, _HEAD_WIDTH, q.stride(1),
                                       _HEAD_WIDTH, k.stride(1), _HEAD_WIDTH, v.stride(1), 0, 0)
        else:
            # The driver expects two 64-byte-aligned 152-byte Triton tensor maps.
            # TMA copies the logical 64 × 128 operand in two swizzled portions.
            key_map, value_map = (_kv_map(t.data_ptr(), keys, t.stride(1)) for t in (k, v))
            arguments = (_TMA_Q.pack(q.data_ptr()) + bytes(56) + key_map + bytes(40) + value_map
                         + _TMA_TAIL.pack(out.data_ptr(), mask_ptr, queries, keys,
                                          _HEAD_WIDTH, q.stride(1), 0, 0))
        grid = ((queries + _QUERY_TILE - 1) // _QUERY_TILE, _HEADS, 1)
        kernel(grid, torch.cuda.current_stream(device).cuda_stream, arguments)
    return out


def masked_attention(q, k, v, heads, mask):
    """Return MOSS regional attention or None for layouts outside the tested route."""
    if (not _supports_qkv(q, k, v, heads) or mask is None or mask.device != q.device
            or mask.dtype != torch.bfloat16 or mask.is_neg() or mask.data_ptr() % 16):
        return None

    queries, keys = q.size(1), k.size(1)
    if (not _QUERY_TILE <= queries < 6500 or not 1800 <= keys < 6500
            or mask.shape != (queries, keys) or mask.stride() != (0, 1)):
        return None

    capability = torch.cuda.get_device_capability(q.device)
    arch = int(portable_cuda.arch_number(capability))
    if arch < 80 or ((arch != 120 or portable_cuda.prefer_ptx()) and keys < 2600):
        return None

    return _launch(q, k, v, arch, "masked", mask.data_ptr())


def unmasked_attention(q, k, v, heads):
    """Return MOSS Flash attention on Blackwell for the verified sequence range."""
    if q.ndim == 3 and q.size(0) == 2 and q.shape == k.shape == v.shape:
        # The kernel has no batch dimension. Write each independent attention
        # into a disjoint slice, then verify the whole batch in kernel_attention.
        parts = [(q[i:i+1], k[i:i+1], v[i:i+1]) for i in range(2)]
        if (portable_cuda.prefer_ptx() or not 2600 <= q.size(1) < 6500
                or not all(_supports_qkv(*part, heads) for part in parts)
                or torch.cuda.get_device_capability(q.device) != (12, 0)):
            return None
        out = q.new_empty(q.shape)
        name = "flash-64" if k.size(1) >= 3800 else "flash-32"
        for i, part in enumerate(parts):
            _launch(*part, 120, name, 0, out=out[i:i+1])
        return out
    if (portable_cuda.prefer_ptx() or not _supports_qkv(q, k, v, heads) or not 2600 <= k.size(1) < 6500
            or not 768 <= q.size(1) < 6500 or torch.cuda.get_device_capability(q.device) != (12, 0)):
        return None
    name = "flash-64" if k.size(1) >= 3800 else "flash-32"
    return _launch(q, k, v, 120, name, 0)
