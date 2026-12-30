# SPDX-License-Identifier: GPL-3.0-only
"""RSDELTA1 rANS on the current PyTorch stream. No local compiler or shared library."""
import ctypes as ct
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from ..anima_boost_cuda import _driver, _check, _context_cache, _module_from_image

T = 16384
CDF_BYTES = 2 * 257 * 2  # Second CDF is alignment padding in the byte format.


@_context_cache
def _module(device, name):
    with ZipFile(Path(__file__).with_name('kernels.zip')) as bundle:
        ptx = bundle.read(name + '.ptx')
    try:
        with _module_from_image(_driver(), ptx) as module:
            return module
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError as exc:
        raise RuntimeError("RSDELTA1 requires an NVIDIA GPU (SM80+) and a driver supporting CUDA 13 PTX.") from exc


@_context_cache
def _function(device, name, symbol):
    function = ct.c_void_p()
    function.module = _module(device, name)
    _check(_driver().cuModuleGetFunction, ct.byref(function), function.module, symbol.encode())
    return function


def launch(name, symbol, grid, threads, *args):
    if not (0 < grid < 2**31 and 0 < threads <= 1024):
        raise ValueError("Invalid RS CUDA launch dimensions")
    stream = torch.cuda.current_stream()
    params = []
    for value in args:
        if isinstance(value, torch.Tensor):
            if value.device != stream.device or not value.is_contiguous():
                raise ValueError("Invalid RS CUDA buffer")
            # ctypes launches bypass dispatcher tracking. Keep allocations alive
            # until this stream has finished using them, even for offloaded views.
            if value.numel():
                value.record_stream(stream)
            value = ct.c_void_p(value.data_ptr())
        elif isinstance(value, int):
            if not 0 <= value < 2**32:
                raise ValueError("Invalid RS CUDA argument")
            value = ct.c_uint(value)
        params.append(value)
    pointers = (ct.c_void_p * len(params))(*(ct.addressof(x) for x in params))
    _check(_driver().cuLaunchKernel, _function(stream.device, name, symbol),
           grid, 1, 1, threads, 1, 1, 0, stream.cuda_stream, pointers, None)


def empty(n, dtype=torch.uint8):
    return torch.empty(n, dtype=dtype, device='cuda')


def validate(packet, record):
    """Check all data-dependent memory bounds on the same CPU bytes we upload."""
    n, size, kind = (record[k] for k in ('raw', 'size', 'codec'))
    if (any(type(i) is not int or not 0 < i <= 1 << 28 for i in (n, size))
            or size != len(packet) or size % 8):
        raise ValueError("Invalid packet size")
    if kind == 'raw':
        if size != (n + 7) // 8 * 8:
            raise ValueError("Invalid literal length")
        return
    if kind == 'patterns':
        pos = 0
        for length, width in record['parts']:
            count = min(4 << 20, n)
            if not (type(length) is int and type(width) is int and count > 0 and
                    ((width == 0 and length == count) or
                     (3 <= width <= 16 and 4 * ((count + 32*width - 1) // (32*width)) <= length < count))):
                raise ValueError("Invalid pattern chunk")
            pos += (length + 7) // 8 * 8
            n -= count
        if pos != size or n:
            raise ValueError("Invalid pattern span")
        return
    if kind == 'qbyte12':
        if record['dt'] not in ('I8', 'F8_E4M3', 'F8_E5M2'):
            raise ValueError("Unsupported byte layout")
        cdf = np.frombuffer(packet, '<u2', count=257)
        if cdf[0] or cdf[-1] != 4096 or np.any(cdf[1:] < cdf[:-1]):
            raise ValueError("Invalid byte distribution")
        offset, tiles = CDF_BYTES, (n + T - 1) // T
    elif kind in ('words', 'pairs'):
        k, tiles, rows, cols, wide = (record[i] for i in ('k', 'tiles', 'rows', 'cols', 'wide'))
        if (any(type(i) is not int or i < 0 for i in (k, tiles, rows, cols, wide))
                or not 0 < k <= 65536 or wide > 1 or not tiles or bool(rows) != bool(cols)
                or (rows + cols) % 2):
            raise ValueError("Invalid word layout")
        paired = kind == 'pairs'
        width = (2 << wide) << paired
        if (tiles != (n + width*T - 1) // (width*T) or
                (cols and rows * cols != (tiles * T << paired)) or
                (paired and (not cols or cols % 2 or n != tiles * T * width))):
            raise ValueError("Invalid word matrix shape")
        entries = np.frombuffer(packet, '<u4', count=k * 2)
        if np.any(entries[::2] > 65535):
            raise ValueError("Invalid word symbol")
        freq = entries[1::2]
        ends = np.cumsum((freq >> 16) + 1)
        if ends[-1] != 65536 or not np.array_equal(freq & 65535, ends - (freq >> 16) - 1):
            raise ValueError("Invalid word distribution")
        offset = 8*k + 2*(rows+cols) + (3*tiles*T//2 if paired else 0)
    else:
        raise ValueError(f"Unsupported RSDELTA1 codec {kind!r}")
    offsets = np.frombuffer(packet, '<i4', count=tiles+1, offset=offset)
    if (offsets[0] or (np.diff(offsets.astype(np.int64)) < 64).any()
            or offset + offsets.nbytes + 2 * (int(offsets[-1]) + 1) > size):
        raise ValueError("Invalid rANS tile offsets")


def decode(p, r, err):
    """Decode a validated immutable packet, retaining the error flag until checked."""
    kind, n = r['codec'], r['raw']
    if (not p.is_cuda or not p.is_contiguous() or p.dtype != torch.uint8 or p.shape != (r['size'],)
            or p.data_ptr() % 8 or err.device != p.device or err.dtype != torch.int32
            or not err.is_contiguous() or err.numel() != 1 or err.data_ptr() % 4
            or kind not in ('raw', 'patterns', 'qbyte12', 'words', 'pairs')):
        raise ValueError("Invalid RS GPU packet")
    with torch.cuda.device(p.device):
        return _decode(p, r, err, kind, n)


def _decode(p, r, err, kind, n):
    if kind == 'raw':
        return p[:n]
    if kind == 'patterns':
        y, pos, start = empty(n), 0, 0
        for length, width in r['parts']:
            count = min(4 << 20, n-start)
            if width:
                grid = (count + 32*width - 1) // (32*width)
                launch('patterns', f'pattern{width}', grid, 256, p[pos:], length, y[start:], count, err)
            else:
                y[start:start+count].copy_(p[pos:pos+count])
            start += count
            pos += (length+7)//8*8
        return y
    if kind == 'qbyte12':
        t = (n+T-1)//T
        y, lut = empty(n), empty(4096, torch.int32)
        launch('bytes', 'expand', 1, 256, p, lut)
        offsets = p[CDF_BYTES:]
        launch('bytes', 'decompress', (t+3)//4, 128, lut, offsets, offsets[4*(t+1):], y, err, n)
        return y
    t, k, cols, rows, wide = (r[z] for z in ('tiles','k','cols','rows','wide'))
    lut, axes = empty(65536, torch.int64), p[8*k:]
    side = axes[2*(cols+rows):]
    if kind == 'pairs':
        y = empty(n)
        offsets = side[3*t*T//2:]
        launch('pairs', 'spread', (k+127)//128, 128, p, lut, k)
        launch('pairs', f'decode{wide}', (t+3)//4, 128, lut, axes, cols, side,
               offsets, offsets[4*(t+1):], y, t, err)
    else:
        y = empty(t*T*(2 << wide))
        launch('words', 'expand', (k+127)//128, 128, p, lut, k)
        launch('words', f'unpack{int(bool(cols))+2*wide}', (t+3)//4, 128,
               lut, side, side[4*(t+1):], y, t, err, cols, axes)
    return y[:n]
