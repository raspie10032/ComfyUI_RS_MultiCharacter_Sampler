"""MOSS contiguous BF16 operands, MXFP8 block scales and paired SiTU."""
import torch
import triton
import triton.language as tl
from .gb206_accel import _Packed



@triton.jit
def _encode(X, V, S, BAD, GAINS, M, PAD, K: tl.constexpr, B: tl.constexpr):
    # One 128-column panel per row. Write the native 32x4x4 scale layout.
    row = tl.program_id(0) * B + tl.arange(0, B)
    panel = tl.program_id(1)
    idx = row[:, None] * K + panel * 128 + tl.arange(0, 128)[None, :]
    x = tl.load(X + idx, row[:, None] < M, 0.).to(tl.float32)
    if GAINS is not None:
        gain = tl.load(GAINS + row, row < M, 1.)
        x = x * tl.div_rn(tl.full((B,), 1., tl.float32), gain)[:, None]
    bits = tl.abs(x).to(tl.int32, bitcast=True)
    peak = tl.max(tl.reshape(bits, (B, 4, 32)), 2)
    if tl.max(tl.max(peak, 0), 0) >= 0x7f800000:
        tl.atomic_or(BAD, 1)
    # ceil(log2(max/448)), with 448 = 1.75 * 2**8.
    e = (peak >> 23) - 135 + ((peak & 0x7fffff) > 0x600000).to(tl.int32)
    e = tl.where(peak == 0, 0, tl.maximum(e, -126))
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    q = tl.reshape(tl.reshape(x, (B, 4, 32)) * inv[:, :, None], (B, 128))
    tl.store(V + idx, q.to(tl.float8e4nv), row[:, None] < PAD)
    base = (row // 128 * (K // 128) + panel) * 512 + row % 32 * 16 + row // 32 % 4 * 4
    tl.store(S + base[:, None] + tl.arange(0, 4)[None, :], e + 127)


def encode(x, bad, *, gains=None):
    m, k = x.shape
    if not x.is_contiguous() or k % 128 or not m or not k or bad.device != x.device or bad.dtype != torch.int32 or bad.numel() != 1:
        raise ValueError("GB206 requires contiguous panels and a shared device flag")
    if gains is not None and (gains.shape != (m,) or gains.device != x.device
                              or gains.dtype != torch.float32 or not gains.is_contiguous()):
        raise ValueError('invalid weight gains')
    pad = triton.cdiv(m, 16) * 16
    tiles = triton.cdiv(m, 128)
    # The kernel computes signed offsets for the full final 128-row tile,
    # including lanes masked out of the input and padded value stores.
    if tiles * 128 * k >= 2**31 or k // 128 > 65535:
        raise ValueError("GB206 panel grid exceeds the supported index range")
    v = torch.empty((pad, k), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((tiles, k//128, 32, 4, 4), device=x.device, dtype=torch.uint8)
    _encode[(tiles*8, k//128)](x, v, s, bad, gains, m, pad, k, 16, num_warps=4)
    return _Packed(v, s.view(torch.float8_e8m0fnu))
