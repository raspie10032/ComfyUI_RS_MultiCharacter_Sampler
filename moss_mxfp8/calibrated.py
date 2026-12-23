"""Offline E4M3 grid search. Only the frozen forward operand changes."""
import torch
import triton
import triton.language as tl
from .gb206_kernels import encode


@triton.jit
def _score(W, ERR, K: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    w = tl.load(W + row * K + chunk * B + tl.arange(0, B))
    x = tl.reshape(w.to(tl.float32), (B // 32, 32))
    # Candidate zero reproduces the unmodified block scale. Use one
    # multiplier per output, so restoration follows the entire K reduction.
    for j in tl.static_range(C):
        gain = 1.0 + j / C
        v = x * (1.0 / gain)
        peak = tl.max(tl.abs(v).to(tl.int32, bitcast=True), 1)
        e = (peak >> 23) - 135 + ((peak & 0x7fffff) > 0x600000).to(tl.int32)
        e = tl.where(peak == 0, 0, tl.maximum(e, -126))
        inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
        scale = ((127 + e) << 23).to(tl.float32, bitcast=True)
        q = (v * inv[:, None]).to(tl.float8e4nv).to(tl.float32)
        diff = x - q * scale[:, None] * gain
        err = tl.sum(tl.reshape(diff * diff, (B,)), 0)
        tl.store(ERR + (row * C + j) * (K // B) + chunk, err)


def calibrated_weight(w, bad):
    n, k = w.shape
    if not w.is_contiguous() or w.dtype != torch.bfloat16 or k % 1024:
        raise ValueError('expected contiguous BF16 MOSS weights')
    errors = torch.empty((n, 16, k // 1024), device=w.device, dtype=torch.float32)
    _score[(n, k // 1024)](w, errors, k, 16, 1024, enable_fp_fusion=False)
    gains = 1. + errors.sum(2).argmin(1).float() / 16
    return encode(w, bad, gains=gains), gains
