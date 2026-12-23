"""Dense MXFP8 projections with FP32 channel gain restoration."""
import torch
import triton
import triton.language as tl


@triton.jit
def _restore(X, G, Y, N, K: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + i, i < N, 0.)
    tl.store(Y + i, x * tl.load(G + i % K), i < N)


def restore(base, gains, n):
    """Restore contiguous scaled_mm rows in FP32, dropping padded rows before BF16 storage."""
    # The flat Triton offsets are signed int32. Keep eager semantics outside that range.
    if not 0 < n * gains.numel() < 2**31 or not base.is_contiguous() or not gains.is_contiguous():
        return (base[:n] * gains).bfloat16()
    if base.ndim != 2 or base.shape[1] != gains.numel() or n > base.shape[0] or gains.device != base.device:
        raise ValueError("Invalid MXFP8 projection shape or device")
    y = base.new_empty((n, gains.numel()), dtype=torch.bfloat16)
    _restore[(triton.cdiv(y.numel(), 1024),)](base, gains, y, y.numel(), gains.numel())
    return y
