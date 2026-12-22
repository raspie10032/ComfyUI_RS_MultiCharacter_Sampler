# SPDX-License-Identifier: GPL-3.0-only
"""Merge FlashAttention groups without materializing full FP32 feature maps."""
import torch
import triton
import triton.language as tl


@triton.jit
def _merge(values, weights, dst, H: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
           strides: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // D
    h = row % H
    s = row // H % S
    b = row // (H * S)
    num = tl.full((BLOCK,), 0., tl.float32)
    den = tl.full((BLOCK,), 0., tl.float32)
    for j in tl.static_range(len(values)):
        off = b * strides[j][0] + h * strides[j][1] + s * strides[j][2] + idx % D
        v = tl.load(values[j] + off).to(tl.float32)
        w = tl.load(weights[j] + (b * H + h) * S + s)
        num = num + w * v
        den = den + w
    tl.store(dst + idx, tl.div_rn(num, den))


def merge(parts, maximum, dtype):
    values = tuple(o for _, o, _ in parts)
    b, h, s, d = values[0].shape
    if b*h*s*d % 512 or any(v.shape != values[0].shape or v.stride(-1) != 1 for v in values):
        return None
    # Keep Torch's exp and original subtraction order. Avoid contracting mul/add.
    weights = tuple(torch.exp(lse + bias - maximum).contiguous() for bias, _, lse in parts)
    dst = torch.empty((b, s, h*d), device=values[0].device, dtype=dtype)
    with torch.cuda.device(dst.device):
        _merge[(dst.numel() // 512,)](values, weights, dst, h, s, d,
                                     tuple(v.stride() for v in values), 512, enable_fp_fusion=False)
    return dst


@triton.jit
def _scale_heads(src, gains, scales, dst, H: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
                 sb: tl.constexpr, sh: tl.constexpr, ss: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // D
    h = row % H
    s = row // H % S
    b = row // (H * S)
    v = tl.load(src + b * sb + h * sh + s * ss + idx % D)
    v = (v.to(tl.float32) * tl.load(gains + h).to(tl.float32)).to(src.dtype.element_ty)
    if scales is not None:
        v = v.to(tl.float32) * tl.load(scales + b).to(tl.float32)
    tl.store(dst + idx, v)


def scale_heads(src, gains, scales):
    b, h, s, d = src.shape
    if (src.numel() % 512 or src.stride(-1) != 1 or gains.shape != (h,) or not gains.is_contiguous()
            or (scales is not None and (scales.shape != (b,) or not scales.is_contiguous()))):
        return None
    dst = src.new_empty((b, s, h*d))
    with torch.cuda.device(dst.device):
        _scale_heads[(dst.numel() // 512,)](src, gains, scales, dst, h, s, d, *src.stride()[:3], 512)
    return dst
