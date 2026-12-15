# SPDX-License-Identifier: GPL-3.0-only
"""NVIDIA Triton kernels for v1 packed blocks. Imported on first CUDA decode."""

import torch
import triton
from triton import language as tl


@triton.jit
def unpack_planes(Offsets, Prefixes, Planes, SignFraction, Escapes, Output,
                  GROUPS, N_ESCAPES, TILE: tl.constexpr, FP16: tl.constexpr):
    group = tl.program_id(0) * TILE + tl.arange(0, TILE)
    pairs = tl.arange(0, 128)
    part = pairs // 16
    lane = (pairs % 16) * 2
    active = group[:, None] < GROUPS
    part_index = group[:, None] * 8 + part[None, :]
    stride: tl.constexpr = 6 if FP16 else 3
    plane_index = stride * part_index
    p0 = tl.load(Planes + plane_index, active, 0).to(tl.uint32)
    p1 = tl.load(Planes + plane_index + 1, active, 0).to(tl.uint32)
    p2 = tl.load(Planes + plane_index + 2, active, 0).to(tl.uint32)
    mask = p0 & p1 & p2
    low_lane = lane[None, :]
    high_lane = low_lane + 1
    lo_code = ((p0 >> low_lane) & 1) | (((p1 >> low_lane) & 1) << 1) | (((p2 >> low_lane) & 1) << 2)
    hi_code = ((p0 >> high_lane) & 1) | (((p1 >> high_lane) & 1) << 1) | (((p2 >> high_lane) & 1) << 2)
    base = tl.load(Prefixes + group * 8, group < GROUPS, 0).to(tl.uint32)
    prefix = tl.load(Prefixes + part_index, active & (part[None, :] != 0), 0).to(tl.int32)
    offsets = tl.load(Offsets + group, group < GROUPS, 0)
    before = mask & ((1 << low_lane) - 1).to(tl.uint32)
    rank = tl.inline_asm_elementwise("popc.b32 $0, $1;", constraints="=r,r",
                                     args=[before], dtype=tl.int32, is_pure=True, pack=1)
    # Offsets and prefixes are payload bytes. Check both pair lanes independently,
    # widening before addition to prevent overflow on corrupt input.
    index_lo = offsets[:, None].to(tl.int64) + prefix + rank
    index_hi = index_lo + (lo_code == 7).to(tl.int32)
    valid_lo = active & (lo_code == 7) & (index_lo >= 0) & (index_lo < N_ESCAPES)
    valid_hi = active & (hi_code == 7) & (index_hi >= 0) & (index_hi < N_ESCAPES)
    escape_lo = tl.load(Escapes + index_lo, valid_lo, 0).to(tl.uint32)
    escape_hi = tl.load(Escapes + index_hi, valid_hi, 0).to(tl.uint32)
    low_exp = tl.where(lo_code == 7, escape_lo, base[:, None] + lo_code)
    high_exp = tl.where(hi_code == 7, escape_hi, base[:, None] + hi_code)
    index = group[:, None] * 128 + pairs[None, :]
    sign_frac = tl.load(SignFraction + index, active, 0).to(tl.uint32)
    if FP16:
        p3 = tl.load(Planes + plane_index + 3, active, 0).to(tl.uint32)
        p4 = tl.load(Planes + plane_index + 4, active, 0).to(tl.uint32)
        p5 = tl.load(Planes + plane_index + 5, active, 0).to(tl.uint32)
        low = ((p3 >> low_lane) & 1) << 8
        low |= ((p4 >> low_lane) & 1) << 9
        low |= ((p5 >> low_lane) & 1) << 15
        high = ((p3 >> high_lane) & 1) << 24
        high |= ((p4 >> high_lane) & 1) << 25
        high |= ((p5 >> high_lane) & 1) << 31
        decoded = (sign_frac & 255) | ((sign_frac & 0xff00) << 8) | low | high
        decoded |= (low_exp << 10) | (high_exp << 26)
    else:
        frac = (sign_frac & 127) | ((sign_frac & 0x7f00) << 8)
        sign = ((sign_frac & 128) << 8) | ((sign_frac & 0x8000) << 16)
        decoded = frac | sign | (low_exp << 7) | (high_exp << 23)
    tl.store(Output + index, decoded.to(tl.int32), active)


@triton.jit
def unpack_fp8_pairs(Offsets, Prefixes, Planes, SignFraction, Escapes, Codebook,
                     Output, GROUPS, N_ESCAPES, TILE: tl.constexpr):
    group = tl.program_id(0) * TILE + tl.arange(0, TILE)
    pair = tl.arange(0, 128)
    active = group[:, None] < GROUPS
    part = group[:, None] * 4 + pair[None, :] // 32
    lane = pair[None, :] % 32
    p0 = tl.load(Planes + part * 5, active, 0).to(tl.uint32)
    p1 = tl.load(Planes + part * 5 + 1, active, 0).to(tl.uint32)
    p2 = tl.load(Planes + part * 5 + 2, active, 0).to(tl.uint32)
    p3 = tl.load(Planes + part * 5 + 3, active, 0).to(tl.uint32)
    p4 = tl.load(Planes + part * 5 + 4, active, 0).to(tl.uint32)
    code = (((p0 >> lane) & 1) | (((p1 >> lane) & 1) << 1)
            | (((p2 >> lane) & 1) << 2) | (((p3 >> lane) & 1) << 3)
            | (((p4 >> lane) & 1) << 4))
    preceding = p0 & p1 & p2 & p3 & p4 & ((1 << lane) - 1).to(tl.uint32)
    rank = tl.inline_asm_elementwise("popc.b32 $0, $1;", constraints="=r,r",
                                     args=[preceding], dtype=tl.int32, is_pure=True, pack=1)
    offsets = tl.load(Offsets + group, group < GROUPS, 0)
    prefixes = tl.load(Prefixes + part, active, 0).to(tl.int32)
    escape_index = offsets[:, None].to(tl.int64) + prefixes + rank
    valid = active & (code == 31) & (escape_index >= 0) & (escape_index < N_ESCAPES)
    escape = tl.load(Escapes + escape_index, valid, 0).to(tl.uint32)
    common = tl.load(Codebook + code, active & (code != 31), 0).to(tl.uint32)
    exp = escape | common
    index = group[:, None] * 128 + pair[None, :]
    sf = tl.load(SignFraction + index, active, 0).to(tl.uint32)
    bits = ((sf & 7) | ((sf & 8) << 4) | ((sf & 112) << 4) | ((sf & 128) << 8)
            | ((exp & 15) << 3) | ((exp & 240) << 7))
    tl.store(Output + index, bits.to(tl.int16), active)


def decode_cuda(codec, payload, layout, nwords, target):
    """Decode a validated v1 layout into a possibly larger device staging buffer."""
    if not payload.is_cuda or target.device != payload.device or torch.version.hip:
        raise ValueError("Packed input and output must be on the same NVIDIA GPU")
    if any(t.dtype != torch.uint8 or t.ndim != 1 or not t.is_contiguous() for t in (payload, target)):
        raise ValueError("Expected contiguous one-dimensional byte buffers")
    if codec not in ("planes-flat", "fp16-planes-flat", "fp8-pairs"):
        raise ValueError(f"Unknown codec: {codec}")
    if not 0 < nwords < (1 << 31) or nwords % 256:
        raise ValueError("Invalid packed word count")
    pairs = codec == "fp8-pairs"
    length = nwords if pairs else nwords * 2
    if target.numel() < length or payload.numel() < layout[-1][1]:
        raise ValueError("Packed input or output buffer too small")

    parts = [payload[start:end] for start, end, _ in layout]
    parts[0] = parts[0].view(torch.int32)
    parts[2] = parts[2].view(torch.int32)
    groups, tile = nwords // 256, 16
    grid = (triton.cdiv(groups, tile),)
    n_escapes = parts[4].numel()
    with torch.cuda.device(payload.device):
        if pairs:
            output = target[:length].view(torch.int16)
            unpack_fp8_pairs[grid](*parts, output, groups, n_escapes, tile)
        else:
            parts[3] = parts[3].view(torch.int16)
            output = target[:length].view(torch.int32)
            unpack_planes[grid](*parts, output, groups, n_escapes, tile, codec == "fp16-planes-flat")
