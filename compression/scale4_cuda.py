# SPDX-License-Identifier: GPL-3.0-only
"""NVIDIA decoder for FP8 scale bytes, imported on demand."""

import torch
import triton
from triton import language as tl

if __package__:
    from .scale4 import TILE, validate_layout
else:
    from scale4 import TILE, validate_layout


@triton.jit
def unpack_scale4(Table, Packed, Literals, Output, NWORDS, NLITERALS, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    index = tile * BLOCK + tl.arange(0, BLOCK)
    active = index < NWORDS
    pair = tl.load(Packed + index // 2, active, 0).to(tl.int32)
    code = (pair >> ((index & 1) * 4)) & 15
    escaped = active & (code == 15)
    rank = tl.cumsum(escaped.to(tl.int32), axis=0)
    # A malformed offset cannot make a literal load escape the input buffer.
    offset = tl.load(Table + 1 + tile).to(tl.int64)
    address = offset + rank - 1
    valid = escaped & (address >= 0) & (address < NLITERALS)
    literal = tl.load(Literals + address, valid, 0).to(tl.int32)
    base = tl.load(Table) & 255
    value = tl.where(escaped, literal, code + base)
    tl.store(Output + index, value.to(tl.uint8), active)


def decode_cuda(payload, layout, nwords, target):
    """Write exactly nwords scale bytes at the beginning of the staging view."""
    if not payload.is_cuda or target.device != payload.device or torch.version.hip:
        raise ValueError("Packed input and output must be on the same NVIDIA GPU")
    if any(t.dtype != torch.uint8 or t.ndim != 1 or not t.is_contiguous() for t in (payload, target)):
        raise ValueError("Expected contiguous one-dimensional byte buffers")
    try:
        size = layout[-1][1] if layout else nwords
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError("Invalid FP8 scale layout") from error
    validate_layout(layout, nwords, size)
    if target.numel() < nwords or payload.numel() < size:
        raise ValueError("FP8 scale input or output buffer too small")
    if not layout:
        target[:nwords].copy_(payload[:nwords])
        return
    table, packed, literals = (payload[start:end] for start, end, _ in layout)
    if table.storage_offset() % 4:
        raise ValueError("Unaligned FP8 scale prefix table")
    with torch.cuda.device(payload.device):
        unpack_scale4[(triton.cdiv(nwords, TILE),)](
            table.view(torch.int32), packed, literals, target, nwords, literals.numel(), TILE,
        )
