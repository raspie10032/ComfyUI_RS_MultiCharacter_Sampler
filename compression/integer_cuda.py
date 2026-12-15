# SPDX-License-Identifier: GPL-3.0-only
"""NVIDIA decoder for the signed INT8 literal stream, imported on demand."""

import torch
import triton
from triton import language as tl

if __package__:
    from .integer import TILE, validate_layout
else:
    from integer import TILE, validate_layout


@triton.jit
def unpack_int8(Offsets, Packed, Literals, Output, NWORDS, NLITERALS, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    index = tile * BLOCK + lane
    active = index < NWORDS
    # Compute bit positions locally so even large groups use 32-bit byte indices.
    pos = tile * (BLOCK // 8 * 7) + (lane * 7) // 8
    shift = (lane * 7) % 8
    low = tl.load(Packed + pos, active, 0).to(tl.int32)
    high = tl.load(Packed + pos + 1, index < NWORDS - 1, 0).to(tl.int32)
    code = ((low | (high << 8)) >> shift) & 127
    escaped = active & (code == 127)
    rank = tl.cumsum(escaped.to(tl.int32), axis=0)
    # Validate the final index even for a corrupt or overflowing tile offset.
    base = tl.load(Offsets + tile).to(tl.int64)
    address = base + rank - 1
    valid = escaped & (address >= 0) & (address < NLITERALS)
    literal = tl.load(Literals + address, valid, 0).to(tl.int32)
    value = tl.where(escaped, literal, code - 63)
    tl.store(Output + index, value.to(tl.uint8), active)


def _check_buffers(first, *others):
    if any(not isinstance(t, torch.Tensor) or t.dtype != torch.uint8 or t.ndim != 1
           or not t.is_contiguous() for t in (first, *others)):
        raise ValueError("Expected contiguous one-dimensional byte buffers")
    if not first.is_cuda or torch.version.hip or any(t.device != first.device for t in others):
        raise ValueError("Packed input and output must be on the same NVIDIA GPU")


def _launch(offsets, packed, literals, target, count):
    if offsets.storage_offset() % 4 or offsets.data_ptr() % 4:
        raise ValueError("Unaligned INT8 offset table")
    with torch.cuda.device(target.device):
        unpack_int8[(triton.cdiv(count, TILE),)](
            offsets.view(torch.int32), packed, literals, target, count, literals.numel(), TILE,
        )


def decode_window_cuda(offsets, packed, literals, target, start, count):
    """Decode one window of 7-bit codes into target[start:start + count].

    Only packed is windowed on entry. Tile offsets index the entire literal
    section, so windows can run independently and in any order.
    """
    _check_buffers(offsets, packed, literals, target)
    if (type(start) is not int or start < 0 or start % TILE or type(count) is not int
            or count <= 0 or count % 256 or start + count >= (1 << 31)):
        raise ValueError("Invalid INT8 window start or count")
    end = start + count
    if (offsets.numel() % 4 or offsets.numel() < 4 * triton.cdiv(end, TILE)
            or packed.numel() != count // 8 * 7 or not 0 < literals.numel() < (1 << 31)
            or target.numel() < end):
        raise ValueError("Invalid INT8 window buffer size")
    _launch(offsets[start // TILE * 4:], packed, literals, target[start:end], count)


def decode_cuda(payload, layout, nwords, target):
    """Write only the decoded prefix into the device staging buffer."""
    _check_buffers(payload, target)
    try:
        size = layout[-1][1] if layout else nwords
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError("Invalid INT8 layout") from error
    validate_layout(layout, nwords, size)
    if target.numel() < nwords or payload.numel() < size:
        raise ValueError("INT8 input or output buffer too small")
    if not layout:
        target[:nwords].copy_(payload[:nwords])
        return
    offsets, packed, literals = (payload[start:end] for start, end, _ in layout)
    _launch(offsets, packed, literals, target, nwords)
