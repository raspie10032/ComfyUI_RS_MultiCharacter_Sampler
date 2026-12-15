# SPDX-License-Identifier: GPL-3.0-only
"""Lossless 4-bit codes for FP8 scale bytes, without floating-point conversion.

A group uses the densest 15 consecutive byte values. Code 15 consumes one
literal byte. One int32 holds the window origin, followed by one literal offset
per 1024 scales. The earlier of two adjacent codes occupies the low nibble.
"""

import numpy as np
import torch

if __package__:
    from .integer import TILE, _bytes, _check_size, _chunks, _positions
else:
    from integer import TILE, _bytes, _check_size, _chunks, _positions


def _layout(nwords, literals):
    table_end = 4 * (1 + (nwords + TILE - 1) // TILE)
    codes_start = (table_end + 15) // 16 * 16
    codes_end = codes_start + nwords // 2
    return [(0, table_end, "torch.int32"), (codes_start, codes_end, "torch.uint8"),
            (codes_end, codes_end + literals, "torch.uint8")]


def validate_layout(layout, nwords, size):
    """Check the exact unpadded byte count and all section boundaries."""
    _check_size(nwords)
    if (not isinstance(layout, (tuple, list)) or len(layout) not in (0, 3)
            or type(size) is not int):
        raise ValueError("Invalid FP8 scale layout")
    if not layout:
        if size != nwords:
            raise ValueError("Invalid raw FP8 scale group size")
        return
    for part in layout:
        if (not isinstance(part, (tuple, list)) or len(part) != 3
                or type(part[0]) is not int or type(part[1]) is not int
                or type(part[2]) is not str):
            raise ValueError("Invalid FP8 scale section")
    literals = layout[-1][1] - layout[-1][0]
    if (literals <= 0 or size != layout[-1][1] or size >= nwords
            or list(map(tuple, layout)) != _layout(nwords, literals)):
        raise ValueError("Invalid packed FP8 scale layout")


def _parts(data, layout):
    table, packed, literals = (data[start:end] for start, end, _ in layout)
    return table.view("<i4"), packed, literals


def encode(words):
    """Pack CPU scale bytes, or reuse the original tensor if packing saves nothing."""
    raw = _bytes(words)
    _check_size(raw.size)
    counts = np.zeros(256, dtype=np.int64)
    for s, _, _ in _chunks(raw.size):
        counts += np.bincount(raw[s], minlength=256)
    prefix = np.concatenate(([0], counts.cumsum()))
    windows = prefix[15:] - prefix[:-15]
    base = int(windows.argmax())
    escapes = raw.size - int(windows[base])
    # A masked load in the no-escape case still needs a real CUDA pointer.
    layout = _layout(raw.size, max(1, escapes))
    if layout[-1][1] >= raw.size:
        return words, []
    data = np.zeros(layout[-1][1], dtype=np.uint8)
    table, packed, literals = _parts(data, layout)
    table[0] = base
    offsets = table[1:]
    cursor = 0
    for s, tiles, _ in _chunks(raw.size):
        # uint8 subtraction wraps values below the window to >= 15.
        codes = np.minimum(raw[s] - base, 15)
        mask = codes == 15
        offsets[tiles], end = _positions(mask, cursor)
        literals[cursor:end] = raw[s][mask]
        cursor = end
        packed[s.start // 2:s.stop // 2] = codes[::2] | (codes[1::2] << 4)
    return torch.from_numpy(data), layout


def decode_cpu(payload, layout, nwords):
    """Reconstruct the original FP8 bytes, checking offsets and literal use."""
    data = _bytes(payload)
    validate_layout(layout, nwords, data.size)
    if not layout:
        return payload
    table, packed, literals = _parts(data, layout)
    base, offsets = int(table[0]), table[1:]
    if not 0 <= base <= 241:
        raise ValueError("Invalid FP8 scale window origin")
    result = np.empty(nwords, dtype=np.uint8)
    cursor = 0
    for s, tiles, _ in _chunks(nwords):
        values = result[s]
        codes = packed[s.start // 2:s.stop // 2]
        values[::2] = codes & 15
        values[1::2] = codes >> 4
        mask = values == 15
        expected, end = _positions(mask, cursor)
        if not np.array_equal(offsets[tiles], expected) or end > literals.size:
            raise ValueError("Invalid FP8 scale offsets or truncated data")
        escaped = literals[cursor:end]
        if np.any(escaped - base < 15):
            raise ValueError("Noncanonical FP8 scale escape")
        values += base
        values[mask] = escaped
        cursor = end
    if max(1, cursor) != literals.size or (cursor == 0 and literals[0] != 0):
        raise ValueError("Unexpected trailing FP8 scale literals")
    return torch.from_numpy(result)
