# SPDX-License-Identifier: GPL-3.0-only
"""Lossless signed INT8 storage, independent of scale and quantization metadata.

Each eight bytes become seven little-endian bytes of 7-bit codes. Values
-63..63 use codes 0..126, and code 127 consumes an unmodified literal byte.
One offset per tile makes GPU programs independent. Unprofitable execution
groups keep the exact source bytes and have an empty layout.
"""

import numpy as np
import torch


TILE = 1024
_CHUNK_TILES = 512


def _check_size(nwords):
    if type(nwords) is not int or not 0 < nwords < (1 << 31) or nwords % 256:
        raise ValueError("Expected a positive multiple of 256 bytes below 2**31")


def _layout(nwords, literals):
    offsets_end = 4 * ((nwords + TILE - 1) // TILE)
    codes_start = (offsets_end + 15) // 16 * 16
    codes_end = codes_start + nwords // 8 * 7
    return [(0, offsets_end, "torch.int32"), (codes_start, codes_end, "torch.uint8"),
            (codes_end, codes_end + literals, "torch.uint8")]


def validate_layout(layout, nwords, size):
    """Validate the exact unpadded size before converting any section to a view."""
    _check_size(nwords)
    if (not isinstance(layout, (tuple, list)) or len(layout) not in (0, 3)
            or type(size) is not int):
        raise ValueError("Invalid INT8 layout")
    if not layout:
        if size != nwords:
            raise ValueError("Invalid raw INT8 group size")
        return
    for part in layout:
        if (not isinstance(part, (tuple, list)) or len(part) != 3
                or type(part[0]) is not int or type(part[1]) is not int
                or type(part[2]) is not str):
            raise ValueError("Invalid INT8 section")
    literals = layout[2][1] - layout[2][0]
    if (literals <= 0 or size != layout[2][1] or size >= nwords
            or list(map(tuple, layout)) != _layout(nwords, literals)):
        raise ValueError("Invalid packed INT8 layout")


def _bytes(data):
    if (not isinstance(data, torch.Tensor) or data.device.type != "cpu"
            or data.dtype != torch.uint8 or data.ndim != 1 or not data.is_contiguous()):
        raise ValueError("Expected contiguous one-dimensional CPU bytes")
    return data.numpy()


def _parts(data, layout):
    offsets, packed, literals = (data[start:end] for start, end, _ in layout)
    return offsets.view("<i4"), packed.reshape(-1, 7), literals


def _chunks(nwords):
    for start in range(0, nwords, TILE * _CHUNK_TILES):
        end = min(nwords, start + TILE * _CHUNK_TILES)
        yield (slice(start, end), slice(start // TILE, (end + TILE - 1) // TILE),
               slice(start // 8, end // 8))


def _positions(mask, cursor):
    counts = np.add.reduceat(mask, np.arange(0, mask.size, TILE), dtype=np.int32)
    cumulative = counts.cumsum(dtype=np.int32) + cursor
    return cumulative - counts, int(cumulative[-1])


def encode(words):
    """Pack CPU byte storage, retaining the input tensor itself on raw fallback."""
    raw = _bytes(words)
    _check_size(raw.size)
    # Count first so random data never requires a second full-size allocation.
    limit = raw.size - _layout(raw.size, 0)[-1][1]
    count = 0
    for s, _, _ in _chunks(raw.size):
        # uint8 addition maps signed -63..63 onto 0..126 by wraparound.
        count += int(np.count_nonzero(raw[s] + 63 >= 127))
        if count >= limit:
            return words, []

    # Keep a real pointer for a masked CUDA load even when there are no escapes.
    layout = _layout(raw.size, max(1, count))
    data = np.zeros(layout[-1][1], dtype=np.uint8)
    offsets, packed, literals = _parts(data, layout)
    cursor = 0
    for s, tiles, rows in _chunks(raw.size):
        codes = np.minimum(raw[s] + 63, 127)
        mask = codes == 127
        offsets[tiles], end = _positions(mask, cursor)
        literals[cursor:end] = raw[s][mask]
        cursor = end
        codes = codes.reshape(-1, 8)
        for i in range(7):
            packed[rows, i] = (codes[:, i] >> i) | (codes[:, i + 1] << (7 - i))
    return torch.from_numpy(data), layout


def decode_cpu(payload, layout, nwords):
    """Reconstruct the original bytes and verify tile offsets and escape usage."""
    data = _bytes(payload)
    validate_layout(layout, nwords, data.size)
    if not layout:
        return payload
    offsets, packed, literals = _parts(data, layout)
    result = np.empty(nwords, dtype=np.uint8)
    cursor = 0
    for s, tiles, rows in _chunks(nwords):
        codes = result[s].reshape(-1, 8)
        part = packed[rows]
        codes[:, 0] = part[:, 0] & 127
        for i in range(1, 7):
            codes[:, i] = ((part[:, i - 1] >> (8 - i)) | (part[:, i] << i)) & 127
        codes[:, 7] = part[:, 6] >> 1
        mask = result[s] == 127
        expected, end = _positions(mask, cursor)
        if not np.array_equal(offsets[tiles], expected) or end > literals.size:
            raise ValueError("Invalid INT8 literal offsets or truncated data")
        values = literals[cursor:end]
        if np.any(values + 63 < 127):
            raise ValueError("Noncanonical INT8 escape")
        result[s] -= 63
        result[s][mask] = values
        cursor = end
    if max(1, cursor) != literals.size or (cursor == 0 and literals[0] != 0):
        raise ValueError("Unexpected trailing INT8 literals")
    return torch.from_numpy(result)
