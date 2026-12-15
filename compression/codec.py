# SPDX-License-Identifier: GPL-3.0-only
"""Lossless v1 weight packing. All operations here work on raw bits, including NaNs."""

import numpy as np
import torch


GROUP = 256
INTEGER_CODECS = ("int8-escape", "int8-scales4")
CODEC_DTYPES = {"planes-flat": "BF16", "fp16-planes-flat": "F16", "fp8-pairs": "F8_E4M3",
                **dict.fromkeys(INTEGER_CODECS, "I8")}
_CHUNK_GROUPS = 2048


def _layout(codec, nwords, nescapes):
    if codec not in CODEC_DTYPES or codec in INTEGER_CODECS:
        raise ValueError(f"Unknown codec: {codec}")
    if type(nwords) is not int or not 0 < nwords < 1 << 31 or nwords % GROUP:
        raise ValueError("Expected a positive multiple of 256 words below 2**31")
    groups = nwords // GROUP
    if codec == "fp8-pairs":
        lengths = (4 * groups, 4 * groups, 80 * groups, nwords // 2, nescapes, 32)
    else:
        stride = 192 if codec == "fp16-planes-flat" else 96
        lengths = (4 * groups, 8 * groups, stride * groups, nwords, nescapes)
    if not 0 < nescapes <= lengths[3]:
        raise ValueError("Invalid packed escape section length")
    end = 0
    layout = []
    for i, length in enumerate(lengths):
        start = (end + 15) // 16 * 16
        end = start + length
        layout.append((start, end, "torch.int32" if i in (0, 2) else "torch.uint8"))
    return layout


def validate_layout(codec, layout, nwords, size):
    """Check the exact (unpadded) manifest size and every section before GPU use."""
    if codec == "int8-scales4":
        from . import scale4
        # Section zero is raw packed weight data. The remaining sections
        # use offsets relative to the start of the scale stream.
        if (not isinstance(layout, (list, tuple)) or len(layout) not in (1, 4)
                or not isinstance(layout[0], (list, tuple)) or len(layout[0]) != 3
                or type(layout[0][0]) is not int or layout[0][0] != 0
                or type(layout[0][1]) is not int or layout[0][2] != "torch.uint8"
                or type(size) is not int or type(nwords) is not int
                or not 0 < layout[0][1] < nwords < 2**31 or layout[0][1] % GROUP):
            raise ValueError("Invalid integer weight prefix")
        start = layout[0][1]
        return scale4.validate_layout(layout[1:], nwords - start, size - start)
    if codec == "int8-escape":
        from . import integer
        return integer.validate_layout(layout, nwords, size)
    if not isinstance(layout, (list, tuple)) or len(layout) not in (5, 6):
        raise ValueError("Invalid packed section count")
    for part in layout:
        if (not isinstance(part, (tuple, list)) or len(part) != 3
                or type(part[0]) is not int or type(part[1]) is not int):
            raise ValueError("Invalid packed section")
    expected = _layout(codec, nwords, layout[4][1] - layout[4][0])
    if type(size) is not int or size != expected[-1][1] or list(map(tuple, layout)) != expected:
        raise ValueError("Invalid packed layout")


def _cpu_bytes(data):
    if (data.device.type != "cpu" or data.dtype != torch.uint8
            or data.ndim != 1 or not data.is_contiguous()):
        raise ValueError("Expected a contiguous one-dimensional CPU byte tensor")
    return data.numpy()


def _parts(data, layout, groups):
    # One escape stream shared by all groups. FP8 also has a trailing dictionary.
    sections = [data[start:end] for start, end, _ in layout]
    offsets = sections[0].view("<i4")
    prefixes = sections[1].reshape(groups, -1)
    planes = sections[2].reshape(groups, prefixes.shape[1], -1, 4)
    sign_frac = sections[3].reshape(groups, -1)
    return offsets, prefixes, planes, sign_frac, sections[4]


def _chunks(groups):
    for start in range(0, groups, _CHUNK_GROUPS):
        yield slice(start, min(start + _CHUNK_GROUPS, groups))


def _bases(exponents, maximum):
    """Pick the first densest window of 7 exponents, starting at the local minimum."""
    bins = maximum + 1
    rows = np.arange(len(exponents), dtype=np.intp)[:, None]
    freq = np.bincount((rows * bins + exponents).ravel(), minlength=len(rows) * bins)
    counts = freq.reshape(-1, bins).cumsum(axis=1, dtype=np.uint16)
    counts[:, 7:] -= counts[:, :-7]
    best = counts[:, 6:].argmax(axis=1).astype(np.uint8)
    # Windows with leading empty bins can tie the first candidate used in v1.
    first = np.minimum(exponents.min(axis=1), maximum - 6)
    return np.maximum(first, best)


def _pair_exponents(words):
    return (((words >> 3) & 15) | ((words >> 7) & 240)).astype(np.uint8)


def _dictionary(words):
    counts = np.zeros(256, dtype=np.int64)
    for s in _chunks(len(words)):
        counts += np.bincount(_pair_exponents(words[s]).ravel(), minlength=256)
    codebook = np.zeros(32, dtype=np.uint8)
    codebook[:31] = np.argsort(-counts, kind="stable")[:31]
    codes = np.full(256, 31, dtype=np.uint8)
    codes[codebook[:31]] = np.arange(31, dtype=np.uint8)
    return codebook, codes


def _positions(mask, cursor):
    """Return cumulative escape counts before each group and each 32-lane part."""
    counts = mask.reshape(len(mask), -1, 32).sum(axis=2, dtype=np.int32)
    cumulative = counts.cumsum(axis=1, dtype=np.int32)
    offsets = cumulative[:, -1].cumsum(dtype=np.int32) - cumulative[:, -1] + cursor
    return offsets, (cumulative - counts).astype(np.uint8)


def _encode_into(codec, words, data, layout):
    offsets, prefixes, planes, sf, escapes = _parts(data, layout, len(words))
    pairs = codec == "fp8-pairs"
    half = codec == "fp16-planes-flat"
    codebook = None
    if pairs:
        codebook, table = _dictionary(words)

    cursor = 0
    for s in _chunks(len(words)):
        w = words[s]
        if pairs:
            exp = _pair_exponents(w)
            codes = table[exp]
            mask = codes == 31
            sf[s] = (w & 7) | ((w >> 4) & 120) | ((w >> 8) & 128)
        else:
            exp = ((w >> 10) & 31 if half else (w >> 7)).astype(np.uint8)
            base = _bases(exp, 31 if half else 255)
            # uint8 subtraction wraps exponents below the window into the escape range.
            codes = np.minimum(exp - base[:, None], 7)
            mask = codes == 7
            if half:
                codes |= (((w >> 5) & 24) | ((w >> 10) & 32)).astype(np.uint8)
                sf[s] = w
            else:
                sf[s] = (w & 127) | ((w >> 8) & 128)
        offsets[s], prefixes[s] = _positions(mask, cursor)
        if not pairs:
            prefixes[s, 0] = base
        values = exp[mask]
        escapes[cursor:cursor + len(values)] = values
        cursor += len(values)
        for i in range(planes.shape[2]):
            packed = np.packbits((codes >> i) & 1, bitorder="little")
            planes[s, :, i, :] = packed.reshape(len(w), -1, 4)
    return max(1, cursor), codebook


def encode(codec, words, *, weight_bytes=0):
    """Pack flat CPU bytes, returning the unpadded v1 payload and manifest layout."""
    if codec == "int8-scales4":
        from . import scale4
        _cpu_bytes(words)
        prefix = [(0, weight_bytes, "torch.uint8")]
        validate_layout(codec, prefix, words.numel(), words.numel())
        tail, layout = scale4.encode(words[weight_bytes:])
        return (torch.cat((words[:weight_bytes], tail)) if layout else words), prefix + layout
    if codec == "int8-escape":
        from . import integer
        return integer.encode(words)
    raw = _cpu_bytes(words)
    pairs = codec == "fp8-pairs"
    if not pairs and raw.size % 2:
        raise ValueError("Expected whole 16-bit words")
    nwords = raw.size if pairs else raw.size // 2
    # Reserve a worst-case escape tail. Only written pages are needed during packing.
    layout = _layout(codec, nwords, nwords if not pairs else nwords // 2)
    data = np.zeros(layout[-1][1], dtype=np.uint8)
    # FP8 pairs and individual 16-bit words are both read as little-endian uint16.
    blocks = raw.view("<u2").reshape(nwords // GROUP, -1)
    nescapes, codebook = _encode_into(codec, blocks, data, layout)
    layout = _layout(codec, nwords, nescapes)
    data.resize(layout[-1][1])
    if pairs:
        data[layout[-1][0]:] = codebook
    return torch.from_numpy(data), layout


def decode_cpu(codec, payload, layout, nwords):
    """Rebuild original bytes for conversion checks, validating the escape stream."""
    if codec == "int8-scales4":
        from . import scale4
        validate_layout(codec, layout, nwords, _cpu_bytes(payload).size)
        start = layout[0][1]
        scales = scale4.decode_cpu(payload[start:], layout[1:], nwords - start)
        return torch.cat((payload[:start], scales))
    if codec == "int8-escape":
        from . import integer
        return integer.decode_cpu(payload, layout, nwords)
    data = _cpu_bytes(payload)
    validate_layout(codec, layout, nwords, data.size)
    groups = nwords // GROUP
    offsets, prefixes, planes, sf, escapes = _parts(data, layout, groups)
    pairs = codec == "fp8-pairs"
    half = codec == "fp16-planes-flat"
    if pairs:
        table = data[layout[-1][0]:]
    result = np.empty(sf.shape, dtype="<u2")
    cursor = 0
    for s in _chunks(groups):
        fraction = sf[s].astype(np.uint16)
        codes = np.zeros(fraction.shape, dtype=np.uint8)
        for i in range(planes.shape[2]):
            bits = np.unpackbits(planes[s, :, i, :], bitorder="little")
            codes |= bits.reshape(codes.shape) << i
        if pairs:
            mask = codes == 31
            exp = table[codes]
        else:
            mask = (codes & 7) == 7
            base = prefixes[s, 0]
            if np.any(base > (25 if half else 249)):
                raise ValueError("Invalid exponent base")
            exp = (codes & 7) + base[:, None]
        group_offsets, part_offsets = _positions(mask, cursor)
        if not pairs:
            part_offsets[:, 0] = base
        if not np.array_equal(offsets[s], group_offsets) or not np.array_equal(prefixes[s], part_offsets):
            raise ValueError("Invalid escape offsets or prefixes")
        end = cursor + np.count_nonzero(mask)
        if end > len(escapes):
            raise ValueError("Truncated escape stream")
        exp[mask] = escapes[cursor:end]
        cursor = end
        exp = exp.astype(np.uint16)
        if pairs:
            result[s] = ((fraction & 7) | ((fraction & 120) << 4) | ((fraction & 128) << 8)
                         | ((exp & 15) << 3) | ((exp & 240) << 7))
        elif half:
            if np.any(exp > 31):
                raise ValueError("Invalid FP16 exponent")
            aux = codes.astype(np.uint16)
            result[s] = fraction | ((aux & 24) << 5) | ((aux & 32) << 10) | (exp << 10)
        else:
            result[s] = (fraction & 127) | ((fraction & 128) << 8) | (exp << 7)
    if max(1, cursor) != len(escapes):
        raise ValueError("Unexpected trailing escape data")
    return torch.from_numpy(result.ravel().view(np.uint8))


def decode_cuda(codec, payload, layout, nwords, target):
    """Use Triton only for CUDA playback of a previously validated layout."""
    if codec == "int8-scales4":
        from . import scale4_cuda
        # Validate both regions before writing even the uncompressed prefix.
        # Reusable slots may be larger than this particular encoded group.
        if not payload.is_cuda or target.device != payload.device or torch.version.hip:
            raise ValueError("Packed input and output must be on the same NVIDIA GPU")
        if any(t.dtype != torch.uint8 or t.ndim != 1 or not t.is_contiguous() for t in (payload, target)):
            raise ValueError("Expected contiguous one-dimensional byte buffers")
        try:
            size = nwords if len(layout) == 1 else layout[0][1] + layout[-1][1]
        except (IndexError, KeyError, TypeError) as error:
            raise ValueError("Invalid integer/scale layout") from error
        validate_layout(codec, layout, nwords, size)
        if target.numel() < nwords or payload.numel() < size:
            raise ValueError("Integer/scale input or output buffer too small")
        if len(layout) > 1 and payload.storage_offset() % 4:
            raise ValueError("Unaligned FP8 scale prefix table")
        start = layout[0][1]
        target[:start].copy_(payload[:start])
        return scale4_cuda.decode_cuda(payload[start:], layout[1:], nwords - start, target[start:])
    if codec == "int8-escape":
        from . import integer_cuda
        return integer_cuda.decode_cuda(payload, layout, nwords, target)
    if __package__:
        from .decode import decode_cuda as launch
    else:
        from decode import decode_cuda as launch
    launch(codec, payload, layout, nwords, target)
