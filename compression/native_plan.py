# SPDX-License-Identifier: GPL-3.0-only
"""Predict the default integer conversion's stream payloads without packing."""

import os
from types import SimpleNamespace

import numpy as np

from . import integer, scale4
from .archive import _identity
from .codec import INTEGER_CODECS


_CHUNK_BYTES = 256 << 10


def _chunks(src, spans, skip, archive):
    # The weight prefix can span several file regions or share a region
    # with the first scales. Skip it in execution order before any read.
    for start, end in spans:
        if skip >= end - start:
            skip -= end - start
            continue
        start += skip
        skip = 0
        src.seek(start)
        while start < end:
            data = src.read(min(_CHUNK_BYTES, end - start))
            if not data:
                raise EOFError("Short read during native checkpoint scan")
            archive.scan_bytes += len(data)
            start += len(data)
            yield np.frombuffer(data, dtype=np.uint8)


def _predict_block(src, spans, block, archive):
    nwords = block["nwords"]
    if sum(end - start for start, end in spans) != nwords:
        raise ValueError(f"Invalid native spans for {block['name']}")
    prefix = block.get("weight_bytes", 0)
    length = nwords - prefix
    chunks = _chunks(src, spans, prefix, archive)
    if prefix:
        counts = np.zeros(256, dtype=np.int64)
        for data in chunks:
            counts += np.bincount(data, minlength=256)
        cumulative = np.concatenate(([0], counts.cumsum()))
        escapes = length - int((cumulative[15:] - cumulative[:-15]).max())
        tail = scale4._layout(length, max(1, escapes))
    else:
        limit = length - integer._layout(length, 0)[-1][1]
        escapes = 0
        for data in chunks:
            # As in integer.encode, wrapped addition maps -63..63 to 0..126.
            escapes += int(np.count_nonzero(data + 63 >= 127))
            if escapes >= limit:
                break
        tail = integer._layout(length, max(1, escapes))

    # Archive layouts are JSON lists. Scale offsets are relative to the
    # uncompressed weight prefix. A raw fallback keeps only that prefix.
    layout = [[0, prefix, "torch.uint8"]] if prefix else []
    size = nwords
    if tail[-1][1] < length:
        size = prefix + tail[-1][1]
        layout.extend(map(list, tail))
    return dict(block, members=block["members"].copy(), size=size, layout=layout)


def predict_packed(archive, *, exclude=()):
    """Return CPU planning metadata for an open NativeIntegerArchive.

    The returned object has no payloads. Use a separate descriptor to leave
    existing stream readers untouched, and check both the path and descriptor
    in case the source is replaced during the scan.
    """
    if archive.codec not in INTEGER_CODECS:
        raise ValueError("Expected a native integer checkpoint")
    archive.check_file()
    with archive.path.open("rb", buffering=0) as src:
        if _identity(os.fstat(src.fileno())) != archive.identity:
            raise ValueError("Native checkpoint changed before scan")
        blocks = [block if i in exclude else _predict_block(src, spans, block, archive)
                  for i, (spans, block) in enumerate(zip(archive._spans, archive.blocks, strict=True))]
        if _identity(os.fstat(src.fileno())) != archive.identity:
            raise ValueError("Native checkpoint changed during scan")
        archive.check_file()
    return SimpleNamespace(codec=archive.codec, dtype=archive.dtype, blocks=blocks)


def _best_size(block):
    """Lower bound even if all codes are in range and no literals are needed."""
    prefix = block.get("weight_bytes", 0)
    layout = scale4._layout if prefix else integer._layout
    return min(block["nwords"], prefix + layout(block["nwords"] - prefix, 1)[-1][1])


def select_blocks(blocks, deficit):
    """Cover the shortage with the fewest CPU encodes, or skip compression."""
    if deficit <= 0:
        return {}
    chosen = {}
    for i, block in sorted(enumerate(blocks), key=lambda pair: pair[1]["size"] - pair[1]["nwords"]):
        saving = block["nwords"] - block["size"]
        if saving <= 0:
            break
        chosen[i] = block
        deficit -= saving
        if deficit <= 0:
            return chosen
    return {}


def plan_cache(native, resident, budget):
    """Keep resident groups raw. Skip the scan when header sizes suffice."""
    from .native_archive import NativeIntegerArchive

    if not isinstance(native, NativeIntegerArchive):
        raise ValueError("Adaptive caching requires a native integer checkpoint")
    host = [block for i, block in enumerate(native.blocks) if i not in resident]
    deficit = sum(b["nwords"] for b in host) - budget
    if deficit <= 0 or sum(map(_best_size, host)) > budget:
        return {}
    return select_blocks(predict_packed(native, exclude=resident).blocks, deficit)
