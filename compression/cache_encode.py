# SPDX-License-Identifier: GPL-3.0-only
"""Encode a native integer group directly into a split CPU cache entry."""

from itertools import chain

import torch

from . import integer, scale4


def encode_into(native, index, expected, buffers):
    """Fill buffers up to the predicted packed size. Publish only on success."""
    block = native.blocks[index]
    prefix = block.get("weight_bytes", 0)
    windows = iter(buffers)
    pending = None

    def take(size):
        # The weight/scale boundary can fall in the middle of an allocation.
        nonlocal pending
        while size:
            if pending is None:
                pending = next(windows, None)
                if (not isinstance(pending, torch.Tensor) or pending.device.type != "cpu"
                        or pending.dtype != torch.uint8 or pending.ndim != 1
                        or not pending.is_contiguous() or not pending.numel()):
                    raise ValueError("Invalid staging buffer")
            part = pending[:size]
            pending = pending[size:] if size < pending.numel() else None
            size -= part.numel()
            yield part

    # Native weights in W4/W6 groups go straight to their final cache slots.
    # Only the scale tail (or the INT8 group) needs a temporary input tensor.
    raw = torch.empty(block["size"] - prefix, dtype=torch.uint8, device="cpu")
    native.read_windows(index, chain(take(prefix), (raw,)))
    packed, layout = scale4.encode(raw) if prefix else integer.encode(raw)
    del raw
    actual = dict(block, size=prefix + packed.numel(), layout=block["layout"] + list(map(list, layout)))
    if not layout or expected != actual:
        raise ValueError(f"Packed cache prediction mismatch for {block['name']}")

    data = packed.numpy()
    for part in take(packed.numel()):
        part.numpy()[:] = data[:part.numel()]
        data = data[part.numel():]
