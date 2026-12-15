# SPDX-License-Identifier: GPL-3.0-only
"""Stream native safetensors in execution order without a second file."""

from math import prod
import os
from pathlib import Path

import torch

from .archive import Archive, _identity
from .codec import INTEGER_CODECS, validate_layout
from .pack import _check_integer_configs, _MAX_GROUP, _plan, _source_header


class _NativeArchive(Archive):
    """Gather raw weights using the same execution plan as the RS packer.

    Native files have no RS checksums. Validate their safetensors structure and
    integer tags at load time, then check file identity around every group read.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.reader = self._hash_pool = self.hashes = None
        self.scan_bytes = self.group_read_bytes = 0
        self.verified = set()
        self.selected = {}
        self._spans = []
        with self.path.open("rb") as src:
            self.identity = _identity(os.fstat(src.fileno()))
            header, metadata, start = _source_header(self.path, src)
            self.metadata = metadata or {}
            self.codec, _, self.blocks = _plan(header, self.metadata)
            if self.dtype == torch.bfloat16:
                if self.codec != "planes-flat":
                    raise ValueError("Expected a native BF16 checkpoint")
                self.codec = "bf16-raw"
            elif self.codec not in INTEGER_CODECS:
                raise ValueError("Expected a native integer checkpoint")
            for block in self.blocks:
                size = block["nwords"] * self.dtype.itemsize
                if size > _MAX_GROUP:
                    raise ValueError(f"Group {block['name']} exceeds the {_MAX_GROUP >> 20} MiB raw size limit")
                layout = [[0, block["weight_bytes"], "torch.uint8"]] if self.codec == "int8-scales4" else []
                if self.codec in INTEGER_CODECS:
                    validate_layout(self.codec, layout, block["nwords"], size)
                block.pop("payload")  # No synthetic RS tensor exists in the source.
                block.update(size=size, layout=layout)
                spans = []
                for key in block["members"]:
                    spec = header[key]
                    lo, hi = spec["data_offsets"]
                    shape = spec["shape"]
                    if (any(type(d) is not int or not 0 < d < 2**24 for d in shape)
                            or hi - lo != prod(shape) * self.dtype.itemsize):
                        raise ValueError(f"Invalid native matrix size for {key}")
                    self.selected[key] = {"dtype": spec["dtype"], "shape": shape}
                    # Coalesce adjacent members only when file and execution order agree.
                    if spans and spans[-1][1] == start + lo:
                        spans[-1] = (spans[-1][0], start + hi)
                    else:
                        spans.append((start + lo, start + hi))
                self._spans.append(spans)
            self.rest = header.keys() - self.selected.keys()
            if self.codec in INTEGER_CODECS:
                _check_integer_configs(src, start, header, self.selected)
        self.check_file()

    def check_file(self):
        if (_identity(self.path.stat()) != self.identity or
                (self.reader is not None and _identity(os.fstat(self.reader.fileno())) != self.identity)):
            raise ValueError("Native checkpoint changed on disk. Reload the model.")

    def state(self):
        # Use Archive's safetensors passthrough and zero-stride placeholders.
        state = super().state()
        self.check_file()
        return state

    def read_windows(self, index, buffers, filled=None, *, overlap_hash=False):
        """Gather spans into caller-owned windows, submitting each window once."""
        block = self.blocks[index]
        spans = iter(self._spans[index])
        try:
            if self.reader is None:
                self.reader = self.path.open("rb", buffering=0)
            self.check_file()
            offset = available = 0
            for buffer in buffers:
                if (buffer.device.type != "cpu" or buffer.dtype != torch.uint8 or buffer.ndim != 1
                        or not buffer.is_contiguous() or not buffer.numel()):
                    raise ValueError("Invalid staging buffer")
                part = buffer[:block["size"] - offset]
                data = memoryview(part.numpy())
                while data:
                    if not available:
                        start, end = next(spans)
                        self.reader.seek(start)
                        available = end - start
                    n = self.reader.readinto(data[:available])
                    if not n:
                        raise EOFError(f"Short read for {block['name']}")
                    self.group_read_bytes += n
                    available -= n
                    data = data[n:]
                if filled is not None:
                    filled(offset, part)
                offset += part.numel()
                if offset == block["size"]:
                    break
            if offset != block["size"]:
                raise ValueError("Invalid staging buffer")
            self.check_file()
        except BaseException:
            self.close()
            raise


class NativeIntegerArchive(_NativeArchive):
    """Expose raw integer groups, including any grouped scales."""

    dtype = torch.int8


class NativeBF16Archive(_NativeArchive):
    """Matched uncompressed control for the BF16 streaming path."""

    dtype = torch.bfloat16
