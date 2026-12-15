# SPDX-License-Identifier: GPL-3.0-only
"""Validate the safetensors container before exposing groups to the GPU."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import struct

from safetensors import safe_open
import torch

from .codec import CODEC_DTYPES, INTEGER_CODECS, validate_layout

FORMAT = "rs.packed-checkpoint.v1"
SUFFIX = ".comp.safetensors"
LEGACY_SUFFIX = ".rs-packed.safetensors"
DELTA_FORMAT = "rs.delta-checkpoint.v1"
PACKED_SUFFIXES = (SUFFIX, LEGACY_SUFFIX, ".rsdelta1")
DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn,
          "I8": torch.int8, "U8": torch.uint8}


def _identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


class Archive:
    """One reader per model, serialized by the stream controller."""

    def __init__(self, path):
        from .pack import _check_integer_configs, _plan, _MAX_GROUP, _MAX_HEADER

        self.path = Path(path)
        self.reader = None
        self._hash_pool = None
        self.verified = set()
        with self.path.open("rb") as f, safe_open(self.path, framework="pt", device="cpu") as sf:
            self.identity = _identity(os.fstat(f.fileno()))
            n, = struct.unpack("<Q", f.read(8))
            if n > _MAX_HEADER:
                raise ValueError("RS header too large")
            header = json.loads(f.read(n))
            if FORMAT not in (sf.metadata() or {}):
                raise ValueError("Expected an RS packed v1 diffusion model")
            doc = json.loads(header.pop("__metadata__")[FORMAT])
            self.codec = doc["codec"]
            self.dtype = DTYPES[CODEC_DTYPES[self.codec]]
            self.selected = doc["selected"]
            self.metadata = doc["original_metadata"] or {}
            self.blocks = doc["blocks"]
            self.offsets = []
            if not self.blocks or len(self.blocks) > 4096:
                raise ValueError("Invalid RS group count")
            for key, spec in self.selected.items():
                shape = spec["shape"]
                scale = self.codec == "int8-scales4" and key.endswith(".weight_s_rel")
                allowed = ("F8_E4M3", "U8") if scale else (CODEC_DTYPES[self.codec],)
                if (spec["dtype"] not in allowed or len(shape) != 2
                        or any(type(d) is not int or not 0 < d < 2**24 for d in shape)):
                    raise ValueError("Invalid packed weight shape or type")
            keys = [k for block in self.blocks for k in block["members"]]
            if (set(keys) != set(self.selected) or len(keys) != len(self.selected)
                    or self.selected.keys() & header.keys()):
                raise ValueError("Missing or duplicated packed weight")
            codec, grouping, plan = _plan({**header, **self.selected}, self.metadata,
                                          stream_scales=self.codec == "int8-scales4")
            if (codec, grouping) != (self.codec, str(doc["grouping"])):
                raise ValueError("Unsupported packed group format")
            if codec in INTEGER_CODECS:
                _check_integer_configs(f, 8 + n, {**header, **self.selected}, self.selected)
            for b, expected in zip(self.blocks, plan, strict=True):
                if any(b[k] != v for k, v in expected.items()):
                    raise ValueError(f"Wrong packed weight order or size in {expected['name']}")
                validate_layout(codec, b["layout"], b["nwords"], b["size"])
                if codec == "int8-scales4" and (type(b["weight_bytes"]) is not int
                                                or b["layout"][0][1] != expected["weight_bytes"]):
                    raise ValueError("Invalid split between integer weights and scales")
                entry = header.pop(b["payload"])
                start, end = entry["data_offsets"]
                if (entry["dtype"] != "U8" or entry["shape"] != [end - start]
                        or end - start != (b["size"] + 15) // 16 * 16
                        or b["nwords"] * self.dtype.itemsize > _MAX_GROUP):
                    raise ValueError("Invalid RS payload size")
                self.offsets.append(8 + n + start)
            if any(key.startswith("__rs_packed__.") for key in header):
                raise ValueError("Unexpected packed weights")
            self.rest = set(header)
            self.hashes = doc.get("rs_rest_sha256")
            if self.hashes is not None and set(self.hashes) != self.rest:
                raise ValueError("Invalid passthrough manifest")
        self.check_file()

    def check_file(self):
        if _identity(self.path.stat()) != self.identity:
            raise ValueError("Packed checkpoint changed on disk. Reload the model.")

    def state(self):
        self.check_file()
        with safe_open(self.path, framework="pt", device="cpu") as sf:
            state = {key: sf.get_tensor(key) for key in self.rest}
            if self.hashes is not None:
                for key, value in state.items():
                    data = value.reshape(-1).view(torch.uint8).numpy()
                    if sha256(data).hexdigest() != self.hashes[key]:
                        raise ValueError(f"Damaged tensor {key}")
        # Only shape and dtype are used for model detection. Load with assign=True.
        stubs = {dt: torch.zeros((), dtype=DTYPES[dt], device="cpu")
                 for dt in {spec["dtype"] for spec in self.selected.values()}}
        state.update({key: stubs[spec["dtype"]].expand(spec["shape"]) for key, spec in self.selected.items()})
        return state

    def read_into(self, index, buffer):
        self.read_parts(index, [buffer])

    def read_parts(self, index, buffers):
        """Read one contiguous payload into one or more pinned allocations."""
        if sum(t.numel() for t in buffers) < self.blocks[index]["size"]:
            raise ValueError("Invalid staging buffer")
        self.read_windows(index, buffers)

    def read_windows(self, index, buffers, filled=None, *, overlap_hash=False):
        """Consume windows in order. Only a successful return permits decoding.

        A producer that recycles windows must wait for any outstanding copies
        before yielding a window again. The last view can be shorter. With
        overlap_hash, filled must only read a window, as the checksum worker
        can also be reading it. Only the caller thread performs file and GPU I/O.
        """
        b = self.blocks[index]
        try:
            if self.reader is None:
                self.check_file()
                self.reader = self.path.open("rb", buffering=0)
            if _identity(os.fstat(self.reader.fileno())) != self.identity:
                raise ValueError("Packed checkpoint changed during streaming")
            self.reader.seek(self.offsets[index])
            digest = sha256() if index not in self.verified else None
            pending = None
            remaining = b["size"]
            for buffer in buffers:
                if (buffer.device.type != "cpu" or buffer.dtype != torch.uint8 or buffer.ndim != 1
                        or not buffer.is_contiguous() or not buffer.numel()):
                    raise ValueError("Invalid staging buffer")
                part = buffer[:remaining]
                data = memoryview(part.numpy())
                if pending is not None:
                    # Normally two independent windows alternate. Serialize
                    # before writing to a reused or partially overlapping view.
                    address = part.data_ptr()
                    if address < previous_end and previous_start < address + len(data):
                        pending.result()
                        pending = None
                pos = 0
                while pos < len(data):
                    n = self.reader.readinto(data[pos:])
                    if not n:
                        raise EOFError(f"Short read for {b['name']}")
                    pos += n
                if pending is not None:
                    pending.result()
                    pending = None
                if digest is not None:
                    if overlap_hash and remaining > len(data):
                        if self._hash_pool is None:
                            self._hash_pool = ThreadPoolExecutor(1, thread_name_prefix="rs-sha256")
                        previous_start = part.data_ptr()
                        previous_end = previous_start + len(data)
                        pending = self._hash_pool.submit(digest.update, data)
                    else:
                        digest.update(data)
                    if remaining == len(data) and digest.hexdigest() != b["sha256"]:
                        raise ValueError(f"Checksum mismatch in {b['name']}")
                if filled is not None:
                    filled(b["size"] - remaining, part)
                remaining -= len(data)
                if not remaining:
                    break
            if remaining:
                raise ValueError("Invalid staging buffer")
            if _identity(os.fstat(self.reader.fileno())) != self.identity:
                raise ValueError("Packed checkpoint changed during streaming")
            if digest is not None:
                self.verified.add(index)
                if len(self.verified) == len(self.blocks):
                    self._drain_hashes()
        except BaseException:
            self.close()
            raise

    def _drain_hashes(self):
        if self._hash_pool is not None:
            self._hash_pool.shutdown(wait=True)
            self._hash_pool = None

    def close(self):
        # On a short read or failed upload a hash can still own the prior view.
        self._drain_hashes()
        if self.reader:
            self.reader.close()
            self.reader = None
