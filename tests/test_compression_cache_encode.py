# SPDX-License-Identifier: GPL-3.0-only
"""Check transient CPU cache entries against the regular integer encoders."""

from copy import deepcopy
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch


PACKAGE = (Path(__file__).resolve().parents[1] / "compression")
PKG = PACKAGE.parent.name + ".compression"
with patch.object(sys, "path", [str(PACKAGE.parent.parent), *sys.path]):
    encode_into = importlib.import_module(f"{PKG}.cache_encode").encode_into
    NativeIntegerArchive = importlib.import_module(f"{PKG}.native_archive").NativeIntegerArchive
    predict_packed = importlib.import_module(f"{PKG}.native_plan").predict_packed
    codec = importlib.import_module(f"{PKG}.codec")


class CacheEncodeTest(unittest.TestCase):
    def source(self, scales=False):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        path = Path(root.name) / "native.safetensors"
        weights = {}
        for j, name in enumerate(("qkv", "o")):
            key = f"layers.0.proj.{name}."
            if scales:
                weights[key + "weight"] = torch.arange(16 * (128 + 64 * j)).to(torch.int8).view(16, -1)
                data = torch.arange(256).to(torch.uint8) % 15 + 100
                data[j::101] = 255
                dtype = torch.uint8 if j else torch.float8_e4m3fn
                weights[key + "weight_s_rel"] = data.view(dtype).view(16, 16)
                weights[key + "weight_s_channel"] = torch.ones(16)
                fmt = "w6a8_int8" if j else "asym_w4a8_int8"
            else:
                data = (torch.arange(768) % 127 - 63).to(torch.int8)
                data[j::101] = -128
                weights[key + "weight"] = data.view(3, 256)
                weights[key + "weight_scale"] = torch.ones(3)
                fmt = "int8_tensorwise"
            tag = ('{"format":"' + fmt + '"}').encode()
            weights[key + "comfy_quant"] = torch.tensor(list(tag), dtype=torch.uint8)
        save_file(weights, path)
        native = NativeIntegerArchive(path)
        self.addCleanup(native.close)
        block = predict_packed(native).blocks[0]
        raw = torch.cat([weights[k].view(torch.uint8).flatten() for k in block["members"]])
        packed, _ = codec.encode(native.codec, raw, weight_bytes=block.get("weight_bytes", 0))
        self.assertLess(block["size"], raw.numel())
        return native, block, packed

    def check_splits(self, scales):
        native, block, packed = self.source(scales)
        prefix = block.get("weight_bytes", 0)
        size = block["size"]
        splits = (1, 17, 513, size, size + 17)
        if prefix:
            splits += (prefix - 1, prefix, prefix + 1)
        for width in splits:
            with self.subTest(width=width):
                # Disjoint windows with guard bytes, including after the last write.
                rows = torch.full(((size + width - 1) // width, width + 1), 0xDA, dtype=torch.uint8)

                def buffers():
                    for row in rows:
                        yield row[:-1]
                    self.fail("Read past the end of the cache entry")

                encode_into(native, 0, block, buffers())
                actual = rows[:, :-1].flatten()
                self.assertTrue(torch.equal(actual[:size], packed))
                self.assertTrue((actual[size:] == 0xDA).all())
                self.assertTrue((rows[:, -1] == 0xDA).all())

    def test_int8_splits(self):
        self.check_splits(False)

    def test_w4_w6_splits(self):
        self.check_splits(True)

    def test_only_scale_bytes_staged(self):
        native, block, packed = self.source(True)
        out = torch.empty_like(packed)
        prefix = block["weight_bytes"]
        read = native.read_windows
        writes = []

        def inspect(index, buffers):
            read(index, buffers, lambda offset, part: writes.append((offset, part.data_ptr(), part.numel())))

        with patch.object(native, "read_windows", inspect):
            encode_into(native, 0, block, out.split(3072))
        self.assertEqual(writes[:-1], [(0, out.data_ptr(), 3072), (3072, out.data_ptr() + 3072, prefix - 3072)])
        self.assertEqual((writes[-1][0], writes[-1][2]), (prefix, block["nwords"] - prefix))
        self.assertTrue(torch.equal(out, packed))

    def test_short_or_invalid_buffers(self):
        for scales in (False, True):
            native, block, packed = self.source(scales)
            out = torch.empty_like(packed)
            prefix = out[:block.get("weight_bytes", 0)]
            for buffers in ([], [out[:-1]], [prefix], [out[:0]], [out.view(torch.int8)],
                            [out[::2]], [out[None]], [prefix, out.view(torch.int8)]):
                with self.assertRaisesRegex(ValueError, "staging buffer"):
                    encode_into(native, 0, block, buffers)

    def test_reject_wrong_prediction_and_short_read(self):
        for scales in (False, True):
            native, block, packed = self.source(scales)
            out = torch.empty_like(packed)
            wrong = deepcopy(block)
            wrong["layout"][-1][0] += 1
            for bad in (wrong, dict(block, size=block["size"] + 1), native.blocks[0]):
                with self.assertRaisesRegex(ValueError, "prediction"):
                    encode_into(native, 0, bad, [out])
            with patch.object(native.reader, "readinto", return_value=0), self.assertRaises(EOFError):
                encode_into(native, 0, block, [out])
            self.assertIsNone(native.reader)
            encode_into(native, 0, block, [out])
            self.assertTrue(torch.equal(out, packed))


if __name__ == "__main__":
    unittest.main()
