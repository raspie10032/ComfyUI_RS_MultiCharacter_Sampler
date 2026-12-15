# SPDX-License-Identifier: GPL-3.0-only
"""Byte-exact FP8 scale packing tests, with optional NVIDIA validation."""

import importlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch


PACKAGE = (Path(__file__).resolve().parents[1] / "compression")
PKG = PACKAGE.parent.name + ".compression"
with patch.object(sys, "path", [str(PACKAGE.parent.parent), *sys.path]):
    scale4 = importlib.import_module(f"{PKG}.scale4")


def _boundaries():
    data = torch.from_numpy((np.arange(17 * 256) % 15 + 98).astype("u1"))
    data[896:1152] = torch.arange(256).to(torch.uint8)
    data[0], data[-1] = 0, 255
    return data


def _normal():
    values = np.random.default_rng(101).normal(105, 3.5, 2049 * 256)
    return torch.from_numpy(values.round().clip(0, 255).astype("u1"))


class Scale4Test(unittest.TestCase):
    def roundtrip(self, data):
        packed, layout = scale4.encode(data)
        self.assertTrue(packed.is_contiguous())
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertLessEqual(len(packed), len(data))
        self.assertTrue(all(start % 16 == 0 for start, _, _ in layout))
        decoded = scale4.decode_cpu(packed, json.loads(json.dumps(layout)), len(data))
        np.testing.assert_array_equal(decoded.numpy(), data.numpy())
        return packed, layout

    def test_all_patterns_and_partial_tile(self):
        packed, layout = self.roundtrip(_boundaries())
        self.assertEqual(layout[2][1] - layout[2][0], 243)
        self.assertEqual(packed[:24].view(torch.int32).tolist(), [98, 0, 114, 242, 242, 242])
        start = layout[1][0]
        self.assertEqual(packed[start:start + 3].tolist(), [0x1F, 0x32, 0x54])

    def test_extreme_origins_and_no_escapes(self):
        for base in (0, 96, 241):
            data = torch.from_numpy((np.arange(256) % 15 + base).astype("u1"))
            packed, layout = self.roundtrip(data)
            self.assertEqual(int(packed[0]), base)
            self.assertEqual(layout[-1][1] - layout[-1][0], 1)
            packed[-1] = 1
            with self.assertRaises(ValueError):
                scale4.decode_cpu(packed, layout, len(data))

    def test_histogram_and_chunk_size(self):
        data = _normal()
        packed, layout = self.roundtrip(data)
        self.assertLess(len(packed), 0.55 * len(data))
        self.assertEqual(int(packed[0]), 98)
        integer = importlib.import_module(f"{PKG}.integer")
        with patch.object(integer, "_CHUNK_TILES", 5):
            other, other_layout = self.roundtrip(data)
            self.assertEqual(layout, other_layout)
            np.testing.assert_array_equal(packed.numpy(), other.numpy())

    def test_raw_fallback(self):
        exact_tie = torch.zeros(256, dtype=torch.uint8)
        exact_tie[:112] = 255
        for data in (torch.arange(256).to(torch.uint8), exact_tie):
            packed, layout = self.roundtrip(data)
            self.assertIs(data, packed)
            self.assertEqual(layout, [])
            self.assertIs(data, scale4.decode_cpu(packed, layout, len(data)))

    def test_inputs_and_layout(self):
        data = _boundaries()
        for invalid in (None, data[:0], data[:255], data[::2], data.view(torch.int16), data[None]):
            with self.assertRaises(ValueError):
                scale4.encode(invalid)
        for nwords in (True, 0, 1, -256, 256.0, 1 << 31):
            with self.assertRaises(ValueError):
                scale4.validate_layout([], nwords, nwords)
        packed, layout = scale4.encode(data)
        bad = [None, {}, (), layout[:-1], layout + [layout[-1]], [[0], *layout[1:]]]
        for i, (start, end, dtype) in enumerate(layout):
            for part in ((start + 1, end, dtype), (start, end + 1, dtype),
                         (start, end, "torch.float32"), (float(start), end, dtype)):
                bad.append(layout[:i] + [part] + layout[i + 1:])
        for malformed in bad:
            with self.assertRaises(ValueError):
                scale4.decode_cpu(packed, malformed, len(data))

    def test_corrupt_table_and_literals(self):
        data = _boundaries()
        packed, layout = scale4.encode(data)
        for pos in (0, 4, 8, 20, layout[2][0]):
            broken = packed.clone()
            broken[pos] = 105 if pos == layout[2][0] else 255
            with self.assertRaises(ValueError):
                scale4.decode_cpu(broken, layout, len(data))
        start, end, dtype = layout[-1]
        for delta in (-1, 1):
            broken = torch.cat((packed, packed[-1:]))[:end + delta]
            bad_layout = [*layout[:-1], (start, end + delta, dtype)]
            with self.assertRaises(ValueError):
                scale4.decode_cpu(broken, bad_layout, len(data))


@unittest.skipUnless(os.environ.get("RS_CUDA_TESTS") == "1", "opt-in NVIDIA tests")
class CudaScale4Test(unittest.TestCase):
    def test_decode_and_corrupt_offsets(self):
        cuda = importlib.import_module(f"{PKG}.scale4_cuda")
        for data in (_boundaries(), _normal(), torch.zeros(256, dtype=torch.uint8),
                     torch.arange(256).to(torch.uint8)):
            packed, layout = scale4.encode(data)
            target = torch.full((len(data) + 19,), 99, dtype=torch.uint8, device="cuda")
            payload = torch.cat((packed, packed[:17])).cuda()
            cuda.decode_cuda(payload, layout, len(data), target)
            self.assertTrue(torch.equal(target[:len(data)].cpu(), data))
            self.assertTrue((target[len(data):].cpu() == 99).all())
            if layout:
                offsets = payload[4:layout[0][1]].view(torch.int32)
                offsets[::2] = (1 << 31) - 1
                offsets[1::2] = -(1 << 31)
                cuda.decode_cuda(payload, layout, len(data), target)
                torch.cuda.synchronize()
                self.assertTrue((target[len(data):].cpu() == 99).all())


if __name__ == "__main__":
    unittest.main()
