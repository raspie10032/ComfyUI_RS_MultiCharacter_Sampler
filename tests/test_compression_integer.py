# SPDX-License-Identifier: GPL-3.0-only
"""Signed byte codec tests, including opt-in CUDA decode checks."""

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
    integer = importlib.import_module(f"{PKG}.integer")


def _normal(groups):
    values = np.random.default_rng(123).normal(0, 33, groups * 256)
    return torch.from_numpy(values.round().clip(-128, 127).astype("i1").view("u1"))


def _boundaries():
    data = torch.zeros(17 * 256, dtype=torch.uint8)
    # Include all 256 byte patterns and a run of consecutive escapes
    # straddling a tile boundary.
    data[896:1152] = torch.arange(256).to(torch.uint8)
    data[2040:2056] = 128
    data[0], data[-1] = 64, 192
    return data


class IntegerTest(unittest.TestCase):
    def roundtrip(self, data):
        packed, layout = integer.encode(data)
        self.assertTrue(packed.is_contiguous())
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertLessEqual(packed.numel(), data.numel())
        decoded = integer.decode_cpu(packed, json.loads(json.dumps(layout)), len(data))
        np.testing.assert_array_equal(decoded.numpy(), data.numpy())
        self.assertTrue(all(start % 16 == 0 for start, _, _ in layout))
        return packed, layout

    def test_all_patterns_and_partial_tile(self):
        data = _boundaries()
        packed, layout = self.roundtrip(data)
        self.assertTrue(layout)
        # The sequence 0..255 has 129 escapes. Codes map -63..63 directly.
        self.assertEqual(layout[2][1] - layout[2][0], 129 + 16 + 2)
        self.assertEqual(packed[:20].view(torch.int32).tolist(), [0, 65, 138, 146, 146])

    def test_no_literals(self):
        data = torch.zeros(256, dtype=torch.uint8)
        data[:8] = torch.tensor([193, 194, 200, 254, 255, 0, 1, 63], dtype=torch.uint8)
        packed, layout = self.roundtrip(data)
        codeword = sum(x << (7 * i) for i, x in enumerate([0, 1, 7, 61, 62, 63, 64, 126]))
        start = layout[1][0]
        self.assertEqual(packed[start:start + 7].numpy().tobytes(), codeword.to_bytes(7, "little"))
        self.assertEqual(layout[-1][1] - layout[-1][0], 1)
        packed[-1] = 1
        with self.assertRaises(ValueError):
            integer.decode_cpu(packed, layout, len(data))

    def test_chunk_size_and_compression(self):
        data = _normal(2049)
        packed, layout = self.roundtrip(data)
        self.assertLess(len(packed), len(data) * 0.94)
        with patch.object(integer, "_CHUNK_TILES", 5):
            other, other_layout = self.roundtrip(data)
            self.assertEqual(layout, other_layout)
            np.testing.assert_array_equal(packed.numpy(), other.numpy())

    def test_raw_fallback(self):
        uniform = torch.arange(256).to(torch.uint8).repeat(16)
        exact_tie = torch.zeros(256, dtype=torch.uint8)
        exact_tie[:16] = 128
        for data in (uniform, exact_tie):
            packed, layout = self.roundtrip(data)
            self.assertEqual(layout, [])
            self.assertIs(data, packed)
            self.assertIs(data, integer.decode_cpu(packed, [], len(data)))

    def test_bad_inputs(self):
        data = _normal(16)
        for invalid in (None, data[:0], data[:255], data[::2], data.view(torch.int16), data[None]):
            with self.assertRaises(ValueError):
                integer.encode(invalid)
        for nwords in (True, 0, 1, -256, 256.0, 1 << 31):
            with self.assertRaises(ValueError):
                integer.validate_layout([], nwords, nwords)
        with self.assertRaises(ValueError):
            integer.validate_layout([], 256, 255)

    def test_invalid_sections(self):
        data = _boundaries()
        packed, layout = integer.encode(data)
        bad = [None, {}, (), layout[:-1], layout + [layout[-1]], [[0], *layout[1:]]]
        for i, (start, end, dtype) in enumerate(layout):
            for part in ((start + 1, end, dtype), (start, end + 1, dtype),
                         (start, end, "torch.float32"), (float(start), end, dtype)):
                bad.append(layout[:i] + [part] + layout[i + 1:])
        for malformed in bad:
            with self.assertRaises(ValueError):
                integer.decode_cpu(packed, malformed, len(data))
        with self.assertRaises(ValueError):
            integer.decode_cpu(packed[:-1], layout, len(data))

    def test_bad_offsets_and_literals(self):
        data = _boundaries()
        packed, layout = integer.encode(data)
        for pos in (0, 4, 12, 16, layout[2][0]):
            broken = packed.clone()
            broken[pos] = 0 if pos == layout[2][0] else 255
            with self.assertRaises(ValueError):
                integer.decode_cpu(broken, layout, len(data))
        start, end, dtype = layout[-1]
        for delta in (-1, 1):
            broken = torch.cat((packed, packed[-1:]))[:end + delta]
            bad_layout = [*layout[:-1], (start, end + delta, dtype)]
            with self.assertRaises(ValueError):
                integer.decode_cpu(broken, bad_layout, len(data))


@unittest.skipUnless(os.environ.get("RS_CUDA_TESTS") == "1", "opt-in NVIDIA tests")
class CudaIntegerTest(unittest.TestCase):
    def test_decode_and_corrupt_offsets(self):
        cuda = importlib.import_module(f"{PKG}.integer_cuda")
        for data in (_boundaries(), _normal(2049), torch.zeros(256, dtype=torch.uint8),
                     torch.arange(256).to(torch.uint8)):
            packed, layout = integer.encode(data)
            target = torch.full((len(data) + 19,), 99, dtype=torch.uint8, device="cuda")
            payload = torch.cat((packed, packed[:17])).cuda()
            cuda.decode_cuda(payload, layout, len(data), target)
            self.assertTrue(torch.equal(target[:len(data)].cpu(), data))
            self.assertTrue((target[len(data):].cpu() == 99).all())
            if layout:
                offsets = payload[:layout[0][1]].view(torch.int32)
                offsets[::2] = (1 << 31) - 1
                offsets[1::2] = -(1 << 31)
                cuda.decode_cuda(payload, layout, len(data), target)
                torch.cuda.synchronize()
                self.assertTrue((target[len(data):].cpu() == 99).all())


if __name__ == "__main__":
    unittest.main()
