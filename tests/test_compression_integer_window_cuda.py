# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in CUDA tests for staging only one INT8 code window at a time."""

import importlib
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch


PACKAGE = (Path(__file__).resolve().parents[1] / "compression")
PKG = PACKAGE.parent.name + ".compression"
with patch.object(sys, "path", [str(PACKAGE.parent.parent), *sys.path]):
    integer = importlib.import_module(f"{PKG}.integer")


@unittest.skipUnless(os.environ.get("RS_CUDA_TESTS") == "1", "opt-in NVIDIA tests")
class IntegerWindowCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cuda = importlib.import_module(f"{PKG}.integer_cuda")

    def sections(self, data):
        payload, layout = integer.encode(data)
        self.assertTrue(layout)
        offsets, codes, literals = (payload[a:b] for a, b, _ in layout)
        return offsets.cuda(), codes, literals.cuda()

    def test_out_of_order_windows_and_guard_bytes(self):
        tile = integer.TILE
        for tail in (256, 512, 768, tile):
            with self.subTest(tail=tail):
                data = (torch.arange(4 * tile + tail) % 127 - 63).to(torch.uint8)
                # Different numbers of escapes before and inside each window.
                data[:5] = 128
                data[tile - 1:tile + 2] = 64
                data[2 * tile - 3:2 * tile + 5] = 192
                data[3 * tile + 1:3 * tile + 10] = 127
                data[-1] = 129
                offsets, codes, literals = self.sections(data)
                expected = torch.full((len(data) + 37,), 99, dtype=torch.uint8)
                output = expected.cuda()
                target = output[11:]  # Extra capacity on both sides of the block.
                scratch = torch.empty(2 * tile // 8 * 7, device="cuda", dtype=torch.uint8)
                for start, count in ((3 * tile, tile + tail), (tile, 2 * tile), (0, tile)):
                    pos = start // 8 * 7
                    packed = scratch[:count // 8 * 7]
                    packed.copy_(codes[pos:pos + len(packed)])
                    self.cuda.decode_window_cuda(offsets, packed, literals, target, start, count)
                    expected[11 + start:11 + start + count] = data[start:start + count]
                    self.assertTrue(torch.equal(output.cpu(), expected))

    def test_no_escapes(self):
        data = torch.zeros(256, dtype=torch.uint8)
        offsets, codes, literals = self.sections(data)
        target = torch.full_like(data, 99, device="cuda")
        self.cuda.decode_window_cuda(offsets, codes.cuda(), literals, target, 0, len(data))
        self.assertTrue(torch.equal(target.cpu(), data))

    def test_invalid_windows(self):
        tile = integer.TILE
        data = torch.zeros(tile + 256, dtype=torch.uint8)
        offsets, codes, literals = self.sections(data)
        packed = codes[-224:].cuda()
        target = torch.full_like(data, 99, device="cuda")
        valid = (offsets, packed, literals, target, tile, 256)
        unaligned = torch.cat((offsets[:1], offsets))[1:]
        for i, bad in enumerate((
            (offsets[:4], offsets[:-1], unaligned, offsets.cpu()),
            (packed[:-1], codes.cuda(), packed.view(torch.int32), packed.cpu()),
            (literals[:0], literals[None], literals.cpu()),
            (target[:-1], target[::2], target.cpu()),
            (-tile, 256, 1 << 31, float(tile), False),
            (-256, 0, 255, 1 << 31, 256.0, True),
        )):
            for value in bad:
                args = list(valid)
                args[i] = value
                with self.subTest(argument=i), self.assertRaises(ValueError):
                    self.cuda.decode_window_cuda(*args)
        self.assertTrue((target.cpu() == 99).all())


if __name__ == "__main__":
    unittest.main()
