# SPDX-License-Identifier: GPL-3.0-only
"""CPU conversion tests. Set RS_CUDA_TESTS=1 for the NVIDIA decoder tests."""

from hashlib import sha256
import importlib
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
    codec = importlib.import_module(f"{PKG}.codec")

# Reference C++ v1 encoder hashes for every 16-bit pattern (every FP8 pair).
GOLDEN = {
    "planes-flat": "e8fb3c0b55668fe276c84249ecfa747fda2ae8a529117864caaaf0942958ce84",
    "fp16-planes-flat": "a18171da23066acd92e89d6d6eb190e8d3794219e226ce64ad0f046cd4374f13",
    "fp8-pairs": "e27974128812d12b34f01a060edeb68d0977e61da2fbf62c1c87dcabdcd086fa",
}


def _bytes(name, groups, random=True):
    size = groups * 256 * (1 if name == "fp8-pairs" else 2)
    if random:
        return torch.from_numpy(np.random.default_rng(217).integers(256, size=size, dtype=np.uint8))
    return torch.zeros(size, dtype=torch.uint8)


class CodecTest(unittest.TestCase):
    def check_roundtrip(self, name, data, nwords):
        payload, layout = codec.encode(name, data)
        self.assertTrue(payload.is_contiguous())
        self.assertEqual(payload.dtype, torch.uint8)
        self.assertEqual(payload.ndim, 1)
        # Layout lists and tuples must both work after a JSON round trip.
        decoded = codec.decode_cpu(name, payload, list(map(list, layout)), nwords)
        np.testing.assert_array_equal(decoded.numpy(), data.numpy())
        return payload, layout

    def test_v1_golden_all_bit_patterns(self):
        words = np.arange(65536, dtype="<u2").view(np.uint8)
        for name, expected in GOLDEN.items():
            with self.subTest(name=name):
                data = words if name == "fp8-pairs" else np.tile(words, 2)
                payload, _ = self.check_roundtrip(name, torch.from_numpy(data), 131072)
                self.assertEqual(sha256(payload.numpy()).hexdigest(), expected)

    def test_chunk_boundaries_and_padded_sections(self):
        for name in GOLDEN:
            with self.subTest(name=name):
                data = _bytes(name, 17)
                whole, whole_layout = codec.encode(name, data)
                with patch.object(codec, "_CHUNK_GROUPS", 3):
                    payload, layout = self.check_roundtrip(name, data, 17 * 256)
                self.assertEqual(layout, whole_layout)
                self.assertTrue(torch.equal(payload, whole))
                self.assertTrue(all(start % 16 == 0 for start, _, _ in layout))

    def test_no_escapes(self):
        for name in GOLDEN:
            with self.subTest(name=name):
                data = _bytes(name, 4, random=False)
                payload, layout = self.check_roundtrip(name, data, 4 * 256)
                start, end, _ = layout[4]
                self.assertEqual(end - start, 1)
                self.assertEqual(payload[start].item(), 0)
                self.assertLess(payload.numel(), data.numel())

    def test_bad_inputs(self):
        data = _bytes("planes-flat", 2)
        for bad in (data[:0], data[:1], data[:255], data[::2], data.view(torch.int16), data[None]):
            with self.assertRaises(ValueError):
                codec.encode("planes-flat", bad)
        with self.assertRaises(ValueError):
            codec.encode("unknown", data)

    def test_bad_layout_and_escape_metadata(self):
        for name in GOLDEN:
            with self.subTest(name=name):
                data = _bytes(name, 17)
                payload, layout = codec.encode(name, data)
                for i, (start, end, dtype) in enumerate(layout):
                    for changed in ((start - 1, end, dtype), (start, end, "torch.float32")):
                        invalid = layout.copy()
                        invalid[i] = changed
                        with self.assertRaises(ValueError):
                            codec.decode_cpu(name, payload, invalid, 17 * 256)
                with self.assertRaises(ValueError):
                    codec.decode_cpu(name, payload[:-1], layout, 17 * 256)
                for offset in (0, layout[1][0] + 1):
                    malformed = payload.clone()
                    malformed[offset] ^= 255
                    with self.assertRaises(ValueError):
                        codec.decode_cpu(name, malformed, layout, 17 * 256)


@unittest.skipUnless(os.environ.get("RS_CUDA_TESTS") == "1", "opt-in NVIDIA tests")
class CudaCodecTest(unittest.TestCase):
    def test_integer_scale_buffers_are_validated_before_write(self):
        for scales in (torch.zeros(256, dtype=torch.uint8), torch.arange(256).to(torch.uint8)):
            raw = torch.cat((torch.arange(256).to(torch.uint8), scales))
            name = "int8-scales4"
            packed, layout = codec.encode(name, raw, weight_bytes=256)
            payload = torch.cat((packed, packed[:8])).cuda()
            target = torch.full((520,), 99, device="cuda", dtype=torch.uint8)
            bad = [(payload[:len(packed) - 1], target), (payload, target[:511]),
                   (payload, target.view(torch.int16)), (payload, target[::2]), (payload, target.cpu())]
            if len(layout) > 1:
                bad.append((payload[1:], target))
            for source, dest in bad:
                with self.assertRaises(ValueError):
                    codec.decode_cuda(name, source, layout, 512, dest)
                self.assertTrue((target == 99).all())
            codec.decode_cuda(name, payload, layout, 512, target)
            self.assertTrue(torch.equal(raw, target[:512].cpu()))
            self.assertTrue((target[512:] == 99).all())

    def test_decode_prefix_and_corrupt_offsets(self):
        for name in GOLDEN:
            for groups, random in ((1, False), (17, True)):
                with self.subTest(name=name, groups=groups):
                    data = _bytes(name, groups, random)
                    payload, layout = codec.encode(name, data)
                    target = torch.full((data.numel() + 19,), 99, dtype=torch.uint8, device="cuda")
                    original = target[data.numel():].clone()
                    codec.decode_cuda(name, payload.cuda(), layout, groups * 256, target)
                    self.assertTrue(torch.equal(data, target[:data.numel()].cpu()))
                    self.assertTrue(torch.equal(original, target[data.numel():]))
                    if random:
                        start, end, _ = layout[0]
                        offsets = payload[start:end].view(torch.int32)
                        offsets[::2] = 2**31 - 1
                        offsets[1::2] = -(2**31)
                        codec.decode_cuda(name, payload.cuda(), layout, groups * 256, target)
                        torch.cuda.synchronize()
                        self.assertTrue(torch.equal(original, target[data.numel():]))


if __name__ == "__main__":
    unittest.main()
