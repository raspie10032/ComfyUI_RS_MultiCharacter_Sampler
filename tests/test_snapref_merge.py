# SPDX-License-Identifier: GPL-3.0-only
import importlib
from pathlib import Path
import sys
import unittest

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda and importlib.util.find_spec("triton"),
                     "NVIDIA GPU with Triton required")
class MergeTests(unittest.TestCase):
    def check_bytes(self, expected, actual):
        self.assertEqual(expected.dtype, actual.dtype)
        self.assertEqual(expected.shape, actual.shape)
        self.assertTrue(torch.equal(expected.contiguous().view(torch.uint8), actual.contiguous().view(torch.uint8)))

    @torch.inference_mode()
    def test_merge(self):
        ops = importlib.import_module(root.name + '.snapref_merge')
        rng = torch.Generator(device='cuda').manual_seed(330)
        def rand(*shape, dtype=torch.float32):
            return torch.randn(*shape, device='cuda', dtype=dtype, generator=rng)
        for dtype in (torch.float16, torch.bfloat16):
            for n in (2, 3, 9):
                parts = []
                for j in range(n):
                    v = rand(2, 1024, 8, 128, dtype=dtype).transpose(1, 2)
                    if j % 2:
                        v = v.contiguous()
                    parts.append((j * -.4, v, rand(2, 8, 1024, 1)))
                maximum = torch.stack([l + a for a, _, l in parts]).amax(0)
                num = den = 0.
                for a, v, l in parts:
                    w = torch.exp(l + a - maximum)
                    num = num + w * v.float()
                    den = den + w
                self.check_bytes((num/den).to(dtype).transpose(1, 2).flatten(2), ops.merge(parts, maximum, dtype))
                gain = rand(8, dtype=dtype)
                for scale in (None, rand(2, dtype=dtype)):
                    expected = v * gain[None, :, None, None]
                    if scale is not None:
                        expected = expected * scale[:, None, None, None]
                    self.check_bytes(expected.transpose(1, 2).flatten(2), ops.scale_heads(v, gain, scale))
