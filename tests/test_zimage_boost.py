"""Cover BF16 rounding in both Z-Image operations and the original residual's ownership."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
boost = importlib.import_module(Path(__file__).resolve().parents[1].name + ".zimage_boost")


class ZImagePointwiseTests(unittest.TestCase):
    @torch.inference_mode()
    def check(self, device, width):
        generator = torch.Generator(device=device).manual_seed(1127)
        shape = (2, 128, width)
        branch, x = (torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator) for _ in range(2))
        scale, gate, _, _ = torch.randn((2, 4 * width), dtype=torch.bfloat16, device=device,
                                        generator=generator).chunk(4, dim=-1)
        original = x.clone()
        audit = Mock()
        accelerated = boost.ZImagePointwise(audit)
        for _ in range(2):
            for expected, result in (
                    (branch * (1 + scale[:, None]), accelerated(branch, scale)),
                    (x + gate[:, None] * branch, accelerated(branch, gate, x))):
                self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))
                self.assertNotEqual(result.data_ptr(), x.data_ptr())
        self.assertTrue(torch.equal(x.view(torch.int16), original.view(torch.int16)))
        if device == "cuda":
            self.assertEqual(audit.call_count, 4)
        else:
            audit.assert_not_called()

    def test_cpu_fallback(self):
        self.check("cpu", 24)

    @unittest.skipUnless(torch.version.cuda and torch.cuda.is_available()
                         and torch.cuda.get_device_capability()[0] >= 8, "requires NVIDIA Ampere or later")
    def test_cuda_reuses_both_validated_kernels(self):
        self.check("cuda", 3840)


if __name__ == "__main__":
    unittest.main()
