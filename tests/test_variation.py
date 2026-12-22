# SPDX-License-Identifier: GPL-3.0-only
import importlib
from pathlib import Path
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
v = importlib.import_module(Path(__file__).resolve().parents[1].name + ".variation")


class VariationTests(unittest.TestCase):
    def test_noise_and_rng(self):
        comfy = ModuleType("comfy")
        comfy.sample = ModuleType("comfy.sample")
        def draw(x, seed):
            return torch.randn(x.shape, generator=torch.manual_seed(seed)).to(x.dtype)
        comfy.sample.prepare_noise = draw
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.sample": comfy.sample}), torch.random.fork_rng(devices=[]):
            for x in (torch.empty(2, 4, 8, 8), torch.empty(2, 16, 1, 8, 8, dtype=torch.bfloat16)):
                b = draw(x, 456)
                a = draw(x, 123)
                state = torch.get_rng_state()
                def noise(t, seed=456, method="slerp"):
                    return v.initial_noise(x, dict(seed=123, variation_seed=seed,
                        variation_strength=t, variation_method=method))
                with patch.object(v.torch, "Generator", side_effect=AssertionError):
                    self.assertTrue(torch.equal(a, noise(0)))
                    self.assertTrue(torch.equal(a, noise(.5, 123)))
                self.assertTrue(torch.equal(b, noise(1)))
                self.assertTrue(torch.equal(torch.lerp(a, b, .25), noise(.25, method="linear")))
                self.assertEqual(noise(.5).dtype, x.dtype)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_per_sample_slerp(self):
        a = torch.tensor([[1., 0], [1., 0], [0., 0], [1., 0]])
        b = torch.tensor([[0., 1], [-1., 0], [0., 1], [1., 0]])
        expected = torch.tensor([[.5**.5, .5**.5], [0., 0], [0., .5], [1., 0]])
        torch.testing.assert_close(v.interpolate(a, b, .5, "slerp"), expected)

    def test_metadata_validation(self):
        v.validate_variation({})
        for key, value in [('seed', -1), ('seed', 2**64), ('strength', float('nan')),
                           ('strength', True), ('strength', 1.1), ('method', 'unknown')]:
            with self.assertRaises(ValueError):
                v.validate_variation({'variation_' + key: value})
