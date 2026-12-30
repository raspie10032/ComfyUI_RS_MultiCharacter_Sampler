import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "boost"))
import gated_residual as residual

apply_mod = residual._apply_mod_reference


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Identity()

    def forward(self, x, value, gate, dims=None):
        x += apply_mod(self.projection(value), gate, None, dims)
        return x


class OutOfPlace(Block):
    def forward(self, x, value, gate):
        return x + apply_mod(value, gate, None, None)


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.module = Block().eval()
        self.product = Mock(wraps=residual.GatedResidual())
        self.forward = residual.build_residual_forward(self.module, self.product)
        self.assertIsNotNone(self.forward)

    def test_alias_and_child_hooks_preserved(self):
        hook = self.module.projection.register_forward_hook(lambda _, inputs, out: out * 2)
        with torch.inference_mode():
            x = torch.randn(1, 5, 8, dtype=torch.bfloat16)
            value = torch.randn_like(x)
            gate = torch.randn_like(x[:, :1])
            expected = self.module(x.clone(), value, gate)
            self.assertIs(self.forward(x, value, gate), x)
            self.assertTrue(torch.equal(x, expected))
        self.product.assert_called_once()
        hook.remove()

    def test_slice_modulation_mutates_branch_as_in_native_forward(self):
        with torch.inference_mode():
            x = torch.randn(1, 5, 8)
            value = torch.randn_like(x)
            gates = torch.randn_like(value[:, :2])
            dims = [(0, 2, 1), (2, 5, 0)]
            reference_branch = value.clone()
            expected = self.module(x.clone(), reference_branch, gates, dims)
            self.assertTrue(torch.equal(self.forward(x, value, gates, dims), expected))
            self.assertTrue(torch.equal(reference_branch, value))

    def test_runtime_helper_replacement_and_training(self):
        x = torch.randn(1, 5, 8)
        value = torch.randn_like(x)
        gate = value[:, :1]
        with torch.inference_mode(), patch.dict(globals(), apply_mod=lambda v, g, a, d: v - 123):
            self.assertTrue(torch.equal(self.forward(x.clone(), value, gate), x + (value - 123)))
        self.module.train()
        self.product.reset_mock()
        with torch.inference_mode():
            self.assertTrue(torch.equal(self.forward(x.clone(), value, gate), self.module(x.clone(), value, gate)))
        self.product.assert_not_called()

    def test_unrelated_and_patched_forwards(self):
        self.module.forward = lambda *args: args[0]
        self.assertIsNone(residual.build_residual_forward(self.module, self.product))
        self.assertIsNone(residual.build_residual_forward(OutOfPlace(), self.product))
        with patch.dict(globals(), apply_mod=lambda v, g, a, d: v):
            self.assertIsNone(residual.build_residual_forward(Block(), self.product))


if __name__ == '__main__':
    unittest.main()
