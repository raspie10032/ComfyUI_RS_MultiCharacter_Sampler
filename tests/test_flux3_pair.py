"""CPU checks for FLUX.3 projection eligibility and single-use activation reuse."""
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
pair = importlib.import_module(root.name + ".flux3_pair")


def projection(width):
    # Comfy's MixedPrecisionOps.Linear derives directly from Module, not Linear.
    layer = nn.Identity().eval()
    layer.in_features, layer.out_features = 3072, width
    layer.bias = None
    layer.quant_format = "int8_tensorwise"
    layer.layout_type = "TensorWiseINT8Layout"
    layer._full_precision_mm = False
    layer.weight_function = []
    layer.bias_function = []
    return layer


class PairGuardTests(unittest.TestCase):

    def test_hook_and_forward_override_reject_otherwise_compatible_layer(self):
        layer = projection(9216)
        self.assertTrue(pair._compatible(layer, 9216))
        with layer.register_forward_pre_hook(lambda *args: None):
            self.assertFalse(pair._compatible(layer, 9216))
        self.assertTrue(pair._compatible(layer, 9216))
        for method in ("forward", "_forward", "forward_comfy_cast_weights"):
            with self.subTest(method=method), patch.object(layer, method, lambda x: x, create=True):
                self.assertFalse(pair._compatible(layer, 9216))

    def test_incomplete_block_and_linear_fall_back(self):
        self.assertFalse(pair._pair(SimpleNamespace()))
        layer = projection(9216)
        self.assertFalse(pair._pair(SimpleNamespace(fused_qkv=True, qkv=layer)))
        del layer.weight_function
        self.assertFalse(pair._compatible(layer, 9216))


class PairCallTests(unittest.TestCase):
    def setUp(self):
        self.block = SimpleNamespace(qkv=projection(9216), mlp_in=projection(18432))
        self.checked, self.audit = {}, Mock()
        self.call = pair._Call(self.block, None, self.checked, self.audit)
        self.x = torch.zeros(1, 2, 1, dtype=torch.bfloat16)
        self.key = self.x.device, self.x.shape[1]
        # Seed the state normally produced by the CUDA-only qkv projection.
        self.call.inputs = self.x, object(), self.key
        comfy = SimpleNamespace(ops=SimpleNamespace(run_every_op=Mock()))
        self.enterContext(patch.dict(sys.modules, {"comfy": comfy}))
        self.project = self.enterContext(patch.object(pair, "_project"))

    def test_matching_input_is_consumed_once_and_never_shared_between_calls(self):
        self.project.return_value = self.x.clone()
        sibling = pair._Call(self.block, None, self.checked, self.audit)
        self.assertIs(sibling.mlp_in(self.x), self.x)
        self.assertIs(self.call.mlp_in(self.x), self.project.return_value)
        self.assertIs(self.checked[self.key], True)
        self.assertIs(self.call.mlp_in(self.x), self.x)
        self.project.assert_called_once()
        self.audit.assert_called_once_with("pair_reuse")

    def test_same_storage_different_tensor_discards_activation(self):
        alias = self.x.view_as(self.x)
        self.assertIs(self.call.mlp_in(alias), alias)
        self.assertIs(self.call.mlp_in(self.x), self.x)
        self.project.assert_not_called()
        self.assertEqual(self.checked, {})

    def test_cpu_qkv_fallback_discards_pending_activation(self):
        self.assertIs(self.call.qkv(self.x), self.x)
        self.assertIs(self.call.mlp_in(self.x), self.x)
        self.project.assert_not_called()

    def test_signed_zero_mismatch_returns_native_result_and_disables_pair(self):
        self.project.return_value = -self.x
        self.assertIs(self.call.mlp_in(self.x), self.x)
        self.assertIs(self.checked[self.key], False)
        self.audit.assert_called_once_with("pair_mismatch")

    def test_failure_after_verification_disables_pair(self):
        self.checked[self.key] = True
        self.project.side_effect = RuntimeError("projection unavailable")
        self.assertIs(self.call.mlp_in(self.x), self.x)
        self.assertIs(self.checked[self.key], False)
        self.audit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
