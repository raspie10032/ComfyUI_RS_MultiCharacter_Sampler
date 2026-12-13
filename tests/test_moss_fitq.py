"""CPU checks for MOSS FITQ routing without installing the optional extension."""
import importlib
from functools import wraps
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
moss = importlib.import_module(root.name + ".moss_generic")


class MossFitqTests(unittest.TestCase):
    def setUp(self):
        self.boost = moss._MossBoost("cpu", {})
        self.layout = SimpleNamespace(linear_input_act=Mock())
        self.params = SimpleNamespace(code="t4", rot_in=1024, rot_out=1, transposed=False)
        weight = SimpleNamespace(params=self.params, layout_cls=self.layout)
        self.quant = SimpleNamespace(QuantizedTensor=SimpleNamespace, get_layout_class=lambda _: self.layout)
        self.layer = Mock(quant_format="fitq", layout_type="FITQLayout", weight=weight, bias=None,
                          _full_precision_mm=False, pre_quant_scale=None, comfy_force_cast_weights=False,
                          comfy_force_forward=False, weight_function=[], bias_function=[],
                          weight_lowvram_function=None, bias_lowvram_function=None)
        self.x = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        self.mod = torch.ones_like(self.x[:, :1])
        self.proj = torch.ones_like(self.x)
        self.layer.return_value = self.proj
        self.ops = Mock()
        comfy = SimpleNamespace(ops=self.ops)
        stub = patch.dict(sys.modules, {"comfy": comfy})
        stub.start()
        self.addCleanup(stub.stop)

    def residual(self, activation=None):
        return moss._fitq_residual(self.boost, self.x, self.layer, self.x, self.mod, activation)

    def test_guard_requires_registered_layout_and_unmodified_weights(self):
        self.assertTrue(moss._fitq_linear(self.layer, self.quant))
        for field, value in (("weight", self.x), ("weight_lowvram_function", Mock()),
                             ("weight_function", [Mock()]), ("pre_quant_scale", 2),
                             ("quant_format", "int8_tensorwise"), ("_full_precision_mm", True)):
            with self.subTest(field=field), patch.object(self.layer, field, value):
                self.assertFalse(moss._fitq_linear(self.layer, self.quant))
        for field, value in (("code", "t3p5"), ("rot_out", 1024), ("transposed", True)):
            with self.subTest(field=field), patch.object(self.params, field, value):
                self.assertFalse(moss._fitq_linear(self.layer, self.quant))

        del self.params.rot_in
        self.assertFalse(moss._fitq_linear(self.layer, self.quant))

    def test_core_does_not_unwrap_extension_patches(self):
        def forward():
            pass

        @wraps(forward)
        def wrapped():
            return forward()

        core = SimpleNamespace(MOSSImage=SimpleNamespace(_forward=wrapped))
        with patch.object(moss, "_source_signature") as signature:
            self.assertFalse(moss._native_core(core))
            signature.assert_not_called()

    def test_both_projections_are_checked_and_reused_separately(self):
        self.ops.linear_input_act.return_value = self.proj
        for act in (None, "situ", None, "situ"):
            self.assertIs(self.residual(act), self.proj)
        self.layer.assert_called_once_with(self.x)
        self.assertEqual(self.ops.linear_input_act.call_count, 5)
        self.assertEqual(self.boost.audit["kernel_checks_passed"], 2)
        self.assertEqual(self.boost.audit["fitq_ffn_residual_calls"], 2)
        self.assertEqual(self.boost.audit["fitq_out_residual_calls"], 2)
        self.ops.linear_input_act.assert_called_with(
            self.layer, self.x, "situ", residual=self.x, residual_scale=self.mod)

    def test_single_bit_difference_returns_reference_and_disables_only_that_path(self):
        incorrect = self.proj.clone()
        incorrect.view(torch.uint8)[0, 0, 0] ^= 1
        self.ops.linear_input_act.return_value = incorrect
        self.assertTrue(torch.equal(self.residual(), self.proj))
        self.assertIsNone(self.residual())
        self.ops.linear_input_act.assert_called_once()
        self.ops.linear_input_act.return_value = self.proj
        self.assertIs(self.residual("situ"), self.proj)
        self.assertEqual(self.boost.audit["kernel_checks_failed"], 1)

    def test_zero_gate_cannot_validate_a_later_projection(self):
        self.mod.zero_()
        self.ops.linear_input_act.return_value = self.x.clone()
        self.assertTrue(torch.equal(self.residual(), self.x))
        self.assertFalse(self.boost.exact)
        self.mod.fill_(1)
        self.assertTrue(torch.equal(self.residual(), self.proj))
        self.assertEqual(self.boost.audit["kernel_checks_failed"], 1)
        self.assertNotIn("fitq_out_residual_calls", self.boost.audit)

    def test_batched_attention_keeps_each_lane_in_its_own_slice(self):
        kernels = importlib.import_module(root.name + ".moss_boost_attention")
        q = torch.zeros(2, 4096, 4)
        q[1].fill_(7)
        def launch(qi, ki, vi, arch, name, mask_ptr, *, out):
            self.assertEqual((arch, name, mask_ptr), (120, "flash-64", 0))
            self.assertEqual(qi.size(0), 1)
            out.copy_(qi + ki + vi)

        with (patch.object(kernels.portable_cuda, "prefer_ptx", return_value=False),
              patch.object(kernels, "_supports_qkv", return_value=True),
              patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
              patch.object(kernels, "_launch", side_effect=launch) as run):
            actual = kernels.unmasked_attention(q, q + 1, q + 2, 24)
            self.assertTrue(torch.equal(actual, q * 3 + 3))
            self.assertEqual(run.call_count, 2)
            self.assertIsNone(kernels.unmasked_attention(q[:, :512], q[:, :512], q[:, :512], 24))
            self.assertEqual(run.call_count, 2)

    def test_unsupported_api_falls_back_and_oom_propagates(self):
        self.ops.linear_input_act.side_effect = TypeError("unknown residual argument")
        self.assertIsNone(self.residual())
        self.assertIsNone(self.residual())
        self.ops.linear_input_act.assert_called_once()
        self.ops.linear_input_act.side_effect = torch.cuda.OutOfMemoryError()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            self.residual("situ")

    def test_attention_override_is_local_and_keeps_masked_path(self):
        original = Mock(return_value=self.proj)
        options = {"block_index": 1}
        args = dict(img=self.x, mod=self.mod, pe=None, transformer_options=options)
        forward = Mock(return_value=self.x)
        moss._replace_block(forward, args, {}, attention=self.boost.fitq_attention)
        self.assertEqual(options, {"block_index": 1})
        callback = forward.call_args.args[3]["optimized_attention_override"]
        with patch.object(self.boost, "kernel_attention") as kernel:
            self.assertIs(callback(original, self.x, self.x, self.x, 24, mask=self.mod), self.proj)
            kernel.assert_not_called()
        original.assert_called_once_with(self.x, self.x, self.x, 24, mask=self.mod)
