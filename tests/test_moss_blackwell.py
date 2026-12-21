# SPDX-License-Identifier: GPL-3.0-only
"""Check rejection, fallback, LoRA casting and BF16 projection arithmetic."""
import importlib
from pathlib import Path
import sys
from contextlib import nullcontext
from functools import wraps
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
bw = importlib.import_module(root.name + ".moss_blackwell")


class MossProjectionTests(unittest.TestCase):
    def setUp(self):
        self.state = bw._MossBoost(torch.device("cpu"), {})
        self.x = torch.ones(1, 3, 3072, dtype=torch.bfloat16)
        self.scale = torch.ones_like(self.x[:, :1])
        self.y = torch.full_like(self.x, 2)
        self.weight = torch.empty(3072, 3072, dtype=self.x.dtype)
        self.linear = SimpleNamespace(weight=None, comfy_cast_weights=True)
        self.ops = Mock()
        self.ops.CastBiasWeightContext.return_value = nullcontext((self.weight, None))
        self.kernel = Mock()
        module = SimpleNamespace(project=self.kernel)
        modules = patch.dict(sys.modules, {root.name + ".moss_situ_cuda": module})
        modules.start()
        self.addCleanup(modules.stop)
        linear = patch.object(torch.nn.functional, "linear", return_value=self.y)
        self.native = linear.start()
        self.addCleanup(linear.stop)

    def call(self):
        return bw._project(self.state, self.ops, self.linear, self.y, self.x, self.scale)

    def run_kernel(self, y, weight, out, *, residual, scale):
        self.assertIs(weight, self.weight)
        out.copy_(torch.addcmul(residual, y, scale))

    def test_one_bad_bit_returns_reference_and_stops_retrying(self):
        def wrong(*args, **kwargs):
            self.run_kernel(*args, **kwargs)
            args[2].view(torch.int16)[0, 0, 0] ^= 1
        self.kernel.side_effect = wrong
        self.assertIs(self.call(), self.x)
        self.assertTrue(torch.all(self.x == 3))
        self.assertIsNone(self.call())
        self.kernel.assert_called_once()
        self.assertEqual(self.state.audit["kernel_checks_failed"], 1)

    def test_zero_gate_cannot_authorize_in_place_updates(self):
        self.kernel.side_effect = self.run_kernel
        self.scale.zero_()
        self.call()
        self.assertFalse(self.state.exact)
        self.scale.fill_(1)
        self.call()
        self.assertIsNot(self.kernel.call_args.args[2], self.x)
        self.call()
        self.assertIs(self.kernel.call_args.args[2], self.x)
        self.assertEqual(self.native.call_count, 2)
        self.assertTrue(torch.all(self.x == 5))
        self.assertEqual(self.ops.CastBiasWeightContext.call_count, 3)

    def test_no_triton_leaves_residual_intact(self):
        self.kernel.side_effect = ImportError("missing triton")
        self.assertIsNone(self.call())
        self.assertIsNone(self.call())
        self.kernel.assert_called_once()
        self.assertTrue(torch.all(self.x == 1))
        self.native.assert_not_called()

    def test_oom_propagates_to_comfy(self):
        self.kernel.side_effect = torch.cuda.OutOfMemoryError()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            self.call()
        self.assertFalse(self.state.exact)

    def test_unsupported_triton_option_keeps_native_residual(self):
        self.kernel.side_effect = TypeError("unsupported compiler option")
        self.assertIsNone(self.call())
        self.assertTrue(torch.all(self.x == 1))
        self.assertEqual(self.state.audit["gated_residual_fallbacks"], 1)

    def test_situ_never_bypasses_a_decorated_activation(self):
        situ = importlib.import_module(root.name + ".moss_situ")
        def activation(x):
            return x
        @wraps(activation)
        def wrapped(x):
            return activation(x)
        ops = SimpleNamespace(INPUT_ACT_EAGER={"situ": wrapped}, _situ_eager=wrapped)
        with patch.object(situ, "_source_signature") as signature:
            self.assertFalse(situ._native_situ(ops))
            signature.assert_not_called()

    def test_reused_model_reports_only_actual_calls_for_each_sample(self):
        generic = importlib.import_module(root.name + ".generic_boost")
        state = bw._DenseBoost(torch.device("cpu"), generic._count)
        with generic.audit_generic_boost() as first:
            state.count("kernel_checks_failed")
            state.count("up_situ_calls")
        with generic.audit_generic_boost() as second:
            state.count("gated_residual_calls")
            state.count("unmasked_flash_calls")
        self.assertEqual(first, {"moss_bf16_up_situ_calls": 1})
        self.assertEqual(second, {"moss_bf16_gated_residual_calls": 1, "moss_bf16_unmasked_flash_calls": 1})

    def test_rejects_non_dense_or_wrong_size_inputs_before_cast(self):
        self.scale = self.scale[..., :1].expand_as(self.scale)
        self.assertIsNone(self.call())
        self.scale = torch.ones_like(self.x[:, :1])
        self.x = self.x[:, :, :-1]
        self.assertIsNone(self.call())
        self.ops.CastBiasWeightContext.assert_not_called()


@unittest.skipUnless(torch.version.cuda and torch.cuda.is_available()
                     and torch.cuda.get_device_capability() == (12, 0), "requires SM120")
class MossBlackwellTests(unittest.TestCase):
    @torch.inference_mode()
    def test_batched_tail_matches_bf16_situ_and_both_residuals(self):
        if importlib.util.find_spec("triton") is None:
            self.skipTest("Triton unavailable")
        kernels = importlib.import_module(root.name + ".moss_situ_cuda")
        generator = torch.Generator(device="cuda").manual_seed(318)
        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=generator)

        x = rand(2, 4065, 3072)
        weight = rand(16384, 3072) * 0.02
        gate, hidden, ready = bw._tables(x.device)
        torch.cuda.current_stream().wait_event(ready)
        value, g = torch.nn.functional.linear(x, weight).chunk(2, dim=-1)
        expected = (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(value / 25.0))
        actual = torch.empty_like(expected)
        kernels.project(x, weight, actual, gate=gate, hidden=hidden)
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
        for y in (actual, x.clone()):
            scale = rand(2, 6, 3072)[:, 2:3]
            w = rand(3072, y.shape[-1]) * 0.02
            expected = torch.addcmul(x, torch.nn.functional.linear(y, w), scale)
            kernels.project(y, w, x, residual=x, scale=scale)
            self.assertTrue(torch.equal(x.view(torch.int16), expected.view(torch.int16)))
