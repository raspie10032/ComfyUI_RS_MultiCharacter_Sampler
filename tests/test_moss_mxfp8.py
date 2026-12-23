"""Opt-in and memory reservation checks without loading Triton."""
import importlib
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(root.parent), *sys.path]):
    mx = importlib.import_module(root.name + ".moss_mxfp8")
    rs = importlib.import_module(root.name)


class LossyBoostTests(unittest.TestCase):
    def test_default_and_explicit_modes(self):
        for cls in (rs.RSModelBoost, rs.RSUniversalModelBoost):
            choices, cfg = cls.INPUT_TYPES()["optional"]["blackwell_lossy"]
            self.assertEqual(choices, ["off", "MXFP8 FFN", "MXFP8 Full"])
            self.assertEqual(cfg["default"], "off")
            with patch.object(mx, "patch") as select:
                for mode in choices[1:]:
                    model = object()
                    self.assertIs(cls().patch(model, mode), select.return_value)
                    select.assert_called_with(model, mode)

    def test_cpu_rejected_before_clone(self):
        model = Mock(load_device=torch.device("cpu"))
        with patch.dict(sys.modules, {"comfy.patcher_extension": SimpleNamespace(WrappersMP=object())}):
            with self.assertRaisesRegex(RuntimeError, "Blackwell"):
                mx.patch(model, "MXFP8 Full")
            with self.assertRaises(ValueError):
                mx.patch(model, "invalid")
        model.clone.assert_not_called()

    def test_reservation(self):
        mm = Mock()
        mm.minimum_inference_memory.return_value = 2048
        model = Mock(load_device=torch.device("cpu"))
        model.get_model_object.return_value.layers = [None] * 42
        modules = {"comfy": SimpleNamespace(model_management=mm), "comfy.model_management": mm}
        with patch.dict(sys.modules, modules), patch.object(torch, "empty") as alloc:
            for mode, rows in zip(mx.MODES[1:], (19456, 31744)):
                expected = 42 * ((75497472 if rows == 19456 else 113246208) * 33 // 32 + 4 * rows)
                self.assertIs(mx.Reserve(mode)(lambda m: m, model), model)
                mm.free_memory.assert_called_with(expected + 2048, model.load_device)
                alloc.assert_called_with(expected, dtype=torch.uint8, device=model.load_device)

    def test_snapref_reserves_kept_tokens_and_rope_slices(self):
        snap = importlib.import_module(root.name + ".moss_snapref")
        runtime = object.__new__(snap.MossSnapRefRuntime)
        runtime.dm = SimpleNamespace(layers=[None] * 42)
        runtime.refs = [SimpleNamespace(keep=None, latent=torch.empty(1, 128, 2, 3)),
                        SimpleNamespace(keep=[0, 2])]
        size = 42 * (6 + 2) * (3072 * 2 + 768) * 2
        self.assertEqual(runtime.bank_bytes(), size)
        mm = Mock()
        mm.minimum_inference_memory.return_value = 2048
        model = SimpleNamespace(load_device=torch.device("cuda"))
        modules = {"comfy": SimpleNamespace(model_management=mm), "comfy.model_management": mm}
        with patch.dict(sys.modules, modules), patch.object(torch, "empty") as alloc:
            self.assertIs(runtime.reserve_banks(lambda m: m, model), model)
            mm.free_memory.assert_called_with(size + 2048, model.load_device)
            alloc.assert_called_once_with(size, dtype=torch.uint8, device=model.load_device)


class DenseProjectionTests(unittest.TestCase):
    def test_restore_matches_eager_bytes(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("Requires Blackwell SM120")
        dense = importlib.import_module(root.name + ".moss_mxfp8.dense")
        generator = torch.Generator(device="cuda").manual_seed(123)
        for width in (3072, 9216):
            gains = 1.0 + torch.arange(width, device="cuda") % 16 / 16
            base = torch.randn(256, width, device="cuda", generator=generator)
            base[0, :4] = torch.tensor([-0., 0., 1.00390625, -1.00390625], device="cuda")
            for rows in (0, 1, 127, 128, 129, 256):
                with self.subTest(rows=rows, width=width):
                    expected = (base[:rows] * gains).bfloat16()
                    actual = dense.restore(base, gains, rows)
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
