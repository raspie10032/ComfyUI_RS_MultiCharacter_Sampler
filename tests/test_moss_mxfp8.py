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
