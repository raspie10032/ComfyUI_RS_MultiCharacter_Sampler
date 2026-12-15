# SPDX-License-Identifier: GPL-3.0-only
"""Exercise packed Krea dispatch and patcher cleanup without ComfyUI or a GPU."""

from contextlib import nullcontext
from contextvars import ContextVar
from functools import partial
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from weakref import ref

import torch


_ACTIVE = ContextVar("test_krea_boost", default=None)


class KreaBoost:
    def native_forward(self, base_ref, *args):
        raise AssertionError("The loader must not invoke the outer wrapper")

    def __init__(self):
        self.core = SimpleNamespace()
        self._attention = Mock(return_value="attention")
        self._ffn = Mock(return_value="ffn")


class LoaderBoostTest(unittest.TestCase):
    def setUp(self):
        class Patcher:
            pre_run = Mock()
            cleanup = Mock()
            detach = Mock()
            partially_unload = Mock(return_value=3)

        package = ModuleType("_packed_test")
        package.__path__ = [str((Path(__file__).resolve().parents[1] / "compression"))]
        modules = patch.dict(sys.modules, {
            "_packed_test": package,
            "comfy": SimpleNamespace(model_detection=None, model_management=None, ops=None, utils=None),
            "comfy.model_patcher": SimpleNamespace(ModelPatcher=Patcher),
            "comfy.quant_ops": SimpleNamespace(QuantizedTensor=object),
            "comfy.patcher_extension": SimpleNamespace(WrappersMP=SimpleNamespace(DIFFUSION_MODEL="diffusion_model")),
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.loader = import_module("_packed_test.loader")
        self.base = Patcher
        self.patcher = self.loader.PackedModelPatcher()
        self.patcher.model = torch.nn.Module()
        self.stream = self.patcher.model.rs_stream = Mock(pipeline=True, krea_boost=None)
        self.owner = KreaBoost()
        self.wrapper = partial(self.owner.native_forward, ref(self.patcher.model))
        self.patcher.get_wrappers = Mock(return_value=[self.wrapper])
        self.x = torch.ones(1, dtype=torch.bfloat16)

    def test_only_one_native_wrapper_referencing_this_model(self):
        self.assertEqual(self.loader._boost_context(self.patcher), (_ACTIVE, self.owner))
        self.patcher.get_wrappers.assert_called_once_with("diffusion_model", "rs_krea2_model_boost")
        other = torch.nn.Module()
        for wrappers in ([], [self.wrapper] * 2, [self.owner.native_forward],
                         [partial(self.owner.native_forward, ref(other))],
                         [partial(self.owner.native_forward, self.patcher.model)],
                         [partial(self.owner._ffn, ref(self.patcher.model))]):
            with self.subTest(wrappers=wrappers):
                self.patcher.get_wrappers.return_value = wrappers
                self.assertIsNone(self.loader._boost_context(self.patcher))

    def module(self, name):
        cls = type(name, (torch.nn.Module,), {
            "__module__": "comfy.ldm.krea2.model", "forward": lambda self, x, **kw: "original",
        })
        setattr(self.owner.core, name, cls)
        module = cls()
        module.gate = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
        module.eval()
        self.patcher.pre_run()
        return module

    def test_attention_only_for_matching_active_owner_and_plain_bf16(self):
        module = self.module("Attention")
        self.loader._krea_forward(module, self.stream, "_attention", ("gate",))
        self.assertEqual(module(self.x), "original")
        self.addCleanup(_ACTIVE.reset, _ACTIVE.set(KreaBoost()))
        self.assertEqual(module(self.x), "original")
        self.addCleanup(_ACTIVE.reset, _ACTIVE.set(self.owner))
        self.assertEqual(module(self.x, mask=None), "attention")
        self.owner._attention.assert_called_once_with(module, module.forward.__wrapped__, self.x, mask=None)
        self.assertEqual(module(self.x.float()), "original")
        self.assertEqual(module.train()(self.x), "original")
        module.eval()
        with module.gate.register_forward_pre_hook(lambda *args: None):
            self.assertEqual(module(self.x), "original")
        with patch.object(module.gate, "forward", Mock()):
            self.assertEqual(module(self.x), "original")
        module.gate = torch.nn.Identity().eval()
        self.assertEqual(module(self.x), "original")

    @torch.inference_mode()
    def test_streamed_weight_scoped_to_boost_even_on_error(self):
        module = self.module("Attention")
        self.loader._krea_forward(module, self.stream, "_attention", ("gate",))
        module.gate.weight = None
        self.stream.use.side_effect = lambda *args: nullcontext(self.x)
        self.loader._bind(module, [(module.gate, (1, 1), 0, 1, None)], self.stream, 2)
        self.addCleanup(_ACTIVE.reset, _ACTIVE.set(self.owner))

        def fail(layer, original, x):
            self.assertEqual(layer.gate.weight.data_ptr(), x.data_ptr())
            raise RuntimeError("kernel")

        self.owner._attention.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "kernel"):
            module(self.x)
        self.stream.use.assert_called_once_with(2, self.x.device)
        self.assertIsNone(module.gate.weight)
        self.owner._attention.side_effect = None
        self.assertEqual(module(self.x), "attention")
        self.assertIsNone(module.gate.weight)

    @torch.inference_mode()
    def test_ffn_preserves_streamed_projection_binding(self):
        module = self.module("SwiGLU")
        module.gate.weight = None
        self.stream.use.return_value = nullcontext(self.x)
        self.loader._bind(module.gate, [(module.gate, (1, 1), 0, 1, None)], self.stream, 1)
        self.loader._krea_forward(module, self.stream, "_ffn", ("gate",))
        self.addCleanup(_ACTIVE.reset, _ACTIVE.set(self.owner))
        self.owner._ffn.side_effect = lambda layer, original, x: layer.gate(x)
        self.assertTrue(torch.equal(module(self.x), self.x))
        self.stream.use.assert_called_once_with(1, self.x.device)
        self.assertIsNone(module.gate.weight)

    def test_cleanup_and_detach_clear_scope_even_on_error(self):
        self.patcher.pre_run()
        self.assertEqual(self.stream.krea_boost, (_ACTIVE, self.owner))
        self.base.cleanup.side_effect = RuntimeError("cleanup")
        with self.assertRaisesRegex(RuntimeError, "cleanup"):
            self.patcher.cleanup()
        self.assertIsNone(self.stream.krea_boost)
        self.stream.finish.assert_called_once_with()
        self.patcher.pre_run()
        self.assertIs(self.patcher.detach(False), self.base.detach.return_value)
        self.assertIsNone(self.stream.krea_boost)
        self.assertEqual(self.stream.finish.call_count, 2)
        self.stream.close.assert_not_called()
        self.stream.pipeline = False
        self.patcher.pre_run()
        self.assertIsNone(self.stream.krea_boost)
        self.patcher.detach(False)
        self.stream.close.assert_called_once_with(keep_host=True)
        self.patcher.detach()
        self.stream.close.assert_called_with(keep_host=False)

    def test_partial_unload_accounts_for_stream_first(self):
        self.stream.device_bytes.return_value = 8
        self.assertEqual(self.patcher.partially_unload("cpu", 8), 8)
        self.stream.close.assert_called_once_with(keep_host=True)
        self.base.partially_unload.assert_not_called()
        self.assertEqual(self.patcher.partially_unload("cpu", 10), 11)
        self.base.partially_unload.assert_called_once_with("cpu", 2, False)
        self.assertEqual(self.patcher.partially_unload("cpu", 4, True), 11)
        self.base.partially_unload.assert_called_with("cpu", 0, True)

    def test_partial_unload_integer_pipeline(self):
        self.stream.archive.codec = "int8-scales4"
        self.stream.trim_device.side_effect = [6, 2]
        self.assertEqual(self.patcher.partially_unload("cpu", 4), 6)
        self.stream.trim_device.assert_called_once_with(4)
        self.base.partially_unload.assert_not_called()
        self.assertEqual(self.patcher.partially_unload("cpu", 5), 5)
        self.base.partially_unload.assert_called_once_with("cpu", 3, False)
        self.stream.close.assert_not_called()
        self.stream.device_bytes.return_value = 8
        self.assertEqual(self.patcher.partially_unload("cpu", 2, True), 11)
        self.stream.close.assert_called_once_with(keep_host=True)
