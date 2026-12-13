"""Exercise a sampler-local RoPE cache on CPU with an injected stream boundary."""
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
geometry = importlib.import_module(Path(__file__).resolve().parents[1].name + ".rope_geometry")


class EmbedND(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.axes_dim = [4, 4, 2]
        self.theta = 10000
        self.calls = 0

    def forward(self, ids):
        self.calls += 1
        return ids.clone()


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.module = EmbedND().eval()
        self.audit = Mock()
        self.rope = lambda: None
        self.layers = SimpleNamespace(EmbedND=EmbedND, rope=self.rope)
        self.math = SimpleNamespace(rope=self.rope)
        self.enterContext(patch.dict(sys.modules, {
            "comfy.ldm.flux.layers": self.layers, "comfy.ldm.flux.math": self.math}))
        self.enterContext(patch.object(geometry, "_source_signature", side_effect={
            self.rope: "d17b892cb8bee082deea2d63", EmbedND.forward: "5422c938d8fdb74e472db02f"
        }.get))
        self.stream = self.enterContext(patch.object(geometry, "_stream", return_value=1))
        self.ids = torch.zeros(1, 4, 3)
        self.cached = geometry.build_geometry_forward(self.module, audit=self.audit)

    @torch.inference_mode()
    def test_mutation_signed_zero_and_protected_output(self):
        x = self.ids
        self.cached(x).fill_(9)
        self.cached(x.clone()).fill_(8)
        self.assertTrue(torch.equal(self.cached(x), x))
        self.assertEqual(self.module.calls, 1)
        x[..., 0] = -0.0
        self.assertTrue(torch.equal(self.cached(x).view(torch.int32), x.view(torch.int32)))
        self.assertEqual(self.module.calls, 2)
        self.assertEqual(self.audit.call_count, 2)

    @torch.inference_mode()
    def test_layout_reuse_and_stream_configuration(self):
        self.cached(self.ids)
        self.cached(self.ids[:, :2])
        self.cached(self.ids)
        self.stream.return_value = 2
        self.cached(self.ids)
        self.module.theta = 1000
        self.cached(self.ids)
        self.module.axes_dim = [6, 4, 2]
        self.cached(self.ids)
        self.cached(self.ids)
        self.assertEqual(self.module.calls, 5)
        self.assertEqual(self.audit.call_count, 2)

    @torch.inference_mode()
    def test_interleaved_text_and_joint_ids_and_lru(self):
        x = self.ids
        for _ in range(6):
            self.cached(x[:, :2]).zero_()
            self.cached(x).fill_(1)
        self.assertEqual(self.audit.call_count, 10)
        self.cached(x[:, :3])
        self.cached(x[:, :2])
        self.cached(x[:, :1])
        self.cached(x)
        self.assertEqual(self.module.calls, 5)
        self.assertEqual(self.audit.call_count, 11)

    @torch.inference_mode()
    def test_combined_byte_limit_and_no_store_on_oom(self):
        x = self.ids
        with patch.object(geometry, "_MAX_BYTES", 360):
            self.cached(x)
            self.cached(x)
            self.audit.assert_not_called()
        with patch.object(geometry, "_MAX_BYTES", 370):
            self.cached(x)
            self.cached(x)
            with patch.object(torch.Tensor, "clone", side_effect=[
                    x[:, :3].clone(), torch.cuda.OutOfMemoryError()]):
                self.assertTrue(torch.equal(self.cached(x[:, :3]), x[:, :3]))
            self.cached(x)
            self.assertEqual(self.audit.call_count, 1)

    @torch.inference_mode()
    def test_out_of_memory_on_hit_transfers_ownership(self):
        self.cached(self.ids)
        self.cached(self.ids[:, :2])
        with patch.object(torch.Tensor, "clone", side_effect=torch.cuda.OutOfMemoryError):
            result = self.cached(self.ids)
        self.assertTrue(torch.equal(result, self.ids))
        result.fill_(3)
        self.assertTrue(torch.equal(self.cached(self.ids), self.ids))
        self.cached(self.ids[:, :2])
        self.assertEqual(self.module.calls, 4)
        self.audit.assert_called_once_with()

    @torch.inference_mode()
    def test_fallback_hooks_replacement_and_unsupported_call(self):
        self.cached(self.ids)
        hook = self.module.register_forward_hook(lambda *args: None)
        self.cached(self.ids)
        hook.remove()
        self.cached(ids=self.ids)
        self.cached(self.ids.to(torch.float16))
        self.layers.rope = lambda: None
        self.cached(self.ids)
        self.assertIsNone(geometry.build_geometry_forward(self.module))
        self.assertIsNone(geometry.build_geometry_forward(torch.nn.Identity()))
        self.assertIsNone(geometry.build_geometry_forward(self.module, original=lambda ids: ids))
        self.assertEqual(self.module.calls, 5)
        self.audit.assert_not_called()

    def test_eager_training_calls_and_separate_sampler(self):
        self.cached(self.ids)
        self.cached(self.ids)
        self.audit.assert_not_called()
        with torch.inference_mode():
            self.cached(self.ids)
            other = geometry.build_geometry_forward(self.module, audit=self.audit)
            other(self.ids)
            self.module.train()
            other(self.ids)
        self.assertEqual(self.module.calls, 5)
        self.audit.assert_not_called()
