"""SM89 BF16 fast paths, attention fallback and low-memory guards."""
import importlib
from operator import call
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
boost = importlib.import_module(root.name + '.anima_boost_blackwell')
text = importlib.import_module(root.name + '.anima_boost_text')


class AdaGuardTests(unittest.TestCase):
    def test_reject_unaligned_tokens_or_per_frame_gate_before_launch(self):
        for tokens, gates in ((3136, 1), (4096, 2)):
            x = torch.empty(1, tokens, 8192, device='meta')
            w = x.new_empty(2048, 8192)
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                boost.cuda.project(x, w, kind='ffn_down', capability=(8, 9), ada_ffn=True,
                                   gate=x.new_empty(1, gates, 2048), residual=x.new_empty(1, tokens, 2048))

    def test_dynamic_lora_is_opt_in_and_rejects_nonstandard_layers(self):
        class LowVramPatch:
            pass

        class OtherPatch(LowVramPatch):
            pass

        patcher = ModuleType("comfy.model_patcher")
        patcher.LowVramPatch = LowVramPatch
        layer = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        layer.weight_function = []
        layer.bias_function = []
        layer.weight_lowvram_function = LowVramPatch()
        layer.comfy_cast_weights = True
        layer._v = object()
        with patch.dict(sys.modules, {"comfy.model_patcher": patcher}):
            self.assertFalse(boost._plain(layer, (torch.nn.Linear,)))
            self.assertTrue(boost._plain(layer, (torch.nn.Linear,), allow_dynamic=True))
            for field, value in (('weight_lowvram_function', OtherPatch()), ('_v', None),
                                 ('comfy_cast_weights', False), ('weight_function', [Mock()]),
                                 ('forward', Mock()), ('comfy_force_forward', True)):
                with self.subTest(field=field), patch.object(layer, field, value, create=True):
                    self.assertFalse(boost._plain(layer, (torch.nn.Linear,), allow_dynamic=True))
            layer.float()
            self.assertFalse(boost._plain(layer, (torch.nn.Linear,), allow_dynamic=True))

    def test_low_memory_projection_and_edited_caption(self):
        entry = text.UncachedText()
        layer = Mock(side_effect=lambda x: x + 1)
        x = torch.zeros(1, 4, 2048)
        for i in range(2):
            x.fill_(i)
            result = entry.project(layer, x, call, None)
            self.assertTrue(torch.equal(result, x + 1))
        self.assertEqual(layer.call_count, 2)
        self.assertFalse(vars(entry))
        bits = torch.zeros(1, 512, 1024, dtype=torch.int16)
        entry = text._TextEntry(bits, None)
        entry.skip_short_attention = True
        entry.reset(bits + 1)
        self.assertFalse(entry.skip_short_attention)

    def test_ada_zero_tail_checks_both_projections_after_row_32(self):
        with patch.object(boost.cuda, '_arch', return_value='89'):
            attention = boost.RegionalTextAttention(torch.device('cpu'), {})
        k = torch.zeros(1, 512)
        v = torch.zeros_like(k)
        k[:, :32] = 1

        def flags(k, v, stream):
            return ((k != 0) | (v != 0)).reshape(1, -1, 32).any(-1)

        with patch.object(attention, '_flags', side_effect=flags):
            for t in (k, v):
                self.assertTrue(attention._zero_tail(k, v, 0))
                t[:, 32] = 1
                self.assertFalse(attention._zero_tail(k, v, 0))
                t[:, 32] = 0


@unittest.skipUnless(torch.version.cuda and torch.cuda.is_available()
                     and torch.cuda.get_device_capability() == (8, 9) and not boost.portable_cuda.prefer_ptx(),
                     'requires the SM89 cubin path')
class AdaKernelTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.rng = torch.Generator(device=self.device).manual_seed(8347)

    def random(self, *shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=self.device, generator=self.rng)

    @torch.inference_mode()
    def test_aligned_ffn_both_gates(self):
        x = self.random(2, 3072, 2048)
        gate = self.random(2, 1, 2048)
        residual = self.random(*x.shape)
        w1 = self.random(8192, 2048) * 0.02
        w2 = self.random(2048, 8192) * 0.02
        table = boost._gelu_table(torch.cuda.current_stream(self.device))
        up = boost.cuda.project(x, w1, kind='ffn_up', capability=(8, 9), table=table, ada_ffn=True)
        down = boost.cuda.project(up, w2, kind='ffn_down', capability=(8, 9), gate=gate,
                                  residual=residual, ada_ffn=True)
        native_up = F.gelu(F.linear(x, w1))
        native = torch.addcmul(residual, gate, F.linear(native_up, w2))
        self.assertTrue(boost._same(up, native_up))
        self.assertTrue(boost._same(down, native))

    @torch.inference_mode()
    def test_short_flash_reuse_and_fallback(self):
        q, k, v = (self.random(1, n, 16, 128) for n in (1849, 512, 512))
        choose = getattr(torch, '_fused_sdp_choice', None)
        if choose is None or choose(*(t.transpose(1, 2) for t in (q, k, v))) != 1:
            self.skipTest('PyTorch did not select flash SDPA')
        k[:, 32:] = 0
        v[:, 32:] = 0
        entry = text.UncachedText()
        fast = boost.RegionalTextAttention(self.device, {})
        native = Mock(wraps=boost.sdpa)
        for scale in (1., 6., 20., 1000.):
            with self.subTest(scale=scale):
                result = fast.attend(q * scale, k, v, entry=entry, native=native)
                self.assertTrue(boost._same(result, boost.sdpa(q * scale, k, v)))
        self.assertEqual(native.call_count, 1)
        v[0, 32, 0, 0] = 1
        self.assertTrue(boost._same(fast.attend(q, k, v, entry=entry, native=native), boost.sdpa(q, k, v)))
        self.assertTrue(entry.skip_short_attention)
        self.assertEqual(native.call_count, 2)
        v[0, 32, 0, 0] = 0
        rejected = boost.RegionalTextAttention(self.device, {})
        zeros = q.new_zeros(1, q.shape[1], 2048)
        with patch.object(boost.cuda, '_load_kernel', wraps=boost.cuda._load_kernel) as load:
            for _ in range(2):
                self.assertIs(rejected.attend(q, k, v, entry=text.UncachedText(), native=lambda *a: zeros), zeros)
            self.assertEqual(load.call_count, 2)  # flags and trial, never retried
