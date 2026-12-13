"""MiniMax H3 Image span guards, in-place BF16 rounding, and safe fallback."""

import importlib
from functools import wraps
from types import SimpleNamespace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
boost = importlib.import_module(root.name + ".minimax_image_boost")


def reference(h, vector, other, segments, gate=False):
    for a, b, row in segments:
        v = vector[row].to(h.dtype)
        if gate:
            h[a:b].addcmul_(other[a:b], v)
        else:
            h[a:b].mul_(1.0 + other[row].to(h.dtype)).add_(v)
    return h


class ImageModulationTests(unittest.TestCase):
    def test_accepts_only_adjacent_text_and_image(self):
        self.assertEqual(boost._split([(0, 7, 1), (7, 10, 0)], 10), 7)
        for invalid in ([], [(0, 10, 1)], [(0, 7, 1), (6, 10, 0)], [(0, 7, 0), (7, 10, 1)],
                        [(0, 7, 1), (7, 10, torch.tensor(0))], [(0, 0, 1), (0, 10, 0)],
                        [(0, 7, 1), (7, 9, 0)], [(0, 7, 1), (7, 10, False)]):
            self.assertIsNone(boost._split(invalid, 10))

    def test_packed_audio_video_guards(self):
        self.assertEqual(boost._split([(0, 2, 1), (2, 7, 5), (7, 13, 0)], 13),
                         ((2, 7), (1, 5, 0)))
        self.assertEqual(boost._split([(0, 2, 1), (2, 3, 6), (3, 7, 5), (7, 13, 0)], 13),
                         ((2, 3, 7), (1, 6, 5, 0)))
        for bad in ([(0, 2, 1), (3, 7, 5), (7, 13, 0)], [(0, 2, 1), (2, 7, 1), (7, 13, 0)],
                    [(0, 2, 4), (2, 7, 2), (7, 13, 0)], [(0, 2, 1), (2, 7, -1), (7, 13, 0)],
                    [(0, 2, 1), (2, 7, torch.tensor([2])), (7, 13, 0)]):
            self.assertIsNone(boost._split(bad, 13))

    @unittest.skipUnless(torch.version.cuda and torch.cuda.is_available()
                         and torch.cuda.get_device_capability()[0] >= 8, "requires CUDA BF16")
    @torch.inference_mode()
    def test_av_scalar_and_conditioned_spans(self):
        try:
            importlib.import_module(root.name + ".minimax_image_cuda")
        except ImportError:
            self.skipTest("optional Triton backend unavailable")
        checked, audit = {}, Mock()
        rng = torch.Generator(device="cuda").manual_seed(18)
        def values(shape):
            return torch.randn(shape, device="cuda", generator=rng)
        for n, spans in [(3, [(0, 9, 1), (9, 29, 2), (29, 53, 0)]),
                         (6, [(0, 9, 1), (9, 29, 5), (29, 53, 0)]),
                         (9, [(0, 9, 1), (9, 16, 6), (16, 29, 5), (29, 53, 0)]),
                         (9, [(0, 2, 1), (2, 4, 0), (4, 6, 1), (6, 9, 0), (9, 11, 1),
                              (11, 16, 6), (16, 22, 6), (22, 29, 5), (29, 53, 0)])]:
            for gate in (False, True):
                def native(x, v, o, spans):
                    return reference(x, v, o, spans, gate)
                for dtype in (torch.float32, torch.bfloat16) * 2:
                    x = values((53, 5376)).bfloat16()
                    v, s = values((n, 5376 * 6)).to(dtype).chunk(6, 1)[:2]
                    o = values(x.shape).bfloat16() if gate else s
                    expected = native(x.clone(), v, o, spans)
                    self.assertIs(boost._apply(x, v, o, spans, native, checked, audit, gate=gate), x)
                    self.assertTrue(torch.equal(x.view(torch.int16), expected.view(torch.int16)))
        self.assertEqual(list(checked.values()), [True] * 16)
        self.assertEqual(audit.call_count, 32)
        fallback = Mock(return_value=x)
        self.assertIs(boost._apply(x, v[:3], o, spans, fallback, checked, audit, gate=True), x)
        fallback.assert_called_once()
        self.assertEqual(audit.call_count, 32)

    def test_wrapped_or_incompatible_binding_keeps_native_forward(self):
        class Block:
            def forward(self, *args):
                return args
        class Model:
            pass
        def helper():
            pass
        core = SimpleNamespace(DiTBlock=Block, MiniMaxH3ImageModel=Model,
                               _mod_row=helper, _mod_gate=helper, _mod_scale_shift=helper)
        model, block = Model(), Block()
        with patch.dict(sys.modules, {"comfy.ldm.minimax.model": core}), patch.object(boost, "_source_signature") as source:
            self.assertFalse(boost.compatible_block(model, block, block.forward))
            original = Block.forward
            @wraps(original)
            def wrapped(self, *args, **kwargs):
                return original(self, *args, **kwargs)
            with patch.object(Block, "forward", wrapped):
                self.assertIsNone(boost.build_image_forward(model, block, block.forward, {}, Mock()))
            source.assert_not_called()

    def test_cpu_does_not_require_triton(self):
        h, v = torch.ones((3, 8)), torch.ones((3, 8))
        native = Mock(wraps=reference)
        audit = Mock()
        result = boost._apply(h, v, v, [(0, 1, 1), (1, 3, 0)], native, {}, audit)
        self.assertIs(result, h)
        self.assertTrue(torch.equal(result, torch.full_like(h, 3)))
        native.assert_called_once()
        audit.assert_not_called()

    @unittest.skipUnless(torch.version.cuda and torch.cuda.is_available()
                         and torch.cuda.get_device_capability()[0] >= 8, "requires CUDA BF16")
    @torch.inference_mode()
    def test_rounding_identity_and_disable_after_mismatch(self):
        try:
            kernels = importlib.import_module(root.name + ".minimax_image_cuda")
        except ImportError:
            self.skipTest("optional Triton backend unavailable")
        audit, checked = Mock(), {}
        rng = torch.Generator(device="cuda").manual_seed(250)
        spans = [(0, 17, 1), (17, 157, 0)]
        def values(shape):
            return torch.randn(shape, device="cuda", generator=rng)
        for gate in (True, False):
            def native(h, v, other, segments):
                return reference(h, v, other, segments, gate)
            for _ in range(4):
                h = values((157, 5376)).bfloat16()
                v, scale = values((3, 5376 * 6)).chunk(6, 1)[:2]
                other = values(h.shape).bfloat16() if gate else scale
                expected = native(h.clone(), v, other, spans)
                self.assertIs(boost._apply(h, v, other, spans, native, checked, audit, gate=gate), h)
                self.assertTrue(torch.equal(h.view(torch.int16), expected.view(torch.int16)))
        self.assertEqual(list(checked.values()), [True, True])
        self.assertEqual(audit.call_count, 8)
        self.assertEqual(sum(arg[0][0].endswith("_verified") for arg in audit.call_args_list), 2)
        with patch.object(kernels, "launch", side_effect=KeyError("unsupported option")):
            expected = native(h.clone(), v, other, spans)
            self.assertIs(boost._apply(h, v, other, spans, native, {}, audit), h)
            self.assertTrue(torch.equal(h.view(torch.int16), expected.view(torch.int16)))
        checked.clear()
        with patch.object(torch, "empty_like", side_effect=torch.cuda.OutOfMemoryError) as alloc:
            for _ in range(2):
                expected = native(h.clone(), v, other, spans)
                self.assertIs(boost._apply(h, v, other, spans, native, checked, audit), h)
                self.assertTrue(torch.equal(h.view(torch.int16), expected.view(torch.int16)))
            alloc.assert_called_once()
            audit.assert_called_with("h3_validation_skipped")
        checked.clear()
        def bad_launch(h, v, other, out, split, gate):
            out.zero_()
        with patch.object(kernels, "launch", side_effect=bad_launch) as launch:
            for _ in range(2):
                expected = native(h.clone(), v, other, spans)
                self.assertIs(boost._apply(h, v, other, spans, native, checked, audit), h)
                self.assertTrue(torch.equal(h.view(torch.int16), expected.view(torch.int16)))
            launch.assert_called_once()
            audit.assert_called_with("h3_mismatch")
