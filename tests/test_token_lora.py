import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pkg = Path(__file__).resolve().parents[1].name
token = importlib.import_module(pkg + '.token_lora')
comfy_root = os.environ.get('RS_MC_TEST_COMFYUI')


class TokenLoraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if comfy_root:
            sys.path.insert(0, comfy_root)
            cls.addClassCleanup(sys.path.remove, comfy_root)

    def test_caption_affinity_ignores_padding_and_caption_length(self):
        queries = torch.tensor([[[[2.]], [[-2.]]]])
        keys = torch.tensor([[[[0.]], [[50.]], [[2.]], [[2.]], [[-2.]]]])
        lengths = [2, 2, 1]
        spans = token.caption_spans(lengths, [1, 2, 1])
        scores = token.caption_affinity(queries, keys, lengths, spans)
        expected = torch.tensor([[[0., 4., -4.], [0., -4., 4.]]]).softmax(-1)
        torch.testing.assert_close(scores, expected)

    def test_fused_slice_and_negative_weights(self):
        x = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
        up, down = torch.arange(6.).reshape(3, 2), torch.arange(4.).reshape(2, 2)
        weights = torch.tensor([[[1.], [-.5]], [[0.], [0.]]])
        for axis, start in ((0, 2), (1, 1)):
            adapter = SimpleNamespace(weights=(up, down, 4.),
                                      rs_mc_offset=(axis, start, 3 if axis == 0 else 2))
            matrix = torch.zeros(5 if axis == 0 else 3, 4)
            if axis == 0:
                adapter.weights = (up, down.repeat(1, 2), 4.)
                matrix[start:, :] = up @ adapter.weights[1] * 2
            else:
                matrix[:, start:start+2] = up @ down * 2
            expected = F.linear(x, matrix) * weights
            actual = token.token_delta(adapter, x, torch.zeros_like(expected), weights)
            torch.testing.assert_close(actual, expected)

    @unittest.skipUnless(comfy_root, 'Requires native ComfyUI')
    def test_lokr_matches_native_weight_calculation(self):
        try:
            from comfy.weight_adapter.lokr import LoKrAdapter
        except ImportError:
            self.skipTest('ComfyUI does not provide LoKrAdapter')

        first = torch.tensor([[.5, 2.], [-1., .25]])
        left1, right1 = torch.ones(2, 1), torch.tensor([[1., -1.]])
        second = torch.arange(1., 7.).reshape(3, 2)
        left2, right2 = second, torch.eye(2)
        x = torch.randn(1, 3, 4, generator=torch.Generator().manual_seed(17))
        weights = torch.tensor([[[1.], [0.], [-.5]]])
        for direct1, direct2, alpha in ((True, True, 0.), (False, True, 3.),
                                        (True, False, 3.), (False, False, 3.),
                                        (False, False, 0.)):
            factors = (first if direct1 else None, second if direct2 else None, alpha,
                       left1 if not direct1 else None, right1 if not direct1 else None,
                       left2 if not direct2 else None, right2 if not direct2 else None, None, None)
            adapter = LoKrAdapter(set(), factors)
            adapter.rs_mc_is_lokr = True
            shape = token.lokr_shape(factors)
            expected = adapter.calculate_weight(torch.zeros(shape), 'test', 1., 1., None, lambda z: z)
            base = F.linear(x, expected)
            actual = token.token_delta(token.prepare_factors(adapter, x), x, base, weights)
            torch.testing.assert_close(actual, base * weights)

    @unittest.skipUnless(comfy_root, 'Requires native ComfyUI')
    def test_forward_scope_and_reference_suspension_restore_module_state(self):
        from comfy.patcher_extension import WrappersMP

        module = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
        module[0].weight.data.zero_()
        adapter = SimpleNamespace(weights=(torch.eye(2), torch.eye(2), None), rs_mc_full_shape=(2, 2))
        plan = SimpleNamespace(layers=[(module[0], adapter, adapter.weights)], layer_paths=['blocks.0.mlp.layer1'],
                               supports_shared=True)
        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList([torch.nn.Module()])
        model.blocks[0].mlp = torch.nn.Module()
        model.blocks[0].mlp.layer1 = module[0]
        masks = torch.tensor([[[1., 0.]], [[0., 1.]]])
        records = [{'character': 1, 'name': 'a', 'strength_model': 1.}]
        loras = SimpleNamespace(audit=records, hooks=[object(), None], bypasses={'a': (plan, 'ok')})
        router = SimpleNamespace(family='Anima', audit={})
        regions = [SimpleNamespace(bbox=None), SimpleNamespace(bbox=None)]
        runtime = token.TokenRegionalLora(loras, None, router, masks, regions)
        wrappers = []
        runtime.install(SimpleNamespace(add_wrapper_with_key=lambda *args: wrappers.append(args)), router)
        self.assertEqual(wrappers[0][0], WrappersMP.OUTER_SAMPLE)
        self.assertEqual(records[0]['model_backend'], 'attention_tokens')
        self.assertEqual(records[0]['backend_reason'], 'token_routing')
        x = torch.ones(2, 2, 2)
        with self.assertRaisesRegex(RuntimeError, 'probe'):
            with runtime.forward(model, (1, 2), [1, 0], [1, 1, 1]):
                expected = torch.tensor([[[0., 0.], [0., 0.]], [[1., 1.], [0., 0.]]])
                torch.testing.assert_close(module(x), expected)
                with runtime.suspended():
                    self.assertFalse(hasattr(module[0], 'comfy_force_forward'))
                    torch.testing.assert_close(module(x), torch.zeros_like(x))
                torch.testing.assert_close(module(x), expected)
                raise RuntimeError('probe')
        self.assertFalse(hasattr(module[0], 'comfy_force_forward'))
        self.assertNotIn('forward', module[0].__dict__)
        self.assertIsNone(runtime.active)
