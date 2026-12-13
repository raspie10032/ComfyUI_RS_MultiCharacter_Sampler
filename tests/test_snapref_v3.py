"""Exercise adapter selection, v3 branch isolation and FP8 row scaling offline."""
import importlib
from pathlib import Path
import sys
import unittest

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
snap = importlib.import_module(root.name + '.anima_snapref')
Reference = importlib.import_module(root.name + '.image_reference').SnapRefImageReference


class SnapRefV3Tests(unittest.TestCase):
    def setUp(self):
        self.refs = [(i, Reference(b'', (1, 1), 128, .8, i + 1, mode))
                     for i, mode in ((0, 'cs'), (2, 'char'))]
        self.style = Reference(b'', (1, 1), 128, .7, None, 'style')

    def test_auto_and_explicit_adapter_selection_leave_pipe_unmodified(self):
        for adapter, duo, style, expected in (
            ('auto', False, None, 'anima_snapref'),
            ('auto', False, self.style, 'anima_snapref_v2s'),
            ('auto', True, self.style, 'anima_snapref_v3'),
            ('v3', False, None, 'anima_snapref_v3'),
            ('v3_fp8', False, self.style, 'anima_snapref_v3_fp8'),
            ('v3_fp8', True, None, 'anima_snapref_v3_fp8'),
        ):
            with self.subTest(adapter=adapter, duo=duo, style=style):
                name, refs = snap.select_snapref(adapter, duo, self.refs, style)
                self.assertEqual(name, expected)
                self.assertEqual([(i, r.mode) for i, r in refs],
                                 [(0, 'duo'), (2, 'char_duo')] if duo else [(0, 'cs'), (2, 'char')])
                self.assertEqual([r.mode for _, r in self.refs], ['cs', 'char'])
        self.assertEqual(snap.select_snapref('auto', True, self.refs[:1], None)[0], 'anima_snapref_v3')
        for refs in ([], self.refs + self.refs[:1]):
            with self.assertRaisesRegex(ValueError, 'one or two'):
                snap.select_snapref('auto', True, refs, self.style)
        with self.assertRaises(ValueError):
            snap.select_snapref('typo', False, self.refs, None)
        with self.assertRaises(ValueError):
            snap.select_snapref('v3', 'false', self.refs, None)

    def test_extra_branch_runs_only_on_character_prefill_and_positive_targets(self):
        _, refs = snap.select_snapref('auto', True, self.refs, self.style)
        runtime = snap.SnapRefRuntime(refs, {}, None, Path('adapter'), 3, {})
        linear = torch.nn.Linear(1, 1, bias=False)
        linear.weight.data.zero_()
        base = [torch.ones(1, 1), torch.ones(1, 1), 2.]
        duo = [torch.ones(1, 1), torch.ones(1, 1), 3.]
        runtime.weights = {s: [(linear, base, {'duo': duo})] for s in ('ref', 'tgt')}
        for mode in ('duo', 'char_duo', 'style'):
            with runtime.lora('ref', mode=mode):
                self.assertEqual(linear(torch.ones(1, 1)).item(), 2 if mode == 'style' else 5)
        for kinds in ((0,), (1,), (1, 0), (0, 1), (0, 0, 1, 1)):
            inputs = torch.ones(len(kinds), 2, 1)
            with runtime.lora('tgt', kinds=kinds):
                expected = torch.tensor([2. if kind else 5. for kind in kinds])[:, None, None]
                torch.testing.assert_close(linear(inputs), expected.expand_as(inputs))
            self.assertFalse(linear._forward_hooks)
        with self.assertRaisesRegex(ValueError, 'batch layout'):
            with runtime.lora('tgt', kinds=(1, 0)):
                linear(torch.ones(1, 1))
        self.assertFalse(linear._forward_hooks)

    def test_negative_callback_only_handles_negative_rows_in_cfg_order(self):
        _, refs = snap.select_snapref('v3', True, self.refs, None)
        runtime = snap.SnapRefRuntime(refs, {}, None, Path('adapter'), 3, {})
        runtime.banks = {i: [(torch.zeros(1, 1, 1, 1), torch.full((1, 1, 1, 1), value))]
                         for i, value in ((0, 8.), (2, 16.))}
        groups = [torch.tensor([0]), torch.empty(0, dtype=torch.long), torch.tensor([1])]
        bias = torch.tensor([[0., -2.], [-2., 0.]])
        for kinds in ((0,), (1,), (1, 0), (0, 1), (1, 0, 1, 0)):
            with self.subTest(kinds=kinds):
                rows = torch.arange(len(kinds), dtype=torch.float32).view(-1, 1, 1, 1)
                q = rows.expand(-1, 2, 1, 1).contiguous()
                k, v = q + 1, q + 2
                seen = []

                def negative(qi, ki, vi):
                    seen.append(qi[0, 0, 0, 0].item())
                    return snap.sdpa(qi, ki, vi, bias) - 10

                expected = runtime.attention(q, k, v, groups, bias, kinds, 0)
                indices = [i for i, kind in enumerate(kinds) if kind]
                expected[indices] -= 10
                actual = runtime.attention(q, k, v, groups, bias, kinds, 0, negative=negative)
                self.assertEqual(seen, indices)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_fp8_scaling_is_per_row_and_rejects_missing_or_incompatible_scales(self):
        # Integer fixture also works on PyTorch builds without FP8 support.
        weights = {'w': torch.tensor([[1, -2], [3, 4]], dtype=torch.int8)}
        with self.assertRaisesRegex(ValueError, 'Missing'):
            snap._matrix(weights, 'w')
        weights['w_scale'] = torch.ones(2)
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            snap._matrix(weights, 'w')
        weights['w_scale'] = torch.tensor([[.5], [2.]])
        expected = torch.tensor([[.5, -1.], [6., 8.]], dtype=torch.bfloat16)
        torch.testing.assert_close(snap._matrix(weights, 'w'), expected, rtol=0, atol=0)
