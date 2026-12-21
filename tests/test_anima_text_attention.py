"""Verify masked regional attention against PyTorch's BF16 efficient SDPA."""

import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
boost = importlib.import_module(Path(__file__).resolve().parents[1].name + '.anima_boost_blackwell')


class TextPaddingTests(unittest.TestCase):
    def test_index_plan_rejects_duplicate_or_out_of_range_rows(self):
        q = torch.empty(1, 4, 16, 128)
        k = torch.empty(1, 1536, 16, 128)
        for last in (1, -1, 4):
            groups = [torch.tensor([0, 1]), torch.tensor([2, last])]
            self.assertIs(boost._index_plan(q, k, k, groups), False)

    def test_zero_tail_follows_in_place_edits_to_either_input(self):
        # One CPU flag per 32 tokens, with the first two tiles always allowed.
        def flags(k, v, stream):
            return ((k != 0) | (v != 0)).reshape(1, -1, 32).any(-1)

        with patch.object(boost.cuda, '_arch', return_value='120'):
            attention = boost.RegionalTextAttention(torch.device('cpu'), {})
        for infer_k, infer_v in ((True, True), (True, False), (False, True), (False, False)):
            with self.subTest(infer_k=infer_k, infer_v=infer_v):
                with torch.inference_mode(infer_k):
                    k = torch.zeros(1, 96)
                with torch.inference_mode(infer_v):
                    v = torch.zeros(1, 96)
                attention.clear()
                with torch.inference_mode(), patch.object(attention, '_flags', wraps=flags) as check:
                    k[:, :64] = 1
                    self.assertTrue(attention._zero_tail(k, v, 0))
                    self.assertTrue(attention._zero_tail(k, v, 0))
                    initial_checks = check.call_count
                    for tensor in (k, v):
                        tensor[:, 64] = 1
                        self.assertFalse(attention._zero_tail(k, v, 0))
                        tensor[:, 64] = 0
                        self.assertTrue(attention._zero_tail(k, v, 0))
                    self.assertEqual(initial_checks, 2 if infer_k or infer_v else 1)
                    if infer_k or infer_v:
                        self.assertFalse(attention.padding)


@unittest.skipUnless(torch.version.cuda and torch.cuda.is_available()
                     and torch.cuda.get_device_capability() in ((8, 9), (12, 0)), 'requires NVIDIA SM 8.9 or 12.0')
class RegionalTextAttentionTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.rng = torch.Generator(device=self.device).manual_seed(5748)
        self.audit = {}
        self.attention = boost.RegionalTextAttention(self.device, self.audit)

    def random(self, tokens):
        return torch.randn((1, tokens, 16, 128), device=self.device, dtype=torch.bfloat16, generator=self.rng)

    @torch.inference_mode()
    def test_masked_tiles_match_sdpa_on_first_call_and_reuse(self):
        choose = getattr(torch, '_fused_sdp_choice', None)
        if choose is None:
            self.skipTest('SDPA backend selection unavailable')
        # Vary the contents for each verified layout, including fully padded and dense contexts.
        for tokens in (1, 63, 64, 65, 1365):
            for length, prior in ((32, -7.437), (129, -torch.inf), (0, -6.24), (512, -6.24)):
                with self.subTest(tokens=tokens, length=length, prior=prior):
                    q, k, v = self.random(tokens), self.random(1024), self.random(1024)
                    for tensor in (k, v):
                        tensor[:, length:512].zero_()
                        tensor[:, 512 + length:].zero_()
                    bias = q.new_full((1, 1024), -6.24)
                    bias[:, :512] = prior
                    if choose(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=bias) != 2:
                        self.skipTest('PyTorch did not select efficient SDPA')
                    expected = boost.sdpa(q, k, v, bias)
                    before = self.audit.get('text_masked_calls', 0)
                    result = self.attention.attend(q, k, v, bias)
                    self.assertEqual(self.audit.get('text_masked_calls', 0), before + 1)
                    self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))

    @torch.inference_mode()
    def test_indexed_reuse_matches_cell_routing(self):
        routing = importlib.import_module(boost.__package__ + '.routing')
        masks = torch.zeros(3, 11, 19)
        masks[0, :, :9] = 1
        masks[1, :9, 7:15] = 1
        masks[2, 3:, 14:] = 1
        split = masks.clone()
        split[1, 9:, 9:14] = 1
        split[2, :3, 15:] = 1
        for boxes, kinds in ((False, [0]), (True, [0, 1]), ((True, False, True), [1, 0])):
            groups = routing.token_groups(masks if boxes else split, 11, 19, self.device, boxes)
            for length, prior, gain in ((77, .05, 1.7), (512, 0., 1.), (0, 1., 3.)):
                with self.subTest(boxes=boxes, length=length):
                    q, k, v = [self.random(n * len(kinds)).reshape(len(kinds), n, 16, 128)
                               for n in (209, 2048, 2048)]
                    for t in (k, v):
                        t.view(-1, 512, 16, 128)[:, length:].zero_()
                    args = (q, k, v, groups, [512] * 4, kinds)
                    weights = (prior, 1.)
                    expected = routing.route_cross(*args, weights=weights, character_gain=gain)
                    before = self.audit.get('text_indexed_calls', 0)
                    result = self.attention.route(*args, weights, gain)
                    self.assertEqual(self.audit.get('text_indexed_calls', 0), before + 1)
                    self.assertTrue(boost._same(result, expected))
        self.attention.clear()
        self.assertIsNone(self.attention.plan)
        self.assertIsNone(self.attention.bias)

    @torch.inference_mode()
    def test_indexed_mismatch_and_unsupported_cases_use_cell_routing(self):
        routing = importlib.import_module(boost.__package__ + '.routing')
        q, k, v = self.random(65), self.random(1536), self.random(1536)
        groups = [torch.arange(32, device=self.device), torch.arange(32, 65, device=self.device)]
        args = (q, k, v, groups, [512] * 3, [0])
        weights = (.05, 1.)
        expected = routing.route_cross(*args, weights=weights)
        with patch.object(self.attention, '_indexed', return_value=torch.zeros_like(expected)) as kernel:
            self.assertTrue(boost._same(self.attention.route(*args, weights, 1.), expected))
            self.assertIsNone(self.attention.route(*args, weights, 1.))
            kernel.assert_called_once()
        self.attention.clear()
        with patch.object(boost.portable_cuda, 'prefer_ptx', return_value=True):
            self.assertIsNone(self.attention.route(*args, weights, 1.))
        triple = routing.token_groups(torch.ones(3, 1, 65), 1, 65, self.device, True)
        self.assertIsNone(self.attention.route(q, self.random(2048), self.random(2048), triple,
                                               [512] * 4, [0], weights, 1.))

    @torch.inference_mode()
    def test_unsupported_layout_uses_native_sdpa(self):
        q, k, v = self.random(65), self.random(1024), self.random(1024)
        bias = q.new_full((1, 1024), -6.24)
        for inputs in ((q.transpose(1, 2).contiguous().transpose(1, 2), k, v, bias),
                       (q, k[:, :512], v[:, :512], bias[:, :512])):
            with self.subTest(head_stride=inputs[0].stride(2), keys=inputs[1].shape[1]):
                expected = boost.sdpa(*inputs)
                with patch.object(boost, 'sdpa', wraps=boost.sdpa) as native:
                    result = self.attention.attend(*inputs)
                native.assert_called_once()
                self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))
                self.assertEqual(self.audit.get('text_masked_calls', 0), 0)
                self.assertFalse(self.attention.verified)


if __name__ == '__main__':
    unittest.main()
