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
