"""Exercise the packaged Anima kernels with both partial and complete key tiles."""

import importlib
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
boost = importlib.import_module(root.name + '.anima_boost')
cuda = importlib.import_module(root.name + '.anima_boost_cuda')
routing = importlib.import_module(root.name + '.routing')
interaction = importlib.import_module(root.name + '.interaction')


class RegionalGuardTests(unittest.TestCase):
    def test_normalization_never_moves_across_hooks_or_patches(self):
        class Plain(torch.nn.Module):
            weight_function = bias_function = None

        nn = SimpleNamespace(RMSNorm=Plain, Linear=Plain)
        ops = SimpleNamespace(manual_cast=nn, disable_weight_init=nn)
        module = SimpleNamespace(q_norm=Plain(), k_norm=Plain(), v_proj=Plain())
        self.assertTrue(boost.can_pack_key_norm(module, ops))
        for layer in (module.q_norm, module.k_norm, module.v_proj):
            with layer.register_forward_pre_hook(lambda *args: None):
                self.assertFalse(boost.can_pack_key_norm(module, ops))
            with patch.object(layer, 'forward', lambda *args: None):
                self.assertFalse(boost.can_pack_key_norm(module, ops))
            with patch.object(layer, 'weight_function', [object()]):
                self.assertFalse(boost.can_pack_key_norm(module, ops))

    def test_token_bounds(self):
        for sm in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0), (12, 1)):
            for tokens in (1536, 1849, 3952, 4096, 6400, 16384):
                self.assertTrue(boost._supports_regional_attention_tokens(tokens, sm))
            for tokens in (1535, 16385):
                self.assertFalse(boost._supports_regional_attention_tokens(tokens, sm))
        self.assertFalse(boost._supports_regional_attention_tokens(4096, (7, 5)))

    def test_short_prior_rejected_before_launch(self):
        for sm, variant in (((8, 9), 'staged-padded'), ((9, 0), 'staged-padded-mma8'),
                            ((12, 0), 'blackwell-padded-tail')):
            for length in (128, 129, 136, 248):
                q = torch.empty(1, 16, 129, 128, dtype=torch.bfloat16)
                with self.assertRaisesRegex(ValueError, '128-key'):
                    cuda.masked_attention(q, q, q, None, q.new_empty(1, length), sm, variant=variant)

    def test_ada_ffn_shape_and_hook_guards(self):
        ada = boost.AdaFeedForward(torch.device('cpu'))
        with patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False):
            for size, expected in ((1536, True), (1537, False), (16384, True), (16400, False)):
                self.assertEqual(ada.supports(torch.empty((1, 1, 1, size, 1))), expected)
            with patch.object(boost.nn_module, '_global_forward_hooks', {1: object()}):
                self.assertFalse(ada.supports(torch.empty((2, 1, 1, 4096, 1))))


@unittest.skipUnless(torch.version.cuda and torch.cuda.is_available()
                     and torch.cuda.get_device_capability() in ((8, 9), (12, 0)), 'requires NVIDIA SM 8.9 or 12.0')
class RegionalKernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_partial_tiles_reuse_and_grid_change(self):
        device = torch.device('cuda', torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(6748)
        audit = dict(attention_calls=0, staged_attention_calls=0)
        wrapper = boost.RegionalAttentionBoost(device, audit)
        for batch, tokens in ((1, 1536), (2, 1544), (1, 1849), (2, 3952), (1, 4096), (2, 6152)):
            groups = list(torch.arange(tokens, device=device).chunk(3))
            for sep in (0.2, 0.81):
                with self.subTest(batch=batch, tokens=tokens, sep=sep):
                    q, k, v = (torch.randn((batch, tokens, 16, 128), device=device,
                                           dtype=torch.bfloat16, generator=generator) for _ in range(3))
                    mask = interaction.protected_self_bias(groups, tokens, q, sep)
                    ref = routing.sdpa(q, k, v, mask)
                    result = wrapper.attend(q, k, v, groups, sep, None, {})
                    if torch._fused_sdp_choice(*(t.transpose(1, 2) for t in (q, k, v)), attn_mask=mask) != 2:
                        self.assertIsNone(result)
                        continue
                    self.assertIsNotNone(result)
                    self.assertTrue(torch.equal(result.view(torch.int16), ref.view(torch.int16)))
                    self.assertEqual(wrapper.prior.rows.shape[1], (tokens + 127) // 128 * 128)
                    self.assertTrue(wrapper.prior.rows[:, tokens:].isneginf().all().item())
        if wrapper.portable or wrapper.capability == (8, 9):
            self.assertEqual(audit['staged_attention_calls'], audit['attention_calls'])
        else:
            self.assertEqual(sum(audit['blackwell_attention_calls_by_tokens'].values()), audit['attention_calls'])
        self.assertGreaterEqual(audit['attention_calls'], 8)

    @torch.inference_mode()
    def test_ada_up_matches_linear_then_gelu(self):
        if torch.cuda.get_device_capability() != (8, 9):
            self.skipTest('requires Ada')
        device = torch.device('cuda', torch.cuda.current_device())
        table = importlib.import_module(root.name + '.anima_boost_blackwell')._gelu_table(
            torch.cuda.current_stream(device))
        rng = torch.Generator(device=device).manual_seed(1346)
        weight = torch.randn((8192, 2048), generator=rng, device=device, dtype=torch.bfloat16) * 0.02
        for batch, tokens in ((2, 2304), (1, 3952), (2, 4096), (1, 6400)):
            with self.subTest(batch=batch, tokens=tokens):
                x = torch.randn((batch, 1, 1, tokens, 2048), generator=rng, device=device, dtype=torch.bfloat16)
                expected = torch.nn.functional.gelu(torch.nn.functional.linear(x, weight))
                result = cuda.project(x, weight, kind='ffn_up', capability=(8, 9), table=table)
                self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))


if __name__ == '__main__':
    unittest.main()
