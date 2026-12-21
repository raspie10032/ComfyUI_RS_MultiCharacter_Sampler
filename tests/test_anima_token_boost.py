# SPDX-License-Identifier: GPL-3.0-only
import importlib
from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pkg = Path(__file__).resolve().parents[1].name
boost = importlib.import_module(pkg + '.anima_boost_token')
token = importlib.import_module(pkg + '.token_lora')


class TokenProjectionTests(unittest.TestCase):
    def test_paired_mismatch_returns_separate_projections_and_disables_reuse(self):
        runtime = boost.TokenBoost(None, (8, 9), {})
        x = torch.ones(1, 8, 16, dtype=torch.bfloat16)
        matrices = [torch.full((32, 16), value, dtype=x.dtype) for value in (1., 2.)]
        linear = F.linear

        def corrupt_pair(image, weight):
            result = linear(image, weight)
            if weight.shape[0] == 64:
                result[..., 32] = 0
            return result

        with patch.object(F, 'linear', side_effect=corrupt_pair) as call:
            for _ in range(2):
                for actual, matrix in zip(runtime._down_projections(x, matrices), matrices):
                    self.assertTrue(torch.equal(actual, linear(x, matrix)))
            self.assertEqual(call.call_count, 5)
        self.assertNotIn('paired_down_calls', runtime.audit)

    def test_hooks_run_once_after_token_delta_and_restore_on_error(self):
        layer = torch.nn.Linear(2048, 2048, bias=False, device='meta')
        router = token.TokenRegionalLora.__new__(token.TokenRegionalLora)
        router.active = {'positive': (0,), 'kinds': (0,)}
        layer.forward = partial(router.linear, layer.forward, (), 'image', None)
        runtime = boost.TokenBoost(router, (8, 9), {})
        runtime.project = Mock(return_value=torch.ones(1, 1, 2048))
        calls = []

        def after(module, args, out):
            calls.append(out)
            return out + 3

        layer.register_forward_hook(after)
        module = SimpleNamespace(n_heads=16, head_dim=128, _forward_hooks={}, _forward_pre_hooks={},
                                 q_proj=layer, k_proj=layer, v_proj=layer, output_proj=layer,
                                 is_selfattn=False, comfy_attention=None, attn_op=lambda q, *a, **kw: q.flatten(2),
                                 v_norm=lambda x: x, k_norm=lambda x: x, q_norm=lambda x: x, output_dropout=lambda x: x)
        core = SimpleNamespace(Attention=type(module), AttentionTensorContainer=lambda x: x)
        x = torch.ones(1, 1, 2048)
        out = runtime.attention(module, x, None, None, {}, core)
        self.assertTrue(torch.equal(out, x * 4))
        self.assertEqual(len(calls), 4)
        self.assertEqual(runtime.project.call_count, 4)
        runtime.project.side_effect = RuntimeError('probe')
        with self.assertRaisesRegex(RuntimeError, 'probe'):
            runtime.attention(module, x, None, None, {}, core)
        self.assertNotIn('hooked_projection', router.active)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() in ((8, 9), (12, 0)),
                     'requires SM89 or SM120')
class TokenCudaTests(unittest.TestCase):
    def test_slot_updates_in_order_with_partial_tiles(self):
        cuda = importlib.import_module(pkg + '.anima_boost_cuda')
        rng = torch.Generator(device='cuda').manual_seed(730)
        for rows, width in ((65, 2048), (128, 8192)):
            base = torch.randn(1, rows, width, device='cuda', dtype=torch.bfloat16, generator=rng)
            expected = base.clone()
            factors = []
            for i in range(10):
                low = torch.randn(1, rows, 32, device='cuda', dtype=base.dtype, generator=rng)
                up = torch.randn(width, 32, device='cuda', dtype=base.dtype, generator=rng)
                expected = expected + F.linear(low, up)
                factors.append((low, up))
                if i >= 2:
                    actual = cuda.slot_updates(base, factors)
                    self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))
            for invalid in (factors[:2], factors + factors[:1], factors[:2] + [(low, up[:-1])]):
                with self.assertRaises(ValueError):
                    cuda.slot_updates(base, invalid)

    @torch.inference_mode()
    def test_mixed_slot_ranks_preserve_native_scale_and_order(self):
        cuda = importlib.import_module(pkg + '.anima_boost_cuda')
        cap = torch.cuda.get_device_capability()
        rng = torch.Generator(device='cuda').manual_seed(758)

        def tensor(*shape):
            return torch.randn(*shape, device='cuda', dtype=torch.bfloat16, generator=rng) * .125

        router = SimpleNamespace(prepared={}, coefficients=lambda name, *args: scales[name])
        runtime = boost.TokenBoost(router, cap, {})
        for width, ranks in ((2048, (8, 16, 32, 64, 128)),
                             (8192, (8, 32, 128, 64, 16, 32, 32)),
                             (2048, (128,) * 10),
                             (2048, (64, 64, 64)),
                             (2048, (16, 8, 32))):
            x, base = tensor(1, 65, 2048), tensor(1, 65, width)
            scales = [tensor(1, 65, 1) for _ in ranks]
            adapters = [(i, SimpleNamespace(weights=(tensor(width, r), tensor(r, 2048), 7 if i else None)))
                        for i, r in enumerate(ranks)]
            runtime.router.prepared.clear()
            before = runtime.audit.get('slot_update_calls', 0)
            with patch.object(cuda, 'slot_updates', wraps=cuda.slot_updates) as call:
                for _ in range(2):
                    expected = base
                    for i, adapter in adapters:
                        expected = expected + token.token_delta(adapter, x, base, scales[i])
                    result = runtime.slot_delta(adapters, 'image', None, x, base)
                    self.assertIsNotNone(result, (width, ranks))
                    self.assertTrue(torch.equal(expected.view(torch.int16), result.view(torch.int16)))
                    x = tensor(*x.shape)
                if cap == (12, 0) and width == 8192:
                    for args, _ in call.call_args_list:
                        self.assertNotIn(64, [up.shape[-1] for _, up in args[1]])
                    self.assertEqual(call.call_count, 4)
                self.assertEqual(runtime.audit['slot_update_calls'] - before, call.call_count)

    @torch.inference_mode()
    def test_unsupported_rank_and_small_gemv_are_skipped(self):
        runtime = boost.TokenBoost(None, torch.cuda.get_device_capability(), {})
        x = torch.ones(1, 32, 2048, device='cuda', dtype=torch.bfloat16)
        for rank, rows in ((48, 32), (64, 1), (128, 1)):
            adapters = [(i, SimpleNamespace(weights=(x.new_empty(2048, rank), x.new_empty(rank, 2048), None)))
                        for i in range(3)]
            image = x[:, :rows]
            self.assertIsNone(runtime.slot_delta(adapters, 'image', None, image, image))
        self.assertFalse(runtime.verified)

    @torch.inference_mode()
    def test_mixed_slot_mismatch_disables_only_that_rank_layout(self):
        cuda = importlib.import_module(pkg + '.anima_boost_cuda')
        x = torch.ones(1, 32, 2048, device='cuda', dtype=torch.bfloat16)
        scale = x.new_ones((1, 32, 1))
        router = SimpleNamespace(prepared={}, coefficients=lambda *args: scale)
        runtime = boost.TokenBoost(router, torch.cuda.get_device_capability(), {})

        def adapter(rank):
            return SimpleNamespace(weights=(x.new_zeros(2048, rank), x.new_zeros(rank, 2048), None))

        adapters = [(i, adapter(rank)) for i, rank in enumerate((128, 16, 32))]
        with patch.object(cuda, 'slot_updates', return_value=torch.zeros_like(x)) as call:
            for _ in range(2):
                self.assertIsNone(runtime.slot_delta(adapters, 'image', None, x, x))
            call.assert_called_once()
        reordered = list(reversed(adapters))
        result = runtime.slot_delta(reordered, 'image', None, x, x)
        self.assertTrue(torch.equal(result, x))
        self.assertEqual(runtime.audit['slot_wide_calls'], 1)

    @torch.set_grad_enabled(False)
    def test_slot_router_verifies_and_falls_back_on_mismatch(self):
        cuda = importlib.import_module(pkg + '.anima_boost_cuda')
        rng = torch.Generator(device='cuda').manual_seed(729)
        router = token.TokenRegionalLora.__new__(token.TokenRegionalLora)
        router.family = 'Anima'
        router.prepared = {}
        router.audit = {'adapter_calls': 0}
        router.active = {'positive': (1,), 'kinds': (1, 0)}
        x = torch.randn(2, 4096, 2048, device='cuda', dtype=torch.bfloat16, generator=rng)
        adapters = []
        coefficients = {}
        for i in range(10):
            up = torch.randn(2048, 32, device=x.device, dtype=x.dtype, generator=rng)
            down = torch.randn(32, 2048, device=x.device, dtype=x.dtype, generator=rng)
            adapters.append((i, SimpleNamespace(weights=(up, down, 16))))
            coefficients[i] = torch.randn(1, 4096, 1, device=x.device, dtype=x.dtype, generator=rng)
        router.coefficients = lambda name, *args: coefficients[name]

        def run():
            return router.linear(lambda image: image, adapters, 'image', None, x)

        expected = run()
        runtime = boost.TokenBoost(router, torch.cuda.get_device_capability(), {})
        router.active['slot_boost'] = runtime
        for _ in range(2):
            self.assertTrue(torch.equal(expected.view(torch.int16), run().view(torch.int16)))
        self.assertEqual(runtime.audit.get('slot_update_calls'), 2)
        self.assertEqual(router.audit['adapter_calls'], 30)
        runtime.verified.clear()
        with patch.object(cuda, 'slot_updates', return_value=x[:1]) as call:
            for _ in range(2):
                self.assertTrue(torch.equal(expected.view(torch.int16), run().view(torch.int16)))
            call.assert_called_once()
        self.assertEqual(runtime.audit['slot_update_calls'], 2)
        self.assertEqual(router.audit['adapter_calls'], 50)
        runtime.verified.clear()
        linear = F.linear

        def corrupt_down(image, weight):
            result = linear(image, weight)
            if weight.shape[0] > 32 and weight.shape[1] == 2048:
                result[..., 0].fill_(float('nan'))
            return result

        with patch.object(F, 'linear', side_effect=corrupt_down), patch.object(cuda, 'slot_updates') as call:
            self.assertTrue(torch.equal(expected.view(torch.int16), run().view(torch.int16)))
            call.assert_not_called()
        self.assertEqual(router.audit['adapter_calls'], 60)
        runtime.verified.clear()
        adapters[1][1].rs_mc_offset = (0, 0, 2048)
        self.assertIsNone(runtime.slot_delta(adapters, 'image', None, x[:1], x[:1]))

    @torch.inference_mode()
    def test_affinity_replay_changes_queries_and_ignores_padding(self):
        rng = torch.Generator(device='cuda').manual_seed(712)
        for real in ((17, 15, 17), (40, 44, 44), (40, 44, 45)):
            runtime = boost.TokenBoost(None, torch.cuda.get_device_capability(), {'affinity_calls': 0})
            lengths = (512,) * 3
            spans = token.caption_spans(lengths, real)
            for _ in range(3):
                q, k = (torch.randn(2, n, 16, 128, device='cuda', dtype=torch.bfloat16, generator=rng)[1:]
                        for n in (4096, sum(lengths)))
                expected = token.caption_affinity(q, k, lengths, spans)
                actual = runtime.affinity(q, k, lengths, spans, None)
                self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
            runtime.clear()
            self.assertFalse(runtime.graphs)

    @torch.inference_mode()
    def test_paired_replay_with_new_weights(self):
        runtime = boost.TokenBoost(None, torch.cuda.get_device_capability(), {})
        rng = torch.Generator(device='cuda').manual_seed(714)
        for width in (2048, 8192):
            for _ in range(3):
                x, a, b = (torch.randn(n, width, device='cuda', dtype=torch.bfloat16, generator=rng)
                           for n in (4096, 32, 32))
                for weight, actual in zip((a, b), runtime._down_projections(x, [a, b])):
                    self.assertTrue(torch.equal(F.linear(x, weight).view(torch.int16), actual.view(torch.int16)))
