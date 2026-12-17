"""Check Anima's compact text cache on CPU, including exact BF16 padding bits."""

import importlib
from operator import call
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
text_kv = importlib.import_module(Path(__file__).resolve().parents[1].name + '.anima_boost_text')


class Caption:
    is_cuda = True

    def __init__(self, data):
        self.data = data

    def __getattr__(self, name):
        return getattr(self.data, name)


class Linear(torch.nn.Module):
    bias = weight_function = bias_function = None

    def __init__(self):
        super().__init__()
        self.weight = torch.tensor(1., dtype=torch.bfloat16)

    def forward(self, x):
        return x.repeat(1, 1, 2) * self.weight


class CompactTextKVTests(unittest.TestCase):
    def setUp(self):
        # Only selection needs CUDA metadata. Projections and validation run on CPU.
        self.x = torch.zeros(2, 8, 1024, dtype=torch.bfloat16)
        self.x[0, 0], self.x[1, 5] = 2., -3.
        self.caption = Caption(self.x)
        self.free = Mock(return_value=1 << 30)
        host = SimpleNamespace(get_free_memory=self.free)
        self.enterContext(patch.dict(sys.modules, {'comfy.model_management': host}))
        self.enterContext(patch.multiple(torch.cuda, current_device=lambda: None, current_stream=lambda _: None,
                                         is_current_stream_capturing=lambda: False))
        matmul = SimpleNamespace(allow_bf16_reduced_precision_reduction=True)
        self.enterContext(patch.object(torch.backends.cuda, 'matmul', matmul))
        self.ops = SimpleNamespace(disable_weight_init=SimpleNamespace(Linear=Linear, RMSNorm=torch.nn.RMSNorm),
                                   manual_cast=torch.nn)
        # One block, two active rows plus one padding row, index maps and validation flags.
        self.size = self.x.nbytes + 8 * (16 + 3) + 2 * (3 * 2048 * 2 + 1)

    def test_split_k_change_cannot_reuse_validated_projection(self):
        cache = text_kv.TextKV({}, 2 * self.size, 1)
        with patch.object(torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction_split_k',
                          True, create=True):
            first = cache.select(self.caption, {})
            self.assertIsNotNone(first)
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k = False
            second = cache.select(self.caption, {})
            self.assertIsNotNone(second)
            self.assertIsNot(first, second)

    def test_lora_cache_requires_cosmos_and_a_stable_page(self):
        cache = text_kv.TextKV({}, self.size, 1)
        layer = Linear()
        layer.weight_lowvram_function = object()
        layer._v_signature, layer._v = b'a', object()
        project = Mock(wraps=call)
        vbar = Mock()
        self.ops.comfy_aimdo = SimpleNamespace(model_vbar=vbar)
        vbar.vbar_fault.return_value = b'a'
        with patch.object(text_kv, '_lora_state', return_value=('resident',)) as state:
            entry = cache.select(self.caption, {})
            entry.project(layer, self.x, project, self.ops)
            state.assert_not_called()
            self.assertFalse(entry.outputs)
            self.assertEqual(entry.audit['text_kv_lora_skips'], 1)

            cache = text_kv.TextKV({}, self.size, 1)
            cache.cosmos_cfg = object()
            entry = cache.select(self.caption, {})
            for _ in range(2):
                entry.project(layer, self.x, project, self.ops)
            self.assertEqual(project.call_count, 2)
            vbar.vbar_unpin.assert_called_once_with(layer._v)
            self.assertEqual(entry.audit['text_kv_lora_hits'], 1)
            # The layer still advertises the old signature until the next cast.
            vbar.vbar_fault.return_value = b'b'
            state.side_effect = [('resident',), ('reloaded',)]
            entry.project(layer, self.x, project, self.ops)
            self.assertNotIn(layer, entry.outputs)
            self.assertEqual(project.call_count, 3)
            self.assertEqual(vbar.vbar_unpin.call_count, 2)
            self.assertEqual(entry.audit['text_kv_hits'], 1)

    def test_prefetch_uses_existing_pin_and_adapter_changes_are_misses(self):
        entry = text_kv._TextEntry(self.x.view(torch.int16), {}, allow_lora=True)
        layer = Linear()
        layer.weight_lowvram_function = object()
        layer._prefetch = {'resident': True, 'signature': b'abc'}
        self.ops.comfy_aimdo = Mock()
        project = Mock(wraps=call)
        with patch.object(text_kv, '_lora_state') as state:
            for state.return_value in (1, 1, 2, None):
                entry.project(layer, self.x, project, self.ops)
        self.assertEqual(project.call_count, 3)
        self.assertNotIn(layer, entry.outputs)
        self.assertEqual(entry.audit['text_kv_hits'], 1)
        self.ops.comfy_aimdo.model_vbar.vbar_fault.assert_not_called()

    def test_no_pin_on_failed_fault_and_no_reuse_without_vbar(self):
        layer = SimpleNamespace(_v=object(), _v_signature=b'a')
        self.assertFalse(text_kv._still_resident(layer, self.ops))
        vbar = Mock()
        self.ops.comfy_aimdo = SimpleNamespace(model_vbar=vbar)
        vbar.vbar_fault.return_value = None
        self.assertFalse(text_kv._still_resident(layer, self.ops))
        vbar.vbar_unpin.assert_not_called()

    def test_budget_and_free_memory_boundaries(self):
        compact, dense = self.size, 5 * self.x.nbytes
        for budget, free, expected in ((compact - 1, 4 * dense, 0), (dense, 4 * compact - 1, 0),
                                       (compact, 4 * compact, compact), (dense - 1, 4 * dense, compact),
                                       (dense, 4 * dense, dense)):
            with self.subTest(budget=budget, free=free):
                self.free.return_value = free
                cache = text_kv.TextKV(None, budget, block_count=1)
                entry = cache.select(self.caption, {})
                self.assertEqual(cache.reserved, expected)
                self.assertEqual(entry is None, expected == 0)
                if entry is not None:
                    self.assertEqual(entry.keep is None, expected == dense)

    def test_norm_and_weight_changes_require_fresh_validation(self):
        entry = text_kv.TextKV({}, self.size, 1).select(self.caption, {})
        key, value = Linear(), Linear()
        norm = torch.nn.RMSNorm(128, dtype=torch.bfloat16)
        project = Mock(wraps=call)
        for step in range(2):
            if step:
                with torch.no_grad():
                    norm.weight.add_(1)
                    value.weight.add_(1)
            for reuse in (False, True):
                k = entry.project(key, self.x, project, self.ops, key_norm=norm)
                v = entry.project(value, self.x, project, self.ops)
                self.assertEqual(set(entry.pending), set() if reuse else {key, value})
                expected = norm(key(self.x).unflatten(-1, (16, 128)))
                self.assertTrue(torch.equal(k.view(torch.int16), expected.view(torch.int16)))
                self.assertTrue(torch.equal(v.view(torch.int16), value(self.x).view(torch.int16)))
            self.assertEqual(project.call_count, 2 * (step + 1))
            self.assertEqual(entry.audit['text_kv_compact_hits'], 2 * (step + 1))

    def test_long_caption_shares_compact_cap_with_other_cfg(self):
        self.free.return_value = 4 << 30
        caption = Caption(torch.zeros(1, 4096, 1024, dtype=torch.bfloat16))
        caption.data[0, :900] = 1
        cache = text_kv.TextKV({}, 768 << 20, 28)
        entry = cache.select(caption, {})
        self.assertGreater(entry.size, 128 << 20)
        self.assertLessEqual(entry.size, 384 << 20)
        self.assertEqual(entry.keep.numel(), 901)
        self.assertIsNone(cache.select(caption, {'cond_or_uncond': [1]}))
        self.assertEqual(cache.reserved, entry.size)
        self.assertIsNone(text_kv.TextKV(None, entry.size - 1, 28).select(caption, {}))
        self.free.return_value = 4 * entry.size - 1
        self.assertIsNone(text_kv.TextKV(None, 768 << 20, 28).select(caption, {}))

    @torch.inference_mode()
    def test_inference_scale_is_read_live_and_replacements_revalidate(self):
        self.x[0, 0] = torch.linspace(-1, 1, 1024, dtype=self.x.dtype)
        entry = text_kv.TextKV({}, self.size, 1).select(self.caption, {})
        key, project = Linear(), Mock(wraps=call)
        norm = torch.nn.RMSNorm(128, dtype=self.x.dtype)
        for step in range(5):
            if step == 1:
                norm.weight.mul_(-2.)
            elif step == 2:
                norm.weight = torch.nn.Parameter(torch.ones_like(norm.weight))
            elif step == 3:
                norm.eps = 0.1
            expected = norm(key(self.x).unflatten(-1, (16, 128)))
            with patch.object(torch.nn.functional, 'rms_norm', wraps=torch.nn.functional.rms_norm) as rms:
                result = entry.project(key, self.x, project, self.ops, key_norm=norm)
            self.assertEqual(result.dtype, expected.dtype)
            self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))
            shapes = [tuple(c.args[0].shape) for c in rms.call_args_list]
            self.assertEqual(shapes, ([] if step in (1, 4) else [tuple(expected.shape)]) + [(1, 3, 16, 128)])
        self.assertEqual(project.call_count, 3)
        self.assertEqual(entry.audit['text_k_live_norm_hits'], 2)

    @torch.inference_mode()
    def test_packed_norm_mismatch_and_runtime_failure_use_dense_result(self):
        original = torch.nn.functional.rms_norm
        key, norm = Linear(), torch.nn.RMSNorm(128, dtype=self.x.dtype)
        expected = norm(key(self.x).unflatten(-1, (16, 128)))
        for fault in ('sign', 'dtype', 'failure'):
            entry = text_kv.TextKV({}, self.size, 1).select(self.caption, {})

            def altered(keys, *args):
                result = original(keys, *args)
                if keys.shape[1] == 3:
                    if fault == 'failure':
                        raise RuntimeError('unsupported compact shape')
                    if fault == 'dtype':
                        return result.float()
                    result[0, 0, 0, 0] = -0.
                return result

            with self.subTest(fault=fault), patch.object(torch.nn.functional, 'rms_norm', altered):
                for _ in range(2):
                    actual = entry.project(key, self.x, call, self.ops, key_norm=norm)
                    self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
                self.assertIs(entry.outputs[key], False)

    @torch.inference_mode()
    def test_packed_norm_failure_after_validation_restores_before_normalizing(self):
        key, norm = Linear(), torch.nn.RMSNorm(128, dtype=self.x.dtype)
        entry = text_kv.TextKV({}, self.size, 1).select(self.caption, {})
        project = Mock(wraps=call)
        entry.project(key, self.x, project, self.ops, key_norm=norm)
        norm.weight.mul_(-1.)
        expected = norm(key(self.x).unflatten(-1, (16, 128)))
        original = torch.nn.functional.rms_norm

        def changed_dtype(keys, *args):
            result = original(keys, *args)
            return result.float() if keys.shape[1] == 3 else result

        with patch.object(torch.nn.functional, 'rms_norm', changed_dtype):
            result = entry.project(key, self.x, project, self.ops, key_norm=norm)
        self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))
        self.assertIs(entry.outputs[key], False)
        self.assertEqual(project.call_count, 1)

    @torch.inference_mode()
    def test_nonstandard_or_dense_inference_norm_uses_full_rows(self):
        class CustomNorm(torch.nn.RMSNorm):
            pass

        for budget, cls in ((self.size, CustomNorm), (5 * self.x.nbytes, torch.nn.RMSNorm)):
            entry = text_kv.TextKV({}, budget, 1).select(self.caption, {})
            key, norm = Linear(), cls(128, dtype=self.x.dtype)
            actual = entry.project(key, self.x, call, self.ops, key_norm=norm)
            expected = norm(key(self.x).unflatten(-1, (16, 128)))
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
            self.assertNotIn(key, entry.outputs)

    def test_signed_zero_in_padding_disables_only_the_affected_projection(self):
        entry = text_kv.TextKV({}, self.size, 1).select(self.caption, {})
        good, bad = Linear(), Linear()

        def compute(layer, x):
            result = layer(x)
            if layer is bad:
                result[1, 1, 0] = -0.
            return result

        project = Mock(wraps=compute)
        for _ in range(3):
            entry.project(good, self.x, project, self.ops)
            result = entry.project(bad, self.x, project, self.ops)
            self.assertTrue(result[1, 1, 0].signbit())
        self.assertEqual(project.call_count, 4)
        self.assertEqual(entry.audit['text_kv_compact_rejects'], 1)
        self.assertEqual(entry.audit['text_kv_compact_hits'], 2)

    def test_changed_text_rebuilds_maps_and_releases_space_without_evicting_other_cfg(self):
        cache = text_kv.TextKV({}, 2 * self.size, 1)
        first = cache.select(self.caption, {})
        other = cache.select(self.caption, {'cond_or_uncond': [1, 0]})
        self.assertEqual(cache.reserved, 2 * self.size)
        first.project(Linear(), self.x, call, self.ops)
        self.x[1, 1, 0] = -0.
        updated = cache.select(self.caption, {})
        self.assertIsNot(updated, first)
        self.assertFalse(updated.outputs)
        self.x[1, 5].zero_()
        self.x[1, 6].fill_(1.)
        moved = cache.select(self.caption, {})
        self.assertEqual(moved.keep.tolist(), [1, 0, 14])
        self.x.fill_(1.)
        self.assertIsNone(cache.select(self.caption, {}))
        self.assertEqual(cache.reserved, self.size)
        self.assertEqual(cache.audit['text_kv_reserved_bytes'], self.size)
        self.assertIn(other, cache.entries.values())


if __name__ == '__main__':
    unittest.main()
