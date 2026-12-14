# SPDX-License-Identifier: GPL-3.0-only
"""Verify selector ownership and mask validation independently of installed ComfyUI."""
from dataclasses import dataclass
from functools import partial
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
attention = importlib.import_module(root.name + '.anima_attention')


class SelectorTests(unittest.TestCase):
    def setUp(self):
        class ModelPatcher:
            @staticmethod
            def set_model_optimized_attention(optimized_attention):
                def optimized_attention_override(*args):
                    return optimized_attention(*args)
                return optimized_attention_override

        self.select = ModelPatcher.set_model_optimized_attention
        self.pt = lambda *a: None
        self.ck = lambda *a: None
        self.ck.container_function = lambda *a: None
        self.sol = lambda *a: None
        model = SimpleNamespace(ModelPatcher=ModelPatcher)
        registered = SimpleNamespace(attention_pytorch=self.pt, attention_comfy_kitchen_int8=self.ck,
                                     attention_comfy_kitchen_sol=self.sol)
        sparse = ModuleType('comfy_extras.nodes_sparse_attention')
        exec("""
class SparseAttnPatch:
    vsa = False

def make_attention_override(patch, previous):
    def override():
        return patch, previous
    patch.installed = {override}
    return override
""", vars(sparse))
        self.sparse = sparse
        modules = patch.dict(sys.modules, {
            'comfy': SimpleNamespace(model_patcher=model),
            'comfy.ldm.modules': SimpleNamespace(attention=registered),
            sparse.__name__: sparse,
        })
        modules.start()
        self.addCleanup(modules.stop)

    def test_stock_backend_must_preserve_container_owner(self):
        pt = self.select(self.pt)
        self.assertTrue(attention.native_attention_override(pt))
        pt.container_function = None
        self.assertFalse(attention.native_attention_override(pt))
        ck = self.select(self.ck)
        self.assertFalse(attention.native_attention_override(ck))
        ck.container_function = self.ck.container_function
        self.assertTrue(attention.native_attention_override(ck))
        ck.container_function = lambda: None
        self.assertFalse(attention.native_attention_override(ck))

    def test_reject_third_party_override(self):
        for fn in (object(), self.select(lambda *args: None), lambda *args: None, None):
            self.assertFalse(attention.native_attention_override(fn))

    def test_sparse_wrapper_allows_only_stock_chain(self):
        patch_state = self.sparse.SparseAttnPatch()
        wrap = partial(self.sparse.make_attention_override, patch_state)
        self.assertTrue(attention.native_attention_override(wrap(None)))
        self.assertTrue(attention.native_attention_override(wrap(self.select(self.pt))))
        self.assertFalse(attention.native_attention_override(wrap(self.select(lambda *a: None))))
        injected = wrap(None)
        injected.container_function = None
        self.assertFalse(attention.native_attention_override(injected))
        patch_state.vsa = True
        self.assertFalse(attention.native_attention_override(wrap(None)))

    def test_regional_int8_requires_explicit_config(self):
        method = 'comfy_kitchen_int8'
        pref = SimpleNamespace(config={'attention': method}, function=self.ck, method=method)
        self.assertIsNone(attention.regional_backend(pref, True))
        pref.config['rs_regional'] = 1
        self.assertIsNone(attention.regional_backend(pref, True))
        pref.config['rs_regional'] = True
        self.assertEqual(attention.regional_backend(pref, False), 'int8')
        pref.function = self.pt
        self.assertIsNone(attention.regional_backend(pref, True))
        pref.function = None
        self.assertIsNone(attention.regional_backend(pref, True))

    def test_sol_requires_zero_bias_and_explicit_tau(self):
        method = 'comfy_kitchen_sol'
        config = {'attention': method, 'rs_zero_bias_only': True, 'tau': 1.0}
        pref = SimpleNamespace(config=config, method=method, function=partial(self.sol, tau=1.0))
        self.assertEqual(attention.regional_backend(pref, True), 'sol')
        self.assertIsNone(attention.regional_backend(pref, False))
        config['tau'] = True
        self.assertIsNone(attention.regional_backend(pref, True))
        config['tau'] = 1.0
        pref.function = partial(self.sol, tau=0.5)
        self.assertIsNone(attention.regional_backend(pref, True))


class ZeroBiasTests(unittest.TestCase):
    def setUp(self):
        self.q = torch.zeros(2, 2, 8, 4, dtype=torch.bfloat16)
        self.bias = self.q.new_zeros(8, 8)
        self.out = self.q.transpose(1, 2).flatten(2)
        self.record = {}
        self.preferred = SimpleNamespace(function=Mock(return_value=self.out))
        self.runtime = attention.RegionalKitchen()

    def run_attention(self, boost=True, zero=True):
        with patch('torch.cuda.is_current_stream_capturing', return_value=False):
            return self.runtime.attend(self.preferred, self.q, self.q, self.q, self.bias,
                                       boost, zero, self.record)

    def test_mask_layout_checked_before_conversion(self):
        @dataclass
        class Packed:
            attn_mask: torch.Tensor
            cta_k: int = 64

        mask = self.bias.expand(2, 2, 8, 8)
        packed = Packed(mask)
        ck = SimpleNamespace(prequantize_int8_attention=Mock(return_value=packed),
                             int8_attention_from_prequantized=Mock(return_value=self.q))
        with patch.dict(sys.modules, comfy_kitchen=ck):
            call = partial(attention._zero_attention, self.q, self.q, self.q, self.bias)
            self.assertTrue(torch.equal(call(), self.out))
            view = ck.int8_attention_from_prequantized.call_args.args[0].attn_mask
            self.assertEqual(view.stride(), (0, 0, 0, 0))
            self.assertEqual(mask.stride(), (0, 0, 8, 1))
            packed.cta_k = 128
            self.assertIsNone(call())
            packed.cta_k = 64
            packed.attn_mask = self.bias.clone().expand_as(mask)
            self.assertIsNone(call())
            ck.int8_attention_from_prequantized.assert_called_once()

    def test_nonzero_and_disabled_never_optimize(self):
        with patch.object(attention, '_zero_attention') as fast:
            self.run_attention(zero=False)
            self.run_attention(boost=False)
            fast.assert_not_called()

    def test_unsupported_layout_falls_back_and_fatal_errors_propagate(self):
        for error in (torch.OutOfMemoryError('test'), RuntimeError('CUDA error: test')):
            with patch.object(attention, '_zero_attention', side_effect=error):
                with self.assertRaises(type(error)):
                    self.run_attention()
        with patch.object(attention, '_zero_attention', side_effect=RuntimeError('unsupported layout')) as fast:
            self.assertIs(self.run_attention(), self.out)
            self.assertIs(self.run_attention(), self.out)
            fast.assert_called_once()

    def test_signed_zero_mismatch_disables_this_layout(self):
        with patch.object(attention, '_zero_attention', return_value=-self.out) as fast:
            self.assertIs(self.run_attention(), self.out)
            self.assertIs(self.run_attention(), self.out)
            fast.assert_called_once()
            self.assertNotIn('kitchen_zero_view_calls', self.record)

    def test_first_call_checks_the_reference_then_reuses_view(self):
        with patch.object(attention, '_zero_attention', return_value=self.out.clone()) as fast:
            self.run_attention()
            self.run_attention()
            self.assertEqual(fast.call_count, 2)
            self.preferred.function.assert_called_once()
            self.assertEqual(self.record, {'kitchen_int8_calls': 2, 'kitchen_zero_view_calls': 2})
