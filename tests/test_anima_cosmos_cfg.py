# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the CFG decision on CPU, independently of the optional GPU kernels."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
cfg = importlib.import_module(root.name + '.anima_boost_cfg')
boost = importlib.import_module(root.name + '.anima_boost')


class CosmosCFGTests(unittest.TestCase):
    def setUp(self):
        self.audit = {}
        self.cache = cfg.CosmosCFG(self.audit)
        self.x = torch.zeros(2, 2, 2, 3, 4, dtype=torch.bfloat16)
        self.x[:, 1] = 2  # The reference frame differs from the target.
        self.emb = torch.zeros(2, 1, 2048, dtype=self.x.dtype)
        self.offset = torch.zeros(2, 1, 6144, dtype=self.x.dtype)
        self.caption = torch.zeros(2, 8, 1024, dtype=self.x.dtype)
        self.options = {'cond_or_uncond': [1, 0]}
        self.compute = Mock(side_effect=lambda x, c: x.clone())
        self.native = Mock(return_value=self.x.clone())
        self.config = self.enterContext(patch.object(cfg, 'sdpa_configuration', return_value=()))
        matmul = SimpleNamespace(allow_bf16_reduced_precision_reduction=True)
        self.enterContext(patch.object(torch.backends.cuda, 'matmul', matmul))

    def apply(self, block=0, bundled=False, options=None):
        return self.cache.run(self.compute, self.native, block, self.x, self.emb, self.caption,
                              self.offset, self.options if options is None else options, bundled)

    def test_trial_returns_native_then_shares_both_frames(self):
        self.assertIs(self.apply(), self.native.return_value)
        shared = self.apply()
        self.assertEqual(self.audit, {'cosmos_cfg_verified': 1, 'cosmos_cfg_shared': 1})
        self.assertTrue(shared.is_contiguous())
        self.assertTrue(torch.equal(shared.view(torch.int16), self.x.view(torch.int16)))
        self.native.assert_called_once()
        self.assertEqual(self.compute.call_args.args[0].shape[:2], (1, 2))
        self.assertEqual(self.compute.call_args.args[1].shape[0], 1)
        self.apply(block=1)
        self.apply(bundled=True)
        self.config.return_value = (False,)
        self.apply()
        self.assertEqual(self.native.call_count, 4)

    def test_rejects_one_bit_mismatch_and_remembers_per_block(self):
        self.native.return_value.view(torch.int16)[1, 1, 0, 0, 0] = 1
        for _ in range(2):
            self.assertIs(self.apply(), self.native.return_value)
        self.compute.assert_called_once()
        self.assertEqual(self.native.call_count, 2)
        self.assertEqual(self.audit, {'cosmos_cfg_rejected': 1})

    def test_probe_oom_keeps_completed_native_result_and_disables_only_this_block(self):
        self.compute.side_effect = torch.OutOfMemoryError('probe')
        for _ in range(2):
            self.assertIs(self.apply(), self.native.return_value)
        self.compute.assert_called_once()
        self.assertEqual(self.native.call_count, 2)
        self.compute.side_effect = lambda x, c: x.clone()
        self.apply(block=1)
        self.assertEqual(self.audit, {'cosmos_cfg_probe_oom': 1, 'cosmos_cfg_verified': 1})

    def test_native_oom_and_unrelated_probe_errors_propagate(self):
        self.native.side_effect = torch.OutOfMemoryError('native')
        with self.assertRaisesRegex(torch.OutOfMemoryError, 'native'):
            self.apply()
        self.compute.assert_not_called()
        self.native.side_effect = None
        self.compute.side_effect = RuntimeError('unexpected failure')
        with self.assertRaisesRegex(RuntimeError, 'unexpected failure'):
            self.apply()
        self.assertEqual(self.cache.verified, {})

    def test_signed_zero_or_changed_image_forces_two_rows(self):
        self.apply()
        for tensor in (self.x, self.caption, self.emb, self.offset):
            with self.subTest(shape=tensor.shape):
                tensor[1].flatten()[0] = -0.
                self.apply(options={'cond_or_uncond': [0, 1]})
                self.assertIs(self.compute.call_args.args[0], self.x)
                self.assertIs(self.compute.call_args.args[1], self.caption)
                tensor[1].flatten()[0] = 0.
        self.assertEqual(self.audit, {'cosmos_cfg_verified': 1})

    def test_condition_and_view_live_for_exactly_one_forward(self):
        def call(transformer_options):
            self.apply(options=transformer_options)
            first = self.compute.call_args.args[1]
            self.apply(block=1, options=transformer_options)
            self.assertIs(first, self.compute.call_args.args[1])
            return first.shape[0]

        with patch.object(cfg, 'same_rows', wraps=cfg.same_rows) as compare:
            for value, batch in ((0, 1), (1, 2), (0, 1)):
                self.caption[1, 0, 0] = value
                self.assertEqual(boost._mark_diffusion_call(call, transformer_options=self.options), batch)
            self.assertEqual(compare.call_count, 3)
        self.assertEqual(self.options, {'cond_or_uncond': [1, 0]})

    def test_non_cfg_and_patched_attention_bypass_trial(self):
        for flags in ({'cond_or_uncond': [0, 0]}, {'rs_reference_frame': True},
                      {'optimized_attention_override': object()}):
            self.apply(options={**self.options, **flags})
            self.assertIs(self.compute.call_args.args[0], self.x)
        self.native.assert_not_called()
        self.assertEqual(self.cache.verified, {})
