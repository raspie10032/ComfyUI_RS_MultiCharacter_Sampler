# SPDX-License-Identifier: GPL-3.0-only
"""Sampling-local console diagnostics, without requiring ComfyUI or CUDA."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
boost = importlib.import_module(root.name + '.anima_boost')
diag = importlib.import_module(root.name + '.anima_boost_log')


class BoostLogTests(unittest.TestCase):
    def setUp(self):
        self.options = {'wrappers': {'diffusion_model': {diag.COSMOS: [object()]}}}
        self.extra = {'model_options': {'transformer_options': self.options}}
        self.guider = SimpleNamespace(model_patcher=SimpleNamespace(get_free_memory=Mock()),
                                      inner_model=None, conds={})
        self.attention = SimpleNamespace(attention_pytorch=object(), REGISTERED_ATTENTION_FUNCTIONS={})
        self.core = SimpleNamespace(optimized_attention=self.attention.attention_pytorch)
        self.enterContext(patch.dict(sys.modules, {
            'comfy.ldm.cosmos': SimpleNamespace(predict2=self.core),
            'comfy.ldm.modules': SimpleNamespace(attention=self.attention),
            'comfy.patcher_extension': SimpleNamespace(CallbacksMP=object()),
        }))

    def sample(self, executor):
        return boost._sample_boost(executor, self.guider, range(2), self.extra, None, None, device_label='SM89')

    def test_early_guard_still_logs_once_and_preserves_existing_kernel_counter(self):
        original = self.options[boost.COUNT_BLACKWELL] = Mock()
        self.options['cond_or_uncond'] = [0, 1]

        def block(transformer_options):
            transformer_options[diag.SAMPLE_LOG].blocks += 1
            transformer_options[boost.COUNT_BLACKWELL]('ada_ffn_up', 6144)
            return 17

        def run(*args):
            return boost._mark_diffusion_call(block, transformer_options=self.options)

        with self.assertLogs(boost.log, 'INFO') as captured:
            for _ in range(2):
                self.assertEqual(self.sample(run), 17)
                self.assertNotIn(diag.SAMPLE_LOG, self.options)
                self.assertIs(self.options[boost.COUNT_BLACKWELL], original)
        self.assertEqual(original.call_count, 2)
        self.assertEqual(len(captured.records), 2)
        for record in captured.records:
            msg = record.getMessage()
            self.assertIn('[RS Anima Boost] SM89 BF16 | default_attn=pytorch', msg)
            self.assertIn('CFG 0/1 shared, 0 verified (single step) | batch=paired', msg)
            self.assertIn('FFN(up/down)=1/0', msg)

    def test_cancellation_propagates_and_cleans_up_without_success_log(self):
        with self.assertNoLogs(boost.log, 'INFO'), patch.object(boost.log, 'isEnabledFor', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                self.sample(Mock(side_effect=RuntimeError('interrupted')))
        self.assertNotIn(diag.SAMPLE_LOG, self.options)

    def test_disabled_info_does_not_instrument_sampling(self):
        with patch.object(boost.log, 'isEnabledFor', return_value=False), patch.object(boost, 'SampleLog') as report:
            self.assertEqual(self.sample(lambda *_: len(self.options)), 1)
            report.assert_not_called()

    def test_audit_is_per_call_even_if_the_rs_sampler_reuses_its_counters(self):
        audit = dict(cosmos_cfg_shared=20, cosmos_cfg_verified=3, cosmos_cfg_rejected=2, text_kv_hits=55)
        report = diag.SampleLog(self.options)
        self.assertIs(report.observe(audit), audit)
        report.forward({'cond_or_uncond': [1, 0]})
        report.blocks = 4
        audit.update(cosmos_cfg_shared=22, cosmos_cfg_verified=4, cosmos_cfg_lora_changed=1, text_kv_hits=61)
        report.kernel('ffn_up_runtime', 6144)
        report.kernel('ffn_down', 6144)
        report.reserved = 2**20
        line = report.summary()
        self.assertIn('CFG 2/4 shared, 1 verified (LoRA changed=1)', line)
        self.assertIn('FFN(up/down)=1/1 KV=6 hits (1.0 MiB reserved)', line)
        self.assertNotIn('verification failed', line)

    def test_split_batches_and_override_are_independent_of_the_default_backend(self):
        report = diag.SampleLog(self.options)
        self.options[diag.SAMPLE_LOG] = report
        report.blocks = 2
        for flag in (0, 1):
            report.forward({'cond_or_uncond': [flag], 'optimized_attention_override': object()})
            self.assertFalse(diag.cfg_skip(self.options, 'no two-row CFG pair'))
        self.assertIn('(attention override, no two-row CFG pair) | batch=split', report.summary())
        self.assertEqual(diag.attention_label(self.core, self.attention), 'pytorch')
        self.core.optimized_attention = object()
        self.assertEqual(diag.attention_label(self.core, self.attention), 'other')
        self.attention.REGISTERED_ATTENTION_FUNCTIONS['sage'] = self.core.optimized_attention
        self.assertEqual(diag.attention_label(self.core, self.attention), 'sage')

    def test_two_row_verification_is_separate_from_cfg_sharing_and_kv_hits(self):
        report = diag.SampleLog(self.options)
        report.forward({'cond_or_uncond': [1, 0]})
        report.blocks = 560
        audit = report.observe(None)
        audit.update(cosmos_cfg_shared=114, cosmos_cfg_verified=6, cosmos_cfg_rejected=22,
                     cosmos_cfg_paired=418, cosmos_cfg_paired_verified=22,
                     text_kv_hits=1108, text_kv_lora_hits=1108)
        summary = report.summary()
        self.assertIn('CFG 114/560 shared, 6 verified (verification failed=22)', summary)
        self.assertIn('two-row Boost=418 calls, 22 verified', summary)
        self.assertIn('KV=1108 hits', summary)
        self.assertIn('LoRA_KV=1108', summary)
        report.observe(audit)
        audit['text_kv_lora_skips'] = 1
        self.assertNotIn('two-row Boost', report.summary())
        self.assertIn('LoRA cache bypassed', report.summary())

    def test_single_condition_and_no_cosmos_do_not_report_a_failed_check(self):
        for options, reason in ((self.options, 'one condition only'), ({}, 'no Cosmos')):
            report = diag.SampleLog(options)
            self.assertIn('no Boost blocks reached', report.summary())
            report.forward({'cond_or_uncond': [0]})
            report.blocks = 1
            self.assertIn(f'CFG n/a ({reason}) | batch=pos', report.summary())
