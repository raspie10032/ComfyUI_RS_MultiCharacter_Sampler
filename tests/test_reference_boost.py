# SPDX-License-Identifier: GPL-3.0-only
"""Byte checks for reference routing, including the kernel-free path."""
from contextlib import nullcontext
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

root = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(root.parent), *sys.path]):
    spatial = importlib.import_module(root.name + '.reference_spatial')
    role = importlib.import_module(root.name + '.anima_role_engine')
    frame = importlib.import_module(root.name + '.anima_ref_frame')
    joint = importlib.import_module(root.name + '.native_reference')
    interaction = importlib.import_module(root.name + '.interaction')
    routing = importlib.import_module(root.name + '.routing')
    boost = importlib.import_module(root.name + '.universal_boost')


class ReferenceBoostTests(unittest.TestCase):
    def setUp(self):
        self.runtime = boost.Runtime(65536, None, region_device=torch.device('cpu'))
        self.g = torch.Generator().manual_seed(1146)

    def test_reject_broadcast_when_signed_zero_changes(self):
        q = torch.ones(1, 3, 1, 4)
        row = torch.ones(1, 3)
        called = []

        def attend(q, k, v, bias):
            called.append(len(bias))
            return torch.full((1, 3, 4), -0. if len(bias) == 1 else 0.)

        with patch.object(spatial, 'sdpa', attend):
            for _ in range(2):
                out = spatial.checked_reference_attention(q, q, q, row, self.runtime)
                self.assertFalse(out.view(torch.int32).any())
        self.assertEqual(called, [3, 1, 3])
        self.runtime.close()
        self.assertFalse(self.runtime.reference_layouts)

    def test_overlapping_regions_and_shared_style_match_dense_bytes(self):
        masks = torch.zeros(2, 4, 6)
        masks[0, 1:, :4] = masks[1, 1:, 2:] = 1
        groups = routing.token_groups(masks, 4, 6, boxes=True)
        q, k, v = torch.randn(3, 1, 72, 2, 8, generator=self.g, dtype=torch.bfloat16)
        pair = tuple(torch.randn(2, 1, 2, 6, 8, generator=self.g, dtype=q.dtype))
        strengths = (.8, 1.25)

        def evaluate(mask):
            yield frame.route_character_references(q, k, v, groups, 24, mask, (0, 1), strengths)
            for style in (None, (pair, .6)):
                yield role.regional_cached_attention(q[:, :24], k[:, :24], v[:, :24], groups,
                        mask, [pair, None], strengths, shared=style)

        for separation in (.2, .85, 0.):
            dense = interaction.protected_self_bias(groups, 24, q, separation, None)
            compact = spatial.compact_bias(groups, 24, 24, q, separation)
            expected = list(evaluate(dense))
            with patch.object(boost, 'regional_cache', return_value=self.runtime):
                for _ in range(2):
                    for src, dst in zip(expected, evaluate(compact), strict=True):
                        self.assertTrue(torch.equal(src.view(torch.uint8), dst.view(torch.uint8)))

    def test_native_plan_budget_exhaustion_never_drops_a_cell(self):
        q = torch.empty(1, 9, 8)
        plan = SimpleNamespace(state={}, reference_lengths=[2], pause_malloc_graph=nullcontext)
        calls = [(torch.arange(i + 1), torch.arange(i + 2)) for i in range(6)]
        self.runtime.budget = 32
        first = joint._cached_calls(plan, q, self.runtime, iter(calls))
        self.assertEqual(list(first), calls)
        self.assertIsNone(plan.state['reference_calls'][1])
        plan.state = {}
        self.runtime.budget = 4096
        built = joint._cached_calls(plan, q, self.runtime, iter(calls))
        self.assertIs(joint._cached_calls(plan, q, self.runtime, iter(())), built)
        plan.reference_lengths = [1, 1]
        self.assertIsNot(joint._cached_calls(plan, q, self.runtime, iter(calls)), built)

    def test_context_cache_keeps_signed_zero_distinct(self):
        spec = frame.ReferencePlan(None, 'unused', 1., 4.5, 'none', True)
        rt = frame.FrameRuntime(spec, torch.zeros(1, 16, 1, 8, 8), {})
        x = torch.zeros(1, 3, 2, dtype=torch.bfloat16)
        a = rt._context_id(x, True)
        self.assertEqual(a, rt._context_id(x.clone(), True))
        x[0, 0, 0] = -0.
        self.assertNotEqual(a, rt._context_id(x, True))
