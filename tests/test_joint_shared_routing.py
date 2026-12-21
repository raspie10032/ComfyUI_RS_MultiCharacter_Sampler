# SPDX-License-Identifier: GPL-3.0-only
"""CPU regressions for joint attention plans, background K/V and caption RoPE."""
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(root.parent), *sys.path]):
    flux = importlib.import_module(root.name + ".flux_engine")
    joint = importlib.import_module(root.name + ".joint_engine")
    gather = importlib.import_module(root.name + ".joint_gather")
    boost = importlib.import_module(root.name + ".universal_boost")


class JointSharedTests(unittest.TestCase):
    def assertBits(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))

    def test_batched_caption_rotations_match_each_caption_bitwise(self):
        generator = torch.Generator().manual_seed(57)
        for family, rotate, dim in (("FLUX3", flux.reset_flux3_positions, 128),
                                    ("MOSS", joint.moss_caption_positions, 64)):
            tables = {}
            for lengths in ([2, 3, 5], [3, 5, 2]):
                for shaped in (False, True):
                    for dtype in (torch.float32, torch.float16, torch.bfloat16):
                        with self.subTest(family=family, lengths=lengths, shaped=shaped, dtype=dtype):
                            # The same table must work for fresh Q and K, including strided inputs.
                            raw = torch.randn(2, 17, 3, dim, generator=generator, dtype=dtype)
                            x = raw.transpose(1, 2) if shaped else raw.flatten(2)
                            args = (x, 3, lengths, 7, shaped)
                            expected = rotate(*args)
                            options = (dict(tables=tables) if family == "FLUX3"
                                       else dict(table_cache=tables, batch=True))
                            actual = rotate(*args, **options)
                            self.assertBits(actual, expected)
                            key = (("flux3", x.device, tuple(lengths)) if family == "FLUX3"
                                   else ("moss_batched", (x.device, dim, tuple(lengths))))
                            self.assertIn(key, tables)

    def make_routing(self, family):
        masks = torch.tensor([[[1., 1., 0., 0.]]])
        cls = flux.FluxRouting if family == "FLUX2" else joint.JointRouting
        routing = cls(family, [], masks, {}, dict(cross_calls=0, self_calls=0), boxes=True)
        routing.state = dict(lengths=[2, 3], image_tokens=4, common=.3, gain=1.2, separation=.5,
                             groups=joint.token_groups(masks, 1, 4, boxes=True),
                             attention_plans={}, record=dict(joint_calls=0),
                             shared=boost.Runtime(65536, None))
        return routing

    @staticmethod
    def backend(native):
        module = SimpleNamespace(attention_pytorch=SimpleNamespace(__wrapped__=native))
        return patch.dict(sys.modules, {"comfy.ldm.modules.attention": module})

    def test_large_masks_cache_rows_only_and_restore_native_layout(self):
        for family in ("FLUX2", "Krea2", "MOSS"):
            for boxes in (False, True):
                with self.subTest(family=family, boxes=boxes):
                    routing = self.make_routing(family)
                    masks = torch.zeros(2, 8, 16)
                    masks[0, :, :10 if boxes else 8] = 1.
                    masks[1, :, 6 if boxes else 8:] = 1.
                    groups = joint.token_groups(masks, 8, 16, boxes=boxes)
                    state = routing.state
                    state['torch_regions'] = state.pop('shared')
                    state.update(lengths=[2, 3, 4], groups=groups, image_tokens=128)
                    x = torch.arange(137 * 64, dtype=torch.float32).reshape(1, 137, 64)
                    seen = []

                    def native(q, k, v, heads, mask=None, **kwargs):
                        if mask is not None:
                            self.assertTrue(mask.is_contiguous())
                            seen.append((mask.clone(), k.clone(), v.clone()))
                        return q

                    with (self.backend(native), boost.audit_universal_boost() as audit,
                          patch.object(joint, "MAX_CACHED_BIAS_BYTES", 32768)):
                        for index, budget in enumerate((0, 65536, 65536)):
                            seen.clear()
                            state['torch_regions'].budget = budget
                            routing.attention(native, x, x, x, 1, transformer_options={"block_index": index})
                            if index == 0:
                                self.assertFalse(state['attention_plans'])
                                self.assertTrue(seen)
                                expected = list(seen)
                            else:
                                self.assertEqual(len(expected), len(seen))
                                for actual, prior in zip(seen, expected):
                                    for a, b in zip(actual, prior):
                                        self.assertBits(a, b)
                                for _, _, bias, _ in state['attention_plans'][True][1]:
                                    if bias is not None:
                                        self.assertEqual(bias.stride(0), 0)
                        self.assertEqual(audit['joint_plan_hits'], 1)

    def test_row_verification_reuses_only_byte_identical_layouts(self):
        x = torch.zeros(1, 3, 8)
        bias = torch.zeros(1, 3).expand(3, -1)
        for case in ("match", "signed_zero", "unsupported"):
            with self.subTest(case=case), boost.audit_universal_boost() as audit:
                runtime = boost.Runtime(65536, None)
                layouts = []

                def attend(q, k, v, heads, mask=None, **kwargs):
                    layouts.append(mask.is_contiguous())
                    if not mask.is_contiguous():
                        if case == "unsupported":
                            raise RuntimeError("unsupported mask stride")
                        if case == "signed_zero":
                            return -q
                    return q

                for scale in (1., 1., .5):
                    actual = joint._checked_row_attention(runtime, attend, x, x, x, 1, bias, {"scale": scale})
                    self.assertBits(actual, x)
                self.assertEqual(layouts, [True, False, case != "match", True, False])
                self.assertEqual(audit['joint_row_hits'], int(case == "match"))
                self.assertEqual(audit['joint_row_rejected'], 0 if case == "match" else 2)
                runtime.close()
                self.assertFalse(runtime.joint_layouts)

    def test_external_flux_backend_cannot_corrupt_next_block_bias(self):
        routing = self.make_routing("FLUX2")
        x = torch.arange(72, dtype=torch.float32).reshape(1, 9, 8)
        seen = []

        def native(q, k, v, heads, mask=None, **kwargs):
            if mask is not None:
                seen.append(mask.clone())
            return q

        def mutating(q, k, v, heads, mask=None, **kwargs):
            native(q, k, v, heads, mask=mask)
            if mask is not None:
                mask.fill_(99.)
            return q

        with self.backend(native), boost.audit_universal_boost() as audit:
            for index, backend in enumerate((native, mutating, mutating, native)):
                routing.attention(backend, x, x, x, 1, transformer_options={"block_index": index})
        self.assertEqual(audit["joint_plan_hits"], 1)
        self.assertEqual(len(seen), 4)
        for mask in seen[1:]:
            self.assertBits(mask, seen[0])

    def test_background_kv_reuse_requires_identical_keys_and_no_gain(self):
        x = torch.arange(72, dtype=torch.float32).reshape(1, 9, 8)
        for family in ("FLUX2", "Krea2"):
            for case in ("original", "equal_copy", "gain"):
                with self.subTest(family=family, case=case):
                    routing = self.make_routing(family)
                    calls = list(routing.attention_calls(routing.state, x, True, 5, 0))
                    background = routing.state["groups"].background + 5
                    index = next(i for i, call in enumerate(calls) if torch.equal(call[0], background))
                    queries, keys, bias, gain = calls[index]
                    self.assertIs(keys, calls[0][1])
                    self.assertIsNone(gain)
                    if case == "equal_copy":
                        calls[index] = queries, keys.clone(), bias, None
                    elif case == "gain":
                        calls[index] = queries, keys, bias, x.new_full(keys.shape, 2.)
                    seen = []

                    def native(q, k, v, heads, **kwargs):
                        seen.append((k, v))
                        return q

                    # Emulate an eligible GPU packer declining the operation on CPU.
                    pack = Mock(return_value=None)
                    with (self.backend(native), patch.object(gather, "select", return_value=pack),
                          patch.object(routing, "attention_calls", return_value=calls),
                          boost.audit_universal_boost() as audit):
                        routing.attention(native, x, x + 1, x + 2, 1, transformer_options={"block_index": 0})
                    reuse = case == "original"
                    self.assertEqual(pack.call_count, len(calls) - int(reuse))
                    self.assertEqual(audit["background_kv_hits"], int(reuse))
                    k, v = seen[index]
                    self.assertEqual(k is seen[0][0], reuse)
                    self.assertEqual(v is seen[0][1], reuse)
                    self.assertBits(k, (x + 1).index_select(1, keys))
                    self.assertBits(v, (x + 2).index_select(1, keys) * (2 if case == "gain" else 1))


if __name__ == "__main__":
    unittest.main()
