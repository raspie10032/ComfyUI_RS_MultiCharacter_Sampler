# SPDX-License-Identifier: GPL-3.0-only
"""Check regional CUDA graph replays against uncached cross-attention."""
import importlib
from pathlib import Path
import sys
import unittest

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
graph = importlib.import_module(root.name + ".regional_graph")
routing = importlib.import_module(root.name + ".routing")
boost = importlib.import_module(root.name + ".universal_boost")

LENGTHS = (16, 24, 32)
SCHEDULE = ((1., 1.), (0., 1.5), (.37, 1.1234567), (1., 1.), (0., 3.), (.37, 1.1234567))


def groups_for(boxes, device):
    masks = torch.zeros(2, 8, 8)
    if boxes:
        # Include both a shared cell and a common-only background.
        masks[0, :, :5] = 1
        masks[1, :, 3:7] = 1
    else:
        masks[0, :, :4] = 1
        masks[1, :, 4:] = 1
    return routing.token_groups(masks, 8, 8, device, boxes=boxes)


class RegionalGraphTests(unittest.TestCase):
    def test_plan_skips_common_and_preserves_cell_membership(self):
        for boxes in (False, True):
            groups = groups_for(boxes, "cpu")
            plan = graph._plan(groups, LENGTHS)
            left, right = (16, 40), (40, 72)
            columns = ([(left,)] * 3 + [(left, right)] * 2 + [(right,)] * 2 + [()]
                       if boxes else [(left,)] * 4 + [(right,)] * 4)
            covered = []
            for slices, ids in plan:
                for token in ids.tolist():
                    self.assertEqual(slices, columns[token % 8])
                    covered.append(token)
            self.assertEqual(sorted(covered), list(range(64)))

    def assert_bits(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))

    @torch.inference_mode()
    def check_steps(self, device, dtype, boxes, direct=False):
        groups = groups_for(boxes, device)
        kinds = (1, 0) if boxes else (0, 1)
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        cache = boost.Runtime(64 * 1024**2, stream)
        rng = torch.Generator(device=device).manual_seed(3207)
        tensors = tuple(torch.empty(2, n, 2, 64, dtype=dtype, device=device)
                        for n in (64, sum(LENGTHS), sum(LENGTHS)))
        entry = previous = None
        with boost.audit_universal_boost() as audit:
            for step, (prior, gain) in enumerate(SCHEDULE):
                # Reuse the same storage with fresh Q/K/V, as in an inference loop.
                for tensor in tensors:
                    tensor.normal_(generator=rng)
                before = [t.clone() for t in tensors]
                expected = routing.route_cross(*tensors, groups, LENGTHS, kinds,
                                               weights=(prior, 1.), character_gain=gain)
                if direct:
                    if entry is None:
                        entry = graph._Cross(tensors, groups, LENGTHS, kinds, prior, gain, stream)
                    actual = entry.replay(tensors, prior, gain)
                else:
                    token = boost._live.set(cache)
                    try:
                        actual = graph.regional_cross(*tensors, groups, LENGTHS, kinds, prior, gain)
                    finally:
                        boost._live.reset(token)
                with self.subTest(step=step, prior=prior, gain=gain):
                    self.assert_bits(actual, expected)
                    for tensor, saved in zip(tensors, before):
                        self.assert_bits(tensor, saved)
                    if previous is not None:
                        self.assert_bits(*previous)
                previous = actual, expected
        if stream is None:
            self.assertFalse(cache.graphs)
        elif not direct:
            # A native fallback also returns correct bytes, but never tests replay.
            self.assertEqual(audit["graph_captures"], 1, audit)
            self.assertEqual(audit["graph_replays"], len(SCHEDULE) - 2, audit)
        cache.close()

    def test_cpu_fallback_with_active_runtime(self):
        for boxes in (False, True):
            with self.subTest(boxes=boxes):
                self.check_steps(torch.device("cpu"), torch.float32, boxes)

    @unittest.skipUnless(torch.version.cuda and torch.cuda.is_available(), "requires CUDA")
    def test_cuda_replay_and_dispatch(self):
        device = torch.device("cuda", torch.cuda.current_device())
        for dtype in (torch.float16, torch.bfloat16):
            for boxes in (False, True):
                for direct in (True, False):
                    with self.subTest(dtype=dtype, boxes=boxes, direct=direct):
                        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                            self.skipTest("requires CUDA BF16")
                        if not direct and not torch.backends.cuda.mem_efficient_sdp_enabled():
                            self.skipTest("regional graph dispatch requires efficient SDPA")
                        self.check_steps(device, dtype, boxes, direct)


if __name__ == "__main__":
    unittest.main()
