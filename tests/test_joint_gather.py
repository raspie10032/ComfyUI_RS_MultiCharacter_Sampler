# SPDX-License-Identifier: GPL-3.0-only
"""CUDA parity and fail-closed tests for shared FLUX, MOSS and Krea regional gathers."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
gather = importlib.import_module(root.name + ".joint_gather")
boost = importlib.import_module(root.name + ".universal_boost")
portable = importlib.import_module(root.name + ".portable_cuda")


def reference(q, k, v, queries, keys, gain, axis):
    result = (q.index_select(axis, queries), k.index_select(axis, keys), v.index_select(axis, keys))
    if gain is not None:
        result[2].mul_(gain.reshape(-1, 1))
    return result


class JointGatherTests(unittest.TestCase):
    def assert_bytes(self, result, expected):
        for a, b in zip(result, expected, strict=True):
            self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))

    def test_no_gpu_runtime(self):
        t = torch.zeros((1, 4, 128), dtype=torch.float16)
        runtime = boost.Runtime(4096, None)
        self.assertIsNone(gather.select(runtime, t, t, t, 1))
        self.assertIsNone(gather.select(None, t, t, t, 1))
        self.assertIsNone(runtime.gather)

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "NVIDIA CUDA")
    @torch.inference_mode()
    def test_ptx_strided_gqa_and_alignment_changes(self):
        rng = torch.Generator(device="cuda").manual_seed(481)
        queries = torch.tensor([7, 5, 0, 7], device="cuda")
        keys = torch.tensor([2, 5, 3, 8, 10], device="cuda")
        with (patch.object(portable, "prefer_ptx", return_value=True),
              patch.object(gather, "_triton", side_effect=AssertionError("unexpected Triton call")) as triton):
            for dtype in (torch.float16, torch.bfloat16):
                if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
                    continue
                with self.subTest(dtype=dtype), boost.audit_universal_boost() as counts:
                    runtime = boost.Runtime(1024**2, torch.cuda.current_stream())
                    q = torch.randn((1, 8, 6, 128), generator=rng, device="cuda", dtype=dtype).transpose(1, 2)
                    k = torch.randn((1, 2, 11, 132), generator=rng, device="cuda", dtype=dtype)[..., :128]
                    values = torch.randn((1, 11, 136), generator=rng, device="cuda", dtype=dtype)
                    values[..., 1] = -0.
                    gain = torch.tensor([0., 1., -1., 0.13, 2.], device="cuda", dtype=dtype)
                    for offset in (0, 1, 0, 1):
                        # Broadcast V over heads. The second slice has identical
                        # strides but cannot be read with eight-byte vector loads.
                        v = values[..., offset:offset + 128].unsqueeze(1).expand_as(k)
                        pack = gather.select(runtime, q, k, v, 2)
                        for g in (gain, None):
                            self.assert_bytes(pack(queries, keys, g), reference(q, k, v, queries, keys, g, 2))
                        gain.mul_(0.75)
                    self.assertEqual(counts["gather_verified"], 4)
                    self.assertEqual(counts["joint_gathers_ptx"], 8)
            triton.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "NVIDIA CUDA")
    @torch.inference_mode()
    def test_ptx_on_import_or_late_launch_failure(self):
        q, k, v = torch.randn((3, 1, 9, 385), dtype=torch.float16, device="cuda")[..., :384].unbind()
        ids = torch.tensor([7, 5, 3, 0], device="cuda")
        expected = reference(q, k, v, ids, ids, None, 1)
        with patch.object(portable, "prefer_ptx", return_value=False):
            for late in (False, True):
                fake = Mock() if late else None
                if late:
                    fake.launch.side_effect = [expected, RuntimeError("Triton launch failed")]
                with (self.subTest(late=late), boost.audit_universal_boost() as counts,
                      patch.dict(sys.modules, {root.name + ".joint_gather_cuda": fake})):
                    runtime = boost.Runtime(1024**2, torch.cuda.current_stream())
                    pack = gather.select(runtime, q, k, v, 1)
                    for _ in range(3):
                        self.assert_bytes(pack(ids, ids, None), expected)
                    self.assertEqual(counts["gather_triton_unavailable"], 1)
                    self.assertEqual(counts["gather_verified"], 1 + int(late))
                    self.assertEqual(counts["joint_gathers_ptx"], 3 - int(late))

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "NVIDIA CUDA")
    @torch.inference_mode()
    def test_ptx_rows_beyond_grid_y_limit(self):
        ids = torch.arange(128, device="cuda")
        q = torch.randn((1, 1, 128, 128), device="cuda", dtype=torch.float16).expand(1, 512, 128, 128)
        k, v = torch.randn((2, 1, 1, 128, 128), device="cuda", dtype=torch.float16).unbind()
        ptx = importlib.import_module(root.name + ".joint_gather_ptx")
        self.assert_bytes(ptx.launch(q, k, v, ids, ids, None, 2), reference(q, k, v, ids, ids, None, 2))

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "NVIDIA CUDA")
    @torch.inference_mode()
    def test_ptx_gain_rounding_over_all_value_bits(self):
        ptx = importlib.import_module(root.name + ".joint_gather_ptx")
        ids = torch.arange(8, device="cuda")
        bits = torch.arange(65536, device="cuda", dtype=torch.int32).short()
        for dtype in (torch.float16, torch.bfloat16):
            if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
                continue
            with self.subTest(dtype=dtype):
                values = bits.view(dtype).expand(1, len(ids), -1)
                info = torch.finfo(dtype)
                gain = torch.tensor([0., -0., -1., 1., info.tiny, 1.23, info.max, torch.inf],
                                    device="cuda", dtype=dtype)
                args = (values, values, values, ids, ids, gain, 1)
                self.assert_bytes(ptx.launch(*args), reference(*args))

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "NVIDIA CUDA")
    @torch.inference_mode()
    def test_rejection_oom_and_budget(self):
        q, k, v = torch.ones((3, 1, 8, 128), dtype=torch.float16, device="cuda").unbind()
        ids = torch.tensor([3, 6], device="cuda")
        expected = reference(q, k, v, ids, ids, None, 1)
        for error in ("mismatch", "oom", "budget"):
            with self.subTest(error=error):
                runtime = boost.Runtime(1 if error == "budget" else 65536, torch.cuda.current_stream())
                broken = tuple(t.clone() for t in expected)
                broken[0].view(torch.uint8)[0, 0, 0] ^= 1
                runtime.gather = fn = Mock(return_value=broken)
                if error == "oom":
                    fn.side_effect = torch.cuda.OutOfMemoryError("simulated kernel allocation failure")
                pack = gather.select(runtime, q, k, v, 1)
                self.assert_bytes(pack(ids, ids, None), expected)
                if error == "oom":
                    fn.side_effect = None
                    fn.return_value = expected
                    self.assert_bytes(pack(ids, ids, None), expected)
                    self.assertEqual(fn.call_count, 2)
                    fn.side_effect = torch.cuda.OutOfMemoryError("after verification")
                    with self.assertRaises(torch.cuda.OutOfMemoryError):
                        pack(ids, ids, None)
                else:
                    self.assertIsNone(pack(ids, ids, None))
                    self.assertEqual(fn.call_count, int(error != "budget"))
        runtime = boost.Runtime(65536, torch.cuda.current_stream())
        runtime.gather = fn = Mock(return_value=expected)
        pack = gather.select(runtime, q, k, v, 1)
        self.assert_bytes(pack(ids, ids, None), expected)
        fn.side_effect = RuntimeError("launch failed after successful verification")
        self.assertIsNone(pack(ids, ids, None))
        self.assertIsNone(gather.select(runtime, q, k, v, 1))

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "NVIDIA CUDA")
    @torch.inference_mode()
    def test_reuse_reads_current_indices_values_and_gains(self):
        if torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("requires BF16 support")
        rng = torch.Generator(device="cuda").manual_seed(625)
        for dtype in (torch.float16, torch.bfloat16):
            for axis in (1, 2):
                with self.subTest(dtype=dtype, axis=axis), boost.audit_universal_boost() as counts:
                    runtime = boost.Runtime(8 * 1024**2, torch.cuda.current_stream())
                    if axis == 1:
                        q, k, v = torch.empty((1, 37, 3 * 384), device="cuda", dtype=dtype).chunk(3, -1)
                    else:
                        # GQA with non-contiguous rows and different head strides.
                        q, k, v = (torch.empty((1, 37, h, 128), device="cuda", dtype=dtype)
                                   .transpose(1, 2) for h in (12, 4, 4))
                    pack = gather.select(runtime, q, k, v, axis)
                    self.assertIsNotNone(pack)
                    for step in range(6):
                        for t in (q, k, v):
                            t.normal_(generator=rng)
                        v[..., 0] = -0.
                        ids = torch.randperm(37, generator=rng, device="cuda")
                        queries, keys = ids[:13], ids[14:]
                        gain = (None if step % 2 else torch.linspace(0., 2. + step, keys.numel(),
                                                                   dtype=dtype, device="cuda"))
                        expected = reference(q, k, v, queries, keys, gain, axis)
                        self.assert_bytes(pack(queries, keys, gain), expected)
                    self.assertEqual(counts["gather_verified"], 2)
                    self.assertEqual(counts["joint_gathers"], 6)
                    self.assertIsNone(pack(ids[:0], ids, None))
                    self.assertIsNone(pack(ids, ids.int(), None))
                    self.assertIsNone(pack(ids, ids, ids.float()))
                    self.assertIsNone(pack(ids, ids[::2], None))
                    with torch.cuda.stream(torch.cuda.Stream()):
                        self.assertIsNone(gather.select(runtime, q, k, v, axis))


if __name__ == "__main__":
    unittest.main()
