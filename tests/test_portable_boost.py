# SPDX-License-Identifier: GPL-3.0-only
"""Portable and tuned GPU routes share an ABI only for certain operations."""
import ctypes
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
ptx = importlib.import_module(root.name + ".portable_cuda")
boost = importlib.import_module(root.name + ".anima_boost")
cuda = importlib.import_module(root.name + ".anima_boost_cuda")
text = importlib.import_module(root.name + ".anima_boost_blackwell")
routing = importlib.import_module(root.name + ".routing")
interaction = importlib.import_module(root.name + ".interaction")


class PortableBundleTests(unittest.TestCase):
    def test_tuned_and_mixed_routes(self):
        with patch.object(ptx, "_FORCE", False):
            for number in ("80", "87", "90", "100", "121", "150"):
                self.assertTrue(ptx.use_ptx(number))
                self.assertTrue(ptx.use_ptx(number, anima=True, name="adaln"))
            for number in ("89", "120"):
                self.assertFalse(ptx.use_ptx(number))
                self.assertFalse(ptx.use_ptx(number, anima=True, name="attention-full"))
            self.assertTrue(ptx.use_ptx("86"))
            for name in ("text-tile-flags-32", "text-attention-masked", "attention-staged-padded"):
                self.assertTrue(ptx.use_ptx("86", anima=True, name=name))
            for name in ("adaln", "attention-full", "attention-tail", "projection-ffn_up-0-0"):
                self.assertFalse(ptx.use_ptx("86", anima=True, name=name))
        with patch.object(ptx, "_FORCE", True):
            self.assertTrue(ptx.use_ptx("120"))
            self.assertTrue(ptx.use_ptx("89", anima=True, name="adaln"))

    def test_bundle_targets_and_launch_metadata(self):
        expected = {"anima/adaln", "anima/text-tile-flags-32", "krea/norm", "krea/pointwise",
                    "moss/adaln", "moss/masked", "moss/qkv", "moss/qkv-captions"}
        for name in ("attention-staged-padded", "attention-full", "attention-tail", "text-attention-masked"):
            expected.update(("anima/" + name, "anima/" + name + "-mma8"))
        expected.update(f"anima/projection-{op}-{rank}-{tail}"
                        for op in ("linear", "ffn_up", "ffn_down") for rank in range(3) for tail in range(2))
        with ZipFile(ptx.BUNDLE) as bundle:
            self.assertEqual(set(json.loads(bundle.read("manifest.json"))), expected)
            self.assertIsNone(bundle.testzip())
        for name in expected:
            data, launch = ptx.image(name)
            self.assertIn(b".version 8.7", data)
            self.assertNotIn("tensor_maps", launch)
            if launch:
                self.assertIn((".entry " + launch["symbol"] + "(").encode(), data)
                self.assertEqual(launch["threads"] % 32, 0)

    def test_missing_or_invalid_image_does_not_poison_cache(self):
        self.addCleanup(ptx.image.cache_clear)
        for data in (None, b"bad zip"):
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "missing.zip"
                if data:
                    path.write_bytes(data)
                ptx.image.cache_clear()
                with patch.object(ptx, "BUNDLE", path), self.assertRaises(RuntimeError):
                    ptx.image("anima/adaln")
                self.assertTrue(ptx.image("anima/adaln")[0])

    def test_projection_rejects_negative_views_and_foreign_buffers(self):
        x = torch.zeros((1, 128, 4), dtype=torch.bfloat16)
        weight = x.new_zeros((256, 4))
        for w in (torch._neg_view(weight), weight.to("meta")):
            with self.assertRaisesRegex(RuntimeError, "one device"):
                cuda.project(x, w, kind="qkv", capability=(8, 0))

    def test_driver_rejection_keeps_sm86_base_image(self):
        def reject_ptx(module, image):
            if ctypes.string_at(image, 4) == b"\x7fELF":
                return 0
            return 222

        driver = type("Driver", (), {"cuModuleLoadData": staticmethod(reject_ptx)})
        with patch.object(ptx, "_FORCE", False):
            with self.assertRaisesRegex(RuntimeError, "222"):
                with cuda._load_module(driver, "86", "attention-staged-padded"):
                    self.fail("Unsupported PTX was accepted")
            for name in ("attention-full", "adaln"):
                with cuda._load_module(driver, "86", name) as module:
                    self.assertIsInstance(module, ctypes.c_void_p)


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip
                     and torch.cuda.get_device_capability()[0] >= 8 and ptx.prefer_ptx(),
                     "run separately with RS_BOOST_PORTABLE=1 on BF16 CUDA")
class PortableAttentionTests(unittest.TestCase):
    @torch.inference_mode()
    def test_tie_then_dense_and_negative_views(self):
        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=device).manual_seed(5347)
        rng = torch.cuda.get_rng_state(device)
        text.resolve_mma_tie.cache_clear()
        audit = dict(attention_calls=0, staged_attention_calls=0)
        region = boost.RegionalAttentionBoost(device, audit)
        n = 1536
        groups = list(torch.arange(n, device=device).chunk(2))
        bias = torch.zeros((1, 1024), device=device, dtype=torch.bfloat16)
        q, k, v = torch.zeros((3, 1, n, 16, 128), device=device, dtype=torch.bfloat16).unbind()
        mask = interaction.protected_self_bias(groups, n, q, .81)
        for i in range(3):
            if i:
                for tensor in (q, k, v, bias):
                    tensor.normal_(generator=gen)
            current = torch._neg_view(v) if i == 2 else v
            out = region.attend(q, k, current, groups, .81, None, {})
            if i == 2:
                self.assertIsNone(out)
            else:
                self.assertIsNotNone(out)
                self.assertTrue(text._same(out, routing.sdpa(q, k, current, mask)))
            args = (q[:, :128], k[:, :1024], current[:, :1024], bias)
            self.assertTrue(text._same(region.text_attention.attend(*args), routing.sdpa(*args)))
        self.assertEqual(audit["text_masked_calls"], 2)
        self.assertEqual(audit["attention_calls"], 2)
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state(device)))
