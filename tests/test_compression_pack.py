# SPDX-License-Identifier: GPL-3.0-only
from hashlib import sha256
import importlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors import safe_open
from safetensors.torch import save_file
import torch


PACKAGE = (Path(__file__).resolve().parents[1] / "compression")
PKG = PACKAGE.parent.name + ".compression"
with patch.object(sys, "path", [str(PACKAGE.parent.parent), *sys.path]):
    packer = importlib.import_module(f"{PKG}.pack")
pack = packer.pack


def raw(tensor):
    return tensor.reshape(-1).view(torch.uint8).numpy().tobytes()


def matrices(keys, dtype):
    # Deliberately include arbitrary NaNs, signed zeroes and independent order.
    generator = torch.Generator().manual_seed(122)
    return {key: torch.randint(256, (16, 16 * dtype.itemsize), generator=generator,
                               dtype=torch.uint8).view(dtype) for key in reversed(keys)}


class PackTest(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.src = Path(root.name) / "원본.safetensors"
        self.dst = Path(root.name) / ("copy" + packer.SUFFIX)

    def round_trip(self, weights, expected, codec, grouping):
        metadata = {"hello": '한글 "test"'}
        weights["ignored.bias"] = torch.tensor(-0.0)
        weights["empty"] = torch.empty(0)
        save_file(weights, self.src, metadata=metadata)
        calls = []
        size = pack(self.src, self.dst, progress=lambda i, n: calls.append((i, n)))
        self.assertEqual(size, self.dst.stat().st_size)
        self.assertEqual(calls, [(i + 1, len(expected)) for i in range(len(expected))])
        with self.dst.open("rb") as file:
            header_size, = struct.unpack("<Q", file.read(8))
            self.assertEqual((8 + header_size) % 16, 0)
        with safe_open(self.dst, framework="pt", device="cpu") as packed:
            m = json.loads(packed.metadata()[packer.FORMAT])
            self.assertEqual(m["codec"], codec)
            self.assertEqual(m["grouping"], grouping)
            self.assertEqual(m["original_metadata"], metadata)
            self.assertEqual(m["source"], self.src.name)
            self.assertEqual(m["source_bytes"], self.src.stat().st_size)
            self.assertEqual([(b["name"], b["members"]) for b in m["blocks"]], expected)
            for i, block in enumerate(m["blocks"]):
                self.assertEqual(block["payload"], f"__rs_packed__.{i}")
                stored = packed.get_tensor(block["payload"])
                self.assertEqual(stored.numel() % 16, 0)
                payload = stored[:block["size"]]
                self.assertEqual(block["sha256"], sha256(raw(payload)).hexdigest())
                decoded = packer.decode_cpu(codec, payload, block["layout"], block["nwords"])
                self.assertEqual(raw(decoded), b"".join(raw(weights[k]) for k in block["members"]))
            self.assertEqual(set(m["selected"]), {k for _, keys in expected for k in keys})
            rest = weights.keys() - m["selected"].keys()
            self.assertEqual(set(m["rs_rest_sha256"]), rest)
            for key in rest:
                self.assertEqual(raw(packed.get_tensor(key)), raw(weights[key]))
                self.assertEqual(m["rs_rest_sha256"][key], sha256(raw(weights[key])).hexdigest())

    def test_moss_numeric_order_and_unfused_projections(self):
        expected = [(f"layers.{i}", [f"layers.{i}.proj.{n}.weight" for n in
                                    ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")])
                    for i in range(11)]
        weights = matrices([k for _, keys in expected for k in keys], torch.float16)
        self.round_trip(weights, expected, "fp16-planes-flat", "0")

    def test_anima_cross_kv_and_text_passthrough(self):
        prefix = "model.diffusion_model.blocks.0."
        selected = [prefix + k + ".weight" for k in
                    ("self_attn.q_proj", "self_attn.output_proj", "cross_attn.q_proj",
                     "cross_attn.output_proj", "mlp.layer1", "adaln_modulation_self_attn.2")]
        weights = matrices(selected + [prefix + "cross_attn.k_proj.weight",
                                        prefix + "cross_attn.v_proj.weight",
                                        "model.diffusion_model.llm_adapter.blocks.0.self_attn.q_proj.weight"],
                           torch.bfloat16)
        self.round_trip(weights, [("blocks.0", selected)], "planes-flat", "0")

    def test_krea_scaled_fp8(self):
        attn = [f"blocks.0.attn.{k}.weight" for k in ("wq", "wk", "wv", "gate", "wo")]
        mlp = [f"blocks.0.mlp.{k}" for k in ("gate", "up", "down")]
        weights = matrices(attn + [k + ".weight" for k in mlp], torch.float8_e4m3fn)
        for key in list(weights):
            base = key.removesuffix(".weight")
            weights[base + ".weight_scale"] = torch.tensor(1.0)
            weights[base + ".comfy_quant"] = torch.tensor(list(b'{"format":"float8_e4m3fn"}'), dtype=torch.uint8)
        self.round_trip(weights, [("blocks.0.attn", attn)] + [(k, [k + ".weight"]) for k in mlp],
                        "fp8-pairs", "linear")

    def test_unsupported_or_reserved(self):
        for key in ("not_a_model", "__rs_packed__.0"):
            save_file({key: torch.zeros(256)}, self.src)
            with self.assertRaises(ValueError):
                pack(self.src, self.dst)
            self.assertEqual(list(self.src.parent.iterdir()), [self.src])

    def test_fitq_does_not_silently_stream_only_modulation(self):
        save_file({
            "blocks.0.self_attn.q_proj.weight": torch.zeros((16, 16), dtype=torch.int32),
            "blocks.0.adaln_modulation_self_attn.2.weight": torch.ones((16, 16), dtype=torch.bfloat16),
        }, self.src)
        with self.assertRaisesRegex(ValueError, "Integer-packed weights"):
            pack(self.src, self.dst)
        self.assertFalse(self.dst.exists())

    @staticmethod
    def grouped(fmt="asym_w4a8_int8", **config):
        prefix = "blocks.0.attn.qkv_proj."
        tag = json.dumps({"format": fmt, **config}).encode()
        width = 192 if fmt == "w6a8_int8" else 128
        return {
            prefix + "weight": torch.arange(16 * width).to(torch.int8).view(16, width),
            prefix + "weight_s_rel": torch.full((16, 16), 99, dtype=torch.uint8).view(torch.float8_e4m3fn),
            prefix + "weight_s_channel": torch.ones(16),
            prefix + "comfy_quant": torch.tensor(list(tag), dtype=torch.uint8),
            "video_patch_proj.weight": torch.ones(16, 16),
            "condition_proj.weight": torch.ones(16, 16),
        }

    def test_h3_group_scale_order(self):
        weights = self.grouped()
        projection = "blocks.0.attn.qkv_proj."
        weights[projection + "weight_codebook"] = torch.arange(16).float()
        weights.update({k.replace("attn.qkv_proj", "mlp.fc1"): t.clone()
                        for k, t in self.grouped("w6a8_int8").items() if k.startswith(projection)})
        # ComfyUI also uses U8 containers for the same FP8 bit patterns.
        scale = "blocks.0.mlp.fc1.weight_s_rel"
        weights[scale] = weights[scale].view(torch.uint8)
        keys = [projection + "weight", "blocks.0.mlp.fc1.weight", projection + "weight_s_rel", scale]
        self.round_trip(weights, [("blocks.0", keys)], "int8-scales4", "0")
        archive = importlib.import_module(f"{PKG}.archive").Archive(self.dst)
        self.addCleanup(archive.close)
        state = archive.state()
        for key in keys:
            self.assertEqual(state[key].stride(), (0, 0))
            self.assertEqual(state[key].dtype, weights[key].dtype)

    def test_bad_native_integer_metadata_rejected_before_encoding(self):
        prefix = "blocks.0.attn.qkv_proj."
        cases = [
            self.grouped("unknown"), self.grouped(group_size=0), self.grouped(group_size=True),
            {**self.grouped("int8_tensorwise"), prefix + "weight_scale": torch.ones(16)},
            {**self.grouped("convrot_w4a4"), prefix + "weight_scale": torch.ones(16)},
            self.grouped(params={"group_size": 32}), self.grouped(convrot_groupsize=512),
            {**self.grouped(), "audio_patch_proj.weight": torch.ones(8, 8)},
            {**self.grouped("w6a8_int8"), prefix + "weight": torch.zeros(16, 128, dtype=torch.int8)},
            {**self.grouped(), prefix + "weight_s_rel": torch.ones(16, 32)},
            {**self.grouped(), prefix + "weight_s_channel": torch.ones(16, 1)},
            {**self.grouped(), prefix + "weight_codebook": torch.ones(256)},
            {**self.grouped(), prefix + "comfy_quant": torch.ones(3, dtype=torch.uint8)},
            {**self.grouped(), prefix + "comfy_quant": torch.tensor(list(b'[]'), dtype=torch.uint8)},
        ]
        for suffix in ("weight_s_channel", "weight_s_rel", "comfy_quant"):
            cases.append({k: v for k, v in self.grouped().items() if not k.endswith(suffix)})
        for i, case in enumerate(cases):
            with self.subTest(case=i), patch.object(packer, "encode", side_effect=AssertionError):
                save_file(case, self.src)
                with self.assertRaises(ValueError):
                    pack(self.src, self.dst)
                self.assertFalse(self.dst.exists())

    def test_integer_vectors_do_not_fall_back_to_bf16(self):
        save_file({"layers.0.proj.qkv.weight": torch.zeros(256, dtype=torch.int8),
                   "layers.0.proj.o.weight": torch.zeros(16, 16, dtype=torch.bfloat16)}, self.src)
        with self.assertRaisesRegex(ValueError, "Integer-packed weights"):
            pack(self.src, self.dst)
        self.assertFalse(self.dst.exists())

    def test_non_integral_weight_boundary_rejected(self):
        save_file(self.grouped(), self.src)
        pack(self.src, self.dst)
        initial = self.dst.read_bytes()
        # The reserved header has trailing spaces. Keep payload offsets intact.
        size, = struct.unpack("<Q", initial[:8])
        header = json.loads(initial[8:8 + size])
        doc = json.loads(header["__metadata__"][packer.FORMAT])
        block = doc["blocks"][0]
        block["weight_bytes"] = float(block["weight_bytes"])
        encoded = packer._serialize(header, doc)
        self.assertLessEqual(len(encoded), size)
        self.dst.write_bytes(initial[:8] + encoded.ljust(size, b" ") + initial[8 + size:])
        with self.assertRaisesRegex(ValueError, "Invalid split"):
            importlib.import_module(f"{PKG}.archive").Archive(self.dst)

    def test_moss_int8_row_scales(self):
        prefix = "layers.0.proj.qkv."
        weights = {
            prefix + "weight": torch.zeros(16, 256, dtype=torch.int8),
            prefix + "weight_scale": torch.ones(16, 1),
            prefix + "comfy_quant": torch.tensor(list(b'{"format":"int8_tensorwise"}'), dtype=torch.uint8),
        }
        self.round_trip(weights, [("layers.0", [prefix + "weight"])], "int8-escape", "0")

    def test_bad_decode_aborts_and_cleans_partial(self):
        save_file(matrices(["layers.0.proj.qkv.weight"], torch.float16), self.src)
        with patch.object(packer, "decode_cpu", return_value=torch.zeros(512, dtype=torch.uint8)):
            with self.assertRaisesRegex(ValueError, "verification failed"):
                pack(self.src, self.dst)
        self.assertEqual(list(self.src.parent.iterdir()), [self.src])

    def test_changed_source_is_not_published(self):
        save_file(matrices(["layers.0.proj.qkv.weight"], torch.float16), self.src)

        def mutate(*_):
            with self.src.open("ab") as f:
                f.write(b"changed")

        with self.assertRaisesRegex(ValueError, "Source changed"):
            pack(self.src, self.dst, progress=mutate)
        self.assertEqual(list(self.src.parent.iterdir()), [self.src])

    def test_cancellation_removes_partial(self):
        save_file(matrices(["layers.0.proj.qkv.weight"], torch.float16), self.src)

        def cancel(*_):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            pack(self.src, self.dst, progress=cancel)
        self.assertEqual(list(self.src.parent.iterdir()), [self.src])

    def test_publication_cannot_replace_racing_output(self):
        save_file(matrices(["layers.0.proj.qkv.weight"], torch.float16), self.src)
        with self.assertRaises(FileExistsError):
            pack(self.src, self.dst, progress=lambda *_: self.dst.write_bytes(b"other process"))
        self.assertEqual(self.dst.read_bytes(), b"other process")
        with self.assertRaises(FileExistsError):
            pack(self.src, self.dst)
        self.assertEqual(set(self.src.parent.iterdir()), {self.src, self.dst})

    def test_dangling_symlink_is_not_followed(self):
        save_file(matrices(["layers.0.proj.qkv.weight"], torch.float16), self.src)
        try:
            self.dst.symlink_to(self.src.parent / "missing")
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            self.skipTest("Windows requires symlink privileges")
        with self.assertRaises(FileExistsError):
            pack(self.src, self.dst)
        self.assertTrue(self.dst.is_symlink())
        self.assertFalse(self.dst.exists())
