# SPDX-License-Identifier: GPL-3.0-only
"""CPU checks for direct streaming of native integer and BF16 safetensors."""

import importlib
from itertools import cycle
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from safetensors.torch import save_file
import torch


PACKAGE = (Path(__file__).resolve().parents[1] / "compression")
PKG = PACKAGE.parent.name + ".compression"
with patch.object(sys, "path", [str(PACKAGE.parent.parent), *sys.path]):
    native = importlib.import_module(f"{PKG}.native_archive")
    Stream = importlib.import_module(f"{PKG}.stream").Stream


def tag(fmt):
    return torch.tensor(list(('{"format":"' + fmt + '"}').encode()), dtype=torch.uint8)


class NativeArchiveTest(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.src = Path(root.name) / "원본.safetensors"
        self.prefix = "layers.0.proj.qkv."
        self.weights = {
            self.prefix + "weight": torch.arange(512).to(torch.int8).view(2, 256),
            self.prefix + "weight_scale": torch.ones(2),
            self.prefix + "comfy_quant": tag("int8_tensorwise"),
        }

    def load(self):
        save_file(self.weights, self.src, metadata={"original": "메타데이터"})
        archive = native.NativeIntegerArchive(self.src)
        self.addCleanup(archive.close)
        return archive

    def test_int8_state_and_direct_upload_plan(self):
        archive = self.load()
        self.assertEqual(archive.codec, "int8-escape")
        self.assertEqual(archive.blocks[0]["layout"], [])
        self.assertEqual(archive.metadata, {"original": "메타데이터"})
        self.assertIsNone(archive.hashes)
        state = archive.state()
        self.assertEqual(state.keys(), self.weights.keys())
        for key in archive.rest:
            self.assertTrue(torch.equal(state[key], self.weights[key]))
        weight = self.prefix + "weight"
        self.assertEqual(state[weight].stride(), (0, 0))
        self.assertEqual(state[weight].untyped_storage().nbytes(), 1)
        self.assertEqual(state[weight].dtype, torch.int8)
        stream = Stream(archive, pipeline=True)
        self.assertEqual(stream._direct, {0})
        self.assertEqual(stream.scratch_bytes, 512)
        out = torch.empty(512, dtype=torch.uint8)
        archive.read_into(0, out)
        self.assertTrue(torch.equal(out.view(torch.int8), self.weights[weight].flatten()))
        self.assertEqual(list(self.src.parent.iterdir()), [self.src])

    def test_bf16_krea_execution_order_bytes_and_direct_transfer(self):
        prefix = "model.diffusion_model.blocks.0."
        keys = [prefix + name + ".weight" for name in (
            "attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down")]
        # Include NaN bits and non-streamed weights between the selected tensors.
        values = torch.arange(256, dtype=torch.int16) + 0x7f00
        weights = {key: values.roll(i).view(torch.bfloat16).reshape(16, 16) for i, key in enumerate(keys)}
        bias = prefix + "attn.wk.bias"
        weights[bias] = torch.ones(16, dtype=torch.bfloat16)
        save_file(weights, self.src)
        archive = native.NativeBF16Archive(self.src)
        self.addCleanup(archive.close)
        self.assertEqual(archive.codec, "bf16-raw")
        self.assertEqual([b["members"] for b in archive.blocks], [keys[:5], *[[key] for key in keys[5:]]])
        state = archive.state()
        self.assertTrue(torch.equal(state[bias], weights[bias]))
        for key in keys:
            self.assertEqual(state[key].stride(), (0, 0))
            self.assertEqual(state[key].dtype, torch.bfloat16)
            self.assertEqual(state[key].untyped_storage().nbytes(), 2)
        stream = Stream(archive, pipeline=True)
        self.addCleanup(stream.close)
        self.assertEqual(stream._direct, set(range(4)))
        self.assertEqual(stream.host_required_bytes, 8 * 512)
        self.assertEqual(stream.scratch_bytes, 6 * 512)
        self.assertEqual(stream._packed, 0)
        stream._producer = Mock(device=torch.device("cpu"))
        # A deliberately odd window boundary cuts through BF16 words.
        stream._window_size = 327
        window = torch.empty(stream._window_size, dtype=torch.uint8)
        with patch.object(torch.cuda, "Event"), patch.object(stream, "_window", return_value=(window, Mock())):
            for i, block in enumerate(archive.blocks):
                expected = torch.cat([weights[k].view(torch.uint8).flatten() for k in block["members"]])
                self.assertEqual(block["size"], block["nwords"] * 2)
                data = stream._stage(i).data
                self.assertTrue(torch.equal(data[:block["size"]], expected))
        self.assertEqual(stream.stats["direct_uploads"], 4)
        self.assertEqual(stream.stats["h2d_bytes"], 8 * 512)
        self.assertEqual(stream.stats["direct_bytes"], 8 * 512)
        self.assertEqual(stream.stats["decodes"], 0)
        self.assertEqual(archive.group_read_bytes, 8 * 512)
        self.assertEqual(list(self.src.parent.iterdir()), [self.src])

    def test_bf16_rejects_other_formats_and_enforces_raw_byte_limit(self):
        save_file(self.weights, self.src)
        with self.assertRaisesRegex(ValueError, "native BF16"):
            native.NativeBF16Archive(self.src)
        key = self.prefix + "weight"
        save_file({key: torch.ones(16, 16, dtype=torch.float16)}, self.src)
        with self.assertRaisesRegex(ValueError, "native BF16"):
            native.NativeBF16Archive(self.src)
        save_file({key: torch.ones(16, 16, dtype=torch.bfloat16)}, self.src)
        with patch.object(native, "_MAX_GROUP", 511), self.assertRaisesRegex(ValueError, "exceeds"):
            native.NativeBF16Archive(self.src)

    def test_bf16_loader_options_and_reload(self):
        save_file({self.prefix + "weight": torch.ones(16, 16, dtype=torch.bfloat16)}, self.src)
        mm = SimpleNamespace(get_torch_device=lambda: torch.device("cuda"))
        modules = {
            "comfy": SimpleNamespace(model_detection=None, model_management=mm, ops=None, utils=None),
            "comfy.model_patcher": SimpleNamespace(ModelPatcher=object),
            "comfy.quant_ops": SimpleNamespace(QuantizedTensor=object),
        }
        with patch.dict(sys.modules, modules):
            loader = importlib.import_module(f"{PKG}.loader")
            for conflict in ("native_integer", "adaptive"):
                with self.assertRaisesRegex(ValueError, "native_bf16"):
                    loader.load_packed(self.src, native_bf16=True, **{conflict: True})
            with self.assertRaisesRegex(ValueError, "packed v1"):
                loader.load_packed(self.src)
            import weakref

            class Model:
                def memory_required(self, x):
                    return 2 * x

            bound = Model()
            loader._reserve_memory(bound, lambda: 3)
            self.assertEqual(bound.memory_required(4), 11)
            ref = weakref.ref(bound)
            del bound
            self.assertIsNone(ref())

            model = SimpleNamespace(diffusion_model=None, memory_required=lambda: 1)
            with patch.object(loader, "_load", return_value=(model, "")), patch.object(loader, "_attach"), \
                    patch.object(loader, "PackedModelPatcher"):
                patcher = loader.load_packed(self.src, native_bf16=True)
                factory, args = patcher.cached_patcher_init
                first = model.rs_stream.archive
                self.assertIsInstance(first, native.NativeBF16Archive)
                factory(*args, disable_dynamic=True)
                self.assertIsInstance(model.rs_stream.archive, native.NativeBF16Archive)
                self.assertIsNot(model.rs_stream.archive, first)

    def test_disjoint_reordered_weights_and_scales_in_recycled_windows(self):
        self.weights = {}
        # File order places "o" before "qkv" with a non-streamed I8 tensor in between.
        members = []
        for i in (0, 1):
            base = f"layers.{i}.proj."
            self.weights[base + "other.bias"] = torch.ones(91, dtype=torch.int8)
            keys = [base + "qkv.", base + "o."]
            for j, key in enumerate(keys):
                width = 128 if j == 0 else 192
                self.weights[key + "weight"] = torch.full((16, width), -1 - i - j, dtype=torch.int8)
                scales = torch.arange(256).to(torch.uint8).roll(i + j).reshape(16, 16)
                self.weights[key + "weight_s_rel"] = scales if j else scales.view(torch.float8_e4m3fn)
                self.weights[key + "weight_s_channel"] = torch.ones(16)
                self.weights[key + "comfy_quant"] = tag("asym_w4a8_int8" if j == 0 else "w6a8_int8")
            members.append([k + suffix for suffix in ("weight", "weight_s_rel") for k in keys])
        archive = self.load()
        self.assertEqual(archive.codec, "int8-scales4")
        self.assertEqual(Stream(archive)._direct, {0, 1})
        state = archive.state()
        for i in (1, 0):
            self.assertEqual(archive.blocks[i]["members"], members[i])
            self.assertEqual(archive.blocks[i]["layout"], [[0, 5120, "torch.uint8"]])
            for key in members[i]:
                self.assertEqual(state[key].dtype, self.weights[key].dtype)
                self.assertEqual(state[key].stride(), (0, 0))
            expected = torch.cat([self.weights[k].view(torch.uint8).flatten() for k in members[i]])
            out = torch.empty_like(expected)
            archive.read_parts(i, out.split([1029, 3080, 1523]))
            self.assertTrue(torch.equal(expected, out))
            window = torch.empty(713, dtype=torch.uint8)
            parts = []

            def filled(offset, part):
                self.assertEqual(offset, len(parts) * window.numel())
                self.assertEqual(part.data_ptr(), window.data_ptr())
                parts.append(part.clone())

            archive.read_windows(i, cycle([window]), filled, overlap_hash=True)
            self.assertTrue(torch.equal(expected, torch.cat(parts)))

    def test_reject_float_invalid_tags_reserved_and_oversize(self):
        with patch.object(native, "_MAX_GROUP", 511), self.assertRaisesRegex(ValueError, "exceeds"):
            self.load()
        self.weights[self.prefix + "comfy_quant"] = tag("unknown")
        with self.assertRaisesRegex(ValueError, "Unsupported native integer"):
            self.load()
        self.weights = {self.prefix + "weight": torch.ones(16, 16, dtype=torch.bfloat16)}
        with self.assertRaisesRegex(ValueError, "integer checkpoint"):
            self.load()
        self.weights["__rs_packed__.0"] = torch.zeros(4)
        with self.assertRaisesRegex(ValueError, "reserved RS"):
            self.load()

    def test_buffer_errors_close_and_allow_retry(self):
        archive = self.load()
        out = torch.empty(512, dtype=torch.uint8)
        for invalid in (out[:0], out[:-1], out[::2], out.view(torch.int8), out.view(2, 256)):
            with self.assertRaisesRegex(ValueError, "staging buffer"):
                archive.read_windows(0, [invalid])
            self.assertIsNone(archive.reader)
        archive.read_into(0, out)
        with patch.object(archive.reader, "readinto", return_value=0), self.assertRaises(EOFError):
            archive.read_into(0, out)
        self.assertIsNone(archive.reader)
        archive.read_into(0, out)

    @unittest.skipIf(sys.platform == "win32", "Windows prohibits replacing an open file")
    def test_replaced_file_during_read_rejected_even_with_open_descriptor(self):
        archive = self.load()
        replacement = self.src.with_name("replacement.safetensors")
        replacement.write_bytes(self.src.read_bytes())
        out = torch.empty(512, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "changed"):
            archive.read_windows(0, [out], lambda *_: replacement.replace(self.src))
        self.assertIsNone(archive.reader)
        with self.assertRaisesRegex(ValueError, "changed"):
            archive.state()
        with self.assertRaisesRegex(ValueError, "changed"):
            archive.read_into(0, out)
        self.assertIsNone(archive.reader)


if __name__ == "__main__":
    unittest.main()
