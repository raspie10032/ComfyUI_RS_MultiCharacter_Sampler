# SPDX-License-Identifier: GPL-3.0-only
"""Container compatibility and exact round trips through the bundled PTX."""
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT.parent), *sys.path]):
    pkg = import_module(ROOT.name)
    delta = import_module(ROOT.name + ".compression.delta")
    cuda = import_module(ROOT.name + ".compression.delta_cuda")
    nodes = import_module(ROOT.name + ".compression.nodes")


class DeltaTests(unittest.TestCase):
    def test_registration_and_names(self):
        self.assertEqual(pkg.NODE_DISPLAY_NAME_MAPPINGS["RSPackedDiffusionLoader"],
                         "RS Universal Compression Streaming")
        self.assertEqual(delta.SUFFIX, ".comp.safetensors")
        for suffix in (delta.SUFFIX, ".rs-packed.safetensors", ".rsdelta1"):
            self.assertTrue(nodes._matches("folder/a" + suffix, "rs_packed"))
            self.assertFalse(nodes._matches("a" + suffix, "diffusion_models"))
        for cls, target in [(nodes.RSPackedCLIPLoader, "CLIP"), (nodes.RSPackedVAELoader, "VAE")]:
            self.assertEqual(cls.RETURN_TYPES, (target,))
            self.assertFalse(nodes._matches("../test.comp.safetensors", cls.FOLDER))
        for cls in (nodes.RSPackTextEncoder, nodes.RSPackVAE, nodes.RSPackDiffusionModel):
            self.assertTrue(cls.OUTPUT_NODE)
        with self.assertRaises(ValueError):
            nodes.RSPackDiffusionModel().convert("anything", "invalid")

    def test_bundle(self):
        with ZipFile(ROOT / "compression/kernels.zip") as bundle:
            self.assertEqual(set(bundle.namelist()), {"words.ptx", "bytes.ptx", "patterns.ptx", "pairs.ptx"})
            for f in bundle.namelist():
                self.assertIn(b".target sm_80", bundle.read(f))

    def test_read_new_and_legacy_index(self):
        for start in (8, 512):
            item = dict(raw=3, frames=[dict(offset=start, raw=3, size=8)])
            tail = json.dumps([item]).encode()
            if start == 8:
                raw = (delta.MAGIC + bytes(8) + tail + sha256(tail).digest()
                       + struct.pack("<Q", len(tail)) + delta.MAGIC)
            else:
                raw = delta._container(520, tail) + bytes(8) + tail
            self.assertEqual(delta.read_index(BytesIO(raw)), item)
            damaged = bytearray(raw)
            damaged[start+8] ^= 1
            with self.assertRaises(ValueError):
                delta.read_index(BytesIO(damaged))

    def test_reject_symbol_bits_reserved_for_decoder(self):
        frame = dict(codec="words", dt="BF16", raw=32768, size=152,
                     rows=0, cols=0, tiles=1, k=1, wide=0)
        data = np.zeros(frame["size"], dtype=np.uint8)
        table = data.view("<u4")
        table[:4] = [65535, 65535 << 16, 0, 64]
        cuda.validate(data, frame)
        table[0] += 1
        with self.assertRaisesRegex(ValueError, "symbol"):
            cuda.validate(data, frame)

    def test_reject_malformed_inputs(self):
        for text in (b'{"a":{},"a":{}}',
                     b'{"a":{"dtype":"I8","shape":[3],"data_offsets":[1,4]}}',
                     b'{"a":{"dtype":"I8","shape":[-2],"data_offsets":[0,-2]}}'):
            with self.assertRaises(ValueError):
                delta.header(struct.pack("<Q", len(text)) + text)
        data = np.zeros(1200, dtype=np.uint8)
        frame = dict(codec="qbyte12", dt="I8", raw=16384, size=len(data))
        with self.assertRaisesRegex(ValueError, "distribution"):
            cuda.validate(data, frame)
        data.view("<u2")[256] = 4096
        with self.assertRaisesRegex(ValueError, "offsets"):
            cuda.validate(data, frame)
        table = data[cuda.CDF_BYTES:].view("<i4")
        table[1] = 64
        cuda.validate(data, frame)
        for end in (-1, 2**31-1):
            table[1] = end
            with self.assertRaises(ValueError):
                cuda.validate(data, frame)

    @unittest.skipUnless(os.environ.get("RS_CUDA_TESTS") == "1", "opt-in NVIDIA tests")
    def test_bitwise_roundtrip_and_corruption(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "원본.safetensors"
            path = Path(tmp) / "원본.comp.safetensors"
            gpu = torch.device("cuda", torch.cuda.current_device())
            tensors = {
                "bf": torch.ones((256, 256), dtype=torch.bfloat16),
                "fp32": torch.full((128, 128), -0., dtype=torch.float32),
                "i.weight": (torch.arange(65536) % 5).to(torch.int8).reshape(256, 256),
                "u": torch.arange(16385).to(torch.uint8),
                "scalar": torch.tensor(-1.5),
            }
            save_file(tensors, src, metadata={"test": "메타"})
            with torch.cuda.stream(torch.cuda.Stream(device=gpu)):
                data = torch.zeros(8, dtype=torch.uint8, device=gpu)
                for bad in (data, data.view(torch.int32), torch.zeros(1, dtype=torch.int32)):
                    with self.assertRaisesRegex(ValueError, "Invalid RS GPU packet"):
                        cuda.decode(data, dict(raw=8, size=8, codec="raw"), bad)
                n = delta.pack(src, path, gpu)
                self.assertEqual(n, path.stat().st_size)
                self.assertTrue(delta.is_delta(path))
                with safe_open(path, framework="pt") as sf:
                    self.assertEqual(set(sf.keys()), {delta._DATA, delta._INDEX})
                with path.open("rb") as file:
                    index = delta.read_index(file)
                    self.assertEqual(index["sha256"], sha256(src.read_bytes()).hexdigest())
                    self.assertEqual({r["codec"] for r in index["frames"]}, {"raw", "qbyte12", "words"})
                sd, metadata, packets = delta.restore(path, gpu)
                self.assertEqual(metadata, {"test": "메타"})
                self.assertFalse(packets)
                for key, t in tensors.items():
                    self.assertEqual(t.reshape(-1).view(torch.uint8).numpy().tobytes(),
                                     sd[key].reshape(-1).view(torch.uint8).numpy().tobytes())
                _, _, packets = delta.restore(path, gpu, stream_int8=True)
                self.assertEqual(list(packets), ["i.weight"])
                with self.assertRaises(FileExistsError):
                    delta.pack(src, path, gpu)
                with path.open("r+b") as file:
                    file.seek(512)
                    value = file.read(1)[0]
                    file.seek(512)
                    file.write(bytes([value ^ 1]))
                with self.assertRaisesRegex(ValueError, "Damaged packet"):
                    delta.restore(path, gpu)
