# SPDX-License-Identifier: GPL-3.0-only
"""The optional CPU cache contains only immutable, verified adapter data."""
from hashlib import sha256
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
snap = importlib.import_module(root.name + '.anima_snapref')
boost = importlib.import_module(root.name + '.universal_boost')


class SnapRefCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'snapref_v3.safetensors'
        self.raw = save({'x': torch.tensor([0., -0., -1.])}, metadata={'key': 'value'})
        self.path.write_bytes(self.raw)
        self.digest = sha256(self.raw).hexdigest()
        for guard in (patch.object(snap, '_adapter_entry', None),
                      patch.object(snap, 'check_interrupted'),
                      patch('psutil.virtual_memory', return_value=SimpleNamespace(available=16*1024**3))):
            guard.start()
            self.addCleanup(guard.stop)

    def test_snapshot_metadata_bytes_and_replacement(self):
        audit = {}
        weights, meta = snap._snapshot(self.path, self.digest, audit)
        self.assertFalse(audit['adapter_cpu_hit'])
        self.assertEqual(meta, {'key': 'value'})
        self.assertTrue(torch.equal(weights['x'].view(torch.uint8),
                                    torch.tensor([0., -0., -1.]).view(torch.uint8)))
        self.assertIs(snap._snapshot(self.path, self.digest, audit)[0], weights)
        self.assertTrue(audit['adapter_cpu_hit'])
        replacement = self.path.with_suffix('.new')
        replacement.write_bytes(self.raw[:-1] + bytes([self.raw[-1] ^ 1]))
        replacement.replace(self.path)
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            snap._snapshot(self.path, self.digest, {})
        self.assertIsNone(snap._adapter_entry)

    def test_verified_reuse_without_boost_and_low_memory(self):
        assets = importlib.import_module(root.name + '.reference_assets')
        for name in ('anima_snapref_v3', 'moss_snapref', 'moss_snapref_v4', 'moss_snapref_v4_fp8'):
            file = self.path.with_name(assets.CATALOG[name]['file'])
            file.write_bytes(self.raw)
            with patch.dict(assets.CATALOG[name], sha256=self.digest), patch.object(boost, 'current', return_value=None):
                audit = {}
                weights, meta = snap._adapter_data(file, audit)
                self.assertFalse(audit['adapter_cpu_hit'])
                self.assertEqual(meta, {'key': 'value'})
                self.assertIs(snap._adapter_data(file, audit)[0], weights)
                self.assertTrue(audit['adapter_cpu_hit'])
        with patch('psutil.virtual_memory', return_value=SimpleNamespace(available=1)):
            self.assertIsNone(snap._snapshot(self.path, self.digest, {}))
            self.assertIsNone(snap._adapter_entry)

    def test_unknown_file_not_cached(self):
        self.path = self.path.rename(self.path.with_name('other.safetensors'))
        with patch.object(boost, 'current', return_value=None):
            self.assertEqual(snap._adapter_data(self.path, {})[1], {'key': 'value'})
            self.assertIsNone(snap._adapter_entry)

    def test_scaled_snapshot_restores_rows_once_in_fp32_order(self):
        packed = {'matrix': torch.tensor([[-2, 1], [0, 5]], dtype=torch.int8),
                  'matrix_scale': torch.tensor([[.607], [-.309]], dtype=torch.float32)}
        expected = snap._matrix(packed, 'matrix')
        raw = save(packed)
        self.path.write_bytes(raw)
        audit = {}
        with patch.object(snap, '_matrix', wraps=snap._matrix) as restore:
            for hit in (False, True):
                tensors, _ = snap._snapshot(self.path, sha256(raw).hexdigest(), audit)
                self.assertEqual(audit['adapter_cpu_hit'], hit)
                self.assertEqual(set(tensors), {'matrix'})
                self.assertTrue(torch.equal(tensors['matrix'].view(torch.int16), expected.view(torch.int16)))
            restore.assert_called_once()

class ReferenceVaeTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cpu_cache_guards_and_mutation(self):
        cache = importlib.import_module(root.name + '.snapref_vae')
        class WanVAE(torch.nn.Module):
            __module__ = 'comfy.ldm.wan.vae'

        class VAE:
            __module__ = 'comfy.sd'
            device = torch.device('cpu')
            patcher = SimpleNamespace(patches_uuid='one', patches={}, object_patches={})
            vae_dtype = torch.float32
            vae_output_dtype = staticmethod(lambda: torch.float32)
            process_input = staticmethod(lambda x: x)
            seamless_tiling = (False, False)
            calls = 0

            def encode(self, pixels):
                self.calls += 1
                return pixels + self.first_stage_model.weight

        vae = VAE()
        vae.first_stage_model = WanVAE().eval()
        vae.first_stage_model.weight = torch.nn.Parameter(torch.ones(1))
        x = torch.zeros(1, 16, 16, 3)
        with patch.object(cache, '_entries', cache.OrderedDict()):
            cache.encode_reference(vae, x).zero_()
            self.assertTrue(torch.equal(cache.encode_reference(vae, x.clone()), x + 1))
            self.assertEqual(vae.calls, 1)
            x.add_(1)
            cache.encode_reference(vae, x)
            vae.first_stage_model.weight.add_(1)
            self.assertTrue(torch.equal(cache.encode_reference(vae, x), x + 2))
            vae.patcher.patches_uuid = 'two'
            cache.encode_reference(vae, x)
            vae.patcher.patches['test'] = True
            cache.encode_reference(vae, x)
            self.assertEqual(vae.calls, 5)

        class AutoencoderKL(torch.nn.Module):
            __module__ = 'comfy.ldm.models.autoencoder'

        net = vae.first_stage_model = AutoencoderKL().eval()
        net.weight = torch.nn.Parameter(torch.ones(1))
        vae.patcher.patches.clear()
        net.regularization = SimpleNamespace(sample=True)
        with patch.object(cache, '_entries', cache.OrderedDict()):
            cache.encode_reference(vae, x)
            cache.encode_reference(vae, x)
            self.assertEqual(vae.calls, 7)
            net.regularization.sample = False
            cache.encode_reference(vae, x)
            cache.encode_reference(vae, x)
            self.assertEqual(vae.calls, 8)
            net.regularization.sample = True
            cache.encode_reference(vae, x)
            self.assertEqual(vae.calls, 9)
