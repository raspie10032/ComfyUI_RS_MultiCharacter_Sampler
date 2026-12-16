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

    def test_native_off_and_low_memory(self):
        with patch.object(boost, 'current', return_value=None):
            self.assertEqual(snap._adapter_data(self.path, {})[1], {'key': 'value'})
            self.assertIsNone(snap._adapter_entry)
        snap._snapshot(self.path, self.digest, {})
        with patch('psutil.virtual_memory', return_value=SimpleNamespace(available=1)):
            self.assertIsNone(snap._snapshot(self.path, self.digest, {}))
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
