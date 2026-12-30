# SPDX-License-Identifier: GPL-3.0-only
"""Exercise cache, memory pressure and cross-stream handling without requiring CUDA for CI."""
from concurrent.futures import ThreadPoolExecutor
import importlib
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))


def module(name):
    return importlib.import_module(root.name + '.' + name)


cuda = module('anima_boost_cuda')


class DriverTests(unittest.TestCase):
    def test_kernel_load_is_serialized_and_context_scoped(self):
        calls = []

        @cuda._context_cache
        def load(name):
            calls.append(name)
            time.sleep(.005)
            return object()

        with patch.object(cuda, '_context_id', return_value=1) as context:
            with ThreadPoolExecutor(4) as pool:
                results = list(pool.map(load, ['qkv'] * 4))
            self.assertEqual(len(set(results)), 1)
            context.return_value = 2
            self.assertIsNot(load('qkv'), results[0])
            context.return_value = 1
            self.assertIs(load('qkv'), results[0])
        self.assertEqual(calls, ['qkv', 'qkv'])

    def test_failed_symbol_lookup_releases_module_once(self):
        driver = Mock()
        driver.cuModuleLoadData.return_value = 0
        with self.assertRaisesRegex(ValueError, 'missing'):
            with cuda._module_from_image(driver, b'image') as handle:
                raise ValueError('missing')
        driver.cuModuleUnload.assert_called_once_with(handle)

    def test_driver_oom_and_adaln_retry(self):
        boost = module('anima_boost')
        boost._backend.cache_clear()
        self.addCleanup(boost._backend.cache_clear)
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            cuda._check(lambda: 2)
        expected = object()
        with (patch.object(torch.cuda, 'get_device_capability', return_value=(12, 0)),
              patch.object(torch.cuda, 'get_device_name', return_value='test'),
              patch.object(cuda, 'load_adaln', side_effect=[torch.cuda.OutOfMemoryError(), expected])):
            device = torch.device('cuda:0')
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                boost._backend(device)
            self.assertIs(boost._backend(device), expected)

    def test_oom_does_not_blacklist_krea_or_moss(self):
        krea = module('krea2_boost').KreaBoost('cpu', {})
        moss = module('moss_boost').MossAttentionBoost('cpu', {})
        moss.active = True
        tensor = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        op = Mock(side_effect=[torch.cuda.OutOfMemoryError(), tensor])
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            krea._try('test', (), lambda: tensor, op)
        self.assertEqual(krea.verified, {})
        krea._try('test', (), lambda: tensor, op)
        self.assertTrue(krea.verified['test', ()])
        with (patch.object(module('moss_boost_attention'), 'masked_attention',
                           side_effect=torch.cuda.OutOfMemoryError()), self.assertRaises(torch.cuda.OutOfMemoryError)):
            moss.kernel_attention(Mock(), tensor, tensor, tensor, 1, tensor)
        self.assertEqual(moss.exact, {})

    def test_mxfp8_waits_before_reading_the_tables(self):
        event, gate, hidden, stream = (Mock() for _ in range(4))
        mx = module('moss_mxfp8')

        def concatenate(values):
            stream.wait_event.assert_called_once_with(event)
            for tensor in (gate, hidden):
                tensor.record_stream.assert_called_once_with(stream)
            self.assertEqual(values, [hidden, gate])

        with (patch.object(module('moss_situ'), '_tables', return_value=(gate, hidden, event)),
              patch.object(torch.cuda, 'current_stream', return_value=stream),
              patch.object(torch, 'cat', side_effect=concatenate)):
            mx._activation_table('cuda')

    @unittest.skipUnless(torch.version.cuda and torch.cuda.is_available()
                         and torch.cuda.get_device_capability()[0] >= 8, 'NVIDIA BF16')
    @torch.inference_mode()
    def test_mxfp8_cross_stream_table_bits_and_krea_gate(self):
        situ = module('moss_situ')
        mx = module('moss_mxfp8')
        krea = module('krea2_boost_cuda')
        device = torch.device('cuda', torch.cuda.current_device())
        producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
        situ._tables.cache_clear()
        with torch.cuda.stream(producer):
            gate, hidden, _ = situ._tables(device)
        with torch.cuda.stream(consumer):
            actual = mx._activation_table(device)
            x = torch.randn((2, 64, 512), device=device, dtype=torch.bfloat16)
            y = torch.randn_like(x)
            product = krea.swiglu(x, y)
            self.assertTrue(torch.equal(product, torch.nn.functional.silu(x) * y))
        torch.cuda.current_stream().wait_stream(consumer)
        self.assertTrue(torch.equal(actual.view(torch.int16), torch.cat([hidden, gate]).view(torch.int16)))
