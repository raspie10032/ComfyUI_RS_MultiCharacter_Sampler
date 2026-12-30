# SPDX-License-Identifier: GPL-3.0-only
"""Regression checks for the workspace, pose and optional runtime dependencies."""
import asyncio
from contextvars import copy_context
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))


def module(name):
    return importlib.import_module(root.name + '.' + name)


class RuntimeGuards(unittest.TestCase):
    def test_short_reads_and_missing_or_understated_length(self):
        read_text = module('http_body').read_text

        def read(data, length=None, server_limit=0):
            pieces = iter(bytes([byte]) for byte in data)

            async def chunk(n):
                self.assertGreater(n, 0)
                return next(pieces, b'')

            req = SimpleNamespace(content_length=length, client_max_size=server_limit,
                                  content=SimpleNamespace(read=chunk))
            return asyncio.run(read_text(req, 3, 'limit'))

        text = '가'.encode()
        self.assertEqual(read(text), '가')
        for body, length, cap in ((text + b'x', None, 0), (text + b'x', 1, 0),
                                  (b'', 4, 0), (text, None, 2)):
            with self.assertRaisesRegex(ValueError, 'limit'):
                read(body, length, cap)

    def test_windows_relative_paths_preserve_original_names(self):
        catalog = module('app_catalog')
        encoder, _, vae = catalog.ENCODERS['flux3']
        files = dict(text_encoders=['txt\\' + encoder], vae=['sub\\folder\\' + vae],
                     checkpoints=[], diffusion_models=['model.safetensors'])
        paths = SimpleNamespace(get_filename_list=files.get, get_full_path_or_raise=lambda *_: __file__)
        with (patch.dict(sys.modules, {'folder_paths': paths}), patch.object(catalog, '_header'),
              patch.object(catalog, 'classify', return_value='flux3')):
            item, = catalog.installed_models()['models']
        self.assertFalse(item['missing'])
        self.assertEqual((item['encoder'], item['vae']), (files['text_encoders'][0], files['vae'][0]))

    def test_pose_adapter_must_resolve_to_the_verified_copy(self):
        resolve = module('pose_pipe')._pose_patch_name
        with TemporaryDirectory() as temp:
            base = Path(temp)
            target = base / 'patches' / 'model.safetensors'
            paths = SimpleNamespace(get_folder_paths=lambda _: [target.parent],
                                    get_full_path=Mock(return_value=target))
            self.assertEqual(resolve(target, paths), target.name)
            with self.assertRaises(ValueError):
                resolve(target.parent / '..' / target.name, paths)
            paths.get_full_path.return_value = base / 'other' / target.name
            with self.assertRaises(ValueError):
                resolve(target, paths)

    def test_progress_and_preview_without_running_server(self):
        progress = module('tagger_progress')
        pose = module('pose_nodes')
        bar = Mock()
        utils = SimpleNamespace(ProgressBar=lambda size, node_id: bar)
        server = SimpleNamespace(PromptServer=SimpleNamespace(instance=None))
        with (patch.dict(sys.modules, {'server': server, 'comfy': SimpleNamespace(utils=utils),
                                      'comfy.utils': utils}), patch.object(progress, 'check_interrupted')):
            pose.register_preview_route()
            progress.TaggerProgress('17').report('Ready', 1, force=True)
        bar.update_absolute.assert_called_once_with(1000, 1000)

    def test_embedding_exception_clears_pending_korean_ids(self):
        korean = module('anima_korean_text')
        embedding = torch.nn.Embedding(4, 2)
        table = torch.tensor([[1., 2.]])
        model = SimpleNamespace(get_model_object=lambda key: getattr(embedding, key.split('.')[-1]),
                                add_object_patch=lambda key, value: setattr(embedding, key.split('.')[-1], value))
        korean._patch_vocab(model, table)
        with self.assertRaises((IndexError, RuntimeError)):
            embedding(torch.tensor([korean.T5_SIZE, -1]))
        for var, value in copy_context().items():
            if var.name == 'rs_anima_korean_ids':
                self.assertIsNone(value)
        self.assertTrue(torch.equal(embedding(torch.tensor([korean.T5_SIZE])), table))
