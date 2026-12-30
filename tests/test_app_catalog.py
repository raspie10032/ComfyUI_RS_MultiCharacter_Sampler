"""Model selection must not route an unknown architecture into a known loader."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('rs_test_app_catalog', Path(__file__).resolve().parents[1]/'src/workspace/app_catalog.py')
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


class AppCatalogTests(unittest.TestCase):
    def test_anima_block_count_and_prefix(self):
        for count, expected in [(28, 'anima'), (40, 'anima29'), (32, None)]:
            with self.subTest(count=count):
                header = {'model.diffusion_model.llm_adapter.blocks.0.cross_attn.q_proj.weight': {}}
                header.update({f'model.diffusion_model.blocks.{i}.weight': {} for i in range(count)})
                self.assertEqual(catalog.classify(header), expected)

    def test_flux_dimensions_and_variant(self):
        for dim, expected in [(3072, 'klein4_base'), (4096, 'klein9_base'), (6144, 'flux2_dev'), (1024, None)]:
            with self.subTest(dim=dim):
                h = {'double_blocks.0.img_attn.norm.key_norm.scale': {},
                     'double_stream_modulation_img.lin.weight': {}, 'img_in.weight': {'shape': [dim, 128]}}
                self.assertEqual(catalog.classify(h, 'model-base.safetensors'), expected)

    def test_checkpoint_context_width_and_unknown(self):
        for width, expected in [(768, 'sd15'), (2048, 'sdxl'), (1024, None)]:
            h = {'input_blocks.0.0.weight': {}, 'input_blocks.1.attn2.to_k.weight': {'shape': [320, width]}}
            self.assertEqual(catalog.classify(h), expected)
        self.assertIsNone(catalog.classify({'input_blocks.0.0.weight': 'invalid tensor'}, 'anima.safetensors'))

    def test_header_only_and_invalid_length(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'model.safetensors'
            header = {'tensor': {'shape': [1]}, '__metadata__': {'note': 'kept'}}
            data = json.dumps(header).encode()
            p.write_bytes(struct.pack('<Q', len(data)) + data + b'payload')
            self.assertEqual(catalog._header(str(p), p.stat().st_size, p.stat().st_mtime_ns), header)
            p.write_bytes(struct.pack('<Q', 2**40))
            with self.assertRaises(ValueError):
                catalog._header(str(p), p.stat().st_size, p.stat().st_mtime_ns)

    def test_pose_capability_routes_and_combination_gates(self):
        self.assertEqual(catalog.capabilities('anima')['pose'], 'lllite')
        self.assertIsNone(catalog.capabilities('anima29')['pose'])
        for profile in ['krea2', 'moss']:
            cap = catalog.capabilities(profile)
            self.assertEqual(cap['pose'], 'scene_adapter')
            self.assertFalse(cap['pose_reference'])
            self.assertFalse(cap['pose_progressive'])

    def test_inventory_keeps_legacy_errors_and_adds_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def write_model(name, header):
                data = json.dumps(header).encode()
                (root / name).write_bytes(struct.pack('<Q', len(data)) + data)
            write_model('model.safetensors', {'txtfusion.projector.weight': {}})
            write_model('분리型.safetensors', {
                'input_blocks.0.0.weight': {}, 'input_blocks.1.attn2.to_k.weight': {'shape': [320, 768]},
            })
            (root / 'broken.safetensors').write_bytes(b'bad')
            names = sorted(p.name for p in root.iterdir())
            folders = SimpleNamespace(
                get_filename_list=lambda folder: names if folder == 'diffusion_models' else [],
                get_full_path_or_raise=lambda folder, name: str(root / name),
            )
            with patch.dict(sys.modules, {'folder_paths': folders}):
                result = catalog.installed_models()
        krea, sd15 = result['models']
        self.assertEqual(result['schema'], 1)
        for message, detail in zip(krea['missing'], krea['missing_details'], strict=True):
            self.assertIn(detail['params']['name'], message)
        self.assertEqual([d['code'] for d in krea['missing_details']], ['modelTextEncoder', 'modelVae'])
        self.assertEqual(sd15['missing_details'], [{'code': 'modelSplitLoader'}])
        self.assertIsInstance(sd15['missing'][0], str)
        self.assertEqual(sd15['capabilities']['note_code'], 'modelSd15Compatibility')
        self.assertIn('SD1.5', sd15['capabilities']['note'])
        unavailable, = result['unavailable']
        self.assertIn('ValueError', unavailable['reason'])
        self.assertEqual(unavailable['reason_params'], {'kind': 'ValueError'})
        self.assertEqual(unavailable['reason_code'], 'modelInvalidHeader')


if __name__ == '__main__':
    unittest.main()
