import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pkg = importlib.import_module(Path(__file__).resolve().parents[1].name)
c = importlib.import_module(pkg.__name__ + ".characters")
m = importlib.import_module(pkg.__name__ + ".metadata")
n = importlib.import_module(pkg.__name__ + ".nodes")
layout = importlib.import_module(pkg.__name__ + ".layout")


class PackageTests(unittest.TestCase):
    def test_release_version_matches_manifest_and_readmes(self):
        root = Path(__file__).resolve().parents[1]
        manifest = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        version = manifest["project"]["version"]
        self.assertEqual(pkg.__version__, version)
        self.assertTrue((root / "docs" / "releases" / f"release-{version}.md").is_file())
        for readme in root.glob("README*.md"):
            with self.subTest(readme=readme.name):
                self.assertIn(f"docs/releases/release-{version}.md", readme.read_text(encoding="utf-8"))

    def setUp(self):
        self.pipe = c.CharacterPipe((c.Character("1girl, 금발", "", .8, .2), c.Character("1girl, 黒髪", "", .2, .8)), "カフェ, 두 명", "bad anatomy")
        self.settings = {**n.DEFAULTS, "seed": 2**60 + 12345}
        self.record = m.build_record(self.pipe, self.settings, {"loaders": [], "unresolved": []}, [[.8,.2],[.2,.8]], {"spatial_slots":2})

    def test_independent_nodes_and_legacy_schema(self):
        self.assertIn("RSMultiCharacterMask", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("RSMultiCharacterReference", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("RSUnifiedCameraControl", pkg.NODE_CLASS_MAPPINGS)
        self.assertEqual({key for key, node in pkg.NODE_CLASS_MAPPINGS.items()
                          if getattr(node, "DEPRECATED", False)},
                         {"RSCameraControl", "RSAtelierSphereCameraControl", "RSAnimaCameraMultiLoRA",
                          "RSMultiCharacterPrompts", "RS3DPoseAdapter", "RSAnimaCharacterReference"})
        for node in pkg.NODE_CLASS_MAPPINGS.values():
            self.assertEqual(node.CATEGORY.endswith("/Legacy"), getattr(node, "DEPRECATED", False))
        self.assertIn('RSImageToPose3D', pkg.NODE_CLASS_MAPPINGS)
        self.assertIn('RSMultiCharacterPose3D', pkg.NODE_CLASS_MAPPINGS)
        self.assertIn('RSAnimaCharacterReference', pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("RSAnimaCameraMultiLoRA", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("RSCameraControl", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("RSAtelierSphereCameraControl", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("RSMultiCharacterPoseMasks", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("RSMultiCharacterInteraction", pkg.NODE_CLASS_MAPPINGS)
        self.assertFalse(any("NAI_API" in key for key in sys.modules))
        with patch.dict(sys.modules, {"folder_paths": SimpleNamespace(get_filename_list=lambda _: [])}):
            self.assertEqual(len(c.RSMultiCharacterPrompts.INPUT_TYPES()["required"]), 51)

    def test_unified_camera_metadata_through_model_output(self):
        from importlib import import_module
        merged = import_module(pkg.__name__ + ".atelier_camera").MERGED_LORA
        graph = {"1": {"class_type": "RSUnifiedCameraControl", "inputs": {
                    "camera_mode": "merged_lora_only", "enabled": True, "model": ["2", 0]}},
                 "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "test", "weight_dtype": "default"}},
                 "3": {"inputs": {"model": ["1", 3]}}}
        audit = m.graph_assets(graph, "3")
        self.assertEqual(audit["unresolved"], [])
        self.assertEqual(audit["loaders"][0]["node"], "UNETLoader")
        self.assertEqual(audit["loaders"][1]["lora_name"], merged)
        for name, value in (("enabled", False), ("lora_strength", 0.), ("lora_strength", ["4", 0]),
                            ("camera_mode", "prompt_only")):
            with patch.dict(graph["1"]["inputs"], {name: value}):
                self.assertNotIn("lora_name", m.graph_assets(graph, "3")["loaders"][1])

    def test_hidden_disabled_empty_slots_never_enter_pipe(self):
        values = {f"character{i}": f"person {i}" for i in range(1, 11)}
        values["character2_enable"] = False
        values["character3"] = " "
        actual, = c.RSMultiCharacterPrompts().build(3, **values)
        self.assertEqual([v.prompt for v in actual.characters], ["person 1"])

    def test_count_and_empty_pipe_rejected(self):
        for count in (0, 11, True):
            with self.assertRaises(ValueError):
                c.RSMultiCharacterPrompts().build(count, character1="girl")
        with self.assertRaises(ValueError):
            c.RSMultiCharacterPrompts().build(3)

    def test_xy_and_duplicate_fallback_preserved(self):
        centers, changed = layout.effective_centers(self.pipe.characters)
        self.assertEqual(centers, ((.8,.2),(.2,.8)))
        self.assertEqual(changed, [])
        centers, _ = layout.effective_centers([c.Character("girl")]*5)
        self.assertEqual(centers, tuple(((i+.5)/5,.5) for i in range(5)))
        masks = layout.region_masks(centers,1536,768,.04)
        torch.testing.assert_close(masks.sum(0), torch.ones_like(masks[0]))

    def test_coordinates_reject_invalid_values(self):
        for value in (float("nan"),float("inf"),-.01,1.01,True,"0.5"):
            with self.assertRaises(ValueError):
                c.Character("girl", x=value)

    def test_png_and_both_webp_round_trip(self):
        pixels = np.random.default_rng(25).integers(0,256,(32,48,3),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            for fmt in m.FORMATS:
                path = m.save_image(Image.fromarray(pixels),Path(folder)/fmt,self.record,fmt)
                with Image.open(path) as image:
                    restored = m.read_record(image)
                    self.assertEqual(restored,self.record)
                    pipe = m.pipe_from_record(restored)
                    self.assertEqual(pipe.characters,self.pipe.characters)
                    self.assertEqual(pipe.prompt,self.pipe.prompt)
                    self.assertEqual(json.loads(pipe.generation_json)["settings"]["seed"],self.settings["seed"])
                    self.assertNotIn("workflow",image.info)
                    self.assertNotIn("prompt",image.info)
                    if fmt != "WebP lossy":
                        np.testing.assert_array_equal(np.array(image),pixels)

    def test_nai_shape_preserves_negatives_without_silently_generating(self):
        pipe = c.CharacterPipe((c.Character("girl", "blue eyes",.25,.6),), "common", "negative", "NovelAI")
        record = m.captions(pipe)
        restored = m.pipe_from_record(record)
        self.assertEqual(restored.characters,pipe.characters)
        self.assertEqual(restored.syntax,"ComfyUI")
        self.assertIsNone(restored.generation_json)

    def test_flux_guidance_round_trip(self):
        for family in ('flux1', 'flux2', 'flux3'):
            record = m.build_record(self.pipe, {**self.settings, 'flux_guidance': 2.7},
                                    {'loaders': [], 'unresolved': []}, [[.8,.2],[.2,.8]], {'spatial_slots': 2},
                                    engine=family+'-spatial-alpha-1')
            restored = m.pipe_from_record(record)
            self.assertEqual(json.loads(restored.generation_json)['settings']['flux_guidance'], 2.7)

    def test_anima_boost_is_optional_for_regular_and_progressive_sampling(self):
        boost = importlib.import_module(pkg.__name__ + '.anima_boost')
        host = SimpleNamespace(KSampler=SimpleNamespace(SAMPLERS=['euler_ancestral'], SCHEDULERS=['sgm_uniform']))
        with patch.dict(sys.modules, {'comfy.samplers': host}):
            for key in ('RSMultiCharacterSampler', 'RSMultiCharacterProgressiveSampler'):
                sampler = pkg.NODE_CLASS_MAPPINGS[key]
                inputs = sampler.INPUT_TYPES()
                self.assertNotIn('anima_boost', inputs['required'])
                self.assertEqual(inputs['optional']['anima_boost'][0], 'BOOLEAN')
                self.assertIs(inputs['optional']['anima_boost'][1]['default'], False)
                width = inputs['required']['width'][1]['default']
                height = inputs['required']['height'][1]['default']
                self.assertTrue(boost.supports_image_tokens((width // 16) * (height // 16)))

    def test_anima_text_kv_reserves_cfg_batch_memory_and_cleans_up(self):
        text_kv = importlib.import_module(pkg.__name__ + '.anima_boost_text')
        options = {}
        extra_args = {'model_options': {'transformer_options': options}}
        noise = SimpleNamespace(is_cuda=True, shape=(1, 16, 1, 96, 144), device=torch.device('cuda:0'))
        patcher = SimpleNamespace(get_free_memory=lambda _: 1024 * 1024 * 1024, get_all_callbacks=lambda _: [])
        requested_shapes = []

        def memory_required(shape):
            requested_shapes.append(shape)
            return 512 * 1024 * 1024

        guider = SimpleNamespace(model_patcher=patcher, inner_model=SimpleNamespace(memory_required=memory_required),
                                 conds={'positive': [{}], 'negative': [{}]})
        host = SimpleNamespace(CallbacksMP=SimpleNamespace(ON_PREPARE_STATE='prepare', ON_APPLY_HOOKS='apply'))
        seen = []

        def sample(*_):
            seen.append(options.get(text_kv.TEXT_KV_KEY))
            raise RuntimeError('interrupted')

        with torch.inference_mode(), patch.dict(sys.modules, {'comfy.patcher_extension': host}):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                text_kv.sample_text_kv(sample, guider, range(3), extra_args, None, noise)
            patcher.get_free_memory = lambda _: 2 * 1024 * 1024 * 1024
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                text_kv.sample_text_kv(sample, guider, range(3), extra_args, None, noise)
            for key in ('rs_anima_cosmos', 'cosmos_temporal_reference'):
                options['wrappers'] = {'diffusion_model': {key: [object()]}}
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    text_kv.sample_text_kv(sample, guider, range(3), extra_args, None, noise)
        self.assertEqual(requested_shapes, [(2, 16, 1, 96, 144)] * 2 + [(2, 16, 2, 96, 144)] * 2)
        self.assertIsNone(seen[0])
        self.assertIsInstance(seen[1], text_kv.TextKV)
        self.assertNotIn(text_kv.TEXT_KV_KEY, options)

    def test_anima_boost_packages_cuda_images_for_all_bundled_architectures(self):
        cuda = importlib.import_module(pkg.__name__ + '.anima_boost_cuda')
        with ZipFile(cuda.BUNDLE) as bundle:
            manifest = json.loads(bundle.read('manifest.json'))
            self.assertEqual(set(manifest), {'86', '89', '120'})
            for arch, entries in manifest.items():
                self.assertIn('attention-full', entries)
                self.assertIn('attention-tail', entries)
                self.assertEqual('slot-updates' in entries, arch in ('89', '120'))
                self.assertEqual('slot-mixed' in entries, arch in ('89', '120'))
                self.assertEqual('attention-staged-padded' in entries, arch == '89')
                for variant in ('full', 'padded-tail'):
                    self.assertEqual(f'attention-blackwell-{variant}' in entries, arch == '120')
                for name in ('text-tile-flags-32', 'text-attention-masked', 'text-index-flags', 'text-indexed'):
                    self.assertEqual(name in entries, arch in ('89', '120'))
                for name in ('text-tile-flags-16', 'text-attention-flash'):
                    self.assertEqual(name in entries, arch in ('89', '120'))
                for name in ('ada-ffn_up', 'ada-ffn_down'):
                    self.assertEqual(name in entries, arch == '89')
                for name in ('tma-ffn-runtime-1', 'tma-ffn-runtime-2'):
                    self.assertEqual(name in entries, arch == '120')
                for batch in (1, 2):
                    for tokens in (1849, 2809, 4096):
                        for projection in ('tma-qk-rope', 'tma-ffn-1', 'tma-ffn-2'):
                            name = f'{projection}-{batch}-{tokens}'
                            self.assertEqual(name in entries, arch == '120')
                            if name in entries:
                                self.assertEqual(len(entries[name]['tensor_maps']), 2)
                names = {'adaln', *entries}
                for projection in ('linear', 'ffn_up', 'ffn_down'):
                    for adapters in range(3):
                        for tail in range(2):
                            self.assertIn(f'projection-{projection}-{adapters}-{tail}', entries)
                for name in names:
                    self.assertTrue(bundle.read(f'{arch}/{name}.cubin').startswith(b'\x7fELF'))

    def test_anima_boost_accepts_ptx_targets_and_leaves_the_switch_available(self):
        boost = importlib.import_module(pkg.__name__ + '.anima_boost')
        cuda = importlib.import_module(pkg.__name__ + '.anima_boost_cuda')
        model = SimpleNamespace(load_device=torch.device('cuda:0'))
        with patch.object(cuda, 'sys', SimpleNamespace(platform='linux')) as host, \
                patch.object(torch.version, 'hip', None), \
                patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'get_device_capability') as capability:
            for platform in ('linux', 'win32'):
                with self.subTest(platform=platform):
                    host.platform = platform
                    for sm in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0), (12, 1)):
                        capability.return_value = sm
                        self.assertEqual(boost.boost_capability(model.load_device), sm)
                    for sm in ((7, 0), (7, 5)):
                        capability.return_value = sm
                        with self.assertLogs(boost.log, 'WARNING') as warnings:
                            self.assertIs(boost.RSAnimaBoost().patch(model)[0], model)
                        self.assertIn('using standard sampling', warnings.output[0])
            host.platform = 'darwin'
            capability.return_value = (8, 9)
            self.assertIsNone(boost.boost_capability(model.load_device))

    def test_moss_routes_windows_bundled_kernels_only_for_supported_architectures(self):
        moss = importlib.import_module(pkg.__name__ + '.moss_boost')
        cuda = importlib.import_module(pkg.__name__ + '.anima_boost_cuda')
        attention = SimpleNamespace(attention_pytorch=lambda: None)
        patches = {'comfy.ldm.modules.attention': attention}
        with patch.object(cuda, 'sys', SimpleNamespace(platform='win32')), patch.dict(sys.modules, patches), \
                patch.object(torch.version, 'hip', None), patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'get_device_capability') as capability:
            for sm in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0), (12, 1)):
                capability.return_value = sm
                boost = moss.MossAttentionBoost('cuda:0', {})
                self.assertTrue(boost.advanced)
                self.assertIs(boost.backend, attention.attention_pytorch)

    def test_packaged_boost_binds_cuda_driver_on_linux_and_windows(self):
        cuda = importlib.import_module(pkg.__name__ + '.anima_boost_cuda')
        self.addCleanup(cuda._driver.cache_clear)
        self.addCleanup(cuda._encode_tensor_map.cache_clear)
        symbols = ('cuModuleLoadData', 'cuModuleGetFunction', 'cuModuleUnload', 'cuFuncSetAttribute', 'cuLaunchKernel')
        for platform in ('linux', 'win32'):
            with self.subTest(platform=platform):
                cuda._driver.cache_clear()
                cuda._encode_tensor_map.cache_clear()
                driver = SimpleNamespace(**{name: Mock() for name in symbols})
                with patch.object(cuda, 'sys', SimpleNamespace(platform=platform)), \
                        patch.object(cuda.ct, 'CDLL', return_value=driver) as linux, \
                        patch.object(cuda.ct, 'WinDLL', return_value=driver, create=True) as windows:
                    self.assertIs(cuda._driver(), driver)
                    self.assertIs(cuda._driver(), driver)
                    if platform == 'win32':
                        windows.assert_called_once_with('nvcuda.dll', winmode=0x00000800)
                        linux.assert_not_called()
                    else:
                        linux.assert_called_once_with('libcuda.so.1')
                        windows.assert_not_called()
                    for name in symbols:
                        self.assertIs(getattr(driver, name).restype, cuda.ct.c_int)
                    self.assertEqual(len(driver.cuLaunchKernel.argtypes), 11)
                    with self.assertRaisesRegex(RuntimeError, 'cuTensorMapEncodeTiled'):
                        cuda._encode_tensor_map()
                    driver.cuTensorMapEncodeTiled = Mock()
                    self.assertIs(cuda._encode_tensor_map(), driver.cuTensorMapEncodeTiled)
                    self.assertEqual(len(driver.cuTensorMapEncodeTiled.argtypes), 12)

    def test_anima_boost_falls_back_when_packaged_kernel_cannot_load(self):
        boost = importlib.import_module(pkg.__name__ + '.anima_boost')
        cuda = importlib.import_module(pkg.__name__ + '.anima_boost_cuda')
        self.addCleanup(boost._backend.cache_clear)
        device = torch.device('cuda:0')
        with patch.object(torch.cuda, 'get_device_capability', return_value=(12, 0)):
            for error in (FileNotFoundError('kernel bundle'), OSError('nvcuda.dll'),
                          RuntimeError('NVIDIA CUDA driver does not export cuModuleLoadData')):
                with self.subTest(error=error):
                    boost._backend.cache_clear()
                    with patch.object(cuda, 'load_adaln', side_effect=error) as load:
                        with self.assertLogs(boost.log, 'WARNING'):
                            self.assertIsNone(boost._backend(device))
                        self.assertIsNone(boost._backend(device))
                        load.assert_called_once_with(device)

    def test_moss_boost_falls_back_when_packaged_attention_cannot_load(self):
        moss = importlib.import_module(pkg.__name__ + '.moss_boost')
        kernels = importlib.import_module(pkg.__name__ + '.moss_boost_attention')
        q = torch.zeros((1, 2, 4), dtype=torch.bfloat16)
        mask = q.new_zeros((2, 2))
        for error in (OSError('nvcuda.dll'), RuntimeError('NVIDIA CUDA driver does not export cuModuleLoadData')):
            with self.subTest(error=error):
                boost = moss.MossAttentionBoost('cpu', {})
                boost.active = True
                backend = Mock()
                with patch.object(kernels, 'masked_attention', side_effect=error) as load:
                    for _ in range(2):
                        self.assertIsNone(boost.kernel_attention(backend, q, q, q, 1, mask))
                    load.assert_called_once_with(q, q, q, 1, mask)
                self.assertEqual(boost.audit['attention_kernel_fallbacks'], 1)
                backend.assert_not_called()

    def test_anima_projection_uses_the_cubin_for_the_selected_gpu(self):
        cuda = importlib.import_module(pkg.__name__ + '.anima_boost_cuda')
        x = torch.zeros((1, 128, 4), dtype=torch.bfloat16)
        weight = x.new_zeros((256, 4))
        with patch.object(torch.cuda, 'device'), patch.object(torch.cuda, 'current_stream'), \
                patch.object(cuda.portable_cuda, 'prefer_ptx', return_value=False), patch.object(cuda, '_load_kernel') as load:
            for sm, arch, grid in (((8, 6), '86', (2, 1, 1)), ((8, 9), '89', (1, 1, 1)),
                                    ((12, 0), '120', (2, 1, 1))):
                cuda.project(x, weight, kind='qkv', capability=sm)
                load.assert_called_with(x.device, arch, 'projection-linear-0-0')
                self.assertEqual(load.return_value.call_args.args[0], grid)

    def test_lora_mode_belongs_to_lora_node_and_is_saved_in_png_and_webp(self):
        from dataclasses import replace
        builder = importlib.import_module(pkg.__name__ + '.character_builder')
        host = SimpleNamespace(KSampler=SimpleNamespace(SAMPLERS=['euler_ancestral'], SCHEDULERS=['sgm_uniform']))
        with patch.dict(sys.modules, {'comfy.samplers': host}):
            optional = n.RSMultiCharacterSampler.INPUT_TYPES()['optional']
        self.assertNotIn('lora_application_mode', optional)
        with patch.dict(sys.modules, {'folder_paths': SimpleNamespace(get_filename_list=lambda _: [])}):
            lora_inputs = builder.RSMultiCharacterLoRA.INPUT_TYPES()
        self.assertEqual(list(lora_inputs['required'])[-1], 'character10_lora_clip_strength')
        self.assertEqual(lora_inputs['optional']['lora_application_mode'][0], ['normal', 'precision', 'token'])
        self.assertEqual(lora_inputs['optional']['lora_application_mode'][1]['default'], 'precision')
        with tempfile.TemporaryDirectory() as folder:
            for mode in ('normal', 'precision', 'token'):
                pipe = replace(self.pipe, lora_application_mode=mode)
                record = m.build_record(pipe, self.settings, {}, [[.8,.2],[.2,.8]], {'spatial_slots':2})
                for fmt in m.FORMATS:
                    path = m.save_image(Image.new('RGB', (48, 32)), Path(folder)/fmt, record, fmt)
                    with Image.open(path) as image:
                        restored = m.pipe_from_record(m.read_record(image))
                    self.assertEqual(restored.lora_application_mode, mode)
                    self.assertEqual(restored.characters, pipe.characters)

    def test_old_images_default_to_precision_and_invalid_metadata_is_rejected(self):
        record = copy.deepcopy(self.record)
        record['rs_multicharacter'].pop('lora_application_mode', None)
        self.assertEqual(m.pipe_from_record(record).lora_application_mode, 'precision')
        for invalid in ('fastest', None, True, []):
            record['rs_multicharacter']['lora_application_mode'] = invalid
            with self.assertRaisesRegex(ValueError, 'normal, precision or token'):
                m.pipe_from_record(record)

    def test_malformed_metadata_rejected(self):
        for record in ({}, {"v4_prompt":None}):
            with self.assertRaises(ValueError):
                m.pipe_from_record(record)
        for field in ("version","engine"):
            record = copy.deepcopy(self.record)
            record["rs_multicharacter"][field] = "unknown"
            with self.assertRaises(ValueError):
                m.pipe_from_record(record)
        record = copy.deepcopy(self.record)
        record["v4_prompt"]["caption"]["char_captions"][0]["centers"].append({"x":.4,"y":.4})
        with self.assertRaises(ValueError):
            m.pipe_from_record(record)

    def test_no_metadata_reports_error(self):
        with self.assertRaisesRegex(ValueError,"No character metadata"):
            m.read_record(Image.new("RGB",(8,8)))

    def test_metadata_cannot_inject_nan_or_non_object(self):
        for text in ('{"seed":NaN}', '[]', 'null', '"test"'):
            with self.assertRaises(ValueError):
                m.object_json(text)

    def test_restored_settings_validated_before_sampling(self):
        host = SimpleNamespace(KSampler=SimpleNamespace(
            SAMPLERS=["euler_ancestral"], SCHEDULERS=["sgm_uniform"]))
        with patch.dict(sys.modules, {"comfy.samplers": host}):
            n.validate_settings(self.settings)
            full_hd = dict(self.settings, width=1920, height=1080, steps=1, cfg=0.)
            for family in ("SDXL", "SD1.5"):
                n.validate_settings(full_hd, family)
            with self.assertRaises(ValueError):
                n.validate_settings(full_hd, "Anima")
            n.validate_settings(dict(full_hd, width=7680, height=4320, steps=10000,
                                     cfg=100., boundary_hold_steps=10000), "Anima")
            for key,value in (("seed",-1),("steps",0),("width",1153),("cfg",float("inf")),("sampler_name","unknown"),("scheduler","unknown"),("boundary_hold_steps",False)):
                with self.assertRaises(ValueError):
                    n.validate_settings({**self.settings,key:value})

    def test_host_inventory_retains_defaults_and_accepts_new_choices(self):
        host = SimpleNamespace(KSampler=SimpleNamespace(
            SAMPLERS=["euler", "euler_ancestral", "dpmpp_2m_cfg_pp", "future_sampler"],
            SCHEDULERS=["simple", "sgm_uniform", "future_scheduler"]))
        with patch.dict(sys.modules, {"comfy.samplers": host}):
            required = n.RSMultiCharacterSampler.INPUT_TYPES()["required"]
            for key, choices in (("sampler_name", host.KSampler.SAMPLERS), ("scheduler", host.KSampler.SCHEDULERS)):
                self.assertEqual(required[key][0], choices)
                self.assertEqual(required[key][1]["default"], n.DEFAULTS[key])
                required[key][0].append("local_mutation")
                self.assertNotIn("local_mutation", choices)
            for sampler in host.KSampler.SAMPLERS:
                for scheduler in host.KSampler.SCHEDULERS:
                    with self.subTest(sampler=sampler, scheduler=scheduler):
                        n.validate_settings({**self.settings, "sampler_name": sampler, "scheduler": scheduler})
            host.KSampler.SAMPLERS.append("newly_registered")
            self.assertIn("newly_registered", n.RSMultiCharacterSampler.INPUT_TYPES()["required"]["sampler_name"][0])

    def test_nondefault_sampler_metadata_replay_requires_available_choices(self):
        settings = {**self.settings, "sampler_name": "dpmpp_2m_sde_gpu", "scheduler": "beta"}
        record = m.build_record(self.pipe, settings, {}, [[.8,.2],[.2,.8]], {"spatial_slots":2})
        host = SimpleNamespace(KSampler=SimpleNamespace(
            SAMPLERS=["euler_ancestral", "dpmpp_2m_sde_gpu"], SCHEDULERS=["sgm_uniform", "beta"]))
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {"comfy.samplers": host}):
            for fmt in m.FORMATS:
                with self.subTest(format=fmt):
                    path = m.save_image(Image.new("RGB", (32, 32)), Path(folder)/fmt, record, fmt)
                    with Image.open(path) as image:
                        pipe = m.pipe_from_record(m.read_record(image))
                    restored = json.loads(pipe.generation_json)["settings"]
                    self.assertEqual(restored, settings)
                    n.validate_settings(restored)
            host.KSampler.SAMPLERS.remove("dpmpp_2m_sde_gpu")
            with self.assertRaisesRegex(ValueError, "Sampler 'dpmpp_2m_sde_gpu'.*unavailable"):
                n.validate_settings(restored)
            host.KSampler.SAMPLERS.append("dpmpp_2m_sde_gpu")
            host.KSampler.SCHEDULERS.remove("beta")
            with self.assertRaisesRegex(ValueError, "Scheduler 'beta'.*unavailable"):
                n.validate_settings(restored)

    def test_provenance_omits_graph_and_secret_values(self):
        graph={"1":{"class_type":"UNETLoader","inputs":{"unet_name":"anima.safetensors","weight_dtype":"default","token":"DO_NOT_COPY"}},
            "2":{"class_type":"LoraLoaderModelOnly","inputs":{"model":["1",0],"lora_name":"style.safetensors","strength_model":1.}},
            "3":{"class_type":"RSMultiCharacterSampler","inputs":{"model":["2",0]}}}
        record=m.graph_assets(graph,"3")
        self.assertEqual([v["node"] for v in record["loaders"]],["UNETLoader","LoraLoaderModelOnly"])
        self.assertNotIn("DO_NOT_COPY",json.dumps(record))
        self.assertNotIn("model",record["loaders"][1])


if __name__ == "__main__":
    unittest.main()
