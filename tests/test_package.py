import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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
        self.assertTrue((root / "docs" / f"release-{version}.md").is_file())
        for readme in root.glob("README*.md"):
            with self.subTest(readme=readme.name):
                self.assertIn(f"docs/release-{version}.md", readme.read_text(encoding="utf-8"))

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
            for key,value in (("seed",-1),("steps",1),("width",1153),("cfg",float("inf")),("sampler_name","unknown"),("scheduler","unknown"),("boundary_hold_steps",False)):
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
