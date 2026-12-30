import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pkg = Path(__file__).resolve().parents[1].name
d = importlib.import_module(pkg + ".detailer")
c = importlib.import_module(pkg + ".characters")
b = importlib.import_module(pkg + ".detector_bundle")
m = importlib.import_module(pkg + ".metadata")
r = importlib.import_module(pkg + ".mask_repair")
progress = importlib.import_module(pkg + ".tagger_progress")


@contextmanager
def temporary_modules(mapping):
    # Restore only the mocked names, retaining modules lazily imported by torch.
    missing = object()
    previous = {key:sys.modules.get(key, missing) for key in mapping}
    sys.modules.update(mapping)
    try:
        yield
    finally:
        for key,value in previous.items():
            if value is missing: sys.modules.pop(key,None)
            else: sys.modules[key] = value


class FakeDetector:
    def __init__(self, masks=None):
        self.masks = masks
        self.calls = 0

    def detect(self, image, *args, **kwargs):
        self.calls += 1
        masks = self.masks
        if masks is None:
            masks = np.zeros((2, 48, 64), np.float32)
            masks[0, 8:25, 8:28] = 1
            masks[1, 8:25, 27:48] = 1
        from types import SimpleNamespace
        regions = [SimpleNamespace(bbox=r.bounds(mask), crop_region=(0, 0, 64, 48), cropped_mask=mask) for mask in masks]
        return (48, 64), regions


class FakeTagger:
    def __init__(self, ambiguous=False):
        self.ambiguous = ambiguous
        self.calls = 0

    def score(self, images):
        self.calls += 1
        if self.ambiguous:
            return [{"black_hair": .8, "blonde_hair": .8} for _ in images]
        return [{"black_hair": .9, "blonde_hair": .1}, {"blonde_hair": .95, "black_hair": .1}][:len(images)]


class DetailerTests(unittest.TestCase):
    def setUp(self):
        self.pipe = c.CharacterPipe((c.Character("1girl, (black hair:1.2)", "hat"), c.Character("1girl, blonde hair", "glasses")), "cafe", "bad anatomy")
        self.image = torch.rand(1, 48, 64, 3)
        self.host = NS(KSampler=NS(SAMPLERS=["euler_ancestral"], SCHEDULERS=["sgm_uniform"]))
        self.host_patch = temporary_modules({
            "comfy.samplers": self.host,
            "comfy_execution.graph": NS(ExecutionBlocker=lambda message: NS(message=message)),
        })
        self.host_patch.__enter__()
        self.sample_calls = []

    def tearDown(self):
        self.host_patch.__exit__(None,None,None)

    def run_detail(self, **changes):
        options = dict(image=self.image, model=object(), clip=object(), vae=object(), character_pipe=self.pipe,
                       detectors=b.DetectionBundle(FakeDetector()), tagger=FakeTagger(), autosave=False, seed=2**64-1)
        options.update(changes)
        def sample(crop, mask, **kw):
            self.sample_calls.append((crop.clone(), mask.clone(), kw))
            if kw.get("boost") is not None:
                kw["boost"]["adaln_calls"] = 3
            return torch.zeros_like(crop), (768, 768)
        with patch.object(d, "_sample_crop", side_effect=sample):
            return d.RSMultiCharacterDetailer().detail(**options)

    def test_original_prompts_seed_wrap_frozen_crops_disjoint_edit_and_outside_pixels(self):
        result = self.run_detail()
        out, mask, pipe, report, close_up = result["result"]
        self.assertIsNone(close_up.message)
        self.assertEqual(json.loads(report)["edited"], 2)
        self.assertEqual(self.sample_calls[0][2]["positive"], "cafe, 1girl, (black hair:1.2)")
        self.assertEqual(self.sample_calls[1][2]["negative"], "bad anatomy, glasses")
        self.assertEqual([x[2]["seed"] for x in self.sample_calls], [2**64-1, 0])
        coverage = torch.zeros(48,64)
        for (crop, mask_part, _), region in zip(self.sample_calls,json.loads(report)["regions"]):
            x1,y1,x2,y2 = region["crop"]
            torch.testing.assert_close(crop, self.image[:,y1:y2,x1:x2])
            coverage[y1:y2,x1:x2] += mask_part
        self.assertLessEqual(coverage.max(),1)
        self.assertTrue(torch.equal(out[mask == 0], self.image[mask == 0]))
        self.assertTrue((out[mask > 0] != self.image[mask > 0]).any())
        self.assertEqual(pipe.characters, self.pipe.characters)
        self.assertIsNone(self.pipe.generation_json)

    def test_ambiguous_regions_retry_then_preserve_source(self):
        tagger = FakeTagger(True)
        out, mask, _, report, _ = self.run_detail(tagger=tagger)["result"]
        self.assertTrue(torch.equal(out, self.image))
        self.assertEqual(mask.sum(), 0)
        self.assertEqual(tagger.calls, 2)
        self.assertEqual(self.sample_calls, [])
        self.assertEqual(json.loads(report)["status"], "no_confident_matches")

    def test_limit_and_no_detections_are_explicit(self):
        result = self.run_detail(max_regions=1)
        report = json.loads(result["result"][3])
        self.assertEqual(report["edited"], 1)
        self.assertEqual(report["regions"][1]["reason"], "max_regions")
        result = self.run_detail(detectors=b.DetectionBundle(FakeDetector([])))
        self.assertEqual(json.loads(result["result"][3])["status"], "no_detections")

    def test_single_character_needs_no_tagger(self):
        result = self.run_detail(character_pipe=c.CharacterPipe((c.Character("person"),)), tagger=None)
        self.assertEqual(json.loads(result["result"][3])["edited"], 2)

    def test_boost_reports_only_sampled_regions(self):
        result = self.run_detail(anima_boost=True, max_regions=1)
        report = json.loads(result["result"][3])
        self.assertEqual(report["regions"][0]["anima_boost"], {"adaln_calls": 3})
        self.assertNotIn("anima_boost", report["regions"][1])
        detail = json.loads(result["result"][2].generation_json)["detail_history"][-1]
        self.assertTrue(detail["settings"]["anima_boost"])
        self.assertIn("1/1 crops", result["ui"]["text"][-1])

    def test_close_up_runs_unmasked_img2img_and_returns_exact_size_batch(self):
        vae = NS(spacial_compression_encode=lambda: 8)
        samples = []

        def sample(pixels, **settings):
            samples.append((pixels, settings))
            settings["boost"]["adaln_calls"] += 3
            return pixels

        with patch.object(d, "_sample_pixels", side_effect=sample):
            result = self.run_detail(close_up_i2i=True, close_up_width=193, close_up_height=257, vae=vae, anima_boost=True)
        image, mask, _, raw_report, close_ups = result["result"]
        self.assertIs(image, self.image)
        self.assertFalse(mask.any())
        self.assertEqual(self.sample_calls, [])
        self.assertEqual(close_ups.shape, (2, 257, 193, 3))
        self.assertEqual(samples[0][1]["positive"], "close-up, face focus, 1girl, (black hair:1.2)")
        report = json.loads(raw_report)
        self.assertEqual(report["close_up_size"], [193, 257])
        self.assertEqual(report["regions"][0]["anima_boost"], {"adaln_calls": 3})
        self.assertIn("2/2 crops", result["ui"]["text"][-1])
        self.assertEqual([region["close_up_index"] for region in report["regions"]], [1, 2])
        self.assertEqual([region["crop"] for region in report["regions"]], [[0, 0, 36, 48], [19, 0, 55, 48]])
        for index, (pixels, settings) in enumerate(samples):
            self.assertEqual(pixels.shape, (1, 272, 208, 3))
            self.assertNotIn("noise_mask", settings)
            left, top, right, bottom = report["regions"][index]["crop"]
            expected = d._resize(self.image[:, top:bottom, left:right], (257, 193)).clamp(0, 1)[0]
            torch.testing.assert_close(pixels[0, 7:264, 7:200], expected)
            torch.testing.assert_close(close_ups[index], expected)

    def test_close_up_refines_conditioning_by_actual_crop_after_matching(self):
        pipe = c.CharacterPipe((
            c.Character('alpha, (black hair, black pants:1.25), blue eyes, silver necklace, red shirt, smile', "hat"),
            c.Character("beta, blonde hair", "glasses"),
        ), '2girls, full body, sky, lush greenery, from below, soft lighting, artist:example, "keep, sky, intact"',
            "bad anatomy")

        vae = NS(spacial_compression_encode=lambda: 8)
        tagger = NS(score=lambda images: [{"red_shirt": .9}, {"blonde_hair": .95}][:len(images)])
        with patch.object(d, "_sample_pixels", side_effect=lambda pixels, **_: pixels) as sample:
            for factor, width, height, refine in (
                (1.0, 128, 128, True), (3.0, 128, 128, True),
                (1.0, 128, 512, True), (1.0, 128, 128, False),
            ):
                with self.subTest(factor=factor, size=(width, height), refine=refine):
                    sample.reset_mock()
                    result = self.run_detail(character_pipe=pipe, vae=vae, tagger=tagger, close_up_i2i=True,
                        crop_factor=factor, close_up_width=width, close_up_height=height,
                        close_up_refine_prompt=refine)
                    positive = sample.call_args_list[0].kwargs["positive"]
                    self.assertIn("alpha", positive)
                    self.assertNotIn("beta", positive)
                    includes_shoulders = factor > 1 or height > width or not refine
                    self.assertIn("blue eyes", positive)
                    self.assertIn("smile", positive)
                    self.assertEqual("silver necklace" in positive, includes_shoulders)
                    self.assertEqual("red shirt" in positive, includes_shoulders)
                    self.assertEqual("lush greenery" in positive, factor > 1 or not refine)
                    self.assertEqual("full body" in positive, not refine)
                    self.assertEqual("2girls" in positive, not refine)
                    self.assertIn("(black hair:1.25)" if refine else "(black hair, black pants:1.25)", positive)
                    self.assertIn('from below, soft lighting, artist:example, "keep, sky, intact"', positive)
                    self.assertEqual(sample.call_args_list[0].kwargs["negative"], "bad anatomy, hat")
                    self.assertEqual(result["result"][2].prompt, pipe.prompt)

    def test_close_up_keeps_body_details_as_crop_expands_but_drops_wider_framing(self):
        face = (240, 100, 280, 140)
        prompt = "close-up of her smiling face, eye focus, wide shot, necklace, denim jacket, black pants, shoes"
        for factor, expected in (
            (1, "close-up of her smiling face, eye focus"),
            (3, "close-up of her smiling face, eye focus, necklace, denim jacket"),
            (8, "close-up of her smiling face, eye focus, necklace, denim jacket, black pants"),
        ):
            with self.subTest(factor=factor):
                crop = d._close_up_frame(face, 640, 480, factor, 1)
                self.assertEqual(d.refine_close_up_prompt(prompt, face, crop), expected)

    def test_close_up_refines_converted_nai_groups_and_preserves_negative(self):
        pipe = c.CharacterPipe((c.Character("1girl, 1.2::full body, brown eyes::, -1::glasses ::", "hat"),),
                               "masterpiece, close-up, white background", "bad anatomy", "NovelAI")
        vae = NS(spacial_compression_encode=lambda: 8)
        with patch.object(d, "_sample_pixels", side_effect=lambda pixels, **_: pixels) as sample:
            self.run_detail(character_pipe=pipe, vae=vae, close_up_i2i=True, crop_factor=1, tagger=None)
        self.assertEqual(sample.call_args.kwargs["positive"],
                         "close-up, face focus, masterpiece, white background, 1girl, (brown eyes:1.2)")
        self.assertEqual(sample.call_args.kwargs["negative"], "bad anatomy, hat, glasses")

    def test_close_up_frames_edge_faces_and_pads_only_if_the_face_cannot_fit(self):
        for bbox, aspect, rect in (
            ((180, 1, 200, 21), .5, (160, 0, 200, 80)),
            ((2, 75, 34, 96), 2, (0, 58, 84, 100)),
            ((0, 10, 120, 90), .25, (0, -190, 120, 290)),
        ):
            with self.subTest(bbox=bbox, aspect=aspect):
                self.assertEqual(d._close_up_frame(bbox, 200, 100, 2, aspect), rect)

        image = torch.linspace(0, 1, 100)[None, :, None, None].expand(1, 100, 200, 3)
        vae = NS(spacial_compression_encode=lambda: 8)
        with patch.object(d, "_sample_pixels", side_effect=lambda pixels, **_: pixels):
            close_up, size = d._sample_close_up(image, (0, -190, 120, 290), 128, 512, vae=vae)
        self.assertEqual(size, (128, 512))
        expected = d._resize(image[:, :, :120], (106, 128)).clamp(0, 1)
        torch.testing.assert_close(close_up[:, 203:309], expected)
        torch.testing.assert_close(close_up[:, :203], expected[:, :1].expand(-1, 203, -1, -1))
        torch.testing.assert_close(close_up[:, 309:], expected[:, -1:].expand(-1, 203, -1, -1))

    def test_close_up_with_no_detection_blocks_only_close_up_output(self):
        result = self.run_detail(close_up_i2i=True, detectors=b.DetectionBundle(FakeDetector([])))
        image, _, _, report, close_up = result["result"]
        self.assertIs(image, self.image)
        self.assertEqual(json.loads(report)["status"], "no_detections")
        self.assertIsNone(close_up.message)

    def test_autosave_separates_detail_image_and_each_close_up(self):
        with tempfile.TemporaryDirectory() as temp:
            def save_path(prefix, output):
                subfolder, filename = prefix.replace("%year%-%month%-%day%", "2026-11-17").rsplit("/", 1)
                folder = Path(output) / subfolder
                folder.mkdir(parents=True, exist_ok=True)
                return str(folder), filename, 1, subfolder, prefix

            folders = NS(get_save_image_path=save_path, get_output_directory=lambda: temp)
            vae = NS(spacial_compression_encode=lambda: 8)
            with temporary_modules({"folder_paths": folders}), \
                 patch.object(d, "_sample_pixels", side_effect=lambda pixels, **_: pixels):
                detail = self.run_detail(autosave=True)
                close_up = self.run_detail(autosave=True, close_up_i2i=True, vae=vae,
                                           close_up_width=129, close_up_height=137)
                empty = self.run_detail(autosave=True, close_up_i2i=True, detectors=b.DetectionBundle(FakeDetector([])))

            self.assertNotIn("images", empty["ui"])
            self.assertEqual([item["subfolder"] for item in detail["ui"]["images"]], ["2026-11-17/detailer"])
            self.assertEqual([item["subfolder"] for item in close_up["ui"]["images"]], ["2026-11-17/close_up"] * 2)
            self.assertEqual(sorted(path.name for path in (Path(temp) / "2026-11-17" / "close_up").iterdir()),
                             ["RS_MC_close_up_00001_.png", "RS_MC_close_up_00002_.png"])
            for index, item in enumerate(close_up["ui"]["images"], start=1):
                with Image.open(Path(temp) / item["subfolder"] / item["filename"]) as saved:
                    self.assertEqual(saved.size, (129, 137))
                    record = json.loads(saved.info["Comment"])
                    self.assertEqual((record["width"], record["height"]), saved.size)
                    self.assertEqual(record["rs_close_up"]["close_up_index"], index)

    def test_invalid_inputs_fail_before_detection_or_sampling(self):
        for change in ({"tagger":None}, {"detectors":b.DetectionBundle()}, {"denoise":0}, {"denoise":float("nan")},
                       {"steps":True}, {"seed":-1}, {"max_regions":65}, {"fill_holes":"false"}, {"anima_boost":"false"},
                       {"image":self.image.repeat(2,1,1,1)}, {"sampler_name":"missing"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_detail(**change)
        self.assertEqual(self.sample_calls, [])

    def test_nonfinite_mask_rejected(self):
        mask = np.ones((1,48,64), np.float32)
        mask[0,5,5] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.run_detail(detectors=b.DetectionBundle(FakeDetector(mask)))

    def test_segm_precedence_off_and_no_unused_model_download(self):
        loaded = []
        class Provider:
            def doit(self, name):
                loaded.append(name)
                return "bbox", "segm"
        with patch.object(b, "available_models", return_value=([b.DEFAULT_SEGM], [])), \
             patch.object(b, "provider", return_value=Provider), patch.object(b, "ensure_detection_model") as download:
            bundle, = b.RSMultiCharacterDetectionLoader().load(face_bbox_model="invalid-unused", sam_model="invalid-unused")
            self.assertEqual(bundle, b.DetectionBundle("segm", primary_model_name=b.DEFAULT_SEGM))
            self.assertEqual(loaded, [b.DEFAULT_SEGM])
            download.assert_called_once()
            download.reset_mock()
            bundle, = b.RSMultiCharacterDetectionLoader().load(face_segm_model="OFF")
            self.assertEqual(bundle, b.DetectionBundle())
            download.assert_not_called()

    def test_repair_fills_small_eye_hole_and_retains_disjoint_ownership(self):
        masks = np.zeros((2,100,130),bool)
        masks[0,5:95,5:85] = True
        masks[0,40:44,40:44] = False
        masks[1,5:95,75:125] = True
        _, fixed, reports = r.plan_masks(masks, dilation=8)
        self.assertTrue(fixed[0,40:44,40:44].all())
        self.assertFalse((fixed[0] & fixed[1]).any())
        self.assertGreater(reports[0]["repair_added_pixels"],0)

    def test_nai_syntax_converted_only_at_encoding_boundary(self):
        original = c.CharacterPipe((c.Character("1girl, 1.2::black hair::", "hat"),), "1.1::cafe::", "bad", "NovelAI")
        result = self.run_detail(character_pipe=original, tagger=None)
        self.assertIn("(black hair:1.2)", self.sample_calls[0][2]["positive"])
        self.assertEqual(result["result"][2].characters, original.characters)

    def test_detail_metadata_round_trip_keeps_origin_and_appends_history(self):
        settings = {"seed":55, "steps":30, "cfg":4., "width":64, "height":48, "sampler_name":"euler_ancestral", "scheduler":"sgm_uniform"}
        original = m.build_record(self.pipe, settings, {}, [], {"spatial_slots":2})
        origin_pipe = m.pipe_from_record(original)
        result = self.run_detail(character_pipe=origin_pipe)
        enriched = result["result"][2]
        for _ in range(2):
            record = d.detail_record(enriched,64,48,{"seed":9}, {}, {})
            with tempfile.TemporaryDirectory() as folder:
                for fmt in m.FORMATS:
                    path = m.save_image(Image.new("RGB",(64,48)),Path(folder)/"output",record,fmt)
                    with Image.open(path) as image:
                        restored = m.read_record(image)
                        self.assertNotIn("workflow", image.info)
                        self.assertEqual(restored["seed"],55)
                        self.assertEqual(restored["rs_multicharacter"]["settings"],settings)
                        enriched = m.pipe_from_record(restored)
        self.assertEqual(len(json.loads(enriched.generation_json)["detail_history"]),3)

    def test_detail_metadata_keeps_current_pose_and_interaction_from_direct_pipe(self):
        from dataclasses import replace
        from importlib import import_module
        masks = import_module(pkg + '.region_mask')
        region = masks.prepare_mask(torch.ones(48, 64), margin=0)
        character = replace(self.pipe.characters[0], region_mask=region,
                            body_parts=(('head', region),), body_part_strength=.2)
        interaction = json.dumps(dict(preset='delay6', delay_steps=6, decrement=.2))
        direct = replace(self.pipe, characters=(character,), interaction_json=interaction)
        # The returned pipe must work for another sampler/detail pass before saving.
        detailed = self.run_detail(character_pipe=direct)['result'][2]
        self.assertEqual(detailed.characters, direct.characters)
        self.assertEqual(detailed.interaction_json, interaction)
        stale = m.build_record(self.pipe, {'seed': 55, 'steps': 30, 'cfg': 4.,
            'width': 64, 'height': 48, 'sampler_name': 'euler_ancestral',
            'scheduler': 'sgm_uniform'}, {}, [], {'spatial_slots': 2})['rs_multicharacter']
        stale.update(body_parts=[[], []], body_part_strengths=[0., 0.],
                     interaction=dict(preset='baseline', delay_steps=6, decrement=.2))
        for source in (direct, replace(direct, generation_json=json.dumps(stale))):
            record = d.detail_record(source, 64, 48, {'seed': 9}, {}, {})
            with tempfile.TemporaryDirectory() as folder:
                for fmt in m.FORMATS:
                    path = m.save_image(Image.new('RGB', (64,48)), Path(folder)/'detail', record, fmt)
                    with Image.open(path) as image:
                        restored = m.pipe_from_record(m.read_record(image))
                    self.assertEqual(restored.characters, source.characters)
                    self.assertEqual(json.loads(restored.interaction_json), json.loads(interaction))
            self.assertEqual(len(record['rs_multicharacter']['detail_history']), 1)

        cleared = replace(direct, characters=(self.pipe.characters[0],), interaction_json=None,
                          generation_json=json.dumps(stale))
        restored = m.pipe_from_record(d.detail_record(cleared, 64, 48, {'seed': 9}, {}, {}))
        self.assertEqual(restored.characters, cleared.characters)
        self.assertIsNone(restored.interaction_json)

    def test_crop_sampler_supports_2d_and_anima_single_frame_latents(self):
        for video in (False,True):
            class VAE:
                def spacial_compression_encode(self): return 8
                def encode(self, pixels):
                    self.pixels = pixels
                    return torch.zeros((1,16,1,16,16) if video else (1,4,16,16))
                def decode(self, latent):
                    return self.pixels[:,None] if video else self.pixels
            observed = []
            def sample(*args, **kw):
                observed.append((args[8],kw))
                return (args[8],)
            clip = NS(tokenize=lambda t:t, encode_from_tokens_scheduled=lambda t:t)
            with temporary_modules({"nodes":NS(common_ksampler=sample)}):
                out, size = d._sample_crop(self.image, torch.ones(48,64), model=None, clip=clip, vae=VAE(),
                    positive="face", negative="bad", seed=1,steps=20,cfg=4.,sampler_name="euler_ancestral",
                    scheduler="sgm_uniform",denoise=.25,guide_size=128,max_size=256)
            self.assertEqual(out.shape,self.image.shape)
            self.assertEqual(observed[0][0]["samples"].ndim,5 if video else 4)
            self.assertEqual(observed[0][0]["noise_mask"].ndim,3)
            self.assertEqual(observed[0][1]["denoise"],.25)

    def test_crop_boost_counts_on_a_private_clone_of_an_upstream_boost(self):
        boost_module = importlib.import_module(pkg + ".anima_boost")

        class Model:
            def __init__(self):
                self.model_options = {"transformer_options": {}}

            def get_wrappers(self, _, key):
                return [True] if key == boost_module.BOOST_KEY else []

            def clone(self):
                return Model()

        class VAE:
            def spacial_compression_encode(self): return 8
            def encode(self, pixels): return pixels.movedim(-1, 1)
            def decode(self, latent): return latent.movedim(1, -1)

        def sample(sample_model, *args, **kwargs):
            self.assertIsNot(sample_model, model)
            sample_model.model_options["transformer_options"][boost_module.COUNT_ADALN]()
            return (args[-1],)

        model, audit = Model(), {"adaln_calls": 0}
        clip = NS(tokenize=lambda text: text, encode_from_tokens_scheduled=lambda tokens: tokens)
        wrappers = NS(WrappersMP=NS(DIFFUSION_MODEL="diffusion_model"))
        with temporary_modules({"nodes": NS(common_ksampler=sample), "comfy.patcher_extension": wrappers}), \
             patch.object(boost_module, "patch_anima_boost", return_value=model):
            d._sample_crop(self.image, torch.ones(48, 64), model=model, clip=clip, vae=VAE(),
                           positive="face", negative="bad", seed=1, steps=20, cfg=4., sampler_name="euler_ancestral",
                           scheduler="sgm_uniform", denoise=.25, guide_size=128, max_size=256, boost=audit)
        self.assertEqual(audit, {"adaln_calls": 1})
        self.assertEqual(model.model_options, {"transformer_options": {}})

    def test_native_delegate_cleanup_preserves_unrelated_object_patches(self):
        boost_module = importlib.import_module(pkg + ".anima_boost")

        def boosted_forward(): pass

        def custom_forward(): pass

        setattr(boosted_forward, boost_module.BOOST_KEY, True)
        removed, removed_callbacks = [], []
        model = NS(object_patches={"block0": boosted_forward, "block1": custom_forward},
                   model=object(), get_wrappers=lambda *_: [True],
                   remove_wrappers_with_key=lambda *args: removed.append(args),
                   remove_callbacks_with_key=lambda *args: removed_callbacks.append(args))
        wrappers = NS(DIFFUSION_MODEL="diffusion_model", SAMPLER_SAMPLE="sampler_sample")
        host = NS(WrappersMP=wrappers, CallbacksMP=NS(ON_CLONE="on_clone"))
        with temporary_modules({"comfy.patcher_extension": host}):
            boost_module._remove_boost_from_delegate(NS(model=model.model), model)
            self.assertEqual(model.object_patches, {"block0": boosted_forward, "block1": custom_forward})
            boost_module._remove_boost_from_delegate(NS(model=object()), model)
        self.assertEqual(model.object_patches, {"block1": custom_forward})
        self.assertEqual(removed, [("diffusion_model", boost_module.BOOST_KEY),
                                   ("sampler_sample", boost_module.BOOST_KEY)])
        self.assertEqual(removed_callbacks, [("on_clone", boost_module.BOOST_KEY)])

    def test_matching_recognizes_literal_hair_phrases_without_rewriting_prompts(self):
        matching=importlib.import_module(pkg + ".detailer_matching")
        chars=[c.Character("long blonde hair, white blouse"),c.Character("short black hair, red jacket")]
        match=matching.match_characters({"black_hair":.95,"blonde_hair":.01,"red_eyes":.1},chars)
        self.assertEqual(match.character_index,1)
        self.assertNotIn("black hair",matching.prompt_tags("without black hair",{"black hair":.9}))
        self.assertEqual(chars[1].prompt,"short black hair, red jacket")

    def test_legacy_progress_bar_uses_global_hook(self):
        calls = []

        class LegacyProgress:
            def __init__(self, total):
                calls.append(total)

            def update_absolute(self, value, total):
                calls.append((value, total))

        with patch.dict(sys.modules, {"comfy.utils": NS(ProgressBar=LegacyProgress), "server": None}):
            reporter = progress.TaggerProgress("123")
            reporter.report("Loading", 0.25, force=True)
        self.assertEqual(calls, [1000, (250, 1000)])
        self.assertIsNone(reporter._server)

    def test_download_progress_is_separate_and_preserves_byte_counts(self):
        events=[]
        reporter=progress.TaggerProgress()
        reporter.report=lambda text,fraction=0,**kw: events.append((text,fraction))
        bar=reporter.download_bar("weights.safetensors")(total=1024*1024)
        bar.update(512*1024)
        self.assertIn("50%",events[-1][0])
        self.assertEqual(events[-1][1],.5)
        bar.close()


if __name__ == "__main__": unittest.main()
