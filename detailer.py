# SPDX-License-Identifier: GPL-3.0-only
"""Local detail correction and close-up img2img with original character prompts."""
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .sampling_limits import MAX_CFG, MAX_SIDE, MAX_STEPS
from .characters import CharacterPipe, PIPE_TYPE
from .close_up_prompt import refine_close_up_prompt
from .detection import RepairedDetector, _detect, _context_crop, _crop_box, _native_crop_mask
from .detector_bundle import DetectionBundle, detection_bundle
from .detector_prompts import append_prompt, detector_prompt, parse_detector_prompt_overrides
from .detailer_matching import Match, match_characters, selected_prompts
from .image_utils import tensor_to_pil, validate_single_image
from .metadata import FORMATS, autosave_images, captions, graph_assets, object_json, validate_format, text_region_records
from .runtime_control import check_interrupted
from .regional_lora import RegionalLoras, active_lora, lora_records


def _prompts(pipe):
    from .nai_prompts import local_prompts
    if pipe.syntax == "NovelAI":
        prompt, negative = local_prompts(pipe.prompt or "", pipe.negative_prompt or "")
    else:
        prompt, negative = pipe.prompt or "", pipe.negative_prompt or ""
    convert = local_prompts if (pipe.character_syntax or pipe.syntax) == "NovelAI" else lambda p, n: (p, n)
    chars = []
    for character in pipe.characters:
        positive, uc = convert(character.prompt, character.uc)
        chars.append(SimpleNamespace(prompt=positive, uc=uc))
    return prompt, negative, chars


def _resize(image, size):
    return F.interpolate(image.movedim(-1, 1), size=size, mode="bicubic", align_corners=False,
                         antialias=True).movedim(1, -1)


def _sample_crop(crop, mask, *, model, clip, vae, positive, negative, seed, steps, cfg,
                 sampler_name, scheduler, denoise, guide_size, max_size, lora_hook=None, lora_runtime=None,
                 boost=None):
    check_interrupted()
    height, width = crop.shape[1:3]
    ratio = int(vae.spacial_compression_encode())
    multiple = math.lcm(16, ratio)
    scale = min(guide_size / min(height, width), max_size / max(height, width))
    nh, nw = [max(multiple, int(v * scale) // multiple * multiple) for v in (height, width)]
    pixels = _resize(crop, (nh, nw)).clamp(0, 1)
    noise_mask = F.interpolate(mask[None, None].float(), size=(nh, nw), mode="nearest")[:, 0]
    decoded = _sample_pixels(pixels, model=model, clip=clip, vae=vae, positive=positive, negative=negative,
        seed=seed, steps=steps, cfg=cfg, sampler_name=sampler_name, scheduler=scheduler, denoise=denoise,
        noise_mask=noise_mask, lora_hook=lora_hook, lora_runtime=lora_runtime, boost=boost)
    return _resize(decoded.to(crop), (height, width)).clamp(0, 1), (nw, nh)


def _sample_pixels(pixels, *, model, clip, vae, positive, negative, seed, steps, cfg,
                   sampler_name, scheduler, denoise, noise_mask=None, lora_hook=None, lora_runtime=None, boost=None):
    from nodes import common_ksampler
    positive_cond = clip.encode_from_tokens_scheduled(clip.tokenize(positive))
    negative_cond = clip.encode_from_tokens_scheduled(clip.tokenize(negative))
    latent = vae.encode(pixels)
    if latent.ndim not in (4, 5) or latent.shape[0] != 1 or (latent.ndim == 5 and latent.shape[2] != 1):
        raise ValueError("Use an image VAE or Anima single-frame VAE. / 이미지용 또는 Anima 단일 프레임 VAE를 연결해 주세요.")
    if not torch.isfinite(latent).all():
        raise ValueError("VAE encoding produced nonfinite values; check the VAE and its precision.")
    if lora_hook is not None:
        import comfy.hooks
        model = model.clone()
        model.hook_mode = comfy.hooks.EnumHookMode.MinVram
        if lora_runtime is not None:
            lora_runtime.install(model)
        positive_cond = comfy.hooks.set_hooks_for_conditioning(positive_cond, lora_hook)
        negative_cond = comfy.hooks.set_hooks_for_conditioning(negative_cond, lora_hook)
    if lora_hook is not None and getattr(model, "is_dynamic", lambda: False)():
        from .anima_boost import remove_anima_boost

        remove_anima_boost(model)
        if boost is not None:
            boost["fallback_reason"] = "dynamic model with Precision LoRA"
    elif boost is not None:
        from comfy.patcher_extension import WrappersMP
        from .anima_boost import BOOST_KEY, COUNT_ADALN, boost_unavailable_reason, patch_anima_boost
        from .anima_boost_text import TEXT_KV_AUDIT

        patched = patch_anima_boost(model, clone=lora_hook is None)
        if patched.get_wrappers(WrappersMP.DIFFUSION_MODEL, BOOST_KEY):
            if patched is model and lora_hook is None:
                patched = model.clone()

            def count_adaln():
                boost["adaln_calls"] += 1

            transformer_options = patched.model_options.setdefault("transformer_options", {})
            transformer_options[COUNT_ADALN] = count_adaln
            transformer_options[TEXT_KV_AUDIT] = lambda: boost
            model = patched
        else:
            boost["fallback_reason"] = boost_unavailable_reason(model.load_device)
    latent_input = {"samples": latent}
    if noise_mask is not None:
        latent_input["noise_mask"] = noise_mask
    sampled = common_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive_cond,
                             negative_cond, latent_input, denoise=denoise)[0]
    if boost is not None and not boost["adaln_calls"]:
        boost.setdefault("fallback_reason", "kernel unavailable for this crop")
    decoded = vae.decode(sampled["samples"])
    if decoded.ndim == 5 and decoded.shape[1] == 1:
        decoded = decoded.flatten(0, 1)
    if decoded.ndim != 4 or decoded.shape[0] != 1 or decoded.shape[-1] != 3 or not torch.isfinite(decoded).all():
        raise ValueError("VAE must decode one finite RGB image. / VAE 출력이 정상적인 RGB 이미지 한 장이 아닙니다.")
    return decoded


def _close_up_frame(bbox, image_width, image_height, crop_factor, aspect):
    left, top, right, bottom = bbox
    x0, y0, x1, y1 = _crop_box((math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)),
                                image_width, image_height)
    if x1 <= x0 or y1 <= y0:
        return x0, y0, x1, y1

    face_height = max(y1 - y0, (x1 - x0) / aspect)
    fit_height = min(image_height, image_width / aspect)
    frame_height = max(face_height, min(face_height * crop_factor, fit_height))
    frame_width, frame_height = round(frame_height * aspect), round(frame_height)
    left = _frame_start(x0 + x1, frame_width, image_width)
    top = _frame_start(y0 + y1, frame_height, image_height)
    return left, top, left + frame_width, top + frame_height


def _frame_start(center_twice, extent, image_extent):
    edge = image_extent - extent
    start = (center_twice - extent) // 2
    return min(max(start, min(0, edge)), max(0, edge))


def _sample_close_up(image, rect, width, height, **sampling):
    x0, y0, x1, y1 = rect
    image_height, image_width = image.shape[1:3]
    left, top, right, bottom = _crop_box(rect, image_width, image_height)
    crop = image[:, top:bottom, left:right]

    # Only extend the image if the face cannot fit the requested ratio within the source.
    crop_left = min(width - 1, round((left - x0) * width / (x1 - x0)))
    crop_top = min(height - 1, round((top - y0) * height / (y1 - y0)))
    crop_right = max(crop_left + 1, round((right - x0) * width / (x1 - x0)))
    crop_bottom = max(crop_top + 1, round((bottom - y0) * height / (y1 - y0)))
    pixels = _resize(crop, (crop_bottom - crop_top, crop_right - crop_left)).clamp(0, 1)

    # Pad for the latent grid while leaving the requested framing and scale intact.
    multiple = math.lcm(16, int(sampling["vae"].spacial_compression_encode()))
    align_w, align_h = (-width) % multiple, (-height) % multiple
    align_left, align_top = align_w // 2, align_h // 2
    pad = (crop_left + align_left, width - crop_right + align_w - align_left,
           crop_top + align_top, height - crop_bottom + align_h - align_top)
    if any(pad):
        pixels = F.pad(pixels.movedim(-1, 1), pad, mode="replicate").movedim(1, -1)
    sample_width, sample_height = width + align_w, height + align_h
    decoded = _sample_pixels(pixels, **sampling).to(image)
    if decoded.shape[1:3] != (sample_height, sample_width):
        raise ValueError("The VAE must preserve the aligned spatial size for close-up img2img.")
    decoded = decoded[:, align_top:align_top + height, align_left:align_left + width]
    return decoded.clamp(0, 1), (sample_width, sample_height)


def _validate(settings):
    from comfy.samplers import KSampler
    ints = {"seed": (0, 2**64-1), "steps": (1, MAX_STEPS), "max_regions": (1, 64),
            "guide_size": (64, MAX_SIDE), "max_size": (64, MAX_SIDE), "dilation": (0, 128), "mask_feather": (0, 64)}
    floats = {"denoise": (.01, 1.), "cfg": (0., MAX_CFG), "bbox_threshold": (.01, 1.),
              "crop_factor": (1., 8.), "match_min_score": (0., 1.), "match_min_margin": (0., 1.),
              "match_crop_factor": (1., 4.)}
    for key, (lo, hi) in {**ints, **floats}.items():
        v = settings[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi or (key in ints and type(v) is not int):
            raise ValueError(f"{key} must be {'an integer' if key in ints else 'a finite number'} from {lo} to {hi}.")
    for key, choices in (("sampler_name", KSampler.SAMPLERS), ("scheduler", KSampler.SCHEDULERS)):
        if settings[key] not in choices:
            raise ValueError(f"Unavailable {key}: {settings[key]!r}. Select an installed option.")
    for key in ("fill_holes", "closing", "anima_boost"):
        if type(settings[key]) is not bool:
            raise ValueError(f"{key} must be true or false.")


def detail_record(pipe, width, height, settings, assets, report):
    local = object_json(pipe.generation_json) if pipe.generation_json else {
        "version": 1, "engine": "anima-spatial-alpha-1", "prompt_syntax": pipe.syntax,
        "source": "character pipe without local generation settings"}
    # A detail pass must never replace the original T2I settings with crop settings.
    history = local.get("detail_history", [])
    if not isinstance(history, list):
        raise ValueError("Invalid detail history in character metadata.")
    engine = "local-close-up-img2img-v1" if settings.get("close_up_i2i") else "local-masked-img2img-v1"
    local["detail_history"] = [*history, {"engine": engine, "settings": settings,
        "assets": assets, "image_size": [width, height], "report": report}]
    from .region_mask import mask_records
    local["character_masks"] = mask_records(pipe)
    local["boxes"] = [list(c.bbox) if c.bbox is not None else None for c in pipe.characters]
    local["text_regions"] = text_region_records(pipe)
    local["character_loras"] = lora_records(pipe)
    local["lora_application_mode"] = pipe.lora_application_mode
    # Capture the current pipe even when it came directly from Finalize, or
    # changed since the original generation snapshot. Preserve T2I settings.
    local["body_parts"] = [[{"name": name, "mask": mask.record()} for name, mask in c.body_parts]
                           for c in pipe.characters]
    local["body_part_strengths"] = [c.body_part_strength for c in pipe.characters]
    if pipe.interaction_json is None:
        local.pop("interaction", None)
    else:
        from .interaction import interaction_settings
        local["interaction"] = interaction_settings(pipe.interaction_json)
    if pipe.nai_settings_json:
        local["nai_context"] = object_json(pipe.nai_settings_json)
    else:
        local.pop("nai_context", None)
    local["character_syntax"] = pipe.character_syntax
    original = local.get("settings", {})
    record = {"prompt": pipe.prompt or "", "uc": pipe.negative_prompt or "", "width": width, "height": height,
              **captions(pipe), "rs_multicharacter": local}
    for key, value in (("seed", "seed"), ("steps", "steps"), ("scale", "cfg"),
                       ("sampler", "sampler_name"), ("noise_schedule", "scheduler")):
        if value in original:
            record[key] = original[value]
    return record


class RSMultiCharacterDetailer:
    @classmethod
    def INPUT_TYPES(cls):
        from comfy.samplers import KSampler
        return {"required": {
            "image": ("IMAGE",), "model": ("MODEL",), "clip": ("CLIP",), "vae": ("VAE",),
            "character_pipe": ("RS_MC_CHARACTER_PIPE,NAI_CONTEXT",), "detectors": ("RS_MC_DETECTION_BUNDLE,NAI_DETECTION_BUNDLE",),
            "denoise": ("FLOAT", {"default": .25, "min": .01, "max": 1., "step": .01}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "autosave": ("BOOLEAN", {"default": True}),
        }, "optional": {
            "tagger": ("RS_MC_TAGGER,RS_WD_TAGGER", {"tooltip": "Required for multiple characters. Scores only select your original prompt; ambiguous regions are preserved."}),
            "show_advanced": ("BOOLEAN", {"default": False}),
            "steps": ("INT", {"default": 20, "min": 1, "max": MAX_STEPS}),
            "cfg": ("FLOAT", {"default": 4., "min": 0., "max": MAX_CFG, "step": .1}),
            "sampler_name": (list(KSampler.SAMPLERS), {"default": "euler_ancestral"}),
            "scheduler": (list(KSampler.SCHEDULERS), {"default": "sgm_uniform"}),
            "guide_size": ("INT", {"default": 768, "min": 64, "max": MAX_SIDE, "step": 8,
                "tooltip": "Target crop short side. max_size caps the long side. More resolution requires more VRAM."}),
            "max_size": ("INT", {"default": 1024, "min": 64, "max": MAX_SIDE, "step": 8}),
            "max_regions": ("INT", {"default": 10, "min": 1, "max": 64,
                "tooltip": "Maximum regions to edit, not character count. More processed regions do not guarantee quality."}),
            "bbox_threshold": ("FLOAT", {"default": .3, "min": .01, "max": 1., "step": .01}),
            "crop_factor": ("FLOAT", {"default": 3., "min": 1., "max": 8., "step": .1}),
            "dilation": ("INT", {"default": 8, "min": 0, "max": 128}),
            "fill_holes": ("BOOLEAN", {"default": True}),
            "closing": ("BOOLEAN", {"default": True}),
            "mask_feather": ("INT", {"default": 8, "min": 0, "max": 64}),
            "match_min_score": ("FLOAT", {"default": .25, "min": 0., "max": 1., "step": .01}),
            "match_min_margin": ("FLOAT", {"default": .08, "min": 0., "max": 1., "step": .01}),
            "match_crop_factor": ("FLOAT", {"default": 2., "min": 1., "max": 4., "step": .1}),
            "save_format": (FORMATS, {"default": "PNG"}),
            "webp_quality": ("INT", {"default": 90, "min": 1, "max": 100}),
            "close_up_i2i": ("BOOLEAN", {"default": False,
                "tooltip": "Frame each matched face at the chosen width-to-height ratio, redraw it with full-crop img2img, and send it to close_up."}),
            "close_up_width": ("INT", {"default": 768, "min": 64, "max": MAX_SIDE, "step": 1}),
            "close_up_height": ("INT", {"default": 768, "min": 64, "max": MAX_SIDE, "step": 1}),
            "close_up_refine_prompt": ("BOOLEAN", {"default": True,
                "tooltip": "Keep face, identity and style cues. Filter wider framing and details outside the actual face crop."}),
            "auto_detector_prompt": ("BOOLEAN", {"default": False,
                "tooltip": "Add a positive and negative prompt preset for the detected region, such as face, eyes or hands."}),
            "detector_prompt_overrides": ("STRING", {"default": "", "multiline": True,
                "tooltip": 'Optional JSON keyed by face, eyes, hands, hair, clothing, skin, person or the exact detector name. Example: {"eyes": {"positive": "clean eyelids"}}. Use an empty prompt to disable that suffix.'}),
            "anima_boost": ("BOOLEAN", {"default": False, "label_on": "Anima Boost", "label_off": "Standard",
                "tooltip": "Experimental BF16 Anima crop acceleration. If unavailable for your GPU, driver or workflow, crops use standard sampling."}),
        }, "hidden": {"workflow_prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE", "MASK", PIPE_TYPE, "STRING", "IMAGE")
    RETURN_NAMES = ("image", "edited_mask", "character_pipe", "region_report", "close_up")
    FUNCTION = "detail"
    CATEGORY = "RS MultiCharacter"
    OUTPUT_NODE = True
    DESCRIPTION = ("Local character-aware correction. Connect the sampler/image loader image and character pipe, "
        "the same MODEL/CLIP/VAE (including LoRA), Detection Loader and Tagger Loader. Each crop uses one original "
        "character prompt. Ambiguous matches are skipped. SEGM has priority over BBOX/SAM. "
        "Fills small holes/notches, adds dilation and feathers inside disjoint masks. "
        "Optional detector prompts add target-specific instructions to the matched character prompt. "
        "Close-up i2i mode frames each face at the chosen aspect ratio and redraws the entire crop on close_up. "
        "Autosave writes to YYYY-MM-DD/detailer/ or YYYY-MM-DD/close_up/ and keeps generation metadata and detail history. "
        "More regions do not guarantee quality. / 처리수가 많을수록 품질을 보장하지 못합니다.")

    def detail(self, image, model, clip, vae, character_pipe, detectors, denoise=.25, seed=0, autosave=True,
               tagger=None, show_advanced=False, steps=20, cfg=4., sampler_name="euler_ancestral",
               scheduler="sgm_uniform", guide_size=768, max_size=1024, max_regions=10, bbox_threshold=.3,
               crop_factor=3., dilation=8, fill_holes=True, closing=True, mask_feather=8,
               match_min_score=.25, match_min_margin=.08, match_crop_factor=2., save_format="PNG",
               webp_quality=90, workflow_prompt=None, unique_id=None,
               close_up_i2i=False, close_up_width=768, close_up_height=768, close_up_refine_prompt=True,
               auto_detector_prompt=False, detector_prompt_overrides="", anima_boost=False):
        if getattr(model, 'model_options', {}).get('rs_anima_ref_frame_plan') is not None:
            raise ValueError('Reference-frame trial applies to RS generation only. Connect the original model to the detailer. / 디테일러에는 참조 어댑터 이전 모델을 연결해 주세요.')
        settings = {k: v for k, v in locals().items() if k in (
            "denoise", "seed", "steps", "cfg", "sampler_name", "scheduler", "guide_size", "max_size", "max_regions",
            "bbox_threshold", "crop_factor", "dilation", "fill_holes", "closing", "mask_feather",
            "match_min_score", "match_min_margin", "match_crop_factor", "anima_boost")}
        _validate(settings)
        if auto_detector_prompt:
            overrides = parse_detector_prompt_overrides(detector_prompt_overrides)
            settings.update(auto_detector_prompt=True, detector_prompt_overrides=overrides)
        if close_up_i2i:
            for key, dimension in (("close_up_width", close_up_width), ("close_up_height", close_up_height)):
                if type(dimension) is not int or not 64 <= dimension <= MAX_SIDE:
                    raise ValueError(f"{key} must be an integer from 64 to {MAX_SIDE}.")
            settings.update(close_up_i2i=True, close_up_width=close_up_width, close_up_height=close_up_height,
                            close_up_refine_prompt=close_up_refine_prompt)
        validate_single_image(image)
        validate_format(save_format, webp_quality)
        if not isinstance(character_pipe, CharacterPipe):
            raise ValueError("Connect an RS MultiCharacter pipe. / 전용 캐릭터 파이프를 연결해 주세요.")
        detectors = detection_bundle(detectors)
        if not isinstance(detectors, DetectionBundle) or (detectors.segm_detector is None and detectors.bbox_detector is None):
            raise ValueError("Select SEGM or BBOX in RS Detection Loader. SAM alone cannot find regions. / SEGM 또는 BBOX를 선택해 주세요.")
        if not character_pipe.characters:
            raise ValueError("The detailer needs a character prompt. Text regions are not face-matching candidates. / 디테일러에는 캐릭터 프롬프트가 필요합니다.")
        if len(character_pipe.characters) > 1 and not callable(getattr(tagger, "score", None)):
            raise ValueError("Multiple characters need RS Tagger Loader for matching. / 여러 캐릭터를 구분하려면 태거 로더를 연결해 주세요.")
        from .mask_repair import inside_alpha
        from .tagger_progress import TaggerProgress
        progress = TaggerProgress(unique_id)
        prompt, negative, chars = _prompts(character_pipe)
        source = tensor_to_pil(image)
        width, height = source.size
        progress.report("Detecting regions…", force=True)
        if close_up_i2i:
            detector = detectors.segm_detector if detectors.segm_detector is not None else detectors.bbox_detector
            regions = _detect(detector, image, bbox_threshold, 0, crop_factor)
        else:
            repaired = RepairedDetector(detectors, closing=closing, fill_holes=fill_holes, dilation=dilation)
            regions = _detect(repaired, image, bbox_threshold, dilation, crop_factor)
        regions.sort(key=lambda s: ((s.bbox[0] + s.bbox[2]) / 2, (s.bbox[1] + s.bbox[3]) / 2))
        count = min(len(regions), max_regions)
        matches = [Match(0, 1., 1., "single_character") for _ in regions]
        retried = set()
        if len(chars) > 1 and count:
            progress.report("Matching original character prompts…", force=True)
            scores = tagger.score([_context_crop(source, s.bbox, match_crop_factor) for s in regions[:count]])
            if len(scores) != count:
                raise ValueError("Tagger returned the wrong number of regions.")
            matches[:count] = [match_characters(s, chars, match_min_score, match_min_margin) for s in scores]
            uncertain = [i for i in range(count) if matches[i].character_index is None]
            if uncertain and match_crop_factor > 1.25:
                retried.update(uncertain)
                scores = tagger.score([_context_crop(source, regions[i].bbox, 1.25) for i in uncertain])
                if len(scores) != len(uncertain):
                    raise ValueError("Tagger retry returned the wrong number of regions.")
                for i, score in zip(uncertain, scores):
                    matches[i] = match_characters(score, chars, match_min_score, match_min_margin)
        out = image if close_up_i2i else image.clone()
        used, items, close_ups = torch.zeros_like(image[..., 0]), [], []
        loras = None
        for i, (seg, match) in enumerate(zip(regions, matches)):
            check_interrupted()
            if close_up_i2i:
                rect = _close_up_frame(seg.bbox, width, height, crop_factor, close_up_width / close_up_height)
            else:
                rect = _crop_box(seg.crop_region, width, height)
            item = {"region": i+1, "bbox": list(map(float, seg.bbox)), "crop": list(rect),
                "character": (match.character_index+1 if match.character_index is not None and i < count else None),
                "status": "skipped", "reason": match.reason if i < count else "max_regions",
                "score": match.score if i < count else None, "margin": match.margin if i < count else None,
                "tight_crop_retried": i in retried, "mask_repair": getattr(seg, "repair_report", None)}
            items.append(item)
            if i >= count or match.character_index is None:
                continue
            x0, y0, x1, y1 = rect
            if x1 <= x0 or y1 <= y0:
                item["reason"] = "empty_crop"
                continue
            if not close_up_i2i:
                owns = _native_crop_mask(seg, rect) > .5
                if not owns.any():
                    item["reason"] = "empty_mask"
                    continue
            positive, uc = selected_prompts(prompt, negative, chars, match)
            extra_positive = ""
            target = None
            if auto_detector_prompt:
                (extra_positive, extra_negative), item["detector_prompt"] = detector_prompt(
                    detectors.primary_model_name, getattr(seg, "label", None), overrides)
                target = item["detector_prompt"]["target"]
                uc = append_prompt(uc, extra_negative)
            if close_up_i2i:
                face_target = target in (None, "face")
                if close_up_refine_prompt and face_target:
                    source_crop = _crop_box(rect, width, height)
                    positive = refine_close_up_prompt(positive, seg.bbox, source_crop)
                framing = "close-up, face focus" if face_target else "close-up"
                positive = f"{framing}, {positive}" if positive else framing
            positive = append_prompt(positive, extra_positive)
            region_seed = (seed + i) % (1 << 64)
            progress.report(f"Region {i+1}/{count} → character {item['character']}", i/max(1, count), force=True)
            lora_options = {}
            if active_lora(character_pipe.characters[match.character_index]):
                if loras is None:
                    loras = RegionalLoras(model, clip, character_pipe.characters)
                lora_options = {"lora_hook": loras.hooks[match.character_index], "lora_runtime": loras}
                item["lora"] = lora_records(character_pipe)[match.character_index]
            crop_clip = loras.clips[match.character_index] if loras else clip
            boost = {"adaln_calls": 0} if anima_boost else None
            if boost is not None:
                item["anima_boost"] = boost
            sampling = dict(model=model, clip=crop_clip, vae=vae, negative=uc, seed=region_seed,
                            steps=steps, cfg=cfg, sampler_name=sampler_name, scheduler=scheduler,
                            denoise=denoise, boost=boost, **lora_options)
            if close_up_i2i:
                close_up, size = _sample_close_up(image, rect, close_up_width, close_up_height, positive=positive, **sampling)
                close_ups.append(close_up)
                item.update(status="close_up", seed=region_seed, sample_size=list(size),
                            positive=positive, negative=uc, close_up_index=len(close_ups))
                continue
            crop = image[:, y0:y1, x0:x1, :].clone()
            mask = torch.from_numpy(owns.copy()).to(crop.device)
            edited, size = _sample_crop(crop, mask, positive=positive, guide_size=guide_size,
                                        max_size=max_size, **sampling)
            alpha = torch.from_numpy(inside_alpha(owns, mask_feather)).to(crop)[None, ..., None]
            target = out[:, y0:y1, x0:x1, :]
            out[:, y0:y1, x0:x1, :] = torch.where(mask[None, ..., None], crop*(1-alpha)+edited*alpha, target)
            used[:, y0:y1, x0:x1] = torch.maximum(used[:, y0:y1, x0:x1], mask[None].to(used))
            item.update(status="edited", seed=region_seed, sample_size=list(size),
                        positive=positive, negative=uc, mask_pixels=int(owns.sum()))
        edited_count = sum(r["status"] == "edited" for r in items)
        completed = edited_count + len(close_ups)
        report = {"status": "completed" if completed else "no_detections" if not regions else "no_confident_matches",
                  "detected": len(regions), "edited": edited_count, "skipped": len(regions)-completed, "regions": items}
        if close_up_i2i:
            report.update(close_ups=len(close_ups), close_up_size=[close_up_width, close_up_height])
        record = detail_record(character_pipe, width, height, settings, graph_assets(workflow_prompt, unique_id), report)
        generation_json = json.dumps(record["rs_multicharacter"], ensure_ascii=True, allow_nan=False)
        enriched = replace(character_pipe, generation_json=generation_json)
        text = f"{edited_count}/{len(regions)} regions corrected · {report['skipped']} preserved"
        if close_up_i2i:
            text = f"{len(close_ups)}/{len(regions)} close-ups generated · {report['skipped']} skipped"
        ui = {"text": [text], "rs_mc_report": [report]}
        if anima_boost and completed:
            boosted_count = sum(bool(item.get("anima_boost", {}).get("adaln_calls")) for item in items)
            ui["text"].append(f"Anima Boost: {boosted_count}/{completed} crops with AdaLN acceleration")
        if autosave:
            try:
                if not close_up_i2i:
                    ui["images"] = autosave_images("detailer/RS_MC_detail",
                        [(tensor_to_pil(out), record)], save_format, webp_quality)
                elif close_ups:
                    regions = (item for item in items if item["status"] == "close_up")
                    crops = ((tensor_to_pil(crop), {**record, "width": close_up_width, "height": close_up_height,
                                                   "rs_close_up": region})
                             for crop, region in zip(close_ups, regions, strict=True))
                    ui["images"] = autosave_images("close_up/RS_MC_close_up", crops, save_format, webp_quality)
            except (OSError, ValueError) as error:
                raise RuntimeError(f"Detailing finished, but autosave failed: {error}") from error
        progress.report(text, 1., force=True)
        if close_ups:
            close_up_output = torch.cat(close_ups)
        else:
            from comfy_execution.graph import ExecutionBlocker
            close_up_output = ExecutionBlocker(None)
        return {"ui": ui, "result": (out, used, enriched, json.dumps(report, ensure_ascii=False, allow_nan=False), close_up_output)}
