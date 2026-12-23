# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from .characters import CharacterPipe, PIPE_TYPE, TextRegion
from .anima_korean_text import KoreanTextRegions, has_hangul, pack_names
from .image_paths import resolve_image_path
from .layout import effective_centers, character_masks, moss_layout_prompt
from .metadata import (FORMATS, build_record, graph_assets, pipe_from_record,
                       read_record, save_image, validate_format, object_json)
from .pipe_compat import sampling_pipe, regional_negatives
from .prompt_syntax import parse_naiv4, to_comfyui
from .region_mask import explicit_region
from .sampling_limits import MAX_CFG, MAX_SIDE, MAX_STEPS, validate_dimensions, validate_steps
from .variation import DEFAULTS as VARIATION_DEFAULTS, initial_noise, validate_variation


def text_region_caption(region, convert, weighted=True):
    # Convert style weights only. Literal lettering must survive NAI/CLIP syntax.
    literal = json.dumps(region.text, ensure_ascii=False)
    if weighted:
        literal = literal.replace("(", "\\(").replace(")", "\\)")
    return f"{convert(region.prompt)} The visible text reads exactly {literal}."


DEFAULTS = dict(width=1536, height=768, steps=30, cfg=4., sampler_name="euler_ancestral",
                scheduler="sgm_uniform", region_feather=.04, initial_common_prior=.05,
                common_after_step3_boost=.1, initial_character_gain=1.7,
                initial_spatial_separation=.9, boundary_hold_steps=3, boundary_decrement=.2)


def resolve_layout_method(requested, family, model_options):
    """Prefer native MOSS layout for trained pose control; preserve explicit choices."""
    if requested == "auto":
        return "moss_native" if family == "MOSS" and model_options.get("rs_3d_pose") else "regional"
    if requested not in ("regional", "moss_native"):
        raise ValueError("Choose auto, regional or moss_native for the layout method.")
    if requested == "moss_native" and family != "MOSS":
        raise ValueError("MOSS native layout requires MOSS-Image. Choose auto or regional for this model. / 이 모델은 auto 또는 regional을 사용해 주세요.")
    return requested


def validate_settings(settings, family=None):
    from comfy.samplers import KSampler
    validate_variation(settings)
    validate_dimensions(settings["width"], settings["height"], 8 if family in (None, "SDXL", "SD1.5") else 16)
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] <= 2**64 - 1:
        raise ValueError("Seed must be an unsigned 64-bit integer.")
    validate_steps(settings["steps"])
    if settings["sampler_name"] not in KSampler.SAMPLERS:
        raise ValueError(f"Sampler {settings['sampler_name']!r} is unavailable in this ComfyUI installation. Choose an installed sampler.")
    if settings["scheduler"] not in KSampler.SCHEDULERS:
        raise ValueError(f"Scheduler {settings['scheduler']!r} is unavailable in this ComfyUI installation. Choose an installed scheduler.")
    ranges = {"cfg": (0., MAX_CFG), "region_feather": (0., .25), "initial_common_prior": (0., 1.),
              "common_after_step3_boost": (0., 1.), "initial_character_gain": (1., 3.),
              "initial_spatial_separation": (0., .99), "boundary_decrement": (.01, 1.)}
    for key, (lo, hi) in ranges.items():
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{key} must be a finite number from {lo} to {hi}.")
    if type(settings["boundary_hold_steps"]) is not int or not 1 <= settings["boundary_hold_steps"] <= MAX_STEPS:
        raise ValueError(f"Boundary hold must be 1–{MAX_STEPS} steps.")


class RSMultiCharacterSampler:
    SNAPREF_ADAPTERS = ("auto", "v3", "v3_fp8")

    @classmethod
    def VALIDATE_INPUTS(cls, snapref_adapter="auto"):
        # Older graphs can send an empty background prompt in the adapter slot.
        if snapref_adapter in (None, "") or snapref_adapter in cls.SNAPREF_ADAPTERS:
            return True
        return "Choose auto, v3 or v3_fp8 for the SnapRef adapter."

    @classmethod
    def INPUT_TYPES(cls):
        from comfy.samplers import KSampler
        return {"required": {
            "model": ("MODEL",), "clip": ("CLIP",), "vae": ("VAE",),
            "character_pipe": ("RS_MC_CHARACTER_PIPE,NAI_CONTEXT",),
            "prompt": ("STRING", {"default": "masterpiece, best quality, 5girls, university campus", "multiline": True}),
            "negative_prompt": ("STRING", {"default": "low quality, bad anatomy, text, watermark", "multiline": True}),
            "width": ("INT", {"default": 1536, "min": 64, "max": MAX_SIDE, "step": 8}),
            "height": ("INT", {"default": 768, "min": 64, "max": MAX_SIDE, "step": 8}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "steps": ("INT", {"default": 30, "min": 1, "max": MAX_STEPS, "tooltip": "Anima/SDXL: 30; Krea2 Turbo: 8; MOSS: 50. Common weight rises every 3 scheduled steps. Boundary hold uses sampling steps and is capped by the selected step count."}),
            "cfg": ("FLOAT", {"default": 4., "min": 0., "max": MAX_CFG, "step": .1}),
            "sampler_name": (list(KSampler.SAMPLERS), {"default": "euler_ancestral",
                "tooltip": "All installed samplers are selectable. Anima starting points: euler_ancestral + sgm_uniform; euler + linear_quadratic; dpmpp_2m_sde_gpu + beta. Compared at 30 steps / CFG 4, one two-character scene and seed; quality varies. SDXL: euler_ancestral + normal. Krea2 Turbo / MOSS: euler + simple, with the matching example settings."}),
            "scheduler": (list(KSampler.SCHEDULERS), {"default": "sgm_uniform",
                "tooltip": "All installed schedulers are selectable. Anima: try sgm_uniform with euler_ancestral, linear_quadratic with euler, or beta with dpmpp_2m_sde_gpu. SDXL: normal with euler_ancestral. Krea2 Turbo / MOSS: simple with euler. Choose the pair manually; changing a sampler does not reset this value."}),
            "autosave": ("BOOLEAN", {"default": True}),
            "save_format": (FORMATS, {"default": "PNG"}),
            "webp_quality": ("INT", {"default": 90, "min": 1, "max": 100}),
        }, "optional": {
            "prompt_syntax": (["ComfyUI", "NovelAI"], {"default": "ComfyUI"}),
            "use_image_settings": ("BOOLEAN", {"default": False,
                "tooltip": "An image pipe always supplies its prompts/characters. Enable to also restore dimensions, seed, sampling and routing settings. Connected model/LoRA/CLIP/VAE remain your choice; check the image loader report."}),
            "region_feather": ("FLOAT", {"default": .04, "min": 0., "max": .25, "step": .01, "tooltip": "Softens point partitions only. Boxes use fractional cell coverage and ignore this setting."}),
            "initial_common_prior": ("FLOAT", {"default": .05, "min": 0., "max": 1., "step": .01}),
            "common_after_step3_boost": ("FLOAT", {"default": .1, "min": 0., "max": 1., "step": .05}),
            "initial_character_gain": ("FLOAT", {"default": 1.7, "min": 1., "max": 3., "step": .1}),
            "initial_spatial_separation": ("FLOAT", {"default": .9, "min": 0., "max": .99, "step": .05}),
            "boundary_hold_steps": ("INT", {"default": 3, "min": 1, "max": MAX_STEPS}),
            "boundary_decrement": ("FLOAT", {"default": .2, "min": .01, "max": 1., "step": .01}),
            "layout_method": (["regional", "moss_native", "auto"], {"default": "auto",
                "tooltip": "Auto chooses MOSS native with an active 3D pose adapter, otherwise regional. Explicit saved choices are preserved. Regional routes attention for all supported models. MOSS native sends one official layout JSON prompt, requires MOSS and box or mask regions (masks become enclosing rectangles), and ignores regional strength/boundary/feather settings. Experimental: exact object bounds are not guaranteed."}),
            "flux_guidance": ("FLOAT", {"default": 3.5, "min": 0., "max": MAX_CFG, "step": .1,
                "tooltip": "Embedded guidance for FLUX.1 Dev / FLUX.2 Dev; separate from CFG. Schnell, Klein and FLUX 3 ignore this value. FLUX 3 Base uses ordinary CFG."}),
            "korean_text_pack": (["Off", *pack_names()], {"default": "Off",
                "tooltip": "Anima only. Applies the Korean pack to active text boxes whose literal text contains Hangul. The beta pack downloads on first use."}),
            "anima_boost": ("BOOLEAN", {"default": False, "label_on": "Model Boost", "label_off": "Standard",
                "tooltip": "Selects the boost for the connected model. Acceleration depends on your GPU, driver and workflow. If unavailable, generation uses standard sampling."}),
            "snapref_adapter": (list(cls.SNAPREF_ADAPTERS), {"default": "auto",
                "tooltip": "Anima SnapRef. Auto keeps v2a for character references, v2s for shared style and uses v3 BF16 for Two characters. Downloads only the selected adapter on first use. v3_fp8 is smaller and may give different results."}),
            "snapref_two_characters": ("BOOLEAN", {"default": False,
                "tooltip": "Use the SnapRef v3 two-character branch with one or two active snapref or snapref_char images. An optional shared style image is separate. Describe the second person in the prompt when using one picture."}),
            "snapref_guidance": ("RS_SNAPREF_GUIDANCE",),
            "cosmos_reference": ("LATENT", {"tooltip": "Anima only. Encode one page at the final size for both the initial latent and the clean reference. Leave other image references disconnected."}),
            "variation_strength": ("FLOAT", {"default": 0., "min": 0., "max": 1., "step": .01,
                "tooltip": "0 keeps the main noise. 1 uses the second noise. Later steps keep the main seed."}),
            "variation_method": (["slerp", "linear"], {"default": "slerp",
                "tooltip": "SLERP blends directions. Linear can reduce noise variance."}),
            "variation_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                "control_after_generate": True, "tooltip": "Second seed for initial noise only."}),
        }, "hidden": {"workflow_prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE", "LATENT", PIPE_TYPE, "STRING")
    RETURN_NAMES = ("image", "latent", "character_pipe", "generation_info")
    FUNCTION = "generate"
    CATEGORY = "RS MultiCharacter"
    OUTPUT_NODE = True
    DESCRIPTION = "Anima / SDXL / Krea2 / MOSS; SD1.5 generation is experimental and unstable. 1–10 character/text regions with X/Y points, boxes or mixed layouts. MOSS native layout is optional and experimental. Validation coverage differs by model; see the examples and validation docs. Horizontal arrangements work best. Coordinates control prompt regions, not exact body positions. More characters do not guarantee quality. Autosaves NAI-shaped metadata without a workflow."

    def generate(self, model, clip, vae, character_pipe, prompt, negative_prompt, width=1536, height=768,
                 seed=0, steps=30, cfg=4., sampler_name="euler_ancestral", scheduler="sgm_uniform",
                 autosave=True, save_format="PNG", webp_quality=90, prompt_syntax="ComfyUI",
                 use_image_settings=False, region_feather=.04, initial_common_prior=.05,
                 common_after_step3_boost=.1, initial_character_gain=1.7, initial_spatial_separation=.9,
                 boundary_hold_steps=3, boundary_decrement=.2, workflow_prompt=None, unique_id=None,
                 layout_method="auto", flux_guidance=3.5, korean_text_pack="Off", anima_boost=False,
                 snapref_adapter="auto", snapref_two_characters=False, cosmos_reference=None,
                 variation_seed=0, variation_strength=0., variation_method="slerp", snapref_guidance=None):
        import comfy.model_management
        import comfy.sample
        import comfy.utils
        import folder_paths
        import latent_preview
        from comfy import model_base, supported_models
        from comfy.patcher_extension import WrappersMP
        from .flux_engine import flux_family

        if not isinstance(character_pipe, CharacterPipe):
            raise ValueError("Connect RS MultiCharacter Prompts or Load Image. / 전용 캐릭터 파이프를 연결해 주세요.")
        if isinstance(model.model, getattr(model_base, "Anima", ())):
            family = "Anima"
        elif type(model.model) is model_base.SDXL and model.model.diffusion_model.in_channels == 4:
            family = "SDXL"
        elif (type(model.model) is model_base.BaseModel
              and type(model.model.model_config) is supported_models.SD15
              and model.model.diffusion_model.in_channels == 4):
            family = "SD1.5"
        elif isinstance(model.model, getattr(model_base, "Krea2", ())):
            family = "Krea2"
        elif isinstance(model.model, getattr(model_base, "MOSSImage", ())):
            family = "MOSS"
        elif (flux_kind := flux_family(model)) is not None:
            family = flux_kind
        else:
            raise ValueError("Connect Anima, SD1.5 base, SDXL base, Krea2, MOSS-Image or native FLUX.1/2/3. FLUX Fill/Control, SD2, Refiner, inpainting and instruct-pix2pix models need different inputs and are unsupported here.")
        snap_style = character_pipe.snapref_style
        if cosmos_reference is not None and family != "Anima":
            raise ValueError("Cosmos Reference requires Anima. / Anima 모델을 연결해 주세요.")
        if snap_style is not None and family != 'Anima':
            raise ValueError('RS SnapRef Style Reference requires an Anima 2B or 2.9B model.')
        from .anima_pose_control import validate_model_patches
        from .pose_pipe import append_pose_actions, apply_pipe_pose, incompatible_pose_references
        pose_control = validate_model_patches(model, family)
        if pose_control and incompatible_pose_references(model, character_pipe, family):
            raise ValueError('Choose SnapRef or Reference Frame v2 with Anima LLLite. / '
                             'Anima LLLite와 함께 쓸 때는 SnapRef 또는 Reference Frame v2를 선택하세요.')
        settings = {k: v for k, v in locals().items() if k in DEFAULTS or k in VARIATION_DEFAULTS or k == "seed"}
        resolved_pipe = sampling_pipe(character_pipe, prompt, negative_prompt, prompt_syntax)
        prompt, negative_prompt, prompt_syntax = resolved_pipe.prompt, resolved_pipe.negative_prompt, resolved_pipe.syntax
        if use_image_settings:
            if character_pipe.generation_json is None:
                raise ValueError("No local settings in this pipe. Disable 'use_image_settings' and use the sampler settings.")
            stored = object_json(character_pipe.generation_json).get("settings", {})
            if not all(k in stored for k in (*DEFAULTS, "seed")):
                raise ValueError("Image generation settings are incomplete.")
            settings = {k: stored[k] for k in (*DEFAULTS, "seed")}
            settings.update({k: stored.get(k, v) for k, v in VARIATION_DEFAULTS.items()})
            layout_method = stored.get("layout_method", "regional")
            flux_guidance = stored.get("flux_guidance", 3.5)
            korean_text_pack = stored.get("korean_text_pack", korean_text_pack)
        lora_application_mode = character_pipe.lora_application_mode
        settings["lora_application_mode"] = lora_application_mode
        requested_layout = layout_method
        if family.startswith("FLUX"):
            if isinstance(flux_guidance, bool) or not isinstance(flux_guidance, (int, float)) or not math.isfinite(flux_guidance) or not 0 <= flux_guidance <= MAX_CFG:
                raise ValueError(f"FLUX guidance must be a finite number from 0 to {MAX_CFG:g}.")
            settings["flux_guidance"] = flux_guidance
        validate_settings(settings, family)
        validate_format(save_format, webp_quality)
        if not isinstance(prompt, str) or not isinstance(negative_prompt, str) or prompt_syntax not in ("ComfyUI", "NovelAI"):
            raise ValueError("Choose valid prompt text and syntax.")
        pipe = resolved_pipe
        refs = [(i, c.reference) for i, c in enumerate(pipe.characters)
                if c.reference is not None and c.reference.strength > 0]
        cosmos = page = None
        if family == 'Anima':
            from .anima_cosmos import prepare_sampler
            model, cosmos, page = prepare_sampler(model, cosmos_reference, settings,
                other_reference=bool(refs or snap_style is not None), pose=pose_control)
        model, pipe_pose_status = apply_pipe_pose(model, vae, pipe, family, settings['width'], settings['height'],
                                                  unique_id, cosmos=bool(cosmos))
        if pipe_pose_status and (action_tags := pipe_pose_status.get('action_tags')):
            prompt = append_pose_actions(prompt, action_tags)
            pipe = replace(pipe, prompt=prompt)
        from .pose_adapter import prepare_pose, pose_conditioning, scene_pose_reference_error
        if (family in ('Krea2', 'MOSS') and model.model_options.get('rs_3d_pose') and
                incompatible_pose_references(model, pipe, family)):
            raise scene_pose_reference_error(family, legacy=True)
        pose_control = validate_model_patches(model, family)
        layout_method = resolve_layout_method(layout_method, family, model.model_options)
        if (requested_layout == 'auto' and family == 'MOSS' and lora_application_mode == 'token'
                and any(c.lora_name != 'None' and c.lora_strength for c in pipe.characters)):
            layout_method = 'regional'
        settings['layout_method'] = layout_method
        from .anima_ref_frame import PLAN, FrameRuntime, FrameImageReference, patch_extra_conds, ReferencePlan, base_block_indices
        from .image_reference import (FrameV2ImageReference, MossSnapRefImageReference,
                                      RoleKVImageReference, SnapRefImageReference)
        role_refs = [(i, ref) for i, ref in refs if isinstance(ref, RoleKVImageReference)]
        snap_refs = [(i, ref) for i, ref in refs if isinstance(ref, SnapRefImageReference)]
        use_snapref = bool(snap_refs or snap_style is not None)
        moss_snap_refs = [(i, ref) for i, ref in refs if isinstance(ref, MossSnapRefImageReference)]
        v2_refs = [(i, ref) for i, ref in refs if isinstance(ref, FrameV2ImageReference)]
        if moss_snap_refs and (family != 'MOSS' or len(moss_snap_refs) != len(refs)):
            raise ValueError('SnapRef Moss requires MOSS-Image and snapref_moss on all active image references.')
        if family in ('Krea2', 'MOSS') and (role_refs or snap_refs or v2_refs):
            raise ValueError(f'Choose anima_method=reference_frame on the numbered Image Reference nodes for {family}. / '
                             f'{family} 이미지 참조는 각 번호의 Image Reference에서 anima_method를 reference_frame으로 설정하세요.')
        if use_snapref and (family != 'Anima' or PLAN in model.model_options or len(snap_refs) != len(refs)):
            raise ValueError('SnapRef requires Anima and SnapRef on all active references. Disconnect the reference-frame adapter.')
        if use_snapref and model.get_wrappers(WrappersMP.DIFFUSION_MODEL, 'snapref'):
            raise ValueError('Disconnect the standalone SnapRef MODEL node to use RS SnapRef references.')
        if use_snapref:
            from .anima_snapref import select_snapref
            if use_image_settings:
                snapref_adapter = stored.get('snapref_adapter', snapref_adapter)
                if len(snap_refs) in (1, 2):
                    snapref_two_characters = stored.get('snapref_two_characters', snapref_two_characters)
            if snapref_adapter in (None, ''):
                snapref_adapter = 'auto'
            if not snap_refs:
                snapref_two_characters = False
            snap_asset, snap_refs = select_snapref(snapref_adapter, snapref_two_characters, snap_refs, snap_style)
            settings.update(snapref_adapter=snapref_adapter, snapref_two_characters=snapref_two_characters)
        if use_snapref or v2_refs:
            if family != 'Anima':
                raise ValueError('Choose Anima to use SnapRef or Reference Frame v2.')
            base_block_indices(len(model.get_model_object('diffusion_model').blocks))
        if v2_refs and len(v2_refs) != len(refs):
            raise ValueError('Choose Reference Frame v2 for all active references.')
        if role_refs and (family != 'Anima' or PLAN in model.model_options or
                any(c.reference is not None and c.reference.strength > 0 and
                    not isinstance(c.reference, RoleKVImageReference) for c in pipe.characters)):
            raise ValueError('Role K/V needs Anima and matching reference methods. Disconnect the reference-frame adapter. / '
                             'Anima 모델과 동일한 참조 방식을 사용하고 참조 프레임 어댑터는 분리해 주세요.')
        if role_refs:
            role_net = model.get_model_object('diffusion_model')
            versions = {ref.version for _, ref in role_refs}
            if len(versions) != 1:
                raise ValueError('Choose the same Role Ref KV version on all active reference nodes.')
            role_version = versions.pop()
            base_block_indices(len(role_net.blocks))
            if role_version == 'v1' and len(role_net.blocks) != 28:
                raise ValueError('Legacy Role K/V requires Anima 2B. Choose Role Ref KV v2 or v3 for Anima 2.9B.')
            if any(
                    block.self_attn.q_proj.weight.dtype not in (torch.bfloat16, torch.float32)
                    for block in role_net.blocks):
                raise ValueError('Role K/V requires native Anima Base BF16/FP32; quantized models are not supported. / '
                                 'Role K/V는 Anima Base BF16·FP32 전용이며 양자화 모델은 지원하지 않습니다.')
            if any(c.body_part_strength > 0 and c.body_parts for c in pipe.characters):
                raise ValueError('Role K/V does not apply body-part name guidance yet. Set body-part strength to 0; masks remain usable. / '
                                 'Role K/V는 부위 이름 유도를 아직 지원하지 않습니다. 부위 강도를 0으로 두세요. 마스크는 사용할 수 있습니다.')
        if family == 'Anima' and refs and not (role_refs or use_snapref):
            from .reference_assets import frame_adapter, _verified_adapter
            model = model.clone()
            pipe = replace(pipe, characters=tuple(replace(c, reference=FrameImageReference(
                c.reference.pixels, c.reference.size, c.reference.resolution,
                c.reference.strength, c.reference.character_id)) if c.reference is not None else c
                for c in pipe.characters))
            if PLAN not in model.model_options:
                path = _verified_adapter('anima_frame_v2', unique_id) if v2_refs else frame_adapter(model, unique_id)
                model.model_options[PLAN] = ReferencePlan(None, str(path), 1., 4.5, 'apg', False,
                    backend='asymmetric_v2' if v2_refs else 'pilot')
            elif v2_refs and model.model_options[PLAN].backend != 'asymmetric_v2':
                raise ValueError('Reference Frame v2 needs matching weights on the connected reference adapter.')
            model.model_options.setdefault('rs_reference_follow_resolution', True)
            model.model_options.setdefault('rs_reference_compact_spatial', True)
        frame_plan = model.model_options.get(PLAN)
        frame_refs = [(i, c.reference) for i, c in enumerate(pipe.characters)
                      if isinstance(c.reference, FrameImageReference) and c.reference.strength > 0]
        if frame_refs and frame_plan is None:
            raise ValueError('Character reference frames need RS Anima Reference Frame on the model connection. / 모델에 RS 아니마 참조 어댑터를 연결해 주세요.')
        if frame_plan is not None:
            if pose_control and frame_plan.cache:
                raise ValueError('Disable the reference adapter text K/V cache when combining it with Anima LLLite.')
            if family != 'Anima':
                raise ValueError('Reference-frame adapter requires Anima.')
            if any(c.reference is not None and c.reference.strength > 0 and not isinstance(c.reference, FrameImageReference) for c in pipe.characters):
                raise ValueError('Use one reference method at a time: reference-frame adapter or the older image reference.')
            if frame_plan.pixels is not None and frame_refs:
                raise ValueError('Choose global or per-character reference. Disconnect the global image to use numbered references. / 캐릭터별 참조를 쓰려면 어댑터의 전역 이미지를 분리해 주세요.')
            if frame_plan.pixels is None and not frame_refs:
                raise ValueError('Connect a global reference image or numbered Character Reference nodes. / 전역 이미지 또는 번호별 캐릭터 참조 이미지를 연결해 주세요.')
        from .image_reference import prepare_model_references
        model = prepare_model_references(model, clip, vae, pipe, family, layout_method, unique_id)
        centers, moved = effective_centers(pipe.regions)
        geometry = tuple(explicit_region(c) for c in pipe.regions)
        boxes = geometry if any(geometry) else False
        native_prompt = moss_layout_prompt(pipe, settings["width"], settings["height"]) if layout_method == "moss_native" else None
        if native_prompt is not None and prompt_syntax != "ComfyUI":
            raise ValueError("MOSS native layout uses literal captions. Choose ComfyUI syntax and remove prompt-weight syntax. / MOSS 레이아웃에는 가중치 문법 없는 일반 문장을 사용해 주세요.")
        masks = character_masks(pipe.regions, centers, settings["width"], settings["height"], settings["region_feather"])
        convert = lambda text: text

        model, pose_runtime = prepare_pose(model, family, settings['width'], settings['height'])


        from .regional_lora import RegionalLoras, active_lora
        if role_refs and lora_application_mode != 'normal' and any(active_lora(c) for c in pipe.characters):
            raise ValueError('Role K/V with character LoRAs currently requires Normal application mode. / '
                             'Role K/V와 캐릭터 LoRA를 함께 쓸 때는 LoRA 노드에서 일반 적용을 선택해 주세요.')
        korean = None
        if family == "Anima":
            settings["korean_text_pack"] = korean_text_pack
        if korean_text_pack != "Off" and family == "Anima":
            slots = [i for i, region in enumerate(pipe.regions)
                     if isinstance(region, TextRegion) and has_hangul(region.text)]
            if slots:
                if role_refs or use_snapref:
                    raise ValueError("Korean text boxes use precision LoRA. Choose Reference Frame instead of Role K/V or SnapRef.")
                korean = KoreanTextRegions(model, clip, korean_text_pack, 1., slots)
        loras = (RegionalLoras(model, clip, pipe.regions)
                 if korean or any(active_lora(c) for c in pipe.characters) else None)
        if korean:
            loras.add_text_regions(model, korean_text_pack, korean)
        if native_prompt is not None and loras is not None and any(c is not clip for c in loras.clips):
            raise ValueError("MOSS native layout uses one text encoding. Use regional layout for per-character CLIP LoRA, or set each CLIP strength to zero.")


        def encode(text, converted=False, encoder=None, reference_slot=None):
            comfy.model_management.throw_exception_if_processing_interrupted()
            encoder = clip if encoder is None else encoder
            caption=text if converted else convert(text)
            ref=next((r for r in model.model_options.get('rs_native_reference',[]) if r['slot']==reference_slot),None) if family=='Krea2' else None
            if pose_runtime is not None and family == 'Krea2' and reference_slot is None:
                from comfy.text_encoders.krea2 import KREA2_TEMPLATE
                tokens=encoder.tokenize('Picture 1: <|vision_start|><|image_pad|><|vision_end|>'+caption,
                    images=[pose_runtime['pixels']], llama_template=KREA2_TEMPLATE)
            elif ref is not None:
                px=ref['pixels']
                template="<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n"
                tokens=encoder.tokenize(caption,images=[px],llama_template=template)
            else:tokens=encoder.tokenize(caption)
            result = encoder.encode_from_tokens_scheduled(tokens)
            if len(result) != 1:
                raise ValueError("Scheduled text is unsupported in this beta.")
            t, meta = result[0]
            redux=next((r for r in model.model_options.get('rs_redux_reference',[]) if r['slot']==reference_slot),None)
            if redux is not None:
                if family!='FLUX1':raise ValueError('Redux reference requires FLUX.1.')
                t=torch.cat((t,redux['conditioning'].to(t)),dim=1)
            if family == "Anima" and "t5xxl_ids" not in meta:
                raise ValueError("Connect Anima's matching text encoder.")
            if family == "SD1.5" and (t.ndim != 3 or t.shape[0] != 1 or t.shape[-1] != 768):
                raise ValueError("Connect the SD1.5 checkpoint's matching CLIP-L encoder.")
            if family == "SDXL":
                pooled = meta.get("pooled_output")
                if t.ndim != 3 or t.shape[-1] != 2048 or pooled is None or pooled.shape[-1] != 1280:
                    raise ValueError("Connect the SDXL checkpoint's matching dual CLIP encoder.")
                meta = {**meta, "width": settings["width"], "height": settings["height"],
                        "target_width": settings["width"], "target_height": settings["height"],
                        "crop_w": 0, "crop_h": 0}
            if family in ("Krea2", "MOSS"):
                expected = 30720 if family == "Krea2" else 4096
                if t.ndim != 3 or t.shape[0] != 1 or t.shape[-1] != expected:
                    kind = "krea2" if family == "Krea2" else "moss_image"
                    raise ValueError(f"Connect the matching {family} text encoder with CLIPLoader type {kind!r}.")
            if family.startswith("FLUX"):
                expected = 20480 if family == "FLUX3" else model.model.diffusion_model.params.context_in_dim
                if t.ndim != 3 or t.shape[0] != 1 or t.shape[-1] != expected:
                    raise ValueError(f"Connect the matching {family} text encoder ({expected} features); FLUX generations do not share encoders.")
                if family == "FLUX1" and (meta.get("pooled_output") is None or meta["pooled_output"].shape[-1] != 768):
                    raise ValueError("FLUX.1 needs both CLIP-L and T5, with the pooled CLIP-L output.")
                if family != "FLUX3":
                    meta = {**meta, "guidance": flux_guidance}
            return [[t, dict(meta)]]

        positive = encode(native_prompt if native_prompt is not None else prompt)
        negative = regional_negatives(encode, negative_prompt, pipe.regions, masks, loras.clips if loras else None)
        positive, negative = pose_conditioning(positive, negative, pose_runtime)
        conditions, korean_conditions = [], {}
        if native_prompt is None:
            for index, region in enumerate(pipe.regions):
                if isinstance(region, TextRegion):
                    caption = text_region_caption(region, convert, family not in ("Krea2", "MOSS", "FLUX1", "FLUX2", "FLUX3"))
                    conditions.append(encode(caption, converted=True)[0])
                    if korean and index in korean.slots:
                        korean_conditions[index] = encode(caption, converted=True, encoder=korean.clip)[0]
                else:
                    conditions.append(encode(region.prompt, encoder=loras.clips[index] if loras else clip, reference_slot=index)[0])
        if family == "MOSS" and native_prompt is None:
            from .moss_camera import MOSS_CAMERA_WRAPPER, prepend_moss_camera

            token = model.model_options.get(MOSS_CAMERA_WRAPPER)
            if token is not None:
                conditions = [[prepend_moss_camera(text, token), meta] if not isinstance(region, TextRegion)
                              else [text, meta] for (text, meta), region in zip(conditions, pipe.regions, strict=True)]
        audit = {"layout_method": layout_method, "negative_policy": "regional" if any(c.uc.strip() for c in pipe.regions) else "common",
                 "effective_negative_prompt": negative_prompt,
                 "region_geometry": "masks" if all(c.region_mask is not None for c in pipe.regions) else
                                    "mixed" if any(c.region_mask is not None for c in pipe.regions) else
                                    "boxes" if all(geometry) else "mixed" if any(geometry) else "points",
                 "box_slots": [i+1 for i, c in enumerate(pipe.regions) if c.bbox is not None and c.region_mask is None],
                 "mask_slots": [i+1 for i, c in enumerate(pipe.regions) if c.region_mask is not None]}
        if pipe_pose_status is not None:
            audit['pose3d_pipe'] = pipe_pose_status
        if pose_runtime is not None:
            audit['pose_adapter'] = {k: pose_runtime[k] for k in ('family', 'start', 'end', 'strength')}
        if pose_control:
            from .anima_pose_control import patch_metadata
            audit["anima_lllite"] = patch_metadata(model)
        if korean:
            audit["korean_text"] = {"pack": korean_text_pack, "slots": [i + 1 for i in sorted(korean.slots)]}
        from .interaction import interaction_settings
        interaction = interaction_settings(pipe.interaction_json)
        if interaction is not None:
            if interaction['preset'] != 'baseline' and family not in ('Anima', 'SDXL', 'SD1.5'):
                raise ValueError('Extra interaction separation currently supports Anima/SDXL/SD1.5. / 추가 겹침 제어는 Anima·SDXL·SD1.5만 지원합니다.')
            audit['interaction'] = interaction
            settings['interaction'] = interaction
        pose = None
        active = [(i,c) for i,c in enumerate(pipe.characters) if c.body_parts and c.body_part_strength > 0]
        if active:
            if role_refs:
                raise ValueError('Role K/V currently uses character masks only. Set body-part strength to 0. / '
                                 'Role K/V 사용 시 부위 유도 강도를 0으로 설정해 주세요. 인물 마스크는 사용할 수 있습니다.')
            if family not in ('Anima', 'SDXL') or pipe.text_regions:
                raise ValueError('Experimental body-part prompts support Anima/SDXL character-only layouts. Set body-part strength to 0 to use masks alone. / 부위 조건은 Anima·SDXL 캐릭터 배치만 지원합니다. 강도 0이면 마스크만 사용합니다.')
            strengths = {c.body_part_strength for _,c in active}
            if len(strengths) != 1:
                raise ValueError('Use one shared body-part strength for all pose people.')
            pose = dict(strength=strengths.pop(), parts=[dict(owner=i,name=name,mask=mask.tensor())
                        for i,c in active for name,mask in c.body_parts])
            captions = list(dict.fromkeys(p['name'] for p in pose['parts']))
            pose['bank_ids'] = [captions.index(p['name']) for p in pose['parts']]
            conditions += [encode(t)[0] for t in captions]
            audit['pose_parts'] = dict(strength=pose['strength'],captions=captions,caption_mode='shared_body_names',
                bank_ids=pose['bank_ids'],encoded_part_bank_count=len(captions),controlnet_used=False,
                parts=[dict(owner=p['owner'],name=p['name']) for p in pose['parts']])
            settings['body_part_strength'] = pose['strength']
        work = model.clone()
        routing = None
        if frame_plan is not None:
            if korean and work.is_dynamic():
                # Bind the reference conditioning patch to the precision sampler's model.
                work = work.get_non_dynamic_delegate()
            work.model_options.setdefault('transformer_options', {})['rs_anima_ref_ready'] = True
            from .anima_ref_frame import prepare_reference_latents
            reference_latent, stage_refs, preparation = prepare_reference_latents(
                frame_plan, frame_refs, vae, settings['width'], settings['height'], settings['steps'],
                start_scale=model.model_options.get('rs_progressive_scale', 1.),
                follow=model.model_options.get('rs_reference_follow_resolution', False),
                end_step=model.model_options.get('rs_reference_end_step'))
            runtime_class = FrameRuntime
            if frame_plan.backend == 'asymmetric_v2':
                from .anima_ref_v2 import AsymmetricRuntime
                if loras is not None:
                    raise ValueError('Experimental Anima v2: per-character LoRAs are not validated yet. Use a global style LoRA for this experiment.')
                runtime_class = AsymmetricRuntime
            frame_runtime = runtime_class(frame_plan,
                reference_latent, audit, cache_allowed=loras is None,
                slots=[i for i, _ in frame_refs], strengths=[r.strength for _, r in frame_refs], masks=masks)
            frame_runtime.audit.update(preparation)
            frame_runtime.end_step = preparation['reference_end_step']
            if stage_refs is not None:
                process_ref = work.get_model_object('process_latent_in')
                frame_runtime.stage_references = {grid: process_ref(value) for grid, value in stage_refs.items()}
                frame_runtime.audit['stage_reference_shapes'] = {str(k): list(v.shape) for k,v in frame_runtime.stage_references.items()}
            work.model_options.setdefault('transformer_options', {})['rs_reference_compact_spatial'] = model.model_options.get('rs_reference_compact_spatial', False)
            work.model_options['rs_anima_ref_frame_runtime'] = frame_runtime
            patch_extra_conds(work)
            work.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, 'rs_ref_frame_mark', frame_runtime.mark)
            work.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, 'rs_ref_frame_cleanup', frame_runtime.sample)
        if native_prompt is not None:
            audit.update(spatial_slots=len(pipe.regions), cross_calls=0, self_calls=0,
                         restored_forwards=0, native_layout_json=native_prompt,
                         regional_controls_applied=False)
        elif family == "Anima":
            from .engine import AnimaRouting
            routing = AnimaRouting(conditions, masks, "character_first", audit,
                len(positive[0][1]["t5xxl_ids"]),
                initial_common_prior=settings["initial_common_prior"],
                initial_character_gain=settings["initial_character_gain"],
                initial_spatial_separation=settings["initial_spatial_separation"], late_spatial_separation=0.,
                common_weight_schedule="step_3x0.2", spatial_separation_schedule="hold_decay",
                boundary_hold_steps=min(settings["boundary_hold_steps"], settings["steps"]), boundary_decrement=settings["boundary_decrement"],
                common_after_step3_boost=settings["common_after_step3_boost"], boxes=boxes)
            routing.pose = pose
            if cosmos:
                routing.cosmos = True
                audit['anima_cosmos'] = dict(source=cosmos, initial_page=page is not None)
            routing.korean_text = korean
            routing.korean_conditions = korean_conditions
            if role_refs:
                if interaction is not None and interaction['preset'] != 'baseline':
                    raise ValueError('Role K/V uses balanced routing. Select the baseline interaction preset. / '
                                     'Role K/V에서는 겹침 제어 프리셋을 baseline으로 선택해 주세요.')
                from .anima_role_kv import RoleKVRuntime, encode_role_references
                from .reference_assets import role_kv_adapter, _verified_adapter
                process = work.get_model_object('process_latent_in')
                role_latents = encode_role_references(role_refs, vae, process)
                pose_latents = encode_role_references(
                    [(slot, ref.pose) for slot, ref in role_refs if ref.pose is not None], vae, process)
                path = role_kv_adapter(unique_id) if role_version == 'v1' else _verified_adapter('anima_role_kv_' + role_version, unique_id)
                role_runtime = RoleKVRuntime(role_refs, role_latents, path, routing, audit,
                                             pose_latents=pose_latents, version=role_version)
                routing.role_kv_runtime = role_runtime
                # Strong RS isolation collapsed the trained Role adapter in the
                # research comparison. Keep character text/ownership, use the
                # validated balanced profile. Record this rather than silently
                # claiming the sampler's normal strength schedule was applied.
                routing.mode = 'weighted_static'
                routing.initial_spatial_separation = routing.late_spatial_separation = 0.
            work.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "rs_multicharacter", routing.sample)
            work.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "rs_multicharacter", routing.forward)
        elif family in ("SD1.5", "SDXL"):
            from .sdxl_engine import SDXLRouting
            routing = SDXLRouting(conditions, masks, settings, audit, family=family, boxes=boxes)
            routing.pose = pose
            routing.install(work)
        elif family.startswith("FLUX"):
            from .flux_engine import FluxRouting
            routing = FluxRouting(family, conditions, masks, settings, audit, boxes=boxes, regional_loras=loras is not None)
            routing.install(work)
        else:
            from .joint_engine import JointRouting
            routing = JointRouting(family, conditions, masks, settings, audit, boxes=boxes)
            routing.install(work)
        reference_plan = model.model_options.get("rs_image_reference")
        if reference_plan is not None:
            if family != "Anima":
                raise ValueError("Anima reference plan cannot be used with another model family.")
            from .anima_reference import AnimaReferenceRuntime
            reference_runtime = AnimaReferenceRuntime(reference_plan, masks, boxes, audit)
            work.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "rs_image_reference", reference_runtime.forward)
        if loras is not None:
            positive, negative = loras.condition_pair(work, positive, negative, masks, pipe.regions,
                                                     mode=lora_application_mode, router=routing)
            if role_refs and loras.execution['effective'] == 'precision':
                raise ValueError('This character LoRA needs precision hooks, unsupported by Role K/V. / '
                                 '이 LoRA는 정밀 적용이 필요합니다. 참조 방식을 reference_frame으로 바꿔 주세요.')
            if use_snapref and loras.execution['effective'] == 'precision':
                raise ValueError('SnapRef requires an adapter compatible with Normal or Token application. / '
                                 'SnapRef와 캐릭터 LoRA를 함께 쓸 때는 일반 또는 토큰 적용과 호환되는 어댑터를 선택해 주세요.')
            if moss_snap_refs and loras.execution['effective'] == 'precision':
                reason = loras.execution['fallback_reason']
                extra = f' {reason}' if reason else ''
                raise ValueError(f'SnapRef Moss needs Token mode with regional layout for character LoRAs. A global LoRA is also supported.{extra}')
            audit["regional_loras"] = loras.audit
            audit["lora_application"] = loras.execution
        else:
            audit["lora_application"] = {"requested": lora_application_mode, "effective": "none", "fallback_reason": None}
        if use_snapref:
            from .anima_role_kv import encode_role_references
            from .anima_snapref import SnapRefRuntime
            from .reference_assets import _adapter_label, _verified_adapter
            path = _verified_adapter(snap_asset, unique_id)
            snap_label = _adapter_label(snap_asset) + (' · Two characters' if snapref_two_characters else '')
            snap_inputs = snap_refs if snap_style is None else [*snap_refs, (None, snap_style)]
            from .snapref_controls import Guidance
            guidance = snapref_guidance or Guidance()
            keyed = [(key, pic) for slot, ref in snap_inputs
                     for key, pic in [(slot, ref), *(((slot, i), r) for i, r in enumerate(ref.additional))]]
            latents = encode_role_references(keyed, vae, work.get_model_object('process_latent_in'), snapref=True)
            condition = encode(guidance.ref_caption.strip(), converted=True)[0]
            routing.snapref_runtime = SnapRefRuntime(snap_inputs, latents, condition, path, len(masks), audit)
            routing.snapref_runtime.negative_scale = guidance.negative_scale
            routing.snapref_runtime.fidelity_rows = (guidance.fidelity < 1 and not
                                                      (guidance.ref_in_uncond or guidance.ref_guidance_on))
            if guidance.ref_guidance_on:
                work.set_model_sampler_post_cfg_function(guidance.post_cfg)
        if moss_snap_refs:
            from .moss_snapref import MossSnapRefRuntime, Reference
            from .reference_assets import _verified_adapter
            process = work.get_model_object('process_latent_in')
            adapters = {ref.adapter for _, ref in moss_snap_refs}
            if len(adapters) != 1:
                raise ValueError('Select the same SnapRef Moss version and precision for all RS slots.')
            active_refs = Reference.encode_groups(moss_snap_refs, vae, process)
            if not active_refs:
                raise ValueError('SnapRef Moss has no visible reference tokens. Keep more of the reference image by reducing the mask. / '
                                 'SnapRef Moss에서 참조할 영역이 없습니다. 이미지가 더 많이 보이도록 마스크를 줄여 주세요.')
            path = _verified_adapter(adapters.pop(), unique_id)
            routing.moss_snapref = MossSnapRefRuntime(work.get_model_object('diffusion_model'), active_refs, path,
                masks, boxes, audit, token_lora=getattr(routing, 'token_lora', None))
            routing.moss_snapref.install(work)
        if frame_plan is not None:
            if frame_plan.backend == 'asymmetric_v2':
                frame_runtime.model_patcher = work
            work.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, 'rs_ref_frame', frame_runtime.forward)
        if role_refs:
            work.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, 'rs_anima_role_kv', role_runtime.forward)
        from .generic_boost import audit_generic_boost, remove_generic_boost
        from .universal_boost import audit_universal_boost, has_upstream_boost, patch_universal_boost, torch_regions_only

        if not anima_boost and has_upstream_boost(work):
            audit['boost_from_model'] = True
            anima_boost = True

        boost_fallback = None
        # Frame adapters own the reference prediction. Only their stock base
        # pass and hook-preserving operations can use the block accelerator.
        frame_boost = frame_plan is not None and not (loras or pose_control or pose or korean)
        if family == 'Anima' and ((frame_plan and not frame_boost) or role_refs
                or (use_snapref and not anima_boost) or pose_control or reference_plan or pose is not None):
            boost_fallback = 'reference or pose control is active'
        elif (family == 'Anima' and audit['lora_application']['effective'] == 'precision'
              and getattr(work, 'is_dynamic', lambda: False)()):
            boost_fallback = 'dynamic model with Precision LoRA'
        if boost_fallback:
            from .anima_boost import remove_anima_boost

            remove_anima_boost(work)
        regions_only = anima_boost and torch_regions_only(work)
        if regions_only:
            # Non-CUDA devices share only PyTorch region data. Leave all model
            # operations, including rotary embeddings and grouped attention, alone.
            boost = {'fallback_reason': 'specialized kernels disabled'}
            if (family == 'Anima' and not boost_fallback and (frame_plan or use_snapref or cosmos)
                    and work.load_device.type == 'cuda' and torch.version.hip is None):
                from .anima_boost import patch_anima_boost
                from .anima_boost_text import COMPACT_REFERENCE, TEXT_KV_AUDIT
                audit['anima_boost'] = boost
                work.model_options.setdefault('transformer_options', {}).update({
                    COMPACT_REFERENCE: True, TEXT_KV_AUDIT: lambda: boost})
                patch_anima_boost(work, clone=False)
        elif anima_boost and family in ('Krea2', 'MOSS') and routing is not None:
            # The regional specialist owns these blocks for the duration of each forward.
            remove_generic_boost(work)
        if anima_boost and not regions_only and family == 'Anima':
            boost = audit['anima_boost'] = dict.fromkeys(('adaln_calls', 'attention_calls', 'staged_attention_calls',
                'qkv_calls', 'output_calls', 'ffn_up_calls', 'ffn_down_calls', 'affinity_calls'), 0)
            if boost_fallback:
                boost['fallback_reason'] = boost_fallback
            else:
                from .anima_boost import (BOOST_KEY, COUNT_ADALN, COUNT_BLACKWELL, RegionalAttentionBoost,
                                          boost_unavailable_reason, patch_anima_boost)
                from .anima_boost_text import TEXT_KV_AUDIT

                def count_adaln():
                    boost['adaln_calls'] += 1

                def count_blackwell(kernel, tokens):
                    counts = boost.setdefault(f'{kernel}_by_tokens', {})
                    counts[tokens] = counts.get(tokens, 0) + 1

                work.model_options.setdefault('transformer_options', {}).update({COUNT_ADALN: count_adaln,
                                                                                 COUNT_BLACKWELL: count_blackwell,
                                                                                 TEXT_KV_AUDIT: lambda: boost})
                if use_snapref or cosmos or frame_plan:
                    from .anima_boost_text import COMPACT_REFERENCE
                    work.model_options['transformer_options'][COMPACT_REFERENCE] = True
                patch_anima_boost(work, clone=False)
                if work.get_wrappers(WrappersMP.DIFFUSION_MODEL, BOOST_KEY):
                    routing.attention_boost = RegionalAttentionBoost(work.load_device, boost)
                    if frame_plan:
                        frame_runtime.boost_blocks = True
                    if not cosmos and (token_lora := getattr(routing, 'token_lora', None)):
                        from .anima_boost_token import TokenBoost

                        routing.token_boost = TokenBoost(token_lora, routing.attention_boost.capability, boost)
                else:
                    boost['fallback_reason'] = boost_unavailable_reason(work.load_device)
        elif anima_boost and not regions_only and family == 'Krea2':
            from .krea2_boost import KreaBoost

            boost = audit['krea_boost'] = {}
            if routing is None:
                from .krea2_boost import patch_krea2_boost, remove_krea2_boost

                remove_krea2_boost(work)
                patch_krea2_boost(work, clone=False, audit=boost)
            elif refs or routing.reference_latents or pose_control or routing.pose_runtime is not None:
                boost['fallback_reason'] = 'reference or pose control is active'
            else:
                routing.krea_boost = KreaBoost(work.load_device, boost)
        elif anima_boost and not regions_only and family == 'MOSS':
            from .moss_boost import MossAttentionBoost

            boost = audit['moss_boost'] = dict(compact_attention_calls=0, dense_fallback_calls=0,
                                               verified_layouts=0, rejected_layouts=0)
            if routing is None:
                from .moss_generic import patch_moss_boost, remove_moss_boost

                # This generation's cloned model must report its own counts,
                # even if an upstream MODEL already carries a native wrapper.
                remove_moss_boost(work)
                patch_moss_boost(work, clone=False, audit=boost)
            elif ((refs and not moss_snap_refs) or routing.reference_latents or pose_control
                  or routing.pose_runtime is not None or (moss_snap_refs and loras)):
                boost['fallback_reason'] = 'reference or pose control is active'
            else:
                routing.moss_boost = MossAttentionBoost(work.load_device, boost)
        if anima_boost and role_refs and loras is None and not (pose_control or korean) and work.load_device.type == 'cuda' and torch.version.hip is None:
            # Role KV calls its own block loop, including its own RMS epsilon.
            # Reuse only the unchanged input projections, never its normalization.
            from functools import partial
            from .anima_boost_text import COMPACT_REFERENCE, TEXT_KV_AUDIT, sample_text_kv
            work.model_options.setdefault('transformer_options', {}).update({
                COMPACT_REFERENCE: True, TEXT_KV_AUDIT: lambda: role_runtime.audit})
            blocks = len(work.get_model_object('diffusion_model').blocks)
            work.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, 'rs_role_text',
                                      partial(sample_text_kv, block_count=blocks))
        if anima_boost and (not regions_only or family.startswith('FLUX') or family in ('Krea2', 'MOSS', 'Anima')):
            patch_universal_boost(work, clone=False, regional=routing is not None)
        if page is not None:
            latent = page.to(comfy.model_management.intermediate_device())
        else:
            latent = torch.zeros((1, 4, settings["height"] // 8, settings["width"] // 8), device=comfy.model_management.intermediate_device())
            if family in ("SD1.5", "SDXL"):
                # Already 4-channel H/8 x W/8; older ComfyUI has no ratio keyword.
                latent = comfy.sample.fix_empty_latent_channels(work, latent)
            else:
                latent = comfy.sample.fix_empty_latent_channels(work, latent, downscale_ratio_spacial=8)
        if anima_boost:
            with audit_generic_boost() as gate_calls, audit_universal_boost() as shared_calls:
                samples = self._sample_latent(work, latent, settings, positive, negative, audit)
            if family == 'MOSS' and not regions_only:
                for key in ('up_situ_calls', 'gated_residual_calls', 'unmasked_flash_calls'):
                    count = gate_calls.pop('moss_bf16_' + key, 0)
                    if count:
                        boost[key] = boost.get(key, 0) + count
            audit['generic_gate_calls'] = dict(gate_calls)
            audit['universal_boost'] = dict(shared_calls)
        else:
            samples = self._sample_latent(work, latent, settings, positive, negative, audit)
        images = vae.decode(samples)
        if images.ndim == 5 and images.shape[1] == 1:
            images = images.flatten(0, 1)
        if images.ndim != 4 or images.shape[0] != 1 or not torch.isfinite(images).all():
            raise RuntimeError("The decoder returned invalid images.")
        assets = graph_assets(workflow_prompt, unique_id)
        record = build_record(pipe, settings, assets, centers, audit, engine=family.lower()+"-spatial-alpha-1")
        record["rs_multicharacter"]["lora_application"] = audit["lora_application"]
        enriched = replace(pipe, generation_json=json.dumps(record["rs_multicharacter"], ensure_ascii=True))
        summary = {**record, "auto_layout_groups": moved, "cross_attention_calls": audit["cross_calls"],
                   "self_attention_calls": audit["self_calls"], "restored_forwards": audit["restored_forwards"], "routing_audit": audit}
        ui = {"text": [f"{len(pipe.characters)} characters + {len(pipe.text_regions)} text regions · seed {settings['seed']} · {family}"]}
        if pipe_pose_status is not None:
            ui['text'].append('3D pose: ' + (f"{family} adapter / 자세 어댑터 적용" if pipe_pose_status['applied']
                else 'masks only / 영역 마스크만 사용: ' + pipe_pose_status['reason']))
        ui["text"].append(f"Layout: {requested_layout} → {layout_method}")
        if cosmos:
            ui['text'].append('Anima Cosmos · ' + ('initial page + reference' if page is not None else 'reference only'))
        if regions_only:
            if (boost.get('text_kv_hits') or audit.get('anima_role_kv', {}).get('text_kv_hits')):
                ui['text'].append('Model Boost: PyTorch text K/V reuse')
            elif not audit.get('universal_boost'):
                ui['text'].append('Model Boost: standard path')
        elif anima_boost and family == 'Anima':
            stages = [label for key, label in (('attention_calls', 'regional self-attention'), ('adaln_calls', 'AdaLN'),
                      ('qkv_calls', 'Q/K/V projection'), ('output_calls', 'output projection'),
                      ('ffn_up_calls', 'FFN up'), ('ffn_down_calls', 'FFN down'), ('affinity_calls', 'caption CUDA Graph'),
                      ('text_kv_hits', 'text K/V reuse')) if boost.get(key)]
            if role_refs and role_runtime.audit.get('text_kv_hits'):
                stages.append('Role K/V text reuse')
            ui['text'].append('Anima Boost: ' + (' + '.join(stages) if stages else
                              'standard path · ' + boost.get('fallback_reason', 'kernel unavailable for this run')))
        elif anima_boost and family == 'Krea2':
            stages = [label for key, label in (('norm_affine_calls', 'RMSNorm'), ('norm_rope_calls', 'Q/K RoPE'),
                      ('shared_fp8_calls', 'FP8 input reuse'), ('gqa_calls', 'grouped attention'),
                      ('compact_bias_calls', 'compact regional mask'),
                      ('swiglu_calls', 'SwiGLU'), ('attention_gate_calls', 'attention gate'),
                      ('residual_calls', 'gated residual'), ('rope_cache_hits', 'RoPE reuse')) if boost.get(key)]
            reason = boost.get('fallback_reason') or (
                'FP16 regional mask fits the existing cache' if boost.get('fp16_dense_bias_forwards') else
                'kernel unavailable for this run')
            ui['text'].append('Krea 2 Boost: ' + (' + '.join(stages) if stages else
                              'standard path · ' + reason))
        elif anima_boost and family == 'MOSS':
            stages = [label for key, label in (('compact_attention_calls', 'compact regional PyTorch SDPA'),
                      ('masked_flash_calls', 'masked Flash Attention'), ('unmasked_flash_calls', 'Flash Attention'),
                      ('shared_kv_calls', 'shared K/V'), ('fitq_out_residual_calls', 'FITQ output residual'),
                      ('fitq_ffn_residual_calls', 'FITQ FFN residual'),
                      ('up_situ_calls', 'BF16 FFN + SiTU'), ('gated_residual_calls', 'BF16 projection + residual'),
                      ('fused_ada_calls', 'adaptive normalization'), ('qkv_rope_calls', 'Q/K/V + RoPE'),
                      ('residual_calls', 'gated residual'), ('vector_situ_calls', 'SiTU')) if boost.get(key)]
            reason = boost.get('fallback_reason', 'kernel unavailable for this run')
            ui['text'].append('MOSS Boost: ' + (' + '.join(stages) if stages else 'standard path · ' + reason))
        elif anima_boost and not audit.get('generic_gate_calls') and not audit.get('universal_boost'):
            ui['text'].append('Model Boost: standard path')
        if audit.get('universal_boost'):
            ui['text'].append('Shared operations: ' + ', '.join(
                f'{name} × {n}' for name, n in audit['universal_boost'].items()))
        if audit.get('generic_gate_calls'):
            ui['text'].append('Model Boost: ' + ', '.join(f'{name} × {n}' for name, n in audit['generic_gate_calls'].items()))
        if korean:
            ui["text"].append("Korean text box slots: " + ", ".join(str(i) for i in audit["korean_text"]["slots"]))
        if native_prompt is not None:
            ui["text"].append("MOSS native: masks become enclosing boxes; color/depth pose control remains active when connected. / "
                              "MOSS 네이티브: 마스크는 외곽 사각형으로 바뀌며, 연결된 색상·깊이 포즈 제어는 유지됩니다.")
        if any(c.uc.strip() for c in pipe.regions):
            ui["text"].append("Character negatives use their own regional masks. / 캐릭터 네거티브는 각자의 영역 마스크에 적용합니다.")
        execution = audit["lora_application"]
        ui["text"].append(f"Character LoRA: {execution['requested']} → {execution['effective']}"
                          + (f" ({execution['fallback_reason']})" if execution["fallback_reason"] else ""))
        if 'moss_snapref' in audit:
            slots = ', '.join(str(i) for i in audit['moss_snapref']['slots'])
            from .reference_assets import _adapter_label
            label = _adapter_label(audit['moss_snapref']['adapter'])
            ui["text"].append(f"{label} · slots {slots}")
        elif refs and not use_snapref:
            ui["text"].append("Experimental image reference: supported, not recommended. / 이미지 참조: 실험적 지원, 권장하지 않음. / 画像参照: 実験的対応・非推奨。")
        if role_refs:
            ui['text'].append('Role K/V: balanced regional routing; normal isolation strength schedules are not applied. / '
                              'Role K/V: 균형 영역 제어를 사용하며 기존 강도·경계 스케줄은 적용하지 않습니다.')
        if snap_style is not None:
            label = 'Mix' if snap_refs else 'Style'
            ui['text'].append(f'{snap_label} {label} · shared style {snap_style.strength:g}'
                              + (f' · character slots {", ".join(str(ref.character_id) for _, ref in snap_refs)}' if snap_refs else ''))
        elif snap_refs:
            ui['text'].append(snap_label + ': ' + ', '.join(f'{ref.character_id} ({ref.mode})' for _, ref in snap_refs))
        if autosave:
            folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
                "RS_MultiCharacter/RS_MC", folder_paths.get_output_directory(), settings["width"], settings["height"])
            pixels = (images[0].detach().cpu().clamp(0, 1).numpy() * 255.).astype(np.uint8)
            try:
                path = save_image(Image.fromarray(pixels), Path(folder) / f"{filename}_{counter:05}_.png",
                                  record, save_format, webp_quality)
            except (OSError, ValueError) as error:
                raise RuntimeError(f"Generation completed, but autosave failed: {error}") from error
            ui["images"] = [{"filename": path.name, "subfolder": subfolder, "type": "output"}]
        return {"ui": ui, "result": (images, {"samples": samples}, enriched, json.dumps(summary, ensure_ascii=False))}

    def _sample_latent(self, work, latent, settings, positive, negative, audit):
        import comfy.sample
        import comfy.utils
        import latent_preview
        if 'rs_anima_ref_frame_runtime' in work.model_options:
            from .anima_ref_frame import sample_reference
            return sample_reference(work, latent, settings, positive, negative, audit)
        noise = initial_noise(latent, settings)
        samples = comfy.sample.sample(work, noise, settings["steps"], settings["cfg"],
            settings["sampler_name"], settings["scheduler"], positive, negative, latent, denoise=1.,
            callback=latent_preview.prepare_callback(work, settings["steps"]),
            disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=settings["seed"], force_full_denoise=False)
        return samples


class RSMultiCharacterLoadImage:
    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        return nodes.LoadImage.INPUT_TYPES()

    RETURN_TYPES = ("IMAGE", "MASK", PIPE_TYPE, "STRING")
    RETURN_NAMES = ("image", "mask", "character_pipe", "generation_info")
    FUNCTION = "load"
    CATEGORY = "RS MultiCharacter"
    DESCRIPTION = "Loads character metadata from PNG/WebP into the dedicated pipe, including per-character LoRA filenames and strengths. Matching local LoRAs are used when sampling; missing files give an error. Base model/global LoRA files are informational and must be connected manually. Use sampler 'use_image_settings' to restore seed/settings as well."

    def load(self, image):
        with Image.open(resolve_image_path(image)) as source:
            record = read_record(source)
            pipe = pipe_from_record(record)
            original_size = source.size
            oriented = ImageOps.exif_transpose(source)
            if oriented.size != original_size or source.getexif().get(274, 1) != 1:
                raise ValueError("EXIF-oriented image: rotate/export it without changing the recorded coordinate system first.")
            pixels = np.asarray(oriented.convert("RGB"), dtype=np.float32) / 255.
            mask = 1. - np.asarray(oriented.getchannel("A"), dtype=np.float32) / 255. if "A" in oriented.getbands() else np.zeros(pixels.shape[:2], dtype=np.float32)
        return torch.from_numpy(pixels)[None], torch.from_numpy(mask.copy())[None], pipe, json.dumps(record, ensure_ascii=False)

    @classmethod
    def IS_CHANGED(cls, image):
        with resolve_image_path(image).open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, image):
        try:
            resolve_image_path(image)
        except ValueError as error:
            return str(error)
        return True
