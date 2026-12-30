# SPDX-License-Identifier: GPL-3.0-only
"""Shared camera captions and local Atelier Sphere camera conditioning."""
from dataclasses import dataclass, is_dataclass, replace
import math


DISTANCE_TAGS = ("extreme close-up", "close-up", "medium shot", "full body", "wide shot")
CAMERA_TAG_AXES = {
    **dict.fromkeys(("from front", "viewed from the left side", "viewed from the right side", "from behind"), "azimuth"),
    **dict.fromkeys(("from above", "from below", "overhead view", "worm's-eye view"), "elevation"),
    **dict.fromkeys(DISTANCE_TAGS, "distance"),
    "dutch angle": "roll",
}
RANDOM_RANGES = {
    "balanced": ((-90., 90.), (-35., 35.), (.25, .85), (-10., 10.)),
    "full": ((-180., 180.), (-90., 90.), (0., 1.), (-45., 45.)),
}


def random_camera(mode, seed):
    """Portable seeded PRNG, shared with the editor. Never changes image seed."""
    if mode not in RANDOM_RANGES:
        raise ValueError("Choose balanced/full random view. / 랜덤 구도 모드를 선택해 주세요.")
    if type(seed) is not int or not 0 <= seed <= 0xffffffff:
        raise ValueError("Camera random seed: use an integer from 0 to 4294967295. / 카메라 랜덤 시드는 0~4294967295 정수입니다.")
    state = seed
    result = {}
    for name, (low, high) in zip(("azimuth", "elevation", "distance", "roll"), RANDOM_RANGES[mode]):
        state = (1664525*state + 1013904223) & 0xffffffff
        result[name] = low + (high-low)*(state/4294967296)
    return result


def blend_stops(value, positions, labels):
    for index, (left, right) in enumerate(zip(positions, positions[1:])):
        if value <= right:
            t = max(0., (value-left)/(right-left))
            mix = (1-math.cos(math.pi*t))/2
            return ((labels[index], 1-mix), (labels[index+1], mix))
    return ((labels[-1], 1.),)


def camera_weights(azimuth=0., elevation=0., distance=.5, roll=0., strength=1.2):
    for name, value, low, high in (("azimuth", azimuth, -180, 180),
            ("elevation", elevation, -90, 90), ("distance", distance, 0, 1),
            ("roll", roll, -45, 45), ("strength", strength, 0, 5)):
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Camera {name}: use a finite number from {low} to {high}. / 카메라 {name}: {low}~{high}의 숫자를 입력해 주세요.")
    weights = {}
    def add(tag, value):
        weights[tag] = weights.get(tag, 0.) + value*strength
    # At the poles yaw has no meaning. Both ends of the yaw slider are rear view.
    yaw_scale = math.cos(math.radians(elevation))**2
    side = "viewed from the left side" if azimuth < 0 else "viewed from the right side"
    for tag, value in blend_stops(abs(azimuth), (0, 90, 180), ("from front", side, "from behind")):
        add(tag, value*.85*yaw_scale)
    if elevation:
        for tag, value in blend_stops(abs(elevation), (0, 60, 90),
                ("eye level", "from above" if elevation > 0 else "from below",
                 "overhead view" if elevation > 0 else "worm's-eye view")):
            if tag != "eye level":
                add(tag, value*.8)
    for tag, value in blend_stops(distance, (0, .25, .5, .75, 1), DISTANCE_TAGS):
        add(tag, value)
    if roll:
        add("dutch angle", .6*abs(roll)/45)
    return {tag: value for tag, value in weights.items() if value > 1e-12}


def camera_caption(weights, syntax="ComfyUI", weighting="weighted"):
    if syntax not in ("ComfyUI", "NovelAI") or weighting not in ("weighted", "plain"):
        raise ValueError("Choose ComfyUI/NovelAI syntax and weighted/plain camera captions.")
    # Plain captions cannot encode strength, but axes must remain independent.
    # A yaw/elevation change must never add or remove a distance caption.
    axis_peaks = {}
    for tag, value in weights.items():
        axis = CAMERA_TAG_AXES.get(tag, tag)
        axis_peaks[axis] = max(axis_peaks.get(axis, 0.), value)
    parts = []
    for tag, value in weights.items():
        # This is the display precision, not a second normalization of the axes.
        if value < .005:
            continue
        number = f"{value:.2f}".rstrip("0").rstrip(".")
        if weighting == "plain":
            if value >= axis_peaks[CAMERA_TAG_AXES.get(tag, tag)]*.5:
                parts.append(tag)
        elif syntax == "NovelAI":
            parts.append(f"{number}::{tag}::")
        else:
            parts.append(f"({tag}:{number})")
    return ", ".join(parts)


def join_moss_caption(camera, prompt):
    return (" " if camera.endswith(".") else ", ").join(filter(None, (camera, prompt)))


@dataclass(frozen=True)
class CameraBuildSeed:
    """A first camera carries settings until a shared builder supplies slots."""
    camera_settings: tuple = ()

    def rs_defer_camera(self, options):
        return replace(self, camera_settings=(tuple(options.items()),))

    def rs_as_building_pipe(self, factory):
        return factory(camera_settings=self.camera_settings)


class RSCameraControl:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "azimuth": ("FLOAT", {"default": 0., "min": -180., "max": 180., "step": 1., "tooltip": "Horizontal view: 0 front, ±90 side, ±180 rear. / 좌우 시점: 0 정면, ±90 측면, ±180 뒤."}),
            "elevation": ("FLOAT", {"default": 0., "min": -90., "max": 90., "step": 1., "tooltip": "Positive looks down; negative looks up. This adds captions, not a 3D camera. / 양수는 내려다보기, 음수는 올려다보기입니다. 시점 태그를 추가합니다."}),
            "distance": ("FLOAT", {"default": .5, "min": 0., "max": 1., "step": .01, "tooltip": "0 extreme close-up, 0.5 medium shot, 1 wide shot. / 0 극근접, 0.5 중간 거리, 1 원경."}),
            "roll": ("FLOAT", {"default": 0., "min": -45., "max": 45., "step": 1., "tooltip": "Tilt amount adds dutch angle. Text alone cannot guarantee tilt direction. / 기울기 양을 태그로 유도하며 방향까지 보장하지 않습니다."}),
            "strength": ("FLOAT", {"default": 1.2, "min": 0., "max": 5., "step": .05, "tooltip": "Caption weight scale. Start at 0.8–1.4; high values may distort or split the image. / 0.8~1.4부터 시작하세요. 높이면 왜곡·분할이 생길 수 있습니다."}),
            "weighting": (["weighted", "plain"], {"tooltip": "Plain omits numerical weights for models without weighted prompt parsing. / 가중치 문법을 지원하지 않는 경로에는 plain을 사용하세요."}),
            "prompt_syntax": (["ComfyUI", "NovelAI"], {"tooltip": "Used without context. Connected context keeps its own syntax. / 컨텍스트가 없을 때 사용합니다. 연결 시 원본 문법을 따릅니다."}),
            "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off passes the scene through without camera captions. / 끄면 시점 태그를 추가하지 않습니다."}),
            "scope": (["scene_and_characters", "scene_only"], {"tooltip": "Share the view with character regions, or affect only the common caption. Existing text regions and placements stay fixed. / 캐릭터 영역에도 같은 시점을 전달하거나 공통 문장에만 적용합니다. 글자 영역·배치는 유지됩니다."}),
        }, "optional": {
            "building_pipe": ("RS_MC_BUILD_PIPE,RS_MC_CHARACTER_PIPE,NAI_CONTEXT", {"tooltip": "Draft or final character pipe, or NAI context. In a builder, camera settings apply at Finalize regardless of role order. / 조립·최종 파이프 또는 NAI 컨텍스트. 조립 중 카메라는 순서와 관계없이 Finalize에서 적용됩니다."}),
            # API alias for saved pre-rename graphs; the editor hides this socket.
            "context": ("RS_MC_BUILD_PIPE,RS_MC_CHARACTER_PIPE,NAI_CONTEXT", {"tooltip": "Legacy alias for building_pipe. / building_pipe의 이전 연결 이름입니다."}),
            "base_prompt": ("STRING", {"forceInput": True, "tooltip": "Optional scene caption, in the context's syntax. Required when a connected pipe has no scene. / 연결 파이프에 공통 프롬프트가 없으면 장면 문장을 연결하세요."}),
            "random_mode": (["off", "balanced", "full"], {"default": "off", "tooltip": "Random view overrides the four manual axes. Balanced avoids rear/pole/extreme framing; full uses all ranges. / 랜덤 구도는 수동 각도·거리·기울기를 대신합니다. balanced는 극단 시점을 피하고 full은 전체 범위입니다."}),
            "random_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffff, "control_after_generate": True, "tooltip": "Camera seed only. Fixed reproduces the view; randomize changes it after each queued generation. / 카메라 전용 시드. fixed는 구도 유지, randomize는 생성마다 변경합니다. 이미지 생성 시드는 바꾸지 않습니다."}),
            "layout_sync": (["fixed", "distance_and_roll", "perspective"], {"default": "fixed", "tooltip": "perspective tilts the flat mask plane with view angles; distance_and_roll only zooms/rotates. Text stays fixed. / perspective는 좌우·상하 각도로 평면 마스크를 원근 변형합니다. distance_and_roll은 거리·회전만 연동. 글자는 고정."}),
            "canvas_aspect": ("FLOAT", {"default": 1., "min": 1/256, "max": 256., "step": .001, "tooltip": "Output width divided by height. Use the sampler's ratio to avoid stretched mask rotation. / 생성 너비÷높이. 샘플러와 같은 비율로 맞추세요."}),
        }}

    RETURN_TYPES = ("RS_MC_BUILD_PIPE,RS_MC_CHARACTER_PIPE,NAI_CONTEXT", "STRING", "STRING")
    RETURN_NAMES = ("building_pipe", "prompt", "camera_prompt")
    FUNCTION = "apply"
    CATEGORY = "RS MultiCharacter/Legacy"
    DEPRECATED = True
    DESCRIPTION = "Shared camera captions and optional mask zoom, rotation and flat-plane perspective. / 공용 카메라 시점. 마스크 확대·축소·회전과 평면 원근 변형을 선택할 수 있습니다."

    def apply(self, azimuth=0., elevation=0., distance=.5, roll=0., strength=1.2,
              weighting="weighted", prompt_syntax="ComfyUI", enabled=True, scope="scene_and_characters", context=None, base_prompt=None,
              random_mode="off", random_seed=0, layout_sync="fixed", canvas_aspect=1., *, atelier=False, moss=False,
              visible_details=True, **pipe_inputs):
        # Keep the old context keyword (and positional calls) working. This
        # finalized pipe must not run through the unfinished builder converter.
        pipe = pipe_inputs.pop("building_pipe", None)
        # Older workflows may still send the retired toggle.
        if atelier:
            pipe_inputs.pop("filter_rear_face_tags", None)
        if pipe_inputs:
            raise TypeError(f"Unexpected camera inputs: {', '.join(pipe_inputs)}")
        if pipe is not None:
            if context is not None and context is not pipe:
                raise ValueError("Connect only one building_pipe. / building_pipe는 하나만 연결해 주세요.")
            context = pipe
        apply_nai = getattr(context, "rs_apply_nai_camera", None)
        if not atelier and callable(apply_nai):
            return apply_nai(azimuth=azimuth, elevation=elevation, distance=distance, roll=roll,
                strength=strength, weighting=weighting, prompt_syntax=prompt_syntax,
                enabled=enabled, scope=scope, base_prompt=base_prompt,
                random_mode=random_mode, random_seed=random_seed, layout_sync=layout_sync,
                canvas_aspect=canvas_aspect, visible_details=visible_details)
        if layout_sync not in ("fixed", "distance_and_roll", "perspective"):
            raise ValueError("Choose fixed, distance_and_roll or perspective layout sync. / 마스크 배치 연동 방식을 선택해 주세요.")
        from .camera_layout import framing, camera_layout, layout_preview
        framing(.5, 0, canvas_aspect)
        deferred = context is None or callable(getattr(context, "rs_defer_camera", None))
        if not deferred and (not is_dataclass(context) or not hasattr(context, "characters")
                or not hasattr(context, "prompt") or not hasattr(context, "syntax")):
            raise ValueError("Connect a finalized RS character pipe or NAI context. / 최종 RS 캐릭터 파이프 또는 NAI 컨텍스트를 연결해 주세요.")
        if base_prompt is not None and not isinstance(base_prompt, str):
            raise ValueError("Connect a text STRING as the scene caption. / 장면 프롬프트는 문자열을 연결해 주세요.")
        if scope not in ("scene_and_characters", "scene_only"):
            raise ValueError("Choose scene_and_characters or scene_only. / 시점 적용 범위를 선택해 주세요.")
        scene = base_prompt if base_prompt is not None else (getattr(context, "prompt", "") if context is not None else "")
        if enabled and strength and scene is None:
            raise ValueError("This pipe has no scene caption. Connect base_prompt so the sampler's scene is not replaced by camera tags. / 공통 프롬프트가 없는 파이프입니다. base_prompt에 장면 문장을 연결하세요.")
        # Native NAI character editors may still carry legacy mutable slots.
        # Ask the pipe to normalize them without importing its backend here.
        if enabled and strength and callable(getattr(context, "as_camera_context", None)):
            context = context.as_camera_context()
        source = getattr(context, "source_pipe", None) if deferred else context
        syntax = getattr(source, "syntax", "ComfyUI" if context is not None and deferred else prompt_syntax)
        if random_mode not in ("off", "balanced", "full"):
            raise ValueError("Choose off/balanced/full random view. / 랜덤 구도 모드를 선택해 주세요.")
        if enabled and strength and random_mode != "off":
            view = random_camera(random_mode, random_seed)
            azimuth, elevation, distance, roll = (view[k] for k in ("azimuth", "elevation", "distance", "roll"))
        weights = camera_weights(azimuth, elevation, distance, roll, strength)
        camera = camera_caption(weights, syntax, weighting) if enabled else ""
        use_characters = not deferred and scope == "scene_and_characters"
        character_syntax = (getattr(context, "character_syntax", None) or syntax) if use_characters else syntax
        clean_prompt = None
        add_details = atelier and enabled and strength and visible_details
        if atelier and enabled and strength:
            from .atelier_camera import nearest_view, view_captions
            from .camera_prompt import camera_prompt_filter
            from .camera_visibility import detail_framing, hidden_detail_tags, visible_detail_caption

            # The verified orbit runs kept the scene framing at the center stop.
            framing_weights = {tag: weight for tag, weight in weights.items()
                               if tag == "dutch angle" or (distance != .5 and tag in DISTANCE_TAGS)}
            view = nearest_view(azimuth, elevation)
            clean_prompt = camera_prompt_filter(view, hidden_detail_tags(view))
            if scene:
                scene = clean_prompt(scene, syntax, replace_lateral=True, literal_sentences=moss)
            if add_details:
                scene_framing = detail_framing(scene, syntax, moss, distance, fallback=None)
                if scene_framing is None:
                    local_framings = set()
                    if use_characters:
                        for character in context.characters:
                            raw = getattr(character, "prompt", None)
                            if isinstance(raw, str):
                                framing_hint = detail_framing(raw, character_syntax, moss, distance, fallback=None)
                                if framing_hint is not None:
                                    local_framings.add(framing_hint)
                    scene_framing = ("special" if len(local_framings) > 1 else next(iter(local_framings), "body"))
            learned, support = view_captions(view, strength, syntax, weighting)
            lateral = view[0][0]
            side = ""
            if abs(lateral) > 1e-8:
                side = "from left" if lateral < 0 else "from right"
            if moss:
                from .moss_camera import moss_view_caption

                framing_caption = camera_caption(framing_weights, "ComfyUI", "plain")

                def moss_caption(framing_kind, subject_prompt, subject_syntax):
                    view_caption = moss_view_caption(view, side, show_torso=framing_kind not in ("head", "special"))
                    caption = " ".join(filter(None, (view_caption,
                        f"{framing_caption.capitalize()}." if framing_caption else "")))
                    if not add_details:
                        return caption
                    details = visible_detail_caption(view, framing_kind, subject_prompt, subject_syntax,
                                                     moss=True, camera=view_caption)
                    return join_moss_caption(caption, details)

                camera = moss_caption(scene_framing if add_details else None, scene, syntax)
                character_caption = camera
                prompt = join_moss_caption(camera, scene)
            else:
                camera = ", ".join(filter(None, (
                    learned, support, camera_caption(framing_weights, syntax, weighting), side,
                )))
                character_support = support
                if character_syntax != syntax:
                    _, character_support = view_captions(view, strength, character_syntax, weighting)
                character_caption = ", ".join(filter(None, (character_support,
                    camera_caption(framing_weights, character_syntax, weighting))))
                if add_details:
                    details = visible_detail_caption(view, scene_framing, scene, syntax)
                    camera = ", ".join(filter(None, (camera, details)))
                prompt = ", ".join(filter(None, (camera, scene)))
        else:
            character_caption = camera_caption(weights, character_syntax, weighting) if camera else ""
            prompt = ", ".join(filter(None, (scene, camera)))
        if deferred:
            options = dict(azimuth=azimuth, elevation=elevation, distance=distance, roll=roll,
                strength=strength, weighting=weighting, prompt_syntax=prompt_syntax,
                enabled=enabled, scope=scope, base_prompt=base_prompt,
                layout_sync=layout_sync, canvas_aspect=canvas_aspect)
            if atelier:
                options["atelier"] = True
                options["visible_details"] = visible_details
            if moss:
                options["moss"] = True
            output = (context if context is not None else CameraBuildSeed()).rs_defer_camera(options)
            preview = getattr(context, "rs_camera_preview", None)
            regions = preview() if callable(preview) else []
            return {"ui": {"camera_caption": [camera], "camera_syntax": [syntax],
                    "camera_regions": [regions], "camera_deferred": [True],
                    "camera_layout": [{"mode": layout_sync, "aspect": canvas_aspect}],
                    "camera_values": [{"azimuth": azimuth, "elevation": elevation, "distance": distance, "roll": roll}]},
                    "result": (output, prompt, camera)}
        changes = {"prompt": prompt}
        if camera and use_characters:
            # Regional sampling can suppress an early common caption. Each
            # character must see the same view, using its own prompt syntax.
            characters = []
            for character in context.characters:
                if not is_dataclass(character) or not isinstance(getattr(character, "prompt", None), str):
                    raise ValueError("Invalid character captions in the shared context. / 컨텍스트의 캐릭터 프롬프트 형식을 확인해 주세요.")
                caption = character.prompt
                if clean_prompt is not None:
                    caption = clean_prompt(caption, character_syntax, replace_lateral=moss, literal_sentences=moss)
                if add_details:
                    local_framing = detail_framing(caption, character_syntax, moss, distance, fallback=scene_framing)
                    if moss:
                        new_caption = join_moss_caption(moss_caption(local_framing, caption, character_syntax), caption)
                    else:
                        details = visible_detail_caption(view, local_framing, caption, character_syntax)
                        new_caption = ", ".join(filter(None, (details, caption, character_caption)))
                elif moss:
                    new_caption = join_moss_caption(character_caption, caption)
                else:
                    new_caption = ", ".join(filter(None, (caption, character_caption)))
                characters.append(replace(character, prompt=new_caption))
            changes["characters"] = tuple(characters)
        output = replace(context, **changes) if context is not None and (camera or base_prompt is not None) else context
        source_regions = []
        if context is not None:
            # Preview must not make an old NAI-only context require the local
            # extension unless the user explicitly requests layout conversion.
            try:
                source_regions = layout_preview(context)
            except (ValueError, ImportError):
                if enabled and strength and layout_sync != "fixed":
                    raise
        if output is not None and enabled and strength and layout_sync != "fixed":
            output = camera_layout(output, distance, roll, canvas_aspect, azimuth, elevation,
                                   perspective=layout_sync == "perspective")
        return {"ui": {"camera_caption": [camera], "camera_syntax": [syntax],
                       "camera_regions": [source_regions],
                       "camera_layout": [{"mode": layout_sync, "aspect": canvas_aspect}],
                       "camera_values": [{"azimuth": azimuth, "elevation": elevation, "distance": distance, "roll": roll}]},
                "result": (output, prompt, camera)}


def require_anima_2b(model):
    from comfy import model_base

    if (not isinstance(getattr(model, "model", None), getattr(model_base, "Anima", ()))
            or len(model.get_model_object("diffusion_model").blocks) != 28):
        raise ValueError("The camera and composition LoRA requires Anima 2B. / Anima 2B 모델을 연결해 주세요.")


class RSAnimaCameraMultiLoRA:
    CATEGORY = "RS MultiCharacter/Legacy"
    DEPRECATED = True
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    DESCRIPTION = ("Apply the Anima 2B camera (0.20) and multi-character composition (0.50) merge. "
                   "Downloads the weights from Hugging Face on first use.")

    def __init__(self):
        self._loader = None

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",),
                             "strength_model": ("FLOAT", {"default": 1., "min": 0., "max": 2., "step": .05})}}

    def apply(self, model, strength_model):
        if not strength_model:
            return (model,)
        require_anima_2b(model)
        from nodes import LoraLoaderModelOnly
        from .atelier_camera import ensure_merged_lora

        if self._loader is None:
            self._loader = LoraLoaderModelOnly()
        return self._loader.load_lora_model_only(model, ensure_merged_lora(), strength_model)


class RSAtelierSphereCameraControl(RSCameraControl):
    def __init__(self):
        self._loader = None

    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"]["model"] = ("MODEL", {"tooltip": "Connect Anima 2B or MOSS-Image after style LoRAs. The node selects the camera adapter automatically. / 스타일 LoRA를 적용한 Anima 2B 또는 MOSS-Image 모델을 연결하면 자동 선택합니다."})
        fields["optional"]["lora_strength"] = ("FLOAT", {"default": 1., "min": 0., "max": 2., "step": .05,
            "tooltip": "At 0, keep camera prompts for an A/B comparison. / 0이면 시점 프롬프트만 적용합니다."})
        fields["optional"]["visible_details"] = ("BOOLEAN", {"default": True,
            "tooltip": "Add visible subject details for the selected view and framing. / 선택한 시점과 프레이밍에서 보이는 부위를 묘사합니다."})
        fields["optional"]["anima_lora"] = (["camera_v3", "camera_multi_merge"], {
            "tooltip": "Anima 2B adapter. The merge includes camera 0.20 and composition 0.50 at strength 1.00."})
        fields["required"]["distance"][1]["tooltip"] = "0.5 keeps scene framing; other values add distance tags. / 0.5는 장면 프레이밍을 따르고 다른 값은 거리 태그를 추가합니다."
        return fields

    RETURN_TYPES = (*RSCameraControl.RETURN_TYPES, "MODEL")
    RETURN_NAMES = (*RSCameraControl.RETURN_NAMES, "model")
    DESCRIPTION = ("Detects Anima 2B or MOSS-Image from the input MODEL and selects the nearest of 42 trained views. "
                   "MOSS uses the epoch-5 LoRA, direction caption, and learned positive conditioning token. "
                   "Downloads the selected camera files from Hugging Face. / "
                   "입력 모델에 따라 Anima 2B 또는 MOSS-Image용 카메라를 자동으로 선택합니다. "
                   "MOSS는 5에포크 LoRA·방향 캡션·학습 토큰을 함께 적용합니다.")

    def apply(self, model, lora_strength=1., anima_lora="camera_v3", **kwargs):
        moss = False
        if kwargs.get("enabled", True) and kwargs.get("strength", 1.2) and hasattr(model, "model"):
            from comfy import model_base

            moss = isinstance(model.model, getattr(model_base, "MOSSImage", ()))
        result = super().apply(atelier=True, moss=moss, **kwargs)
        if result["result"][2] and lora_strength:
            from nodes import LoraLoaderModelOnly
            from .atelier_camera import ensure_atelier_lora, ensure_merged_lora, nearest_view_index

            if moss:
                from .moss_camera import install_moss_camera, moss_lora, moss_tokens

                values = result["ui"]["camera_values"][0]
                view_id = nearest_view_index(values["azimuth"], values["elevation"])
                token = moss_tokens()[view_id].clone()
                lora_name = moss_lora()
            else:
                require_anima_2b(model)
                lora_name = ensure_merged_lora() if anima_lora == "camera_multi_merge" else ensure_atelier_lora()
            if self._loader is None:
                self._loader = LoraLoaderModelOnly()
            model, = self._loader.load_lora_model_only(model, lora_name, lora_strength)
            if moss:
                install_moss_camera(model, token, kwargs.get("scope", "scene_and_characters"))
        result["result"] = (*result["result"], model)
        return result


class RSUnifiedCameraControl(RSAtelierSphereCameraControl):
    CATEGORY = "RS/Camera"
    DEPRECATED = False
    SEARCH_ALIASES = ["RS Camera Control", "RS Anima Camera + Multi LoRA", "Atelier Sphere Camera",
                      "카메라 컨트롤", "병합 LoRA"]
    DESCRIPTION = ("Choose merged_lora_only for reference poses, camera_and_lora for the trained "
                   "42-view camera, or prompt_only for camera captions with an optional MODEL.")

    def __init__(self):
        super().__init__()
        self._merged = RSAnimaCameraMultiLoRA()

    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()
        fields["required"].pop("model")
        model = ("MODEL", {"tooltip": "Anima 2B for the merged LoRA, Anima 2B or MOSS-Image for the trained camera. Optional in prompt_only."})
        del fields["optional"]["context"]
        fields["required"] = {
            "camera_mode": (["merged_lora_only", "camera_and_lora", "prompt_only"], {
                "tooltip": "Reference pose: merged LoRA only. Trained view: camera and LoRA. "
                           "Prompt only: continuous camera tags, also available without a model."}),
            **fields["required"],
        }
        fields["optional"] = {"model": model, **fields["optional"]}
        return fields

    def apply(self, camera_mode="merged_lora_only", model=None, lora_strength=1.,
              anima_lora="camera_v3", **kwargs):
        if camera_mode == "prompt_only":
            result = RSCameraControl.apply(self, **kwargs)
            if model is None:
                from comfy_execution.graph import ExecutionBlocker
                model = ExecutionBlocker("Connect a MODEL to use the camera's MODEL output.")
            result["ui"]["camera_mode"] = [camera_mode]
            result["result"] = (*result["result"], model)
            return result
        if camera_mode not in ("merged_lora_only", "camera_and_lora"):
            raise ValueError(f"Unknown camera mode: {camera_mode}")
        if model is None:
            raise ValueError(f"Connect a MODEL for {camera_mode}. / 이 모드에는 MODEL을 연결하세요.")
        if camera_mode == "camera_and_lora":
            result = super().apply(model, lora_strength=lora_strength, anima_lora=anima_lora, **kwargs)
            result["ui"]["camera_mode"] = [camera_mode]
            return result

        if kwargs.get("enabled", True):
            model, = self._merged.apply(model, lora_strength)
        pipe = kwargs.get("building_pipe")
        prompt = kwargs.get("base_prompt")
        if prompt is None:
            prompt = getattr(pipe, "prompt", None) or ""
        return {"ui": {"camera_mode": [camera_mode], "camera_caption": [""]},
                "result": (pipe if pipe is not None else CameraBuildSeed(), prompt, "", model)}
