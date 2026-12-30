# SPDX-License-Identifier: GPL-3.0-only
"""Deferred 3D guidance: the sampler owns model-specific loading and patching."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from .pose3d import read_scene

ANIMA_POSE_MODELS = {'outline_7000': 'anima_pose', 'shaded_6200': 'anima_pose_shaded'}


def _pose_patch_name(path, folder_paths):
    verified = Path(path).resolve()
    for folder in folder_paths.get_folder_paths('model_patches'):
        root = Path(folder).resolve()
        if verified.is_relative_to(root):
            name = str(verified.relative_to(root))
            # A higher-priority folder may contain a different file of the same name.
            selected = folder_paths.get_full_path('model_patches', name)
            if selected and Path(selected).resolve() == verified:
                return name
    raise ValueError('The verified Anima pose adapter must resolve inside a configured model_patches folder.')


def append_pose_actions(prompt, tags):
    if not tags:
        return prompt
    from .prompt_syntax import iter_prompt_tags

    present = {' '.join(tag.replace('_', ' ').casefold().split())
               for tag, _ in iter_prompt_tags(prompt, 'ComfyUI')}
    missing = [tag for tag in tags if tag.casefold() not in present]
    if not missing:
        return prompt
    return ', '.join(part for part in (prompt.rstrip(' ,\t\r\n'), *missing) if part)


def pipe_pose_settings(raw):
    if isinstance(raw, str):
        if len(raw) > 110_000:
            raise ValueError('3D pose settings exceed 110 KB.')
        raw = json.loads(raw)
    if not isinstance(raw, dict) or raw.get('mode') not in ('auto', 'masks_only'):
        raise ValueError('Choose auto or masks_only in the 3D pose node. / 3D 포즈 적용 방식을 확인해 주세요.')
    strength, start, end = (raw.get(k) for k in ('strength', 'start', 'end'))
    for value, low, high in ((strength, 0., 2.), (start, 0., 1.), (end, 0., 1.)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError('Invalid 3D pose strength or interval. / 3D 포즈 강도·구간을 확인해 주세요.')
    if end <= start:
        raise ValueError('3D pose end must follow start. / 3D 포즈 종료는 시작보다 커야 합니다.')
    anima_pose_model = raw.get('anima_pose_model', 'outline_7000')
    if not isinstance(anima_pose_model, str) or anima_pose_model not in ANIMA_POSE_MODELS:
        raise ValueError('Choose outline_7000 or shaded_6200 for Anima 3D pose.')
    return dict(scene=read_scene(raw.get('scene')), mode=raw['mode'], strength=strength, start=start, end=end,
                anima_pose_model=anima_pose_model)


def incompatible_pose_references(model, pipe, family):
    from .anima_ref_frame import PLAN
    from .image_reference import (FrameV2ImageReference, MossSnapRefImageReference,
                                  RoleKVImageReference, SnapRefImageReference)
    frame = model.model_options.get(PLAN)
    if model.model_options.get('rs_image_reference') is not None:
        return True
    active = [c.reference for c in pipe.characters if c.reference is not None and c.reference.strength > 0]
    if family != 'Anima':
        compatible = family == 'MOSS' and all(isinstance(ref, MossSnapRefImageReference) for ref in active)
        return frame is not None or (bool(active) and not compatible) or bool(model.model_options.get('rs_native_reference'))
    if frame is not None:
        return (pipe.snapref_style is not None or frame.backend != 'asymmetric_v2'
                or any(isinstance(ref, (RoleKVImageReference, SnapRefImageReference)) for ref in active))
    return not (not active or all(isinstance(ref, SnapRefImageReference) for ref in active)
                or all(isinstance(ref, FrameV2ImageReference) for ref in active))


def apply_pipe_pose(model, vae, pipe, family, width, height, node_id=None, *, cosmos=False):
    """Never modify the source model or download weights for mask-only routes."""
    if pipe.pose3d_json is None:
        return model, None
    plan = pipe_pose_settings(pipe.pose3d_json)
    status = dict(mode=plan['mode'], family=family, applied=False)
    if tags := plan['scene'].get('action_tags'):
        status['action_tags'] = tags
    if plan['mode'] == 'masks_only' or plan['strength'] == 0:
        return model, {**status, 'reason': 'masks_only'}
    if family not in ('Anima', 'Krea2', 'MOSS'):
        return model, {**status, 'reason': 'No matching trained adapter; region masks only.'}
    if family == 'Anima' and len(model.get_model_object('diffusion_model').blocks) != 28:
        return model, {**status, 'reason': 'Anima pose weights support 2B only; region masks only.'}
    if cosmos:
        raise ValueError('Cosmos cannot use Anima LLLite. Set the 3D pose node to masks_only.')
    if model.model_options.get('rs_3d_pose') or model.model_options.get('transformer_options', {}).get('patches'):
        raise ValueError('3D pose is already patched on MODEL. Use the 3D building pipe alone; remove the older pose adapter. / '
                         '포즈가 모델에 중복 연결되었습니다. 이전 모델 어댑터를 빼고 3D 조립 파이프만 사용해 주세요.')
    if incompatible_pose_references(model, pipe, family):
        if family != 'Anima':
            from .pose_adapter import scene_pose_reference_error
            raise scene_pose_reference_error(family)
        raise ValueError('Choose SnapRef or Reference Frame v2 with Anima LLLite, or use masks_only. / '
                         'Anima LLLite와 함께 쓸 때는 SnapRef 또는 Reference Frame v2를 선택하거나 masks_only를 사용하세요.')
    if family in ('Krea2', 'MOSS'):
        if model.model_options.get('rs_progressive_scale', 1.) != 1.:
            raise ValueError('3D pose adapter needs full resolution on Krea2/MOSS. Choose masks_only or start scale 1. / '
                             'Krea2/MOSS 자세 유도는 고정 해상도로 사용해 주세요.')
        work = model.clone()
        work.model_options['rs_3d_pose'] = dict(family=family, scene=plan['scene'], vae=vae,
            strength=plan['strength'], start=plan['start'], end=plan['end'], node_id=node_id)
    else:
        try:
            from comfy_extras.nodes_model_patch import ModelPatchLoader, AnimaLLLiteApply
        except ImportError as error:
            raise ValueError('Update ComfyUI for native Anima LLLite pose support. / Anima 포즈 지원을 위해 ComfyUI를 업데이트해 주세요.') from error
        import folder_paths
        from .reference_assets import _verified_adapter
        from .anima_pose_control import validate_model_patches
        from .pose3d_node import render_scene
        scene = dict(plan['scene'], width=width, height=height)
        if plan['anima_pose_model'] == 'shaded_6200':
            scene['outline'] = False
        rgb = render_scene(scene, shaded=True)[3]
        image = torch.from_numpy(rgb.astype(np.float32) / 255)[None]
        path = _verified_adapter(ANIMA_POSE_MODELS[plan['anima_pose_model']], node_id)
        name = _pose_patch_name(path, folder_paths)
        patch = ModelPatchLoader().load_model_patch(name)[0]
        work = AnimaLLLiteApply().apply_patch(model, patch, image, plan['strength'], plan['start'], plan['end'])[0]
        validate_model_patches(work, 'Anima')
        status['adapter'] = path.name
    return work, {**status, 'applied': True, 'strength': plan['strength'], 'start': plan['start'], 'end': plan['end']}
