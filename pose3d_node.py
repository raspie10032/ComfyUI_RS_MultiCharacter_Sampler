# SPDX-License-Identifier: GPL-3.0-only
"""3D composition editor boundary: scene -> numbered masks -> building pipe."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from .character_builder import BUILD_PIPE_TYPE, BuildPipe, update_slot
from .pose3d import read_scene, _rasterize
from .mhr import default_scene
from .region_mask import RegionMask

COLORS = [(255, 141, 145), (129, 188, 255), (148, 221, 157), (255, 210, 127), (195, 160, 255)]


class EmptySilhouetteError(ValueError):
    pass


def render_scene(raw, max_side=None, shaded=False):
    scene = read_scene(raw)
    full, visible, rgb = _rasterize(scene, max_side, shaded=shaded)
    masks = full if scene['mask_mode'] == 'full' else visible
    for p, mask in zip(scene['people'], masks):
        if not mask.any():
            raise EmptySilhouetteError(f"Character {p['id']}: no silhouette on the canvas. Move it into view; if hidden, choose full silhouettes. / 캐릭터 {p['id']}: 화면 안에 보이는 영역이 없습니다. 카메라·위치를 조정하거나 전체 실루엣을 선택해 주세요.")
    return (scene, full, visible, rgb) if shaded else (scene, full, visible)


def preview(scene, full, visible):
    masks = full if scene['mask_mode'] == 'full' else visible
    h, w = masks.shape[1:]
    image = np.full((h, w, 3), [23, 28, 37], dtype=np.uint8)
    for p, mask in zip(scene['people'], masks):
        image[mask] = (image[mask].astype(float)*.35+np.array(COLORS[(p['id']-1) % 5])*.65).astype(np.uint8)
    result = Image.fromarray(image)
    draw = ImageDraw.Draw(result)
    for p, mask in zip(scene['people'], masks):
        yy, xx = np.nonzero(mask)
        if len(xx):
            draw.text((int(xx.mean()), int(yy.mean())), str(p['id']), fill='white', stroke_width=1, stroke_fill='black')
    return result


def preview_payload(raw):
    scene, full, visible = render_scene(raw, 192)
    selected = full if scene['mask_mode'] == 'full' else visible
    masks = []
    for p, mask in zip(scene['people'], selected):
        yy, xx = np.nonzero(mask)
        masks.append(dict(number=p['id'], width=mask.shape[1], height=mask.shape[0],
                          data=mask.astype(np.uint8).reshape(-1).tolist(),
                          center=[float((xx+.5).mean()/mask.shape[1]), float((yy+.5).mean()/mask.shape[0])]))
    return dict(canvas_width=scene['width'], canvas_height=scene['height'], masks=masks, scene=scene)


def render_pose_outputs(scene, anima_pose_model):
    guide_scene = dict(scene, outline=False) if anima_pose_model == 'shaded_6200' else scene
    rendered = render_scene(guide_scene, shaded=True)
    return preview_payload(scene), rendered


class RSMultiCharacterPose3D:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'scene_json': ('STRING', {'default': json.dumps(default_scene()), 'multiline': True,
                'tooltip': 'Open 3D editor, arrange mannequins, then Apply. Character numbers map to prompt slots. The scene is saved in the workflow.'})},
                'optional': {'building_pipe': (BUILD_PIPE_TYPE,),
                    'pose_control': (['auto', 'masks_only'], {'default': 'auto', 'tooltip': 'Auto applies a matching pose adapter inside the sampler. Other model families use masks only. / 자동: 샘플러에서 모델에 맞는 포즈 어댑터 적용. 미지원 모델은 마스크만 사용.'}),
                    'pose_strength': ('FLOAT', {'default': 1., 'min': 0., 'max': 2., 'step': .05, 'tooltip': 'Pose guidance strength. 0 uses masks only and downloads nothing. / 자세 유도 강도. 0은 마스크만 사용.'}),
                    'pose_start': ('FLOAT', {'default': 0., 'min': 0., 'max': 1., 'step': .01, 'tooltip': 'Start fraction of denoising. / 자세 유도 시작 구간.'}),
                    'pose_end': ('FLOAT', {'default': 1., 'min': 0., 'max': 1., 'step': .01, 'tooltip': 'End fraction; must follow start. / 자세 유도 종료 구간.'}),
                    'anima_pose_model': (['outline_7000', 'shaded_6200'], {'default': 'outline_7000',
                        'tooltip': 'Anima 2B LLLite: newer outline checkpoint or original shaded-mesh checkpoint. / Anima 2B LLLite 포즈 가중치를 고릅니다.'}),
                    'scene_wildcard': ('STRING', {'default': '',
                        'tooltip': 'Draw a scene with __pose/2/S__. Leave empty for the editor scene. / 장면 와일드카드 예시: __pose/2/S__. 비우면 편집기 장면을 사용합니다.'}),
                    'scene_seed': ('INT', {'default': -1, 'min': -1, 'max': 2**53 - 1,
                        'tooltip': '-1 draws a scene on every queue run. A fixed seed repeats the choice. / -1은 실행마다 추첨, 고정 시드는 같은 장면을 선택합니다.'})},
                'hidden': {'unique_id': 'UNIQUE_ID'}}

    RETURN_TYPES = (BUILD_PIPE_TYPE, 'IMAGE', 'MASK', 'MASK', 'STRING', 'IMAGE', 'STRING')
    RETURN_NAMES = ('building_pipe', 'mask_preview', 'full_masks', 'visible_masks', 'scene_info', 'pose_image', 'scene_json')
    FUNCTION = 'apply'
    CATEGORY = 'RS MultiCharacter/Characters'
    HAS_INTERMEDIATE_OUTPUT = True
    DESCRIPTION = ('Experimental 3D mannequin composition editor. Rotate joints and move people/camera; '
                   'each character number creates a 2D region mask. Full silhouettes overlap; visible silhouettes remove occluded areas. '
                   'Canvas overflow is clipped. Editing and masks need no extra weights. A composition guide, not exact pose enforcement. '
                   'Connect only building_pipe before Finalize. The sampler automatically loads and applies matching Anima 2B/Krea2/MOSS pose adapters; no MODEL, VAE or patch-loader connection is needed here. Auto on other architectures uses masks only and reports the reason. '
                   'New scenes use a native MHR skinned body. Anima 2B pose following has been observed with a separately trained adapter; exact joints and contacts are not guaranteed. Legacy ellipsoid scenes are preserved. Masks alone do not enforce joint angles. '
                   'Scene data is stored in the workflow. Connect anywhere before Finalize.')

    @classmethod
    def IS_CHANGED(cls, scene_wildcard='', scene_seed=-1, **_):
        if isinstance(scene_wildcard, str) and not scene_wildcard.strip():
            return None
        if scene_seed == -1 or scene_seed is None or scene_wildcard is None:
            return float('nan')
        from .pose_library import scene_catalogue_key
        return tuple((str(directory), stamp) for directory, stamp in scene_catalogue_key())

    def apply(self, scene_json, building_pipe=None, unique_id=None, pose_control='auto',
              pose_strength=1., pose_start=0., pose_end=1., anima_pose_model='outline_7000',
              scene_wildcard='', scene_seed=-1):
        if building_pipe is not None and not isinstance(building_pipe, BuildPipe):
            raise ValueError('Connect an RS building pipe. / RS 조립 파이프를 연결해 주세요.')
        from .pose_pipe import pipe_pose_settings
        plan = pipe_pose_settings(dict(scene=scene_json, mode=pose_control, strength=pose_strength,
                                       start=pose_start, end=pose_end, anima_pose_model=anima_pose_model))
        scene = plan['scene']
        preset_info = {}
        if scene_wildcard.strip():
            from .pose_library import shuffled_scenes
            width, height = scene['width'], scene['height']
            for preset in shuffled_scenes(scene_wildcard, scene_seed):
                candidate = dict(preset['scene'], width=width, height=height)
                try:
                    mask_payload, rendered = render_pose_outputs(candidate, anima_pose_model)
                except EmptySilhouetteError:
                    continue
                plan['scene'] = scene = candidate
                preset_info['preset'] = {key: preset[key] for key in ('id', 'name', 'rating')}
                break
            else:
                raise ValueError(f'No scenes for {scene_wildcard} fit a {width}×{height} canvas. / 현재 캔버스에 인물이 모두 들어오는 프리셋이 없습니다.')
        else:
            mask_payload, rendered = render_pose_outputs(scene, anima_pose_model)
        _, full, visible, pose_rgb = rendered
        selected = full if scene['mask_mode'] == 'full' else visible
        pipe = building_pipe or BuildPipe()
        numbers = {p['id'] for p in scene['people']}
        # Remove only masks owned by a previous 3D scene, preserving later edits.
        previous = dict(pipe.pose3d_masks)
        for slot in pipe.slots:
            if slot.number not in numbers and slot.region_mask == previous.get(slot.number) and slot.number in previous:
                pipe = update_slot(pipe, slot.number, region_mask=None, body_parts=(), body_part_strength=0.)
        owned = []
        for p, mask in zip(scene['people'], selected):
            region = RegionMask(scene['width'], scene['height'], np.packbits(mask.reshape(-1)).tobytes())
            pipe = update_slot(pipe, p['id'], region_mask=region, body_parts=(), body_part_strength=0.)
            owned.append((p['id'], region))
        pipe = replace(pipe, pose3d_masks=tuple(owned), pose3d_json=json.dumps(plan))
        image = preview(scene, full, visible)
        pose_image = torch.from_numpy(pose_rgb.astype(np.float32)/255)[None]
        images = []
        if unique_id is not None:
            import folder_paths
            directory = Path(folder_paths.get_temp_directory())/'RS_Pose3D'
            directory.mkdir(parents=True, exist_ok=True)
            filename = hashlib.sha256(image.tobytes()).hexdigest()+'.png'
            image.save(directory/filename)
            images = [{'filename': filename, 'subfolder': 'RS_Pose3D', 'type': 'temp'}]
        info = json.dumps(dict(character_ids=sorted(numbers), mask_mode=scene['mask_mode'],
                               canvas=[scene['width'], scene['height']], body_model="MHR" if scene["version"] == 2 else "legacy", controlnet_used=False,
                               pose_enforcement=False, **preset_info), ensure_ascii=False)
        # Small UI rasters are separate from full-resolution sampling masks.
        return {'ui': {'images': images, 'text': [info],
                       'pose3d': [{**mask_payload, **preset_info, 'wildcard': scene_wildcard.strip()}]},
                'result': (pipe, torch.from_numpy(np.asarray(image).copy().astype(np.float32)/255)[None],
                           torch.from_numpy(full.astype(np.float32)), torch.from_numpy(visible.astype(np.float32)),
                           info, pose_image, json.dumps(scene))}


def register_routes():
    try:
        from server import PromptServer
        from aiohttp import web
    except ImportError:
        return
    server = getattr(PromptServer, 'instance', None)
    if server is None:
        return

    @server.routes.get('/rs_mc/pose3d/library')
    async def pose3d_library(request):
        import asyncio
        from .pose_library import read_library
        return web.json_response(await asyncio.to_thread(read_library))

    @server.routes.post('/rs_mc/pose3d/preview')
    async def pose3d_preview(request):
        try:
            import asyncio
            if request.content_length and request.content_length > 100_000:
                raise ValueError('3D scene exceeds 100 KB.')
            raw = await request.text()
            if len(raw) > 100_000:
                raise ValueError('3D scene exceeds 100 KB.')
            return web.json_response(await asyncio.to_thread(preview_payload, raw))
        except (ValueError, TypeError, KeyError) as error:
            return web.json_response({'error': str(error)}, status=400)


register_routes()
