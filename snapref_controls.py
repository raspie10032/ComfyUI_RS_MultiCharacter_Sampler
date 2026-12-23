# SPDX-License-Identifier: GPL-3.0-only
"""SnapRef inputs for RS regional sampling. See THIRD_PARTY_NOTICES.md."""
from dataclasses import dataclass, replace
from itertools import islice
import math

import torch
import torch.nn.functional as F

from .image_reference import SnapRefImageReference, MossSnapRefImageReference


@dataclass(frozen=True)
class Guidance:
    fidelity: float = 1.
    ref_caption: str = ''
    ref_in_uncond: bool = False
    ref_guidance_on: bool = False
    ref_guidance: float = 4.5
    correction: str = 'apg'
    ref_end: float = 1.

    @property
    def negative_scale(self):
        return 1. if self.ref_in_uncond or self.ref_guidance_on else 1. - self.fidelity

    def post_cfg(self, args):
        from comfy.samplers import calc_cond_batch
        guided, pos = args['denoised'], args['cond_denoised']
        sigma, model = args['sigma'], args['model']
        if self.ref_guidance != 1 and (self.ref_end >= 1 or
                float(sigma.flatten()[0]) >= model.model_sampling.percent_to_sigma(self.ref_end) - 1e-5):
            if args['uncond'] is None:
                cond, ref = args['cond'], pos
            else:
                cond, ref = args['uncond'], args['uncond_denoised']
            options = args['model_options'].copy()
            options['transformer_options'] = dict(options.get('transformer_options', {}), rs_no_snapref=True)
            base, = calc_cond_batch(model, [cond], args['input'], sigma, options)
            guided = guided + (self.ref_guidance - 1.) * (ref - base)
        dims = tuple(range(1, pos.ndim))
        if self.correction == 'apg':
            dtype = torch.float64 if pos.device.type in ('cuda', 'cpu') else torch.float32
            update = (guided - pos).to(dtype)
            unit = F.normalize(pos.to(dtype).flatten(1), dim=1).view_as(pos)
            return pos + (update - (update * unit).sum(dim=dims, keepdim=True) * unit).to(pos.dtype)
        if self.correction == 'rescale':
            std = guided.std(dim=dims, keepdim=True)
            ratio = torch.where(std > 0, pos.std(dim=dims, keepdim=True) / std, 1.)
            return .5 * guided * ratio + .5 * guided
        return guided


class RSSnapRefGuidance:
    CATEGORY = 'RS MultiCharacter/Experimental'
    RETURN_TYPES = ('RS_SNAPREF_GUIDANCE',)
    FUNCTION = 'configure'

    @classmethod
    def INPUT_TYPES(cls):
        unit = {'min': 0., 'max': 1., 'default': 1., 'step': .05}
        return {'required': {
            'fidelity': ('FLOAT', {**unit, 'tooltip': 'Negative read = 1 - fidelity. Overridden by ref_in_uncond or reference guidance.'}),
            'ref_caption': ('STRING', {'default': '', 'multiline': True}),
            'ref_in_uncond': ('BOOLEAN', {'default': False}),
            'ref_guidance_on': ('BOOLEAN', {'default': False}),
            'ref_guidance': ('FLOAT', {'default': 4.5, 'min': 0., 'max': 15., 'step': .1}),
            'correction': (['apg', 'rescale', 'none'],),
            'ref_end': ('FLOAT', {**unit, 'step': .01, 'tooltip': 'End the extra guidance pass. Normal reference attention continues.'}),
        }}

    def configure(self, **kwargs):
        return (Guidance(**kwargs),)


def pictures(inputs, use_batch):
    for i in range(1, 9):
        image = inputs.get(f'image_{i}')
        weight = inputs.get(f'weight_{i}', 1.)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('Invalid SnapRef picture weight.')
        if image is None or not weight:
            continue
        if image.ndim != 4 or min(image.shape) == 0 or image.shape[-1] not in (3, 4):
            raise ValueError('SnapRef requires finite RGB images.')
        mask = inputs.get(f'mask_{i}')
        count = len(image) if use_batch else 1
        if not torch.isfinite(image[:count]).all():
            raise ValueError('SnapRef requires finite RGB images.')
        if mask is not None and (mask.ndim != 3 or len(mask) not in (1, len(image))
                                 or not torch.isfinite(mask[:count]).all()):
            raise ValueError('Use one mask or a mask batch matching the images.')
        for j in range(count):
            m = None
            if mask is not None:
                m = mask[j if len(mask) > 1 else 0]
            yield image[j].detach().cpu().float().clamp(0, 1), m, weight, inputs.get(f'role_{i}', 'char')


def stitch(items):
    from comfy.utils import common_upscale
    height = items[0][0].shape[0]
    parts = []
    for image, *_ in items:
        width = max(1, round(image.shape[1] * height / image.shape[0]))
        rgb = image[None, ..., :3].movedim(-1, 1)
        parts.append(common_upscale(rgb, width, height, 'lanczos', 'disabled').movedim(1, -1)[0])
    return torch.cat(parts, 1)


def moss_gains(mode, active, share, character, style):
    has_char = bool(active & {'cs', 'char'})
    has_style = bool(active & {'cs', 'style'})
    if mode not in ('Mix', 'Character & Style'):
        return float(has_char), float(has_style)
    # Older API prompts may omit all optional controls.
    if share is None:
        share = .5 if character is None and style is None else -1.
    if not -1 <= share <= 1:
        raise ValueError('Invalid MOSS v4 style share.')
    if share >= 0:
        return (1 - share, share) if has_char and has_style else (float(has_char), float(has_style))
    c = 1. if character is None else character
    s = 1. if style is None else style
    if not (0 <= c <= 2 and 0 <= s <= 2):
        raise ValueError('MOSS v4 character and style strengths must be between 0 and 2.')
    return c if has_char else 0., s if has_style else 0.


class RSSnapRefMix:
    CATEGORY = 'RS MultiCharacter/Experimental'
    RETURN_TYPES = ('RS_MC_BUILD_PIPE',)
    RETURN_NAMES = ('building_pipe',)
    FUNCTION = 'apply'
    DESCRIPTION = 'One group per character, plus an optional canvas-wide style group. Connect before Finalize. Use moss_v4 for Character, Style or Mix. moss keeps PRE1 behavior.'

    @classmethod
    def INPUT_TYPES(cls):
        from .character_builder import BUILD_PIPE_TYPE
        optional = {'building_pipe': (BUILD_PIPE_TYPE,)}
        for i in range(1, 9):
            optional[f'image_{i}'] = ('IMAGE',)
            optional[f'weight_{i}'] = ('FLOAT', {'default': 1., 'min': 0., 'max': 100., 'step': .05})
            optional[f'role_{i}'] = (['char', 'cs', 'style'], {'tooltip': 'Anima and MOSS v4. char = character, cs = character and style, style = style only.'})
            if i <= 4:
                optional[f'mask_{i}'] = ('MASK',)
        # Existing workflows store links by socket index, including images 6–8.
        for i in range(5, 9):
            optional[f'mask_{i}'] = ('MASK',)
        optional.update({
            'moss_mode': (['Character', 'Character & Style', 'Style', 'Mix', 'Auto'], {'tooltip': 'MOSS v4 only. Auto selects Style in v4. Mix uses role_1 through role_8.'}),
            'style_share': ('FLOAT', {'default': -1., 'min': -1., 'max': 1., 'step': .05,
                                      'tooltip': 'Legacy balance. Negative enables independent controls. 0–1 overrides them.'}),
            'multi_character': ('BOOLEAN', {'default': False, 'tooltip': 'Separate characters in MOSS v4. Use one image per person. Style-only inputs do not count.'}),
        })
        for role in ('character', 'style'):
            optional[f'{role}_strength'] = ('FLOAT', {
                'default': 1., 'min': 0., 'max': 2., 'step': .05, 'display': 'slider',
                'tooltip': f'MOSS v4 Character & Style or Mix. 0 disables {role}, 1 gives full strength.'})
        return {'required': {
            'target': (['anima', 'style', 'moss', 'moss_v4', 'moss_v4_fp8'],),
            'character_id': ('INT', {'default': 1, 'min': 1, 'max': 10}),
            'strength': ('FLOAT', {'default': 1., 'min': 0., 'max': 100., 'step': .05}),
            'anima_log_strength': ('FLOAT', {'default': 0., 'min': -3., 'max': 3., 'step': .1,
                'tooltip': 'Advanced log bias. Leave strength at 1 for upstream Advanced values.'}),
            'use_batch': ('BOOLEAN', {'default': True}),
            'multi_layout': (['separate', 'stitch'],),
            'ref_megapixels': ('FLOAT', {'default': 1., 'min': .25, 'max': 2., 'step': .05}),
            'moss_fidelity': ('FLOAT', {'default': 1., 'min': 0., 'max': 1., 'step': .05}),
            'background': (['auto', 'remove', 'keep'],),
        }, 'optional': optional}

    def apply(self, target='anima', character_id=1, strength=1., use_batch=True, multi_layout='separate',
              ref_megapixels=1., moss_fidelity=1., background='auto', building_pipe=None, anima_log_strength=0.,
              moss_mode='Character', style_share=None, multi_character=False,
              character_strength=None, style_strength=None, **inputs):
        from .character_builder import BuildPipe, update_slot
        from . import snapref_imaging as im
        if not math.isfinite(strength) or strength < 0:
            raise ValueError('Invalid SnapRef strength.')
        v4 = target in ('moss_v4', 'moss_v4_fp8')
        roles = {'Auto': 'style', 'Character': 'char', 'Character & Style': 'cs', 'Style': 'style', 'Mix': None}
        if v4 and (moss_mode not in roles or not 0 <= moss_fidelity <= 1):
            raise ValueError('Invalid MOSS v4 mode or fidelity.')
        items = list(islice(pictures(inputs, use_batch), 5 if target == 'moss' else 9)) if strength else []
        moss = target == 'moss'
        if len(items) > (4 if moss else 8) or (items and moss and any(inputs.get(f'image_{i}') is not None
                and inputs.get(f'weight_{i}', 1.) for i in range(5, 9))):
            raise ValueError('Use MOSS inputs 1–4 (4 pictures total) or up to 8 Anima / MOSS v4 pictures.')
        gains = None
        if v4 and items:
            active = {roles[moss_mode] or item[3] for item in items}
            if not active <= {'char', 'cs', 'style'}:
                raise ValueError('Invalid MOSS v4 role.')
            gains = moss_gains(moss_mode, active, style_share, character_strength, style_strength)
            if not any(gains):
                return (building_pipe or BuildPipe(),)
        moss = moss or v4
        if not moss:
            strength *= math.exp(anima_log_strength)
        stitched = multi_layout == 'stitch' and len(items) > 1
        if stitched:
            if moss or (target != 'style' and len({item[3] for item in items}) != 1):
                raise ValueError('Stitch needs a single Anima role.')
            items = [(stitch(items), None, 1., items[0][3])]
        refs = []
        for image, mask, weight, role in items:
            if moss:
                role = (roles[moss_mode] or role) if v4 else 'char'
                rgb = im.image_to_pil(image.numpy())
                if mask is None and image.shape[-1] == 4:
                    mask = 1 - image[..., 3]
                alpha, warning = im.alpha_from_mask(None if mask is None else mask.cpu().numpy(), rgb.size)
                if warning:
                    raise ValueError(warning)
                if alpha is not None:
                    rgb = im.whiten_transparent(rgb, alpha)
                ref = MossSnapRefImageReference(rgb.tobytes(), rgb.size, max(rgb.size), strength, character_id,
                    foreground=None if alpha is None else alpha.tobytes(), fidelity=moss_fidelity,
                    weight=weight, background=background, role=role, branch_gains=gains,
                    style_share=.5 if style_share is None else style_share,
                    multi_character=multi_character, adapter=target.replace('moss', 'moss_snapref'))
            else:
                # ComfyUI Lanczos truncates float RGB before resizing.
                from PIL import Image
                rgb = Image.fromarray((image[..., :3] * 255).byte().numpy())
                scale = min(1., math.sqrt(ref_megapixels * 1024**2 / math.prod(rgb.size)))
                size = tuple(max(16, int(n * scale) // 16 * 16) for n in rgb.size)
                rgb = rgb.resize(size, Image.Resampling.LANCZOS)
                ref = SnapRefImageReference(rgb.tobytes(), size, max(size), strength * weight,
                    None if target == 'style' or role == 'style' else character_id,
                    mode='style' if target == 'style' else role,
                    stitched=stitched)
            refs.append(ref)
        def pack(pics):
            return replace(pics[0], additional=tuple(pics[1:])) if pics else None

        pipe = building_pipe or BuildPipe()
        if not items:
            return (pipe,)
        if not moss:
            styles = [r for r in refs if r.mode == 'style']
            if styles:
                pipe = replace(pipe, snapref_style=pack(styles))
                refs = [r for r in refs if r.mode != 'style']
        return (update_slot(pipe, character_id, reference=pack(refs)) if refs else pipe,)
