# SPDX-License-Identifier: GPL-3.0-only
"""Anima page conditioning using a second, clean temporal frame."""
from functools import lru_cache

import torch
import torch.nn.functional as F


COSMOS = 'rs_anima_cosmos'
EXTERNAL = 'cosmos_temporal_reference'
_CACHE = 'rs_cosmos_sample_reference'


def denoiser_shape(shape, options=None):
    """Account for the clean frame added after ComfyUI packs the CFG batch."""
    if len(shape) == 5 and shape[2] == 1:
        if options is not None:
            wrappers = options.get('wrappers', {}).get('diffusion_model', {})
            if not (wrappers.get(COSMOS) or wrappers.get(EXTERNAL)):
                return shape
        return (*shape[:2], 2, *shape[3:])
    return shape


def _prepare_sampling(executor, model, noise_shape, conds, *args, **kwargs):
    # ComfyUI estimates model load headroom before applying the diffusion wrapper.
    # Pass the joint shape for this estimate only. The actual noise stays T=1.
    return executor(model, denoiser_shape(noise_shape), conds, *args, **kwargs)


def cosmos_source(model):
    from comfy.patcher_extension import WrappersMP

    get = getattr(model, 'get_wrappers', None)
    if get is None:
        return None
    internal = get(WrappersMP.DIFFUSION_MODEL, COSMOS)
    external = get(WrappersMP.DIFFUSION_MODEL, EXTERNAL)
    if len(internal) + len(external) > 1:
        raise ValueError('Connect only one Cosmos reference. / Cosmos 참조는 한 번만 연결하세요.')
    return 'rs' if internal else 'external' if external else None


def check_combination(model, *, other_reference=False, pose=False):
    from comfy.patcher_extension import WrappersMP
    from .anima_ref_frame import PLAN

    if (other_reference or PLAN in model.model_options or model.model_options.get('rs_image_reference') is not None
            or model.get_wrappers(WrappersMP.DIFFUSION_MODEL, 'snapref')):
        raise ValueError('Use Cosmos alone. Disconnect SnapRef, Role K/V and other image references.')
    if pose or model.model_options.get('transformer_options', {}).get('patches', {}).get('post_input'):
        raise ValueError('Cosmos adds a second frame. Disconnect Anima LLLite and single-frame input patches.')


def prepare_sampler(model, latent, settings, *, other_reference, pose):
    """Resolve the RS socket or an upstream MODEL wrapper before loading adapters."""
    source = cosmos_source(model)
    if latent is None and source is None:
        return model, None, None
    if other_reference or pose or latent is None:
        check_combination(model, other_reference=other_reference, pose=pose)
    if latent is not None:
        model, = RSAnimaCosmosReference().apply(model, latent)
        page = latent['samples']
        page = page.unsqueeze(2) if page.ndim == 4 else page
        if page.shape != (1, 16, 1, settings['height'] // 8, settings['width'] // 8):
            raise ValueError('Connect one page encoded at the RS sampler width and height. / '
                             '샘플러 해상도와 같은 크기의 페이지 한 장을 연결하세요.')
        # As in the coloring workflow, use this page for both the starting
        # latent and the clean reference. MODEL-only wrappers leave the start alone.
        return model, 'sampler', page
    if source == 'external' and model.model_options.get('rs_progressive_scale', 1.) < 1.:
        raise ValueError('For progressive sampling use the RS cosmos_reference input or set start_scale to 1.')
    return model, source, None


class CosmosReference:
    def __init__(self, reference):
        self.reference = reference

    def _prepare(self, device, dtype, grid):
        ref = self.reference
        if grid != ref.shape[-2:]:
            # Only the RS progressive integrator may request a smaller grid.
            ref = F.interpolate(ref.squeeze(2).float(), size=grid, mode='area').unsqueeze(2)
        return ref.to(device=device, dtype=dtype)

    def sample(self, executor, guider, sigmas, extra_args, *args, **kwargs):
        # ModelPatcher clones share wrapper objects. Keep device tensors local
        # to the current sampling call and release them even on cancellation.
        options = extra_args['model_options']['transformer_options']
        if _CACHE in options:
            raise ValueError('Connect only one Cosmos reference.')
        prepare = lru_cache(maxsize=1)(self._prepare)
        options[_CACHE] = prepare
        try:
            return executor(guider, sigmas, extra_args, *args, **kwargs)
        finally:
            options.pop(_CACHE, None)
            prepare.cache_clear()

    def forward(self, executor, x, *args, **kwargs):
        options = kwargs.get('transformer_options') or {}
        if (x.ndim != 5 or x.shape[1:3] != (16, 1) or options.get('rs_reference_frame')
                or kwargs.get('ref_latents') is not None
                or options.get('wrappers', {}).get('diffusion_model', {}).get(EXTERNAL)):
            raise ValueError('Cosmos expects one Anima image per sample. Remove any additional reference node.')
        if options.get('patches', {}).get('post_input'):
            raise ValueError('Cosmos is incompatible with Anima LLLite and single-frame input patches.')
        grid = tuple(x.shape[-2:])
        source = tuple(self.reference.shape[-2:])
        final = options.get('rs_resolution_separation') or {}
        if tuple(final.get('final_latent_grid', grid)) != source or any(a > b for a, b in zip(grid, source)):
            raise ValueError(f'Cosmos reference size {source[::-1]} must match the final target latent size. '
                             'Encode the page at the sampler resolution. / 참조와 생성 해상도를 맞춰 주세요.')
        # CFG packs whole batches in condition order: [A, B, A, B].
        groups = len(options.get('cond_or_uncond') or (0,))
        count = self.reference.shape[0]
        if x.shape[0] % groups or count not in (1, x.shape[0] // groups):
            raise ValueError('Use one Cosmos reference or one page per image in the batch.')
        ref = options.get(_CACHE, self._prepare)(x.device, x.dtype, grid)
        if count == 1:
            ref = ref.expand(x.shape[0], -1, -1, -1, -1)
        elif groups > 1:
            ref = ref.repeat(groups, 1, 1, 1, 1)
        joint = torch.cat((x, ref), dim=2)
        prediction = executor(joint, *args, **kwargs)
        return prediction[:, :, :1]


class RSAnimaCosmosReference:
    CATEGORY = 'RS MultiCharacter/Reference'
    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'apply'
    DESCRIPTION = ('Append a clean Anima VAE latent for page coloring or edits. '
                   'Connect the MODEL output to KSampler or RS MultiCharacter Sampler. '
                   'Use the same resolution for the reference and target.')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model': ('MODEL',), 'cosmos_reference': ('LATENT', {
            'tooltip': 'VAE Encode the source page once. For coloring, also send that latent to KSampler.'})}}

    def apply(self, model, cosmos_reference):
        from comfy import model_base
        from comfy.patcher_extension import WrappersMP

        if not isinstance(model.model, getattr(model_base, 'Anima', ())):
            raise ValueError('Cosmos Reference requires Anima. / Anima 모델을 연결해 주세요.')
        if cosmos_source(model):
            raise ValueError('Connect only one Cosmos reference. Use either the sampler input or the MODEL node.')
        check_combination(model)
        latent = cosmos_reference.get('samples') if isinstance(cosmos_reference, dict) else None
        if isinstance(latent, torch.Tensor) and latent.ndim == 4:
            latent = latent.unsqueeze(2)
        if (not isinstance(latent, torch.Tensor) or latent.ndim != 5 or latent.shape[1:3] != (16, 1)
                or not latent.is_floating_point() or min(latent.shape) < 1):
            raise ValueError('Cosmos requires a single-frame, 16-channel Anima VAE latent.')
        # Wan21 normalization broadcasts over [B,C,T,H,W], even for 4D inputs.
        ref = model.get_model_object('process_latent_in')(latent.detach().cpu())
        if ref.shape != latent.shape or not torch.isfinite(ref).all():
            raise ValueError('Invalid normalized Cosmos reference. Check the latent and VAE.')
        runtime = CosmosReference(ref)
        patched = model.clone()
        if hasattr(WrappersMP, 'PREPARE_SAMPLING'):
            patched.add_wrapper_with_key(WrappersMP.PREPARE_SAMPLING, COSMOS, _prepare_sampling)
        patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, COSMOS, runtime.sample)
        patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, COSMOS, runtime.forward)
        return (patched,)
