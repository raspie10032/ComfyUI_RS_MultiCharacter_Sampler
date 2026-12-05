# SPDX-License-Identifier: GPL-3.0-only
"""Model-scoped Anima boost for ComfyUI samplers."""

import logging
from functools import lru_cache, partial, wraps
from operator import call

import torch
from torch.nn.modules import module as nn_module

from .anima_boost_blackwell import BlackwellBlockBoost, BlackwellTextAttention, sdpa_configuration
from .anima_boost_cuda import supports_bundled_cuda_platform
from .anima_boost_text import TEXT_KV_KEY, TextKV, sample_text_kv
from .anima_boost_token import TOKEN_BOOST_KEY, supports_image_tokens


log = logging.getLogger(__name__)
BOOST_KEY = "rs_anima_boost"
COUNT_ADALN = "rs_anima_boost_count_adaln"
COUNT_BLACKWELL = "rs_anima_boost_count_blackwell"
_TEXT_FRAME = 'rs_anima_boost_text_frame'
_BUNDLED_SM = {(8, 6), (8, 9), (12, 0)}
_failed_adaln_devices = set()


@lru_cache(maxsize=None)
def _backend(device):
    if torch.cuda.get_device_capability(device) not in _BUNDLED_SM:
        return None
    try:
        from .anima_boost_cuda import load_adaln

        normalize = load_adaln(device)
        log.info("RS Anima Boost: verified BF16 AdaLN on %s", torch.cuda.get_device_name(device))
        return normalize
    except (AttributeError, ImportError, OSError, RuntimeError) as error:
        log.warning("RS Anima Boost: using native AdaLN on %s (%s)", device, error)
        return None


def _mark_diffusion_call(executor, *args, **kwargs):
    options = kwargs.get("transformer_options") or {}
    kwargs["transformer_options"] = {**options, BOOST_KEY: True}
    if isinstance(options.get(TEXT_KV_KEY), TextKV):
        kwargs['transformer_options'][_TEXT_FRAME] = []
    return executor(*args, **kwargs)


def _stock_norms(block, norm_types):
    norms = (block.layer_norm_self_attn, block.layer_norm_cross_attn, block.layer_norm_mlp)
    return all(
        type(norm) in norm_types and "forward" not in vars(norm)
        and not norm.elementwise_affine and norm.normalized_shape == (2048,)
        and norm.weight is None and norm.bias is None
        and not (norm._forward_hooks or norm._forward_pre_hooks)
        and not (getattr(norm, "weight_function", None) or getattr(norm, "bias_function", None))
        for norm in norms
    )


def _text_kv(module, context, options, core):
    frame = options.get(_TEXT_FRAME)
    if (frame is None or type(module) is not core.Attention or module.is_selfattn
            or (module.n_heads, module.head_dim) != (16, 128)
            or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
            or module._forward_hooks or module._forward_pre_hooks
            or type(module.v_norm) is not torch.nn.Identity or 'forward' in vars(module.v_norm)
            or module.v_norm._forward_hooks or module.v_norm._forward_pre_hooks
            or type(module.k_norm) not in (core.comfy.ops.disable_weight_init.RMSNorm,
                                           core.comfy.ops.manual_cast.RMSNorm)
            or 'forward' in vars(module.k_norm) or module.k_norm._forward_hooks or module.k_norm._forward_pre_hooks
            or any(name in vars(module) for name in ('forward', 'compute_qkv', 'compute_attention'))):
        return None
    op = module.attn_op
    if (op is not core.torch_attention_op and not (
            getattr(op, '__module__', None) == __package__ + '.engine'
            and getattr(op, '__qualname__', None) == 'AnimaRouting.forward.<locals>.cross')):
        return None
    if not frame or frame[0] is not context:
        frame[:] = [context, options[TEXT_KV_KEY].select(context, options)]
    return frame[1]


def _boosted_block(block, original, norm_types, core, token_compatible, blackwell):
    @wraps(original)
    def forward(x_B_T_H_W_D, emb_B_T_D, crossattn_emb, rope_emb_L_1_1_D=None,
                adaln_lora_B_T_3D=None, extra_per_block_pos_emb=None, transformer_options=None):
        x, emb, context = x_B_T_H_W_D, emb_B_T_D, crossattn_emb
        rope_emb, adaln, extra_pos = rope_emb_L_1_1_D, adaln_lora_B_T_3D, extra_per_block_pos_emb
        options = transformer_options
        native_args = (x, emb, context, rope_emb, adaln, extra_pos)
        if (not options or not options.get(BOOST_KEY) or extra_pos is not None
                or options.get("patches") or options.get("patches_replace")
                or options.get("optimized_attention_override")
                or not torch.is_inference_mode_enabled() or not x.is_cuda
                or x.dtype != torch.bfloat16 or emb.dtype != x.dtype
                or x.ndim != 5 or x.shape[-1] != 2048 or emb.shape[:2] != x.shape[:2]
                or x.numel() == 0 or not x.is_contiguous() or x.data_ptr() % 8
                or torch.is_autocast_enabled() or torch.compiler.is_compiling()
                or not _stock_norms(block, norm_types)):
            return original(*native_args, transformer_options=options if options is not None else {})

        normalize = _backend(x.device) if x.device not in _failed_adaln_devices else None
        if normalize is None:
            return original(*native_args, transformer_options=options)

        # Keep the stage order and submodule calls of ComfyUI's Cosmos Block.
        # Fuse each residual update with the following adaptive LayerNorm.
        def modulation(module):
            values = module(emb)
            if block.use_adaln_lora:
                values = values + adaln
            return tuple(value[:, :, None, None, :] for value in values.chunk(3, dim=-1))

        self_shift, self_scale, self_gate = modulation(block.adaln_modulation_self_attn)
        cross_shift, cross_scale, cross_gate = modulation(block.adaln_modulation_cross_attn)
        mlp_shift, mlp_scale, mlp_gate = modulation(block.adaln_modulation_mlp)

        def stage(residual, norm, scale, shift, update=None, gate=None):
            modulation_shape = (*residual.shape[:2], 1, 1, residual.shape[-1])
            if (residual.device not in _failed_adaln_devices and scale.shape == shift.shape == modulation_shape
                    and residual.device == scale.device == shift.device
                    and residual.dtype == scale.dtype == shift.dtype == torch.bfloat16
                    and residual.is_contiguous() and all(t.data_ptr() % 8 == 0 for t in (residual, scale, shift))
                    and (update is None or (gate.shape == modulation_shape
                                           and update.device == gate.device == residual.device
                                           and update.dtype == gate.dtype == residual.dtype
                                           and update.is_contiguous() and update.data_ptr() % 8 == gate.data_ptr() % 8 == 0))):
                core.comfy.ops.run_every_op()
                try:
                    result = normalize(residual, scale, shift, norm.eps, update, gate)
                except (OSError, RuntimeError) as error:
                    _failed_adaln_devices.add(residual.device)
                    log.warning('RS Anima Boost: using native AdaLN on %s (%s)', residual.device, error)
                else:
                    if count := options.get(COUNT_ADALN):
                        count()
                    return result
            if update is not None:
                residual = torch.addcmul(residual, gate.to(residual.dtype), update.to(residual.dtype))
            return residual, norm(residual) * (1 + scale) + shift

        token_boost = options.get(TOKEN_BOOST_KEY) if token_compatible else None
        if (token_boost is not None and (token_boost.router.active is None
                or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
                or not supports_image_tokens(x.shape[1] * x.shape[2] * x.shape[3]))):
            token_boost = None
        use_blackwell = blackwell is not None and token_boost is None and blackwell.supports(x)
        count_blackwell = options.get(COUNT_BLACKWELL)

        def attend(module, stage_input, context):
            query = stage_input.to(emb.dtype).flatten(1, 3)
            text_kv = _text_kv(module, context, options, core) if context is not None and token_compatible else None
            if token_boost is not None:
                return token_boost.attention(module, query, context, rope_emb, options, core, text_kv=text_kv).reshape_as(x)
            if text_kv is not None:
                q = module.q_proj(query).unflatten(-1, (16, 128))
                ops = core.comfy.ops
                scale = module.k_norm.weight
                # An inference tensor has no version counter for in-place updates.
                key_norm = module.k_norm if use_blackwell and scale is not None and not scale.is_inference() else None
                k = text_kv.project(module.k_proj, context, call, ops, key_norm=key_norm)
                v = text_kv.project(module.v_proj, context, call, ops).unflatten(-1, (16, 128))
                v = module.v_norm(v)
                q = module.q_norm(q)
                if key_norm is None:
                    k = module.k_norm(k.unflatten(-1, (16, 128)))
                tensors = tuple(core.AttentionTensorContainer(t) for t in (q, k, v))
                del q, k, v
                return module.compute_attention(*tensors, transformer_options=options).reshape_as(x)
            if use_blackwell and context is None:
                qkv = blackwell.qkv(module, query, rope_emb, options, core, count_blackwell)
                if qkv is not None:
                    tensors = tuple(core.AttentionTensorContainer(t) for t in qkv)
                    del qkv
                    return module.compute_attention(*tensors, transformer_options=options).reshape_as(x)
            return module(query, context, rope_emb=rope_emb, transformer_options=options).reshape_as(x)

        x, normalized = stage(x, block.layer_norm_self_attn, self_scale, self_shift)
        image_attention = attend(block.self_attn, normalized, None)
        x, normalized = stage(x, block.layer_norm_cross_attn, cross_scale, cross_shift,
                              image_attention, self_gate)
        text_attention = attend(block.cross_attn, normalized, context)
        x, normalized = stage(x, block.layer_norm_mlp, mlp_scale, mlp_shift,
                              text_attention, cross_gate)
        if token_boost is not None:
            return token_boost.feed_forward(block.mlp, normalized.to(emb.dtype), x, mlp_gate.to(x.dtype), core)
        if use_blackwell:
            result = blackwell.feed_forward(block.mlp, normalized, x, mlp_gate, core, count_blackwell)
            if result is not None:
                return result
        return torch.addcmul(x, mlp_gate.to(x.dtype), block.mlp(normalized.to(emb.dtype)).to(x.dtype))

    setattr(forward, BOOST_KEY, True)
    return forward


class RSAnimaBoost:
    DESCRIPTION = (
        "Accelerates BF16 Anima on supported NVIDIA GPUs with the standard KSampler. "
        "Acceleration may be unavailable for your GPU, driver or workflow. "
        "Uses native execution when the boost is unavailable."
    )
    CATEGORY = "RS/Anima"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    def patch(self, model):
        patched = patch_anima_boost(model)
        if patched is model and boost_capability(model.load_device) is None:
            log.warning('RS Anima Boost: using standard sampling (%s)', boost_unavailable_reason(model.load_device))
        return (patched,)


def boost_capability(device):
    if (device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available()
            or not supports_bundled_cuda_platform()):
        return None
    capability = torch.cuda.get_device_capability(device)
    return capability if capability in _BUNDLED_SM else None


def boost_unavailable_reason(device):
    if boost_capability(device) is None:
        return 'requires 64-bit Linux or Windows, NVIDIA CUDA, and a bundled BF16 kernel (SM 8.6, 8.9 or 12.0)'
    return 'requires a compatible BF16 Anima checkpoint and ComfyUI release'


def _supports_regional_attention_tokens(tokens, capability):
    # Partial attention tiles also cover intermediate progressive resolutions.
    minimum = 2204 if capability == (12, 0) else 3072
    return minimum <= tokens <= 6144 or (capability == (12, 0) and tokens == 1849)


def _remove_boost_from_delegate(source, clone):
    if clone.model is not source.model:
        remove_anima_boost(clone)


def patch_anima_boost(model, *, clone=True):
    capability = boost_capability(model.load_device)
    if capability is None:
        return model

    try:
        from comfy import ops
        from comfy.ldm.anima.model import Anima
        from comfy.ldm.cosmos import predict2
        from comfy.patcher_extension import CallbacksMP, WrappersMP
    except ImportError:
        return model

    diffusion = model.get_model_object("diffusion_model")
    if (type(diffusion) is not Anima or model.model_dtype() != torch.bfloat16
            or model.get_wrappers(WrappersMP.DIFFUSION_MODEL, BOOST_KEY)):
        return model
    if len(diffusion.blocks) not in (28, 40, 52) or any(type(block) is not predict2.Block or block.x_dim != 2048
                                                       for block in diffusion.blocks):
        return model

    norm_types = (torch.nn.LayerNorm, ops.disable_weight_init.LayerNorm, ops.manual_cast.LayerNorm)
    kitchen = getattr(getattr(getattr(predict2, 'comfy', None), 'quant_ops', None), 'ck', None)
    token_compatible = (hasattr(ops, 'CastBiasWeightContext') and hasattr(predict2, 'AttentionTensorContainer')
                        and hasattr(kitchen, 'rms_rope_split_half')
                        and all(getattr(method, '__module__', None) == predict2.__name__ for method in (
                            getattr(predict2.Attention, 'forward', None),
                            getattr(predict2.Attention, 'compute_qkv', None),
                            getattr(predict2.Attention, 'compute_attention', None),
                            getattr(predict2.GPT2FeedForward, 'forward', None),
                        )))
    blackwell = BlackwellBlockBoost(model.load_device) if token_compatible and capability == (12, 0) else None
    forwards = {}
    for index, block in enumerate(diffusion.blocks):
        path = f"diffusion_model.blocks.{index}.forward"
        original = model.get_model_object(path)
        if getattr(original, "__func__", None) is predict2.Block.forward:
            forwards[path] = _boosted_block(block, original, norm_types, predict2, token_compatible, blackwell)
    if not forwards:
        return model
    patched = model.clone() if clone else model
    for path, forward in forwards.items():
        patched.add_object_patch(path, forward)
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, BOOST_KEY, _mark_diffusion_call)
    patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, BOOST_KEY,
                                 partial(sample_text_kv, block_count=len(diffusion.blocks)))
    patched.add_callback_with_key(CallbacksMP.ON_CLONE, BOOST_KEY, _remove_boost_from_delegate)
    return patched


def remove_anima_boost(model):
    from comfy.patcher_extension import CallbacksMP, WrappersMP

    if not model.get_wrappers(WrappersMP.DIFFUSION_MODEL, BOOST_KEY):
        return
    model.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, BOOST_KEY)
    model.remove_wrappers_with_key(WrappersMP.SAMPLER_SAMPLE, BOOST_KEY)
    model.remove_callbacks_with_key(CallbacksMP.ON_CLONE, BOOST_KEY)
    # These forwards close over the original blocks. A native delegate uses its own blocks.
    for path, forward in tuple(model.object_patches.items()):
        if getattr(forward, BOOST_KEY, False) is True:
            del model.object_patches[path]


class RegionalAttentionBoost:
    """Own the compact mask and kernel validation for one RS sampling job."""

    def __init__(self, device, audit):
        self.device = device
        self.capability = boost_capability(device)
        self.audit = audit
        self.text_attention = BlackwellTextAttention(device, audit) if self.capability == (12, 0) else None
        self.verified = {}
        self.clear()

    def clear(self):
        self.groups = self.indices = self.prior = self.prior_key = None

    def attend(self, q, k, v, groups, separation, exclusive, record):
        if (self.capability is None or q.device != self.device or q.dtype != torch.bfloat16
                or q.shape != k.shape or q.shape != v.shape or q.shape[-2:] != (16, 128)
                or not _supports_regional_attention_tokens(q.shape[1], self.capability)
                or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled()
                or torch.compiler.is_compiling()
                or any(t.dtype != q.dtype or t.device != q.device or t.stride(-1) != 1 for t in (q, k, v))):
            return None

        from .reference_spatial import compact_bias

        tokens = q.shape[1]
        if self.groups is not groups:
            self.clear()
            self.groups = groups
            self.indices = torch.zeros(tokens, device=q.device, dtype=torch.int32)
        prior_key = (separation, exclusive)
        if self.prior_key != prior_key:
            prior = compact_bias(groups, tokens, tokens, q, separation, exclusive)
            if self.prior_key is None:
                for index, (_, rows) in enumerate(prior.cells):
                    self.indices[rows] = index
            self.prior_key, self.prior = prior_key, prior

        qt, kt, vt = (t.transpose(1, 2) for t in (q, k, v))
        base_variant = 'full' if tokens % 128 == 0 else 'tail'
        variants = (base_variant,)
        if self.capability == (12, 0):
            if all(t.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in t.stride()[:-1])
                   for t in (qt, kt, vt)):
                variants = (f'blackwell-{base_variant}', base_variant)
        elif self.capability == (8, 9) and base_variant == 'full':
            if all(t.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in t.stride()[:-1])
                   for t in (kt, vt)):
                variants = ('staged', base_variant)
        result = None
        configuration = sdpa_configuration()
        for variant in variants:
            signature = (q.device, q.shape, q.stride(), k.stride(), v.stride(), variant, configuration)
            verified = self.verified.get(signature)
            if verified is False:
                continue
            try:
                from .anima_boost_cuda import masked_attention

                if not verified:
                    from .interaction import protected_self_bias
                    from .routing import sdpa

                    native_mask = protected_self_bias(groups, tokens, q, separation, exclusive)
                    if torch._fused_sdp_choice(qt, kt, vt, attn_mask=native_mask) != 2:
                        self.verified[signature] = False
                        continue
                    expected = sdpa(q, k, v, native_mask)
                    del native_mask
                with torch.cuda.device(q.device):
                    result = masked_attention(qt, kt, vt, self.indices, self.prior.rows, self.capability, variant=variant)
                if not verified:
                    if not torch.equal(result.view(torch.int16), expected.view(torch.int16)):
                        raise RuntimeError('regional attention differs from PyTorch in the BF16 self-check')
                    self.verified[signature] = True
                self.audit['staged_attention_calls'] += int(variant == 'staged')
                if variant.startswith('blackwell-'):
                    by_tokens = self.audit.setdefault('blackwell_attention_calls_by_tokens', {})
                    by_tokens[tokens] = by_tokens.get(tokens, 0) + 1
                break
            except Exception as error:
                self.verified[signature] = False
                log.warning('RS Anima Boost: regional attention variant failed on %s (%s)', q.device, error)
                result = None
        if result is None:
            return None

        if 'self_bias_foreign' not in record and len(groups) > 1:
            row = self.prior.rows[int(self.indices[groups[0][0]])]
            record['self_bias_foreign'] = float(row[groups[1][0]])
            record['self_bias_own'] = float(row[groups[0][0]])
        self.audit['attention_calls'] += 1
        by_tokens = self.audit.setdefault('attention_calls_by_tokens', {})
        by_tokens[tokens] = by_tokens.get(tokens, 0) + 1
        return result
