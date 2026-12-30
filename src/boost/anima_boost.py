# SPDX-License-Identifier: GPL-3.0-only
"""Model-scoped Anima boost for ComfyUI samplers."""

import logging
import os
from functools import lru_cache, partial, wraps
from operator import call

import torch
from torch.nn.modules import module as nn_module

from . import portable_cuda
from .anima_attention import native_attention_override, sdpa_configuration
from .anima_boost_blackwell import (
    AdaFeedForward, BlackwellBlockBoost, RegionalTextAttention, can_pack_key_norm, resolve_mma_tie,
)
from .anima_boost_cuda import _capturing, _context_id, supports_bundled_cuda_platform
from .anima_boost_cfg import int8_fast_ops
from .anima_boost_log import SAMPLE_LOG, SampleLog, attention_label
from .anima_boost_text import COMPACT_REFERENCE, TEXT_KV_KEY, TextKV, UncachedText, sample_text_kv
from .anima_boost_token import TOKEN_BOOST_KEY, supports_image_tokens


log = logging.getLogger(__name__)
BOOST_KEY = "rs_anima_boost"
COUNT_ADALN = "rs_anima_boost_count_adaln"
COUNT_BLACKWELL = "rs_anima_boost_count_blackwell"
_TEXT_FRAME = 'rs_anima_boost_text_frame'
_failed_adaln_devices = set()


@lru_cache(maxsize=None)
def _backend(device, context_id=None):
    # Include the current CUDA context in the key for the validated kernel.
    if torch.cuda.get_device_capability(device)[0] < 8:
        return None
    try:
        from .anima_boost_cuda import load_adaln

        normalize = load_adaln(device)
        log.info("RS Anima Boost: verified BF16 AdaLN on %s", torch.cuda.get_device_name(device))
        return normalize
    except torch.cuda.OutOfMemoryError:
        raise
    except (AttributeError, ImportError, OSError, RuntimeError) as error:
        log.warning("RS Anima Boost: using native AdaLN on %s (%s)", device, error)
        return None


def _normalizer(device):
    if device in _failed_adaln_devices:
        return None
    with torch.cuda.device(device):
        try:
            return _backend(device, _context_id())
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, OSError) as error:
            _failed_adaln_devices.add(device)
            log.warning('RS Anima Boost: no CUDA context on %s (%s)', device, error)
            return None


def _int8_label(blocks):
    # BF16 describes the activations. Inspect stored parameters without
    # invoking cast, patch or dequantization functions on the live model.
    fast = native = 0
    for block in blocks:
        for layer in block.modules():
            attrs = vars(layer)
            weight = attrs.get('_parameters', {}).get('weight')
            if weight is None:
                continue
            if (attrs.get('_is_quantized') and getattr(weight, 'dtype', None) == torch.int8
                    and type(layer) is getattr(int8_fast_ops(type(layer)), 'Linear', None)):
                fast += 1
            elif (attrs.get('quant_format') == 'int8_tensorwise'
                  and getattr(getattr(weight, '_qdata', None), 'dtype', None) == torch.int8):
                native += 1
    return (f' | int8_fast_layers={fast}' if fast else '') + (f' | int8_native_layers={native}' if native else '')


def _sample_boost(executor, guider, sigmas, extra_args, *args, device_label, **kwargs):
    options = extra_args['model_options']['transformer_options']
    if not log.isEnabledFor(logging.INFO) or SAMPLE_LOG in options:
        return sample_text_kv(executor, guider, sigmas, extra_args, *args, **kwargs)
    from comfy.ldm.cosmos import predict2
    from comfy.ldm.modules import attention

    backend = attention_label(predict2, attention)
    report = options[SAMPLE_LOG] = SampleLog(options)
    try:
        result = sample_text_kv(executor, guider, sigmas, extra_args, *args, **kwargs)
    finally:
        options.pop(SAMPLE_LOG, None)
    net = getattr(guider.inner_model, 'diffusion_model', None)
    weights = _int8_label(getattr(net, 'blocks', ()))
    log.info('[RS Anima Boost] %s BF16 | default_attn=%s%s | %s', device_label, backend, weights, report.summary())
    return result


def _mark_diffusion_call(executor, *args, **kwargs):
    options = kwargs.get("transformer_options") or {}
    kwargs["transformer_options"] = {**options, BOOST_KEY: True}
    report = options.get(SAMPLE_LOG)
    if report is not None:
        report.forward(options)
        original = options.get(COUNT_BLACKWELL)
        if original is None:
            kwargs['transformer_options'][COUNT_BLACKWELL] = report.kernel
        else:
            def count(kernel, tokens):
                report.kernel(kernel, tokens)
                original(kernel, tokens)
            kwargs['transformer_options'][COUNT_BLACKWELL] = count
    if isinstance(options.get(TEXT_KV_KEY), TextKV):
        kwargs['transformer_options'][_TEXT_FRAME] = {}
    return executor(*args, **kwargs)


def _plain_norm_type(cls, norm_types):
    if cls in norm_types:
        return True
    # INT8 Fast wraps manual_cast.LayerNorm in an empty subclass.
    return (cls is getattr(int8_fast_ops(cls), 'LayerNorm', None) and cls.__bases__ == (norm_types[-1],)
            and vars(cls).keys() <= {'__module__', '__doc__', '__firstlineno__', '__static_attributes__'})


def _stock_norms(block, norm_types):
    norms = (block.layer_norm_self_attn, block.layer_norm_cross_attn, block.layer_norm_mlp)
    return all(
        _plain_norm_type(type(norm), norm_types)
        and "forward" not in vars(norm) and "forward_comfy_cast_weights" not in vars(norm)
        and not norm.elementwise_affine and norm.normalized_shape == (2048,)
        and norm.weight is None and norm.bias is None
        and not (norm._forward_hooks or norm._forward_pre_hooks)
        and not (getattr(norm, "weight_function", None) or getattr(norm, "bias_function", None))
        for norm in norms
    )


def _text_kv(module, context, options, core, *, allow_uncached=False):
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
    # Mixed CFG blocks alternate between the same one- and two-row views.
    # Compare each caption once per forward, even when the blocks interleave.
    if not isinstance(context, torch.Tensor) or context.ndim != 3:
        return None
    batch = context.shape[0]
    if batch not in frame or frame[batch][0] is not context:
        cache = options[TEXT_KV_KEY]
        # An empty 512-token caption otherwise keeps 112 MiB of projections
        # per row alive alongside the resident LoRA weights.
        compact = ((cache.cosmos_cfg is not None or cache.text_only)
                   and any(getattr(projection, 'weight_lowvram_function', None) is not None
                           for projection in (module.k_proj, module.v_proj)))
        entry = cache.select(context, options, compact=compact) if cache.budget else None
        frame[batch] = (context, entry)
    entry = frame[batch][1]
    if entry is None and allow_uncached:
        entry = UncachedText()
        frame[batch] = (context, entry)
    if not allow_uncached and isinstance(entry, UncachedText):
        return None
    return entry


def _boosted_block(block, original, norm_types, core, token_compatible, blackwell, ada=None, *, bundled=True, ada_text=None):
    @wraps(original)
    def forward(x_B_T_H_W_D, emb_B_T_D, crossattn_emb, rope_emb_L_1_1_D=None,
                adaln_lora_B_T_3D=None, extra_per_block_pos_emb=None, transformer_options=None):
        x, emb, context = x_B_T_H_W_D, emb_B_T_D, crossattn_emb
        rope_emb, adaln, extra_pos = rope_emb_L_1_1_D, adaln_lora_B_T_3D, extra_per_block_pos_emb
        options = transformer_options
        override = options.get("optimized_attention_override") if options else None
        cache = options.get(TEXT_KV_KEY) if options else None
        cfg = cache.cosmos_cfg if isinstance(cache, TextKV) else None
        shared = cfg is not None and cfg.shared_view(x)
        report = options.get(SAMPLE_LOG) if options else None
        if report is not None:
            report.blocks += 1

        def native():
            return original(x.contiguous() if shared else x, emb, context, rope_emb, adaln, extra_pos,
                            transformer_options=options if options is not None else {})

        if (not options or not options.get(BOOST_KEY) or extra_pos is not None
                or options.get("patches") or options.get("patches_replace")
                or (override is not None and (options.get(TOKEN_BOOST_KEY) is not None
                                              or not native_attention_override(override)))
                or not torch.is_inference_mode_enabled() or not x.is_cuda
                or x.dtype != torch.bfloat16 or emb.dtype != x.dtype
                or x.ndim != 5 or x.shape[-1] != 2048 or emb.ndim != 3 or emb.shape[0] != x.shape[0]
                or x.numel() == 0 or not (x.is_contiguous() or shared) or x.data_ptr() % 8
                or torch.is_autocast_enabled() or torch.compiler.is_compiling()
                or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
                or not _stock_norms(block, norm_types)):
            if cfg is not None and report is not None and override is None and not (
                    options.get('patches') or options.get('patches_replace')):
                report.reasons.add('incompatible block or input')
            return native()

        # Cosmos Reference appends frames to one sample. Only share modulation
        # across those frames when the timestep and its AdaLN offset agree.
        shared_timestep = emb.shape[1] == 1
        if emb.shape[1] != x.shape[1]:
            shared_offset = not block.use_adaln_lora or (
                adaln is not None and adaln.shape == (x.shape[0], 1, 3 * x.shape[-1]))
            if not shared_timestep or not shared_offset or options.get(TOKEN_BOOST_KEY) is not None:
                if cfg is not None and report is not None:
                    report.reasons.add('frame modulation')
                return native()

        if _capturing(x.device):
            return native()
        normalize = _normalizer(x.device) if bundled else None

        if (token_compatible and cfg is not None and options.get(TOKEN_BOOST_KEY) is None
                and block.use_adaln_lora and isinstance(rope_emb, torch.Tensor) and rope_emb.shape[0] == 1):
            def compute(inputs, caption, *, padded=False):
                if inputs is x and (normalize is None or shared):
                    return native()
                return run_block(inputs, emb, caption, rope_emb, adaln, options, shared_timestep, normalize, padded)

            return cfg.run(compute, native, block, x, emb, context, adaln, options, normalize is not None)
        if cfg is not None and report is not None:
            report.reasons.add('unsupported block layout')
        # The PyTorch-only reference route can still amortize text projection.
        # Retain the same residual math and call every live adapter projection.
        if shared or (normalize is None and not (token_compatible and isinstance(cache, TextKV)
                and options.get(_TEXT_FRAME) is not None and options.get(COMPACT_REFERENCE)
                and override is None and options.get(TOKEN_BOOST_KEY) is None)):
            return native()
        return run_block(x, emb, context, rope_emb, adaln, options, shared_timestep, normalize)

    def run_block(x, emb, context, rope_emb, adaln, options, shared_timestep, normalize, padded=False):
        override = options.get("optimized_attention_override")
        report = options.get(SAMPLE_LOG)
        # Keep the stage order and submodule calls of ComfyUI's Cosmos Block.
        # Fuse each residual update with the following adaptive LayerNorm.
        def modulation(module):
            values = module(emb)
            if block.use_adaln_lora:
                values = values + adaln
            # Keep the original CFG batch for the small modulation GEMMs.
            # A one-row GEMV can round differently from the two-row GEMM.
            return tuple(value[:x.shape[0], :, None, None, :] for value in values.chunk(3, dim=-1))

        self_shift, self_scale, self_gate = modulation(block.adaln_modulation_self_attn)
        cross_shift, cross_scale, cross_gate = modulation(block.adaln_modulation_cross_attn)
        mlp_shift, mlp_scale, mlp_gate = modulation(block.adaln_modulation_mlp)

        modulation_shape = (x.shape[0], emb.shape[1], 1, 1, x.shape[-1])

        def stage(residual, norm, scale, shift, update=None, gate=None):
            if (normalize is not None and residual.device not in _failed_adaln_devices
                    and scale.shape == shift.shape == modulation_shape
                    and residual.device == scale.device == shift.device
                    and residual.dtype == scale.dtype == shift.dtype == torch.bfloat16
                    and residual.is_contiguous()
                    and all(not t.is_neg() and t.data_ptr() % 8 == 0 for t in (residual, scale, shift))
                    and (update is None or (gate.shape == modulation_shape and update.shape == residual.shape
                                           and update.device == gate.device == residual.device
                                           and update.dtype == gate.dtype == residual.dtype
                                           and not update.is_neg() and not gate.is_neg()
                                           and update.is_contiguous() and update.data_ptr() % 8 == gate.data_ptr() % 8 == 0))):
                core.comfy.ops.run_every_op()
                try:
                    result = normalize(residual, scale, shift, norm.eps, update, gate)
                except torch.cuda.OutOfMemoryError:
                    raise
                except (OSError, RuntimeError) as error:
                    _failed_adaln_devices.add(residual.device)
                    log.warning('RS Anima Boost: using native AdaLN on %s (%s)', residual.device, error)
                else:
                    if report is not None:
                        report.adaln += 1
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
        blackwell_eligible = (normalize is not None and override is None and blackwell is not None
                              and token_boost is None and shared_timestep)
        use_blackwell = blackwell_eligible and blackwell.supports(x)
        count_blackwell = options.get(COUNT_BLACKWELL)

        def attend(module, stage_input, context):
            query = stage_input.to(emb.dtype).flatten(1, 3)
            if override is not None:
                # Preserve the selector, QKV containers, masks and ComfyUI module hooks.
                return module(query, context, rope_emb=rope_emb, transformer_options=options).reshape_as(x)
            text_kv = None
            short = False
            if context is not None and token_compatible:
                short = (ada_text is not None and token_boost is None and query.shape[0] == 1
                         and 1536 <= query.shape[1] <= 16384 and type(module) is core.Attention
                         and isinstance(context, torch.Tensor) and context.shape == (1, 512, 1024)
                         and context.device == query.device and context.dtype == torch.bfloat16
                         and module.attn_op is core.torch_attention_op
                         and getattr(getattr(module, 'comfy_attention', None), 'function', False) is None)
                if short:
                    from comfy.ldm.modules import attention
                    short = (getattr(core, 'optimized_attention', None) is attention.attention_pytorch
                             and getattr(attention.attention_pytorch, 'container_function', None) is None)
                text_kv = _text_kv(module, context, options, core, allow_uncached=short)
            if token_boost is not None:
                return token_boost.attention(module, query, context, rope_emb, options, core, text_kv=text_kv).reshape_as(x)
            if text_kv is not None:
                q = module.q_proj(query).unflatten(-1, (16, 128))
                ops = core.comfy.ops
                scale = module.k_norm.weight
                # An inference tensor has no version counter for in-place updates.
                live_norm = (text_kv.keep is not None and scale is not None and scale.is_inference()
                             and scale.dtype == context.dtype and can_pack_key_norm(module, ops))
                key_norm = module.k_norm if live_norm or (
                    use_blackwell and scale is not None and not scale.is_inference()) else None
                k = text_kv.project(module.k_proj, context, call, ops, key_norm=key_norm)
                v = text_kv.project(module.v_proj, context, call, ops).unflatten(-1, (16, 128))
                v = module.v_norm(v)
                q = module.q_norm(q)
                if key_norm is None:
                    k = module.k_norm(k.unflatten(-1, (16, 128)))
                if short and not text_kv.skip_short_attention:
                    def native_text(q, k, v, bias):
                        tensors = tuple(core.AttentionTensorContainer(t) for t in (q, k, v))
                        return module.attn_op(*tensors, transformer_options=options,
                                              preferred_attention=module.comfy_attention)

                    out = ada_text.attend(q, k, v, native=native_text, entry=text_kv, count=count_blackwell)
                    del q, k, v
                    return module.output_dropout(module.output_proj(out)).reshape_as(x)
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
        if padded:
            # A smaller GEMM can choose a different BF16 reduction. Give only
            # the final projection extra rows, never the attention sequence.
            up = block.mlp.activation(block.mlp.layer1(normalized.to(emb.dtype))).flatten(0, 3)
            rows = up.shape[0]
            padded_up = torch.nn.functional.pad(up, (0, 0, 0, -rows % 1024))
            down = block.mlp.layer2(padded_up)[:rows].reshape_as(x)
            return torch.addcmul(x, mlp_gate.to(x.dtype), down.to(x.dtype))
        if normalize is not None and override is None and ada is not None and shared_timestep and ada.supports(x):
            up = ada.activate(block.mlp, normalized, core, count_blackwell)
            if up is not None:
                out = ada.down(block.mlp, up, x, mlp_gate, core, count_blackwell)
                if out is not None:
                    return out
                return torch.addcmul(x, mlp_gate.to(x.dtype), block.mlp.layer2(up).to(x.dtype))
        if use_blackwell or blackwell_eligible and blackwell.supports(x, allow_runtime_ffn=True):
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
    if (os.environ.get("RS_BOOST_TORCH_ONLY") == "1"
            or device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available()
            or not supports_bundled_cuda_platform()):
        return None
    capability = torch.cuda.get_device_capability(device)
    return capability if capability[0] >= 8 else None


def boost_unavailable_reason(device):
    if os.environ.get("RS_BOOST_TORCH_ONLY") == "1":
        return "RS_BOOST_TORCH_ONLY=1"
    if boost_capability(device) is None:
        return 'requires 64-bit Linux or Windows, NVIDIA CUDA, and hardware BF16 (SM 8.0 or newer)'
    return 'requires a compatible BF16 Anima checkpoint and ComfyUI release'


def _supports_regional_attention_tokens(tokens, capability):
    # Partial attention tiles also cover intermediate progressive resolutions.
    if capability is None or capability[0] < 8:
        return False
    return 1536 <= tokens <= 16384


def _remove_boost_from_delegate(source, clone):
    if clone.model is not source.model:
        remove_anima_boost(clone)


def patch_anima_boost(model, *, clone=True):
    capability = boost_capability(model.load_device)
    if capability is None:
        # Reference workflows can reuse text without packaged kernels.
        from .anima_cosmos import cosmos_source
        if (model.load_device.type != 'cuda' or torch.version.hip is not None
                or not hasattr(model, 'get_wrappers') or not torch.cuda.is_available()
                or not (cosmos_source(model)
                        or model.model_options.get('transformer_options', {}).get(COMPACT_REFERENCE))):
            return model

    try:
        from comfy import ops
        from comfy.ldm.anima.model import Anima
        from comfy.ldm.cosmos import predict2
        from comfy.patcher_extension import CallbacksMP, WrappersMP
    except ImportError:
        return model

    diffusion = model.get_model_object("diffusion_model")
    if type(diffusion) is not Anima or model.get_wrappers(WrappersMP.DIFFUSION_MODEL, BOOST_KEY):
        return model
    dtype = model.model_dtype()
    if dtype != torch.bfloat16:
        log.info('[RS Anima Boost] skipped at setup (requires BF16, got %s)', dtype)
        return model
    if len(diffusion.blocks) not in (28, 40, 52) or any(type(block) is not predict2.Block or block.x_dim != 2048
                                                       for block in diffusion.blocks):
        log.info('[RS Anima Boost] skipped at setup (unsupported block layout)')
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
    portable = capability is not None and portable_cuda.use_ptx(portable_cuda.arch_number(capability), anima=True)
    blackwell = (BlackwellBlockBoost(model.load_device)
                 if token_compatible and capability == (12, 0) and not portable else None)
    ada = (AdaFeedForward(model.load_device, capability)
           if capability is not None and token_compatible and blackwell is None else None)
    ada_text = RegionalTextAttention(model.load_device, {}) if ada is not None and ada.tuned else None
    forwards = {}
    for index, block in enumerate(diffusion.blocks):
        path = f"diffusion_model.blocks.{index}.forward"
        original = model.get_model_object(path)
        if getattr(original, "__func__", None) is predict2.Block.forward:
            forwards[path] = _boosted_block(block, original, norm_types, predict2, token_compatible, blackwell, ada,
                                             bundled=capability is not None, ada_text=ada_text)
    if not forwards:
        log.info('[RS Anima Boost] skipped at setup (all block forwards already replaced)')
        return model
    patched = model.clone() if clone else model
    for path, forward in forwards.items():
        patched.add_object_patch(path, forward)
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, BOOST_KEY, _mark_diffusion_call)
    label = f'SM{capability[0]}{capability[1]}' if capability else 'PyTorch only'
    sample = partial(_sample_boost, block_count=len(diffusion.blocks), short_text=ada_text is not None,
                     device_label=label)
    patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, BOOST_KEY, sample)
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
        self.portable = self.capability is not None and portable_cuda.use_ptx(
            portable_cuda.arch_number(self.capability), anima=True, name="attention-staged-padded")
        if self.portable:
            audit['kernel_route'] = 'ptx'
        self.audit = audit
        self.text_attention = RegionalTextAttention(device, audit) if self.capability is not None else None
        self.verified = {}
        self.clear()

    def clear(self):
        self.groups = self.indices = self.prior = self.prior_key = None

    def attend(self, q, k, v, groups, separation, exclusive, record, *, cosmos_bias=None):
        if (self.capability is None or q.device != self.device or q.dtype != torch.bfloat16
                or q.shape != k.shape or q.shape != v.shape or q.shape[-2:] != (16, 128)
                or not _supports_regional_attention_tokens(q.shape[1], self.capability)
                or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled()
                or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
                or any(t.dtype != q.dtype or t.device != q.device or t.stride(-1) != 1
                       or t.is_neg() for t in (q, k, v))):
            return None

        from .reference_spatial import compact_attention, compact_bias

        tokens = q.shape[1]
        if self.groups is not groups or self.indices is None or self.indices.numel() != tokens:
            self.clear()
            self.groups = groups
            self.indices = torch.zeros(tokens, device=q.device, dtype=torch.int32)
        joint = cosmos_bias is not None
        prior_key = (separation, exclusive, joint)
        if self.prior_key != prior_key:
            prior = cosmos_bias if joint else compact_bias(groups, tokens, tokens, q, separation, exclusive)
            if self.prior_key is None or self.prior_key[-1] != joint:
                for index, (_, rows) in enumerate(prior.cells):
                    self.indices[rows] = index
            # A complete 128-key bias tile masks out-of-range keys without
            # padding or copying the full query, key, value or output tensors.
            if tokens % 128:
                from dataclasses import replace
                prior = replace(prior, rows=torch.nn.functional.pad(prior.rows, (0, -tokens % 128), value=-torch.inf))
            self.prior_key, self.prior = prior_key, prior

        qt, kt, vt = (t.transpose(1, 2) for t in (q, k, v))
        base_variant = 'full' if tokens % 128 == 0 else 'tail'
        variants = (base_variant,)
        if all(
                t.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in t.stride()[:-1]) for t in (qt, kt, vt)):
            # New names prevent older bundles from launching a full tile on a partial row.
            if self.portable or self.capability == (8, 9):
                fast = 'staged-padded'
            else:
                fast = 'blackwell-full' if tokens % 128 == 0 else 'blackwell-padded-tail'
            variants = (fast, base_variant)
        result = expected = None
        configuration = sdpa_configuration()
        for variant in variants:
            signature = (q.device, q.shape, q.stride(), k.stride(), v.stride(), variant, configuration, joint)
            verified = self.verified.get(signature)
            if verified is False:
                continue
            try:
                from .anima_boost_cuda import masked_attention

                if not verified and expected is None:
                    from .interaction import protected_self_bias
                    from .routing import sdpa

                    # Validate against the actual cell-wise fallback. A dense
                    # joint mask at 12,288 tokens would cost 288 MiB in BF16.
                    native_mask = (cosmos_bias.rows[:1] if joint else
                                   protected_self_bias(groups, tokens, q, separation, exclusive))
                    if torch._fused_sdp_choice(qt, kt, vt, attn_mask=native_mask) != 2:
                        self.verified[signature] = False
                        continue
                    expected = compact_attention(q, k, v, cosmos_bias) if joint else sdpa(q, k, v, native_mask)
                    del native_mask
                # The SM 8.6 base kernel is a standalone cubin. A failed
                # staged PTX launch must not disable this fallback.
                paired = self.portable and portable_cuda.use_ptx(
                    portable_cuda.arch_number(self.capability), anima=True, name='attention-' + variant)
                with torch.cuda.device(q.device):
                    def run(name):
                        return masked_attention(qt, kt, vt, self.indices, self.prior.rows,
                                                self.capability, variant=name)

                    if verified:
                        variant = verified
                        result = run(variant)
                    else:
                        matches = []
                        for name in ((variant, variant + '-mma8') if paired else (variant,)):
                            trial = run(name)
                            if torch.equal(trial.view(torch.int16), expected.view(torch.int16)):
                                matches.append(name)
                            del trial
                        if len(matches) == 2:
                            suffix = resolve_mma_tie(q.device, configuration, variant)
                            matches = [] if suffix is None else [variant + suffix]
                        if not matches:
                            self.verified[signature] = False
                            continue
                        self.verified[signature] = variant = matches[0]
                        result = expected
                self.audit['staged_attention_calls'] += int(variant.startswith('staged-padded'))
                if paired:
                    counter = 'mma8_calls' if variant.endswith('-mma8') else 'mma16_calls'
                    self.audit[counter] = self.audit.get(counter, 0) + 1
                if variant.startswith('blackwell-'):
                    by_tokens = self.audit.setdefault('blackwell_attention_calls_by_tokens', {})
                    by_tokens[tokens] = by_tokens.get(tokens, 0) + 1
                break
            except torch.cuda.OutOfMemoryError:
                raise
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
