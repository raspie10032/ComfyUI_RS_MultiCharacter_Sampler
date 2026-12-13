# SPDX-License-Identifier: GPL-3.0-only
"""Use checked MOSS ConvRot and FITQ fast paths in a plain sampling pass."""

from functools import partial
from types import FunctionType, SimpleNamespace
from weakref import ref

import torch

from .krea2_boost import _native_linears, _plain, _source_signature
from .moss_boost import MossAttentionBoost
from .moss_boost_projection import _block, _plain_linear
from .moss_boost_residual import residual_projection


NATIVE_BOOST_KEY = "rs_moss_model_boost"


def _native_core(core):
    # The block replacement mirrors these exact operations and the input mapping
    # in MOSSImage._forward. An unknown core revision keeps its original blocks.
    # inspect.getsource unwraps decorators. Never bypass an extension's wrapper.
    def matches(owner, name, signature):
        method = getattr(owner, name, None)
        return (type(method) is FunctionType and not hasattr(method, "__wrapped__")
                and _source_signature(method) == signature)

    return all(matches(owner, name, signature) for owner, name, signature in (
        (core.MOSSImage, "_forward", "b0a28bc84590a31394705fe1"),
        (getattr(core, "Block", None), "forward", "2d3a786a50cd45baf229679e"),
        (core, "attention", "3869ebb68db8786108253a98"),
        (core, "modulate", "6ac2fc4bbbc5a77925a1f5b4"),
        (core, "residual", "1374a57b8f71c50077202b25"),
        (core, "modulated_rms_norm", "d578bad877ffc7d91c8bc535"),
        (core, "gated_residual", "00fb5b06ca635df22d927711"),
    ))


def _cuda_backend():
    try:
        from comfy_kitchen import registry
        from comfy_kitchen.exceptions import NoCapableBackendError
    except ImportError:
        return False
    try:
        cuda_ops = all(registry.get_capable_backend(op) == "cuda"
                       for op in ("rms_adaln", "rms_rope_split_half", "int8_linear"))
    except (AttributeError, NoCapableBackendError):
        cuda_ops = False
    return cuda_ops


def _fitq_linear(layer, quant_ops):
    # A LoRA or offload pass can leave the format label on a dense weight.
    if (getattr(layer, "quant_format", None) != "fitq" or getattr(layer, "layout_type", None) != "FITQLayout"
            or not isinstance(layer.weight, quant_ops.QuantizedTensor)
            or layer.bias is not None or getattr(layer, "pre_quant_scale", None) is not None
            or getattr(layer, "_full_precision_mm", True) or getattr(layer, "comfy_force_forward", False)
            or getattr(layer, "comfy_force_cast_weights", False) or layer.weight_function or layer.bias_function
            or getattr(layer, "weight_lowvram_function", None) or getattr(layer, "bias_lowvram_function", None)):
        return False
    try:
        layout = quant_ops.get_layout_class("FITQLayout")
        p = layer.weight.params
        return (layer.weight.layout_cls is layout and callable(getattr(layout, "linear_input_act", None))
                and type(p.rot_in) is int and not p.transposed and p.rot_out == 1 and p.code in ("t4", "t5"))
    except (AttributeError, KeyError, ValueError):
        return False


def _compatible_block(block, block_class, *, fitq=False):
    from comfy import ops

    if not (_plain(block, block_class) and block.fused_qkv and block.num_heads == 24):
        return False
    if set(block.proj) != {"qkv", "o", "ffn_up_gate", "ffn_down"}:
        return False
    projections = tuple(block.proj.values())
    if not _native_linears(*projections) or not all(
            type(norm) in (ops.manual_cast.RMSNorm, ops.disable_weight_init.RMSNorm)
            and _plain(norm) and not norm.weight_function and not norm.bias_function
            for norm in (block.norm1, block.norm2, block.q_norm, block.k_norm)):
        return False
    if fitq:
        from comfy import quant_ops
        return all(_fitq_linear(layer, quant_ops) for layer in projections)
    return all(_plain_linear(layer) for layer in projections)


def _fitq_residual(boost, x, linear, inputs, mod, activation=None):
    """Leave rotation, scaling, SiTU and the output epilogue to FITQ itself."""
    from comfy import ops

    if (mod.shape != (1, 1, x.shape[-1]) or mod.dtype != x.dtype or mod.device != x.device
            or inputs.dtype != x.dtype or inputs.device != x.device or not mod.is_contiguous()):
        return None
    params = linear.weight.params
    key = ("fitq_residual", activation, params.code, params.rot_in, x.device,
           inputs.shape, inputs.stride(), x.shape, x.stride(), mod.stride())
    checked = boost.exact.get(key)
    if checked is False:
        return None
    try:
        result = ops.linear_input_act(linear, inputs, activation, residual=x, residual_scale=mod)
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, TypeError, ValueError) as exc:
        boost.exact[key] = False
        boost.audit.setdefault("fitq_fallback_reason", str(exc))
        boost.count("fitq_residual_fallbacks")
        return None
    if checked is None:
        projected = linear(inputs) if activation is None else ops.linear_input_act(linear, inputs, activation)
        reference = torch.addcmul(x, projected, mod)
        if not boost.verify(key, reference, result):
            return reference
        # A zero gate gives no evidence about projection rounding.
        if torch.equal(x.view(torch.uint8), reference.view(torch.uint8)):
            del boost.exact[key]
            return reference
    boost.count("fitq_ffn_residual_calls" if activation else "fitq_out_residual_calls")
    return result


def _replace_block(forward, args, _original, *, attention=None):
    options = args["transformer_options"]
    if attention is not None:
        options = dict(options, optimized_attention_override=attention)
    return {"img": forward(args["img"], args["mod"], args["pe"], options)}


class _MossBoost(MossAttentionBoost):
    def fitq_attention(self, original, q, k, v, heads, mask=None, **kwargs):
        if mask is None and self.supports(original, q):
            result = self.kernel_attention(original, q, k, v, heads, None, **kwargs)
            if result is not None:
                return result
        return original(q, k, v, heads, mask=mask, **kwargs)

    def native_forward(self, base_ref, executor, x, timestep, context, transformer_options=None, **kwargs):
        from comfy import model_management
        from comfy.ldm.modules.attention import attention_pytorch
        from comfy.ldm.moss_image import model as core

        base = base_ref()
        patcher = getattr(base, "current_patcher", None)
        model = executor.class_obj
        options = transformer_options or {}
        wrappers = options.get("wrappers", {})
        nn_modules = torch.nn.modules.module
        if (base is None or model is not base.diffusion_model or type(model) is not core.MOSSImage
                or patcher is None or type(x) is not torch.Tensor or x.device != self.device
                or x.dtype != torch.bfloat16 or x.ndim != 4 or x.shape[0] not in (1, 2)
                or type(context) is not torch.Tensor or context.ndim != 3
                or not 1024 < x.shape[-2] * x.shape[-1] + context.shape[1] <= 6400
                or model_management.in_training or not torch.is_inference_mode_enabled()
                or torch.compiler.is_compiling() or torch.is_autocast_enabled("cuda")
                or torch.cuda.is_current_stream_capturing() or not _plain(model) or "_forward" in vars(model)
                or nn_modules._global_forward_hooks or nn_modules._global_forward_pre_hooks
                or kwargs.get("ref_kv") is not None or kwargs.get("ref_latents")
                or kwargs.get("context_attention_bias") is not None
                or options.get("patches") or options.get("patches_replace") or options.get("callbacks")
                or options.get("optimized_attention_override") or wrappers.get("apply_model")
                or any(key != NATIVE_BOOST_KEY or len(items) != 1
                       for key, items in wrappers.get("diffusion_model", {}).items())
                or patcher.current_hooks is not None or patcher.forced_hooks is not None
                or patcher.weight_wrapper_patches or patcher.object_patches or patcher.object_patches_backup
                or patcher.model_options.get("model_function_wrapper") or not _native_core(core)):
            return executor(x, timestep, context, transformer_options, **kwargs)

        convrot = _cuda_backend()
        # An override would take priority over a checkpoint's preferred backend
        # and over a non-SDPA backend that owns the Q/K/V containers.
        flash = (core.optimized_attention is attention_pytorch
                 and getattr(attention_pytorch, "container_function", None) is None)

        # ComfyUI applies these replacements to this invocation only. The shared
        # module's forwards and the checkpoint's preferred attention stay intact.
        routing = SimpleNamespace(moss_boost=self, state=None)
        replacements = {}
        for index, block in enumerate(model.layers):
            if type(block) is not core.Block:
                continue
            fitq = "qkv" in block.proj and getattr(block.proj["qkv"], "quant_format", None) == "fitq"
            if not (fitq or convrot) or not _compatible_block(block, core.Block, fitq=fitq):
                continue
            # Never install the attention override on text, custom or regional blocks.
            attention = self.fitq_attention if fitq and flash and block.comfy_attention.function is None else None
            if x.shape[0] == 2:
                # ComfyUI can batch equal-length CFG branches. FITQ's epilogue
                # takes one shared gate, so keep the native per-item residuals.
                if attention is None:
                    continue
                forward = block
            else:
                forward = _block(block.forward, block, _fitq_residual if fitq else residual_projection,
                                 native_routing=routing)
            replacements[("single_block", index)] = partial(_replace_block, forward, attention=attention)
        if replacements:
            options = dict(options, patches_replace={"dit": replacements})
            self.count("specialist_forwards")
        return executor(x, timestep, context, options, **kwargs)


def patch_moss_boost(model, *, clone=True, audit=None):
    diffusion = model.get_model_object("diffusion_model")
    if type(diffusion).__module__ != "comfy.ldm.moss_image.model":
        return model
    from comfy.ldm.moss_image import model as core
    from comfy.patcher_extension import WrappersMP

    if (type(diffusion) is not core.MOSSImage or model.model_dtype() != torch.bfloat16
            or model.get_wrappers(WrappersMP.DIFFUSION_MODEL, NATIVE_BOOST_KEY)
            or not _native_core(core) or not any(
                type(block) is core.Block and block.fused_qkv and "qkv" in block.proj
                and getattr(block.proj["qkv"], "quant_format", None) in ("int8_tensorwise", "fitq")
                for block in diffusion.layers)):
        return model
    boost = _MossBoost(model.load_device, audit if audit is not None else {})
    if not boost.advanced:
        return model
    # This instance belongs only to the native wrapper. Its attention callback
    # is passed in the local block options after the guards in native_forward.
    boost.active = True
    patched = model.clone() if clone else model
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, NATIVE_BOOST_KEY,
                                 partial(boost.native_forward, ref(model.model)))
    return patched


def remove_moss_boost(model):
    from comfy.patcher_extension import WrappersMP
    model.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, NATIVE_BOOST_KEY)
