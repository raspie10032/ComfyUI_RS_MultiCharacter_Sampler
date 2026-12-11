# SPDX-License-Identifier: GPL-3.0-only
"""Use the MOSS ConvRot projection kernels in a plain ComfyUI sampling pass."""

from functools import partial
from types import SimpleNamespace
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
    return all(_source_signature(getattr(owner, name, None)) == signature for owner, name, signature in (
        (core.MOSSImage, "_forward", "b0a28bc84590a31394705fe1"),
        (getattr(core, "Block", None), "forward", "2d3a786a50cd45baf229679e"),
        (core, "attention", "3869ebb68db8786108253a98"),
        (core, "modulate", "6ac2fc4bbbc5a77925a1f5b4"),
        (core, "residual", "1374a57b8f71c50077202b25"),
        (core, "modulated_rms_norm", "d578bad877ffc7d91c8bc535"),
        (core, "gated_residual", "00fb5b06ca635df22d927711"),
    ))


def _compatible_block(block, block_class):
    from comfy import ops

    if not (_plain(block, block_class) and block.fused_qkv and block.num_heads == 24):
        return False
    if set(block.proj) != {"qkv", "o", "ffn_up_gate", "ffn_down"}:
        return False
    projections = tuple(block.proj.values())
    return (_native_linears(*projections) and all(_plain_linear(layer) for layer in projections)
            and all(type(norm) in (ops.manual_cast.RMSNorm, ops.disable_weight_init.RMSNorm)
                    and _plain(norm) and not norm.weight_function and not norm.bias_function
                    for norm in (block.norm1, block.norm2, block.q_norm, block.k_norm)))


def _replace_block(forward, args, _original):
    return {"img": forward(args["img"], args["mod"], args["pe"], args["transformer_options"])}


class _MossBoost(MossAttentionBoost):
    def native_forward(self, base_ref, executor, x, timestep, context, transformer_options=None, **kwargs):
        from comfy import model_management
        from comfy.ldm.moss_image import model as core

        base = base_ref()
        patcher = getattr(base, "current_patcher", None)
        model = executor.class_obj
        options = transformer_options or {}
        wrappers = options.get("wrappers", {})
        nn_modules = torch.nn.modules.module
        if (base is None or model is not base.diffusion_model or type(model) is not core.MOSSImage
                or patcher is None or type(x) is not torch.Tensor or x.device != self.device
                or x.dtype != torch.bfloat16 or x.ndim != 4 or x.shape[0] != 1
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

        try:
            from comfy_kitchen import registry
            from comfy_kitchen.exceptions import NoCapableBackendError
        except ImportError:
            return executor(x, timestep, context, transformer_options, **kwargs)
        try:
            cuda_ops = all(registry.get_capable_backend(op) == "cuda"
                           for op in ("rms_adaln", "rms_rope_split_half", "int8_linear"))
        except (AttributeError, NoCapableBackendError):
            cuda_ops = False
        if not cuda_ops:
            return executor(x, timestep, context, transformer_options, **kwargs)

        # ComfyUI applies these replacements to this invocation only. The shared
        # module's forwards and the checkpoint's preferred attention stay intact.
        routing = SimpleNamespace(moss_boost=self, state=None)
        replacements = {}
        for index, block in enumerate(model.layers):
            if _compatible_block(block, core.Block):
                forward = _block(block.forward, block, residual_projection, native_routing=routing)
                replacements[("single_block", index)] = partial(_replace_block, forward)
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
                and getattr(block.proj["qkv"], "quant_format", None) == "int8_tensorwise"
                for block in diffusion.layers)):
        return model
    boost = _MossBoost(model.load_device, audit if audit is not None else {})
    if not boost.advanced:
        return model
    patched = model.clone() if clone else model
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, NATIVE_BOOST_KEY,
                                 partial(boost.native_forward, ref(model.model)))
    return patched


def remove_moss_boost(model):
    from comfy.patcher_extension import WrappersMP
    model.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, NATIVE_BOOST_KEY)
