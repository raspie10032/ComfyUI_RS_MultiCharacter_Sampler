# SPDX-License-Identifier: GPL-3.0-only
"""Local, static ComfyUI model patcher for RS v1 checkpoints."""

from dataclasses import fields
from functools import partial, wraps
from math import prod
import sys
from weakref import ref, proxy, WeakMethod

import torch

from comfy import model_detection, model_management as mm, ops, utils
from comfy.model_patcher import ModelPatcher
from comfy.quant_ops import QuantizedTensor

from .archive import Archive
from .codec import INTEGER_CODECS
from .pack import INTEGER_BITS
from .stream import Stream


class InferenceOnlyPatcher(ModelPatcher):
    # A regular patcher would silently apply just the subset of LoRA keys
    # still present outside the streaming groups. Never export that subset.
    def add_patches(self, *args, **kwargs):
        raise RuntimeError("RS packed models do not support weight patches. Merge them before packing.")

    add_hook_patches = add_patches

    def get_key_patches(self, *args, **kwargs):
        raise RuntimeError("RS packed models cannot be used as merge sources. Merge before packing.")

    def add_weight_wrapper(self, *args, **kwargs):
        raise RuntimeError("RS packed models do not support weight wrappers.")

    def set_injections(self, key, injections):
        if key == "bypass_lora":
            raise RuntimeError("RS packed models do not support bypass LoRA. Merge before packing.")
        return super().set_injections(key, injections)

    def model_state_dict_for_saving(self, *args, **kwargs):
        raise RuntimeError("RS packed models cannot be saved as ordinary diffusion models.")


class PackedModelPatcher(InferenceOnlyPatcher):
    def pre_run(self):
        super().pre_run()
        stream = self.model.rs_stream
        stream.krea_boost = _boost_context(self) if stream.pipeline else None

    # Lifecycle callbacks registered with add_callback would also be copied
    # into transformer_options and incorrectly signal a modified forward.
    def detach(self, unpatch_all=True):
        try:
            return super().detach(unpatch_all)
        finally:
            stream = self.model.rs_stream
            stream.krea_boost = None
            # load_models_gpu also detaches the very same patcher before
            # reattaching it. No ordinary weights move on this soft detach.
            if unpatch_all:
                stream.close(keep_host=False)
            elif stream.pipeline:
                stream.finish()
            else:
                stream.close(keep_host=True)

    def cleanup(self):
        try:
            super().cleanup()
        finally:
            self.model.rs_stream.krea_boost = None
            self.model.rs_stream.finish()

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        # The stream's payload isn't part of module_size. Drop it before
        # allowing Comfy to evict the regular parameters on memory pressure.
        if memory_to_free <= 0 and not force_patch_weights:
            return 0
        stream = self.model.rs_stream
        if stream.pipeline and stream.archive.codec in INTEGER_CODECS and not force_patch_weights:
            freed = stream.trim_device(memory_to_free)
        else:
            freed = stream.device_bytes()
            stream.close(keep_host=True)
        if freed >= memory_to_free and not force_patch_weights:
            return freed
        return freed + super().partially_unload(device_to, max(0, memory_to_free - freed), force_patch_weights)


def _boost_context(patcher):
    """Use only an explicitly selected, already installed native Krea wrapper."""
    from comfy.patcher_extension import WrappersMP
    items = patcher.get_wrappers(WrappersMP.DIFFUSION_MODEL, "rs_krea2_model_boost")
    if len(items) != 1 or not isinstance(items[0], partial):
        return None
    wrapper = items[0]
    owner = getattr(wrapper.func, "__self__", None)
    api = sys.modules.get(type(owner).__module__)
    if (owner is None or getattr(api, "KreaBoost", None) is not type(owner)
            or getattr(wrapper.func, "__func__", None) is not getattr(type(owner), "native_forward", None)
            or not hasattr(api, "_ACTIVE") or not hasattr(owner, "_attention") or not hasattr(owner, "_ffn")
            or len(wrapper.args) != 1 or not isinstance(wrapper.args[0], ref)
            or wrapper.args[0]() is not patcher.model):
        return None
    return api._ACTIVE, owner


def _krea_forward(module, stream, method, projections):
    # The outer packed forward owns weight lifetime. Run the optional kernels
    # inside it, never replace it or change the dispatch of other models.
    original = module.forward
    expected = type(module)
    name = "Attention" if method == "_attention" else "SwiGLU"
    if (expected.__module__ != "comfy.ldm.krea2.model" or expected.__name__ != name
            or "forward" in vars(module)):
        return
    layers = tuple(getattr(module, key) for key in projections)
    signatures = tuple(type(layer).forward for layer in layers)

    @wraps(original)
    def dispatch(x, *args, **kwargs):
        ctx = stream.krea_boost
        if ctx is not None and x.dtype == torch.bfloat16:
            active, owner = ctx
            if (active.get() is owner and getattr(owner.core, name, None) is expected
                    and not module.training and not module._forward_hooks and not module._forward_pre_hooks
                    and not getattr(module, "_compiled_call_impl", None)
                    and all(getattr(module, key) is layer and type(layer).forward is forward
                            and not layer.training and not layer._forward_hooks and not layer._forward_pre_hooks
                            and not getattr(layer, "_compiled_call_impl", None)
                            and not ("forward_comfy_cast_weights" in vars(layer) or "_forward" in vars(layer))
                            and vars(layer).get("forward") is bound
                            for key, layer, forward, bound in zip(projections, layers, signatures, bindings))):
                return getattr(owner, method)(module, original, x, *args, **kwargs)
        return original(x, *args, **kwargs)

    bindings = tuple(vars(layer).get("forward") for layer in layers)
    module.forward = dispatch


class _IntegerParams(torch.nn.ParameterDict):
    """Let Comfy manage grouped scales independently of ephemeral weight views."""

    def __init__(self, params, scale_view=None):
        tensors, fixed = {}, {}
        for field in fields(params):
            if scale_view is not None and field.name == "scale":
                continue
            value = getattr(params, field.name)
            if isinstance(value, torch.Tensor):
                tensors[field.name] = torch.nn.Parameter(value, requires_grad=False)
            else:
                fixed[field.name] = value
        super().__init__(tensors)
        self._scale_view = scale_view
        self._factory = partial(type(params), **fixed)

    def bind(self, flat):
        # The patcher may have evicted only some of these modules. Never
        # retain a separate GPU copy outside the memory accounting.
        params = {name: value.to(flat.device) for name, value in self.items()}
        if self._scale_view is not None:
            start, shape = self._scale_view
            params["scale"] = flat.narrow(0, start, prod(shape)).view(torch.float8_e4m3fn).view(shape)
        return self._factory(**params)


def _bind(module, specs, stream, index):
    original = module.forward
    # The wrapper lives on the module. A strong reference to its own bound
    # method or weight holder would retain CUDA packets until cyclic GC.
    if getattr(original, "__self__", None) is module:
        method = WeakMethod(original)
        original = lambda *a, **kw: method()(*a, **kw)
    specs = [(proxy(layer) if layer is module else layer, *rest) for layer, *rest in specs]

    @wraps(original)
    def run(*args, **kwargs):
        x = args[0] if args else kwargs.get("x", kwargs.get("x_B_T_H_W_D"))
        if not isinstance(x, torch.Tensor):
            raise RuntimeError("Expected a tensor input to the packed module")
        if torch.is_grad_enabled():
            raise RuntimeError("RS packed models are inference-only")
        with stream.use(index, x.device) as flat:
            try:
                for layer, shape, start, count, quant in specs:
                    data = flat.narrow(0, start, count).view(shape)
                    if quant is not None:
                        layout, params = quant
                        bound = params.bind(flat) if isinstance(params, _IntegerParams) else params.to_device(x.device)
                        data = QuantizedTensor(data, layout, bound)
                    # Parameter(QuantizedTensor) clones all scales on detach.
                    # Integer views are inference-only and already detached.
                    layer.weight = (data if quant is not None and isinstance(quant[1], _IntegerParams)
                                    else torch.nn.Parameter(data, requires_grad=False))
                return original(*args, **kwargs)
            finally:
                for layer, *_ in specs:
                    layer.weight = None

    module.forward = run


def _attach(diffusion, stream, prefix):
    archive = stream.archive
    if archive.codec in INTEGER_CODECS:
        diffusion.rs_quant_params = torch.nn.ModuleList()
    krea = (stream.pipeline and archive.dtype == torch.bfloat16
            and type(diffusion).__module__ == "comfy.ldm.krea2.model")
    if krea:
        for block in diffusion.blocks:
            _krea_forward(block.attn, stream, "_attention", ("wq", "wk", "wv", "gate", "wo"))
    for i, block in enumerate(archive.blocks):
        module = diffusion.get_submodule(block["name"])
        specs = []
        offset = 0
        scale_offset = block.get("weight_bytes", 0)
        for key in block["members"]:
            if key.endswith(".weight_s_rel"):
                continue  # Its view is bound with the corresponding weight below.
            name = key.removeprefix(prefix).removesuffix(".weight")
            layer = diffusion.get_submodule(name)
            shape = tuple(archive.selected[key]["shape"])
            logical = (layer.out_features, layer.in_features)
            weight = layer.weight
            if weight is None or weight.shape != logical:
                raise ValueError(f"Unexpected dimensions for {key}")
            quant = None
            if archive.codec in INTEGER_CODECS:
                bits = INTEGER_BITS.get(getattr(layer, "quant_format", None))
                if (not isinstance(weight, QuantizedTensor) or not bits or
                        shape[0] != logical[0] or shape[1] * 8 != logical[1] * bits):
                    raise ValueError(f"Incorrect integer packing for {key}")
                scale_view = None
                if archive.codec == "int8-scales4":
                    scale_key = key.removesuffix(".weight") + ".weight_s_rel"
                    scale_shape = tuple(archive.selected[scale_key]["shape"])
                    scale = weight._params.scale
                    if (layer.quant_format not in ("asym_w4a8_int8", "w6a8_int8")
                            or scale.shape != scale_shape or scale.dtype != torch.float8_e4m3fn):
                        raise ValueError(f"Incorrect packed group scale for {key}")
                    scale_view = scale_offset, scale_shape
                    scale_offset += prod(scale_shape)
                params = _IntegerParams(weight._params, scale_view)
                diffusion.rs_quant_params.append(params)
                quant = weight._layout_cls, params
                weight = weight._qdata
            elif archive.codec == "fp8-pairs":
                if not isinstance(weight, QuantizedTensor) or layer.quant_format != "float8_e4m3fn":
                    raise ValueError(f"Expected scaled FP8 weights for {key}")
                quant = weight._layout_cls, weight._params
                weight = weight._qdata
            if weight.shape != shape or weight.dtype != archive.dtype or weight.stride() != (0, 0):
                raise ValueError(f"Incorrect packed weight placeholder for {key}")
            if archive.codec in INTEGER_CODECS:
                del layer.weight  # Remove the Parameter registration for transient integer views.
            layer.weight = None
            count = prod(shape)
            specs.append((layer, shape, offset, count, quant))
            offset += count
        if archive.codec == "int8-scales4" and (offset != block["weight_bytes"] or scale_offset != block["nwords"]):
            raise ValueError(f"Invalid integer group bounds for {block['name']}")
        _bind(module, specs, stream, i)
    if krea:
        for block in diffusion.blocks:
            _krea_forward(block.mlp, stream, "_ffn", ("gate", "up", "down"))


def _deferred_ops(config):
    # Even uninitialized CPU Linear allocations count against commit on
    # some platforms. assign=True below replaces every meta parameter.
    base = ops.pick_operations(config.unet_config["dtype"], config.manual_cast_dtype, model_config=config)

    class Deferred(base):
        class Linear(base.Linear):
            def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
                super().__init__(in_features, out_features, bias=bias, device="meta", dtype=dtype)

            def _load_from_state_dict(self, *args, **kwargs):
                # Comfy's AIMDO lazy initializer skips registering weight/bias
                # for the default loader. Keep meta shapes and target dtypes
                # available for the assign=True conversion below.
                return super()._load_from_state_dict(*args, **kwargs)

    return Deferred


def _reserve_memory(model, extra):
    # ComfyUI keeps weak references to the model and expects prompt release.
    ordinary = model.memory_required
    if getattr(ordinary, "__self__", None) is model:
        bound = WeakMethod(ordinary)
        ordinary = lambda *a, **kw: bound()(*a, **kw)

    def required(*args, **kwargs):
        return ordinary(*args, **kwargs) + extra()

    model.memory_required = required


def _load(archive, device):
    state, metadata = utils.convert_old_quants(archive.state(), "", metadata=archive.metadata)
    prefix = model_detection.unet_prefix_from_state_dict(state)
    if not all(key.startswith(prefix) for key in archive.selected):
        prefix = ""
    if prefix:
        state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        # convert_old_quants already materialized the prefixed .comfy_quant
        # tensors. Replaying prefixed metadata would add stale keys back.
        if "_quantization_metadata" in (metadata or {}):
            import json
            quant = json.loads(metadata["_quantization_metadata"])
            quant["layers"] = {k.removeprefix(prefix): v for k, v in quant["layers"].items()}
            metadata = {**metadata, "_quantization_metadata": json.dumps(quant)}
        state, metadata = utils.convert_old_quants(state, "", metadata=metadata)
    config = model_detection.model_config_from_unet(state, "", metadata=metadata)
    if not config or config.unet_config.get("image_model") not in ("anima", "moss_image", "krea2", "minimax_h3_image"):
        raise ValueError("Expected Anima, MOSS Image, Krea 2 or MiniMax H3 Image")
    quantized = config.quant_config is not None
    if quantized != (archive.codec == "fp8-pairs" or archive.codec in INTEGER_CODECS):
        raise ValueError("Unsupported mixed quantization in packed model")
    supported = config.supported_inference_dtypes
    dtype = mm.unet_dtype(model_params=utils.calculate_parameters(state), supported_dtypes=supported,
                          weight_dtype=None if quantized else utils.weight_dtype(state))
    if not quantized and dtype != archive.dtype:
        raise ValueError(f"ComfyUI selected {dtype}, but this packed model requires {archive.dtype}")
    manual = mm.unet_manual_cast(None if quantized else dtype, device, supported)
    config.set_inference_dtype(dtype, manual, device=device)
    if not quantized:
        config.custom_operations = _deferred_ops(config)
    model = config.get_model(state, "")
    diffusion = model.diffusion_model
    state = config.process_unet_state_dict(state)
    # Match the ordinary static loader's copy into each destination dtype,
    # including e.g. Krea's non-streamed float32 normalization parameters.
    for key, param in (*diffusion.named_parameters(), *diffusion.named_buffers()):
        if key in state and state[key].dtype != param.dtype:
            if prefix + key in archive.selected:
                raise ValueError(f"Cannot cast packed placeholder for {key} to {param.dtype}")
            state[key] = state[key].to(dtype=param.dtype)
    missing, unexpected = diffusion.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"Packed state mismatch, missing {missing[:5]}, unexpected {unexpected[:5]}")
    if any(p.is_meta for p in diffusion.parameters()):
        raise ValueError("Uninitialized parameter in packed model")
    return model, prefix


def load_packed(path, slots=2, host_cache_mb=0, resident_mb=0, packed_gpu_mb=0, pipeline=False,
                native_integer=False, adaptive=False, *, native_bf16=False, disable_dynamic=True):
    """Build an independent, inference-only model. Never patch global ComfyUI methods."""
    if native_bf16 and (native_integer or adaptive):
        raise ValueError("native_bf16 cannot be combined with native_integer or adaptive")
    device = mm.get_torch_device()
    if device.type != "cuda" or torch.version.hip:
        raise RuntimeError("RS packed streaming requires NVIDIA CUDA and Triton")
    if native_bf16:
        from .native_archive import NativeBF16Archive
        archive = NativeBF16Archive(path)
    elif native_integer:
        from .native_archive import NativeIntegerArchive
        archive = NativeIntegerArchive(path)
    else:
        archive = Archive(path)
    stream = Stream(archive, slots, host_cache_mb, resident_mb, packed_gpu_mb,
                    pipeline=pipeline, adaptive=adaptive)
    model, prefix = _load(archive, device)
    _attach(model.diffusion_model, stream, prefix)
    model.rs_stream = stream
    _reserve_memory(model, stream.remaining_device_bytes)
    patcher = PackedModelPatcher(model, load_device=device, offload_device=torch.device("cpu"))
    factory = partial(load_packed, native_bf16=True) if native_bf16 else load_packed
    patcher.cached_patcher_init = (factory, (path, slots, host_cache_mb, resident_mb, packed_gpu_mb,
                                             pipeline, native_integer, adaptive))
    return patcher
