# SPDX-License-Identifier: GPL-3.0-only
"""Inference accelerators shared by the RS samplers and ordinary ComfyUI samplers."""
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
import os
from threading import Lock

import torch

from .gate_patterns import _has_hooks, _has_method_override, _is_stock_linear

_KEY = "rs_universal"
_audit = ContextVar(_KEY + "_audit", default=None)
_live = ContextVar(_KEY, default=None)
_regions = ContextVar(_KEY + "_regions", default=None)
_frame = ContextVar(_KEY + "_frame", default=None)
_lock = Lock()
_missing = object()
_MIB = 1024**2


@contextmanager
def audit_universal_boost():
    counters = Counter()
    token = _audit.set(counters)
    try:
        yield counters
    finally:
        _audit.reset(token)


def count(key):
    counters = _audit.get()
    if counters is not None:
        counters[key] += 1


def current():
    return _live.get()


def regional_cache(tensor):
    # ROCm also reports is_cuda. Never expose the PyTorch-only scope to
    # callers expecting a CUDA stream, CUDA graphs or a driver module.
    cache = _regions.get()
    if cache is not None:
        return cache if tensor.device == cache.region_device else None
    return current() if tensor.is_cuda else None


def torch_regions_only(model):
    return (model.load_device.type != "cuda" or torch.version.hip is not None
            or not torch.cuda.is_available() or os.environ.get("RS_BOOST_TORCH_ONLY") == "1")


def _pause():
    try:
        from comfy.model_prefetch import pause_malloc_graph
    except ImportError:
        return nullcontext()
    return pause_malloc_graph()


def _bits(x):
    return x.view(torch.uint8)


def _precision():
    m = torch.backends.cuda.matmul
    return tuple(getattr(m, name, None) for name in (
        "allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction",
        "allow_fp16_reduced_precision_reduction_split_k", "allow_bf16_reduced_precision_reduction_split_k",
        "allow_fp16_accumulation"))


class Runtime:
    """One owner, one stream, one sampler invocation. Retain no tensors on the patcher."""
    def __init__(self, budget, stream, *, region_device=None):
        self.budget = budget
        self.stream = stream
        self.region_device = region_device
        self.reserved = 0
        self.masks = {}
        self.partitions = {}
        self.gather = None
        self.gather_checks = {}
        self.text = None
        self.projections = {}
        self.verified = set()
        self.snapshot_weights = False
        self.reference = None
        self.reference_keys = set()
        self.reference_layouts = {}
        self.joint_layouts = {}
        self.buffers = {}
        self.graphs = {}
        self.deferred = None

    def enable_projections(self, context):
        # Comfy's .data writes can bypass even a valid version counter. For short contexts the
        # weight snapshot costs more than a fresh projection. Avoid wrapping
        # hundreds of layers or synchronizing a prompt comparison in this case.
        if not self.snapshot_weights or context.shape[1] < 1024:
            return False
        if self.deferred is not None:
            stack, net, names = self.deferred
            self.deferred = None
            stack.enter_context(_install(self, net, names))
        return self.select(context)

    def groups(self, masks, grid, boxes, build):
        # One sample can visit several latent grids. Only reuse the original
        # partition, never the per-forward schedules or conditional weights.
        key = (masks, grid, boxes)
        if key in self.partitions:
            count("partition_hits")
            return self.partitions[key]
        with _pause() if self.region_device is None else nullcontext():
            groups = build()
        size = sum(g.nbytes for g in groups)
        if hasattr(groups, "cells"):
            size += sum(g.nbytes for _, g in groups.cells) + groups.background.nbytes
        if len(self.partitions) < 8 and self.reserved + size <= self.budget:
            self.partitions[key] = groups
            self.reserved += size
        return groups

    def mask(self, key, build):
        if key in self.masks:
            count("mask_hits")
            return self.masks[key]
        with _pause() if self.region_device is None else nullcontext():
            value = build()
        if len(self.masks) < 128 and self.reserved + value.nbytes <= self.budget:
            self.masks[key] = value
            self.reserved += value.nbytes
        return value

    def reference_mask(self, target, key, build):
        from weakref import ref
        if self.reference is None or self.reference() is not target:
            for prior in self.reference_keys:
                self.reserved -= self.masks.pop(prior).nbytes
            self.reference_keys.clear()
            self.reference = ref(target)
        key = ("reference", *key)
        value = self.mask(key, build)
        if key in self.masks:
            self.reference_keys.add(key)
        return value

    def join(self, role, parts):
        # Scratch buffers are consumed synchronously by SDPA on the same stream.
        # Never expose one to a caller, an extension, or the next sampling run.
        x = parts[0]
        if (self.region_device is not None or not x.is_cuda or x.device != self.stream.device
                or torch.cuda.current_stream(x.device) != self.stream
                or torch.cuda.is_current_stream_capturing() or not all(t.is_contiguous() for t in parts)):
            return torch.cat(parts, 1)
        shape = (x.shape[0], sum(t.shape[1] for t in parts), *x.shape[2:])
        key = (role, x.dtype, shape)
        out = self.buffers.get(key)
        if out is None:
            size = sum(t.nbytes for t in parts)
            if self.reserved + size > self.budget or len(self.buffers) >= 16:
                return torch.cat(parts, 1)
            with _pause():
                self.buffers[key] = out = x.new_empty(shape)
            self.reserved += size
        else:
            count("buffer_hits")
        return torch.cat(parts, 1, out=out)

    def _validate_weights(self):
        # Batch all byte comparisons into one host decision. A missing version
        # counter is never sufficient evidence that a weight is unchanged.
        checks = []
        verified = set()
        for layer, (weight, stamp, snapshot, _) in self.projections.items():
            if layer.weight is weight and weight.data_ptr() == stamp[1] and weight.device == snapshot.device:
                if weight.shape == stamp[2] and weight.is_contiguous() and weight.dtype == snapshot.dtype and not weight.is_neg():
                    checks.append((_bits(weight) == _bits(snapshot)).all())
                    verified.add(layer)
        if checks and torch.stack(checks).all().item():
            self.verified = verified
        elif checks:
            count("weight_changes")

    def select(self, x):
        # Compare once per complete diffusion call. A new allocation can contain
        # identical prompts and a reused allocation can contain a different prompt.
        self.verified.clear()
        if self.text is not None:
            signature, saved = self.text
            if signature == (x.device, x.dtype, x.shape, x.stride(), _precision()) and torch.equal(saved, _bits(x)):
                if self.snapshot_weights:
                    self._validate_weights()
                return True
            self.reserved -= saved.nbytes + sum(row[-1].nbytes + row[2].nbytes
                                               for row in self.projections.values())
            self.projections.clear()
            self.text = None
            count("context_changes")
        if self.reserved + x.nbytes > self.budget:
            return False
        with _pause():
            self.text = (x.device, x.dtype, x.shape, x.stride(), _precision()), _bits(x).clone()
        self.reserved += x.nbytes
        return True

    def project(self, layer, original, x):
        w = layer.weight
        if (layer.training or layer.bias is not None or type(w) not in (torch.Tensor, torch.nn.Parameter)
                or w.dtype != x.dtype or w.device != x.device or not w.is_contiguous() or w.is_neg()
                or _has_hooks(layer) or getattr(layer, "comfy_force_forward", False)
                or getattr(layer, "comfy_cast_weights", False) or getattr(layer, "weight_function", None)
                or getattr(layer, "bias_function", None) or getattr(layer, "weight_lowvram_function", None)
                or _has_method_override(layer, "forward_comfy_cast_weights")):
            return original(x)
        # copy_to_param can write through .data, without changing either
        # the pointer or _version. Require a byte comparison for both kinds.
        if not self.snapshot_weights or x.shape[1] < 1024:
            return original(x)
        prior = self.projections.get(layer)
        stamp = (None if w.is_inference() else w._version, w.data_ptr(), w.shape)
        if prior is not None:
            if (prior[0] is w and prior[1] == stamp and layer in self.verified):
                self.verified.discard(layer)
                if type(layer).__module__ == "comfy.ops":
                    import comfy.ops
                    comfy.ops.run_every_op()
                count("text_kv_hits")
                return prior[-1].clone()
            self.reserved -= prior[-1].nbytes + prior[2].nbytes
            del self.projections[layer]
        out = original(x)
        if (type(out) is torch.Tensor and out.is_contiguous() and out.dtype == x.dtype
                and self.reserved + w.nbytes + out.nbytes <= self.budget):
            with _pause():
                self.projections[layer] = (w, stamp, w.clone(), out.clone())
            self.reserved += w.nbytes + out.nbytes
            count("text_kv_stores")
        return out

    def close(self):
        self.verified.clear()
        self.projections.clear()
        self.text = None
        self.masks.clear()
        self.partitions.clear()
        self.gather_checks.clear()
        self.gather = None
        self.deferred = None
        self.graphs.clear()
        self.buffers.clear()
        self.reference_layouts.clear()
        self.joint_layouts.clear()
        self.reference_keys.clear()
        self.reference = None
        self.reserved = 0


def _projection_forward(runtime, layer, original):
    @wraps(original)
    def forward(*args, **kwargs):
        context = _frame.get()
        if (context is not None and len(args) == 1 and args[0] is context and not kwargs
                and _live.get() is runtime and torch.is_inference_mode_enabled()
                and not torch.is_autocast_enabled("cuda") and not torch.compiler.is_compiling()):
            return runtime.project(layer, original, context)
        return original(*args, **kwargs)
    return forward


@contextmanager
def _install(runtime, diffusion, names):
    restored = []
    try:
        with _lock:
            for name in names:
                try:
                    layer = diffusion.get_submodule(name)
                except AttributeError:
                    continue
                if (not _is_stock_linear(type(layer)) or not isinstance(layer, torch.nn.Linear)
                        or _has_method_override(layer, "forward") or layer._compiled_call_impl or _has_hooks(layer)):
                    continue
                previous = vars(layer).get("forward", _missing)
                layer.forward = forward = _projection_forward(runtime, layer, layer.forward)
                restored.append((layer, previous, forward))
        yield
    finally:
        with _lock:
            for layer, previous, forward in reversed(restored):
                if vars(layer).get("forward") is forward:
                    if previous is _missing:
                        del layer.forward
                    else:
                        layer.forward = previous


def _stock_routing(options):
    from .sdxl_engine import SDXLRouting
    for kind, patches in options.get("patches_replace", {}).items():
        if kind not in ("attn1", "attn2"):
            return False
        for patch in patches.values():
            owner = getattr(patch, "__self__", None)
            if type(owner) is not SDXLRouting or getattr(owner, "token_lora", None) or owner.reference:
                return False
            if patch.__func__ not in (SDXLRouting.cross, SDXLRouting.spatial):
                return False
    return all(name in (_KEY, "rs_multicharacter") for name in options.get("wrappers", {}).get("diffusion_model", {}))


def _diffusion(executor, *args, **kwargs):
    runtime = _live.get()
    context = args[2] if len(args) > 2 else kwargs.get("context")
    options = args[5] if len(args) > 5 else kwargs.get("transformer_options")
    if options is None:
        options = {}
    active = None
    if (_frame.get() is None and runtime is not None and isinstance(options, dict)
            and type(context) is torch.Tensor and context.is_cuda
            and context.ndim == 3 and context.dtype in (torch.float16, torch.bfloat16)
            and context.is_contiguous() and not context.is_neg() and context.numel()
            and not options.get("patches") and not options.get("optimized_attention_override")
            and _stock_routing(options)
            and not torch.cuda.is_current_stream_capturing() and not torch.compiler.is_compiling()
            and runtime.stream == torch.cuda.current_stream(context.device) and runtime.enable_projections(context)):
        active = context
    token = _frame.set(active)
    try:
        return executor(*args, **kwargs)
    finally:
        _frame.reset(token)


def _sample_groups(guider, options):
    # Only stock CFGGuider skips the negative batch at CFG 1. Custom prediction
    # wrappers may still use both groups. Budget for both when in doubt.
    groups = guider.conds
    if (getattr(guider, "cfg", None) == 1.0 and set(groups) == {"positive", "negative"}
            and len(groups["positive"]) == 1 and options.get("disable_cfg1_optimization", False) is False
            and not any(key in options for key in ("sampler_calc_cond_batch_function", "sampler_cfg_function",
                                                    "sampler_pre_cfg_function", "sampler_post_cfg_function",
                                                    "denoise_mask_function"))
            and not any(key in vars(guider) for key in ("outer_predict_noise", "predict_noise"))):
        from comfy.samplers import CFGGuider
        wrappers = options.get("transformer_options", {}).get("wrappers", {})
        if type(guider) is CFGGuider and not wrappers.get("predict_noise") and not wrappers.get("calc_cond_batch"):
            return (groups["positive"],)
    return groups.values()


class _Sample:
    def __init__(self, names, *, regions_only=False):
        self.names = tuple(names)
        self.regions_only = regions_only

    def __call__(self, executor, guider, sigmas, extra_args, callback, noise, *args, **kwargs):
        from comfy.patcher_extension import CallbacksMP

        def run():
            return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)
        if (not torch.is_inference_mode_enabled() or torch.compiler.is_compiling() or len(sigmas) < 3
                or (not self.regions_only and (not noise.is_cuda or torch.cuda.is_current_stream_capturing()))):
            return run()
        options = extra_args["model_options"]
        patcher = guider.model_patcher
        conditions = guider.conds.values()
        if (not callable(getattr(patcher, "get_free_memory", None))
                or "multigpu_clones" in options or options.get("context_handler") or options.get("model_function_wrapper")
                or getattr(patcher, "forced_hooks", None) or patcher.get_all_callbacks(CallbacksMP.ON_PREPARE_STATE)
                or patcher.get_all_callbacks(CallbacksMP.ON_APPLY_HOOKS)
                or any(c.get("control") or c.get("hooks") for group in conditions for c in group)):
            return run()
        conditions = _sample_groups(guider, options)
        shape = (noise.shape[0] * sum(map(len, conditions)), *noise.shape[1:])
        if len(shape) == 5:
            from .anima_cosmos import denoiser_shape
            shape = denoiser_shape(shape, options.get("transformer_options", {}))
        sizes = {}
        for group in conditions:
            for cond in group:
                for name, value in cond.get("model_conds", {}).items():
                    # A legacy or custom condition may lack shape metadata.
                    # Skip the cache rather than underestimate the CFG batch.
                    if not callable(getattr(value, "size", None)):
                        return run()
                    sizes.setdefault(name, []).append(value.size())
        try:
            required = guider.inner_model.memory_required(shape, cond_shapes=sizes)
        except TypeError:  # Older ComfyUI
            required = guider.inner_model.memory_required(shape)
        try:
            headroom = patcher.get_free_memory(noise.device) - 1.5 * required
        except (AttributeError, RuntimeError, TypeError, ValueError, AssertionError):
            if not self.regions_only:
                raise
            return run()
        budget = min(192 * _MIB, headroom - 512 * _MIB)
        if budget <= 0:
            count("low_memory")
            return run()
        if self.regions_only:
            runtime = Runtime(budget, None, region_device=noise.device)
            token = _live.set(None)
            region_token = _regions.set(runtime)
            try:
                count("torch_regions")
                return run()
            finally:
                _regions.reset(region_token)
                _live.reset(token)
                runtime.close()
        runtime = Runtime(budget, torch.cuda.current_stream(noise.device))
        net = guider.inner_model.diffusion_model
        token = _live.set(runtime)
        region_token = _regions.set(None)
        try:
            with ExitStack() as stack:
                if self.names and not any(_has_hooks(layer) for layer in net.modules()):
                    runtime.snapshot_weights = True
                    runtime.deferred = stack, net, self.names
                return run()
        finally:
            _regions.reset(region_token)
            _live.reset(token)
            runtime.close()


def has_upstream_boost(model):
    """The sampler switch adds acceleration. Existing MODEL nodes stay effective."""
    from comfy.patcher_extension import WrappersMP
    if model.model_options.get("rs_torch_regions"):
        return True
    from .anima_boost import BOOST_KEY
    from .generic_boost import _KEY as gate_key
    from .krea2_boost import NATIVE_BOOST_KEY as krea_key
    from .moss_generic import NATIVE_BOOST_KEY as moss_key
    return any(model.get_wrappers(WrappersMP.SAMPLER_SAMPLE, key) for key in (_KEY, gate_key)) or any(
        model.get_wrappers(WrappersMP.DIFFUSION_MODEL, key) for key in (BOOST_KEY, krea_key, moss_key))


def patch_universal_boost(model, *, clone=True, regional=False):
    from comfy.patcher_extension import WrappersMP
    if torch_regions_only(model):
        if regional and not model.get_wrappers(WrappersMP.SAMPLER_SAMPLE, _KEY):
            model = model.clone() if clone else model
            model.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, _KEY, _Sample((), regions_only=True))
        return model

    from .generic_boost import patch_generic_boost
    from .rope_geometry import build_geometry_forward

    diffusion = model.get_model_object("diffusion_model")
    names = [n for n, layer in diffusion.named_modules()
             if n.endswith((".attn2.to_k", ".attn2.to_v", ".cross_attn.to_k", ".cross_attn.to_v"))
             and isinstance(layer, torch.nn.Linear)]
    if type(diffusion).__module__ in ("comfy.ldm.anima.model", "comfy.ldm.moss_image.model", "comfy.ldm.krea2.model"):
        names = []
    if regional and names and model.get_wrappers(WrappersMP.DIFFUSION_MODEL, _KEY):
        # An upstream node runs before routing. Inspect the assembled caption
        # inside the RS wrapper, including the character slots.
        model = model.clone() if clone else model
        clone = False
        model.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, _KEY)
        model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, _KEY, _diffusion)
    if not model.get_wrappers(WrappersMP.SAMPLER_SAMPLE, _KEY) and (names or regional):
        model = model.clone() if clone else model
        clone = False
        model.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, _KEY, _Sample(names))
        if names:
            model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, _KEY, _diffusion)
    # The specialist owns its transformer blocks. The sample-local masks and
    # routing cache are independent of those object patches.
    if type(diffusion).__module__ in ("comfy.ldm.anima.model",) or (
            regional and type(diffusion).__module__ in ("comfy.ldm.moss_image.model", "comfy.ldm.krea2.model")):
        return model
    geometry = build_geometry_forward if hasattr(diffusion, "pe_embedder") else None
    return patch_generic_boost(model, clone=clone, geometry_factory=geometry)


class RSUniversalModelBoost:
    CATEGORY = "RS MultiCharacter"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    DESCRIPTION = ("Use shared inference optimizations and compatible model-specific kernels. "
                   "Connect MODEL before KSampler. Unsupported operations keep their native path.")

    @classmethod
    def INPUT_TYPES(cls):
        from .moss_mxfp8 import MODES
        return {"required": {"model": ("MODEL",)}, "optional": {
            "blackwell_lossy": (list(MODES), {"default": "off", "tooltip": "Experimental MOSS BF16 only. MXFP8 changes output. Full includes attention projections."})}}

    def patch(self, model, blackwell_lossy="off"):
        if blackwell_lossy != "off":
            from .moss_mxfp8 import patch
            return patch(model, blackwell_lossy)
        if torch_regions_only(model):
            # Keep the regional flag even if a Cosmos KSampler can also share
            # duplicate CFG rows with stock PyTorch operations.
            if model.model_options.get("rs_torch_regions"):
                return (model,)
            selected = model.clone()
            selected.model_options["rs_torch_regions"] = True
            if selected.load_device.type == "cuda" and torch.version.hip is None:
                from .anima_boost import patch_anima_boost
                patch_anima_boost(selected, clone=False)
            return (selected,)
        from .anima_boost import patch_anima_boost
        from .krea2_boost import patch_krea2_boost
        from .moss_generic import patch_moss_boost
        selected = patch_anima_boost(model)
        selected = patch_krea2_boost(selected, clone=selected is model)
        selected = patch_moss_boost(selected, clone=selected is model)
        return (patch_universal_boost(selected, clone=selected is model),)
