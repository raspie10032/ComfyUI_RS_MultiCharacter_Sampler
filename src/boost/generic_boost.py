# SPDX-License-Identifier: GPL-3.0-only
"""Select pointwise fusion by the module's computation, independent of the denoiser family."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
from threading import Lock
from types import MethodType
import logging

import torch
from torch.nn import functional as F

from .anima_boost_cuda import supports_bundled_cuda_platform
from .flux3_pair import build_pair
from .gate_patterns import build_gate_forward, kernel_errors
from .minimax_image_boost import build_image_forward, compatible_block
from .moss_situ import MossSiTU, build_moss_situ_forward
from .zimage_boost import ZImagePointwise, build_zimage_forward
from .gated_residual import GatedResidual, build_residual_forward

log = logging.getLogger(__name__)
_KEY = "rs_generic_gate"
_audit = ContextVar(_KEY + "_audit", default=None)
_active = ContextVar(_KEY, default=None)
_patch_lock = Lock()
_missing = object()


@contextmanager
def audit_generic_boost():
    counts = Counter()
    token = _audit.set(counts)
    try:
        yield counts
    finally:
        _audit.reset(token)


def _native(value, gate, activation):
    if activation == "gelu":
        return value * F.gelu(gate)
    return F.silu(gate) * value


def _count(operation):
    audit = _audit.get()
    if audit is not None:
        audit[operation] += 1


def _geometry_hit():
    _count("position_cache_hit")


@lru_cache(maxsize=16)
def _table(device, dtype, activation):
    codes = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16).view(dtype)
    op = F.gelu if activation == "gelu" else F.silu
    table = op(codes)
    stream = torch.cuda.current_stream(device)
    ready = torch.cuda.Event()
    ready.record(stream)
    return table, stream, ready


def _row_stride(tensor):
    # A chunk of a packed projection is dense within a row, with a gap between rows.
    if tensor.ndim < 2 or tensor.stride(-1) != 1:
        return None
    stride = tensor.stride(-2)
    if stride < tensor.size(-1):
        return None
    expected = stride
    for size, actual in zip(reversed(tensor.shape[:-1]), reversed(tensor.stride()[:-1])):
        if size > 1 and actual != expected:
            return None
        expected *= size
    return stride


class _GateProduct:
    def __init__(self):
        self.verified = {}

    def __call__(self, value, gate, activation):
        if (type(value) is not torch.Tensor or type(gate) is not torch.Tensor
                or torch.compiler.is_compiling() or not torch.is_inference_mode_enabled() or not value.is_cuda
                or torch.is_autocast_enabled("cuda") or value.device != gate.device
                or value.dtype not in (torch.float16, torch.bfloat16) or gate.dtype != value.dtype
                or value.layout != torch.strided or gate.layout != torch.strided
                or value.shape != gate.shape or value.numel() < (262144 if activation == "gelu" else 2097152)
                or value.is_neg() or gate.is_neg() or value.is_conj() or gate.is_conj()):
            return _native(value, gate, activation)
        vs, gs = _row_stride(value), _row_stride(gate)
        if vs is None or gs is None or value.numel() > 2**31 - 1:
            return _native(value, gate, activation)
        with torch.cuda.device(value.device):
            if torch.cuda.is_current_stream_capturing():
                return _native(value, gate, activation)
            key = (value.device, value.dtype, activation, value.shape, vs, gs)
            checked = self.verified.get(key)
            if checked is False:
                return _native(value, gate, activation)
            try:
                from .gate_cuda import launch
                lookup, origin, ready = _table(value.device, value.dtype, activation)
                stream = torch.cuda.current_stream(value.device)
                if origin != stream:
                    stream.wait_event(ready)
                    lookup.record_stream(stream)
                out = torch.empty_like(value, memory_format=torch.contiguous_format)
                launch(value, gate, lookup, out, value.size(-1), vs, gs, activation)
                if checked is None:
                    expected = _native(value, gate, activation)
                    self.verified[key] = torch.equal(expected.view(torch.int16), out.view(torch.int16))
                    if not self.verified[key]:
                        log.warning("RS Model Boost used native %s after a bit mismatch for %s", activation, key)
                        return expected
                audit = _audit.get()
                if audit is not None:
                    audit[activation] += 1
                return out
            except torch.cuda.OutOfMemoryError:
                raise
            except kernel_errors() as error:
                self.verified[key] = False
                log.warning("RS Model Boost used native %s for %s (%s)", activation, key, error)
        return _native(value, gate, activation)


def _scoped_forward(token, accelerated, original):
    @wraps(original)
    def forward(*args, **kwargs):
        target = accelerated if _active.get() is token else original
        return target(*args, **kwargs)
    return forward


def _build_forward(module, original, product, residual=None, moss_situ=None, zimage=None):
    return (build_gate_forward(module, product, original=original)
            or build_residual_forward(module, residual, original=original)
            or build_moss_situ_forward(module, moss_situ, original=original)
            or build_zimage_forward(module, original=original, product=product, pointwise=zimage))


class _GateScope:
    def __init__(self, names, geometry_factory=None):
        self.names = tuple(names)
        self.product = _GateProduct()
        self.moss_situ = MossSiTU(_count)
        self.zimage = ZImagePointwise(_count)
        self.residual = GatedResidual(audit=_count)
        self.geometry_factory = geometry_factory

    def __call__(self, executor, guider, *args, **kwargs):
        diffusion = getattr(getattr(guider, "inner_model", None), "diffusion_model", None)
        if diffusion is None or not torch.is_inference_mode_enabled() or torch.compiler.is_compiling():
            return executor(guider, *args, **kwargs)
        # Object patches (including parent replacements) have already been applied.
        # Bind to the actual loaded modules for this sample and restore those same objects.
        installed = []
        token = object()
        checked = {}
        saved = _active.set(token)
        try:
            with _patch_lock:
                for name in self.names:
                    try:
                        module = diffusion.get_submodule(name)
                    except AttributeError:
                        continue
                    accelerated = _build_forward(module, module.forward, self.product, self.residual,
                                                 self.moss_situ, self.zimage)
                    if accelerated is None:
                        accelerated = build_pair(module, module.forward, checked, _count)
                    if accelerated is None and type(module).__module__ == "comfy.ldm.minimax.model":
                        accelerated = build_image_forward(diffusion, module, module.forward, checked, _count)
                    if accelerated is None and self.geometry_factory is not None:
                        accelerated = self.geometry_factory(module, audit=_geometry_hit)
                    if accelerated is None:
                        continue
                    prior = vars(module).get("forward", _missing)
                    forward = _scoped_forward(token, accelerated, module.forward)
                    module.forward = forward
                    installed.append((module, prior, forward))
            return executor(guider, *args, **kwargs)
        finally:
            with _patch_lock:
                for module, prior, forward in reversed(installed):
                    if vars(module).get("forward") is forward:
                        if prior is _missing:
                            del module.forward
                        else:
                            module.forward = prior
            _active.reset(saved)


def remove_generic_boost(model):
    from comfy.patcher_extension import WrappersMP
    from .krea2_boost import remove_krea2_boost
    from .moss_generic import remove_moss_boost
    model.remove_wrappers_with_key(WrappersMP.SAMPLER_SAMPLE, _KEY)
    remove_krea2_boost(model)
    remove_moss_boost(model)


def patch_generic_boost(model, *, clone=True, geometry_factory=None):
    device = model.load_device
    if (device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available()
            or not supports_bundled_cuda_platform() or torch.cuda.get_device_capability(device)[0] < 8):
        return model
    from comfy.patcher_extension import WrappersMP
    from .krea2_boost import NATIVE_BOOST_KEY
    if model.get_wrappers(WrappersMP.SAMPLER_SAMPLE, _KEY):
        return model
    diffusion = model.get_model_object("diffusion_model")
    specialist = model.get_wrappers(WrappersMP.DIFFUSION_MODEL, NATIVE_BOOST_KEY)
    if specialist and geometry_factory is None:
        return model
    names = []
    for name, module in diffusion.named_modules():
        # Discovery may run while a sibling clone has its forward installed. The scope
        # rechecks the effective implementation, fresh weights and hooks at execution.
        original = MethodType(type(module).forward, module)
        if type(module).__module__ == "comfy.ldm.flux3.model" and type(module).__name__ == "Block":
            names.append(name)
        elif type(module).__module__ == "comfy.ldm.minimax.model" and compatible_block(diffusion, module, original):
            names.append(name)
        elif geometry_factory is not None and geometry_factory(module, original=original) is not None:
            names.append(name)
        elif not specialist and _build_forward(module, original, _native) is not None:
            names.append(name)
    if not names:
        return model
    patched = model.clone() if clone else model
    patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, _KEY, _GateScope(names, geometry_factory))
    return patched


from .universal_boost import RSUniversalModelBoost


class RSModelBoost(RSUniversalModelBoost):
    """Compatibility entry point for existing RS Model Boost graphs."""
