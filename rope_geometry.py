# SPDX-License-Identifier: GPL-3.0-only
"""Reuse one native positional embedding inside a single sampler call."""
from functools import wraps
from types import MethodType
import math
import sys

import torch

from .gate_patterns import _has_hooks
from .krea2_boost import _source_signature


def _stream(ids):
    if ids.device.type != "cuda":
        return None
    with torch.cuda.device(ids.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        return torch.cuda.current_stream(ids.device)


def build_geometry_forward(module, original=None, audit=None):
    """Return a local cache for the unchanged native Flux EmbedND implementation."""
    if type(module).__name__ != "EmbedND":
        return None
    layers = sys.modules.get("comfy.ldm.flux.layers")
    rope_math = sys.modules.get("comfy.ldm.flux.math")
    if type(module) is not getattr(layers, "EmbedND", None) or rope_math is None:
        return None
    original = module.forward if original is None else original
    forward = type(module).forward
    rope = getattr(layers, "rope", None)
    if (not isinstance(original, MethodType) or original.__self__ is not module
            or original.__func__ is not forward or rope is not getattr(rope_math, "rope", None)
            or hasattr(forward, "__wrapped__") or hasattr(rope, "__wrapped__")
            or _source_signature(forward) != "5422c938d8fdb74e472db02f"
            or _source_signature(rope) != "d17b892cb8bee082deea2d63"):
        return None

    entry = None

    @wraps(original)
    def cached(*args, **kwargs):
        nonlocal entry
        if len(args) != 1 or kwargs:
            return original(*args, **kwargs)
        ids = args[0]
        if (type(ids) is not torch.Tensor or ids.ndim != 3 or ids.dtype is not torch.float32
                or ids.layout != torch.strided or not ids.is_contiguous() or ids.is_neg()
                or not torch.is_inference_mode_enabled() or torch.compiler.is_compiling()
                or torch.is_autocast_enabled("cuda") or module.training or _has_hooks(module)
                or module._compiled_call_impl or type(module).forward is not forward
                or layers.rope is not rope or rope_math.rope is not rope):
            return original(ids)
        axes = module.axes_dim
        theta = module.theta
        if (type(axes) not in (tuple, list) or len(axes) != ids.shape[-1]
                or any(type(n) is not int or n <= 0 or n % 2 for n in axes)
                or type(theta) not in (int, float) or theta <= 0 or not math.isfinite(theta)):
            return original(ids)
        stream = _stream(ids)
        if stream is None or ids.shape[0] * ids.shape[1] * sum(axes) * 8 > 32 * 1024**2:
            return original(ids)
        key = (ids.shape, ids.stride(), ids.device, stream, tuple(axes), type(theta), theta)
        if entry is not None:
            saved_key, saved_ids, embedding = entry
            if key == saved_key and torch.equal(ids.view(torch.int32), saved_ids):
                if audit is not None:
                    audit()
                return embedding.clone()
        out = original(ids)
        entry = key, ids.view(torch.int32).clone(), out.clone()
        return out

    return cached

