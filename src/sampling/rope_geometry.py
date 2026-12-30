# SPDX-License-Identifier: GPL-3.0-only
"""Reuse native positional embeddings within one sampler call."""
from collections import OrderedDict
from functools import wraps
from types import MethodType
import math
import sys

import torch

from .gate_patterns import _has_hooks
from .krea2_boost import _source_signature


_MAX_BYTES = 32 * 1024**2
_MAX_LAYOUTS = 3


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

    # FLUX.3 alternates text, optional references, and joint positions each
    # step. Keep at most one verified ID snapshot per layout.
    entries = OrderedDict()
    reserved = 0

    @wraps(original)
    def cached(*args, **kwargs):
        nonlocal reserved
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
        if stream is None or ids.nbytes + ids.shape[0] * ids.shape[1] * sum(axes) * 8 > _MAX_BYTES:
            return original(ids)
        key = (ids.shape, ids.stride(), ids.device, stream, tuple(axes), type(theta), theta)
        if key in entries:
            saved_ids, embedding = entries[key]
            if torch.equal(ids.view(torch.int32), saved_ids):
                entries.move_to_end(key)
                if audit is not None:
                    audit()
                try:
                    return embedding.clone()
                except torch.cuda.OutOfMemoryError:
                    # Hand over the private copy. Nothing in the cache may
                    # observe mutations made by the caller after this point.
                    entries.clear()
                    reserved = 0
                    return embedding
            reserved -= saved_ids.nbytes + embedding.nbytes
            del entries[key], saved_ids, embedding
        out = original(ids)
        size = ids.nbytes + out.nbytes
        if size > _MAX_BYTES:
            return out
        while entries and (len(entries) >= _MAX_LAYOUTS or reserved + size > _MAX_BYTES):
            _, (saved_ids, embedding) = entries.popitem(last=False)
            reserved -= saved_ids.nbytes + embedding.nbytes
            del saved_ids, embedding
        try:
            entries[key] = ids.view(torch.int32).clone(), out.clone()
        except torch.cuda.OutOfMemoryError:
            entries.clear()
            reserved = 0
        else:
            reserved += size
        return out

    return cached
