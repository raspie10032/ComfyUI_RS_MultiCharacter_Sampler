# SPDX-License-Identifier: GPL-3.0-only
"""Fuse native MiniMax H3 modulation spans without replacing quantized linears."""

from functools import wraps
from types import FunctionType
import logging
import sys

import torch

from .gate_patterns import _has_hooks, _is_native_binding, kernel_errors
from .krea2_boost import _source_signature

log = logging.getLogger(__name__)


def _split(segments, rows):
    # Vision tokens in the text, reference spans and keyframes can each
    # introduce new boundaries. Per-token timestep masks stay native.
    if (type(segments) is not list or not 2 <= len(segments) <= 16
            or any(type(s) is not tuple or len(s) != 3 or any(type(v) is not int for v in s)
                   for s in segments)):
        return None
    if (segments[0][0] != 0 or segments[-1][1] != rows
            or any(a >= b or row < 0 or (i and segments[i-1][1] != a)
                   for i, (a, b, row) in enumerate(segments))):
        return None
    if len(segments) == 2:
        return segments[0][1] if (segments[0][2], segments[1][2]) == (1, 0) else None
    # Timestep index * 3 + modality (text 1, visual 0, audio 2).
    ids = tuple(s[2] for s in segments)
    if (ids[-1] % 3 != 0 or ids[0] != ids[-1] + 1 or ids[-2] % 3 != 2
            or any(row % 3 != 0 and row != ids[0] for row in ids[:-2])):
        return None
    return tuple(s[1] for s in segments[:-1]), ids


def _vector(v, h):
    return (type(v) is torch.Tensor and v.dtype in (torch.float32, torch.bfloat16)
            and v.device == h.device and v.layout == torch.strided and not v.is_neg()
            and v.shape in ((3, 5376), (6, 5376), (9, 5376)) and v.stride() == (32256, 1))


def _apply(h, vector, other, segments, native, checked, audit, *, gate=False):
    if (type(h) is not torch.Tensor or not h.is_cuda or not h.is_inference()
            or h.dtype != torch.bfloat16 or h.layout != torch.strided or h.ndim != 2
            or not h.is_contiguous() or h.is_neg() or h.size(1) != 5376 or h.numel() >= 2**31
            or not _vector(vector, h)):
        return native(h, vector, other, segments)
    split = _split(segments, h.size(0))
    if split is None or (isinstance(split, tuple) and max(split[1]) >= vector.size(0)):
        return native(h, vector, other, segments)
    if gate:
        if (type(other) is not torch.Tensor or other.layout != torch.strided or other.is_neg()
                or other.dtype != h.dtype or other.device != h.device or other.shape != h.shape
                or not other.is_contiguous() or h.untyped_storage().data_ptr() == other.untyped_storage().data_ptr()):
            return native(h, vector, other, segments)
    elif not _vector(other, h) or other.shape != vector.shape:
        return native(h, vector, other, segments)
    op = "h3_gate" if gate else "h3_scale_shift"
    key = (op, h.device, h.shape, split, vector.dtype, other.dtype)
    valid = checked.get(key)
    with torch.cuda.device(h.device):
        if valid is False or torch.cuda.is_current_stream_capturing():
            return native(h, vector, other, segments)
        # Compare the first launch out of place. Both reference helpers write
        # into h, so later launches must preserve its identity and aliases too.
        out = h
        if valid is None:
            try:
                out = torch.empty_like(h)
            except torch.cuda.OutOfMemoryError:
                checked[key] = False
                audit("h3_validation_skipped")
                return native(h, vector, other, segments)
        try:
            from .minimax_image_cuda import launch
            launch(h, vector, other, out, split, gate)
        except torch.cuda.OutOfMemoryError:
            raise
        except kernel_errors() + (AttributeError, KeyError, TypeError) as error:
            checked[key] = False
            del out
            log.debug("RS H3 kernel unavailable for %s (%s)", key, error)
            return native(h, vector, other, segments)
        if valid is None:
            ref = native(h, vector, other, segments)
            checked[key] = torch.equal(ref.view(torch.int16), out.view(torch.int16))
            audit(op + "_verified" if checked[key] else "h3_mismatch")
            return ref
        audit(op)
        return h


def compatible_block(net, module, original):
    core = sys.modules.get("comfy.ldm.minimax.model")
    if (type(net) not in (getattr(core, "MiniMaxH3ImageModel", None), getattr(core, "MiniMaxH3Model", None))
            or type(module) is not getattr(core, "DiTBlock", None)
            or not _is_native_binding(original, module, type(module).forward)):
        return False
    # inspect.getsource follows __wrapped__. A wrapped method can look like
    # the original while having different call semantics or no defaults.
    helpers = tuple(getattr(core, k, None) for k in ("_mod_gate", "_mod_row", "_mod_scale_shift"))
    if any(type(f) is not FunctionType or hasattr(f, "__wrapped__") for f in (original.__func__, *helpers)):
        return False
    defaults = original.__defaults__
    return (defaults is not None and len(defaults) == 2 and type(defaults[0]) is dict and defaults[1] is None
            and _source_signature(type(module).forward) == "b1124ee840c81ae267baa31e"
            and _source_signature(getattr(core, "_mod_gate", None)) == "8e409885a6a1074e2c299f5b"
            and _source_signature(getattr(core, "_mod_row", None)) == "d4a69315414ff8c83fdd9a23"
            and _source_signature(getattr(core, "_mod_scale_shift", None)) == "caa118c809b8ddf355daa12a")


def build_image_forward(net, module, original, checked, audit):
    if not compatible_block(net, module, original):
        return None
    core = sys.modules["comfy.ldm.minimax.model"]
    native, row, gate = core._mod_scale_shift, core._mod_row, core._mod_gate

    image_model = type(net) is getattr(core, "MiniMaxH3ImageModel", None)

    @wraps(original)
    def block(x, t_emb, mod_segments, rope_freqs, transformer_options=original.__defaults__[0], attention=None):
        opts = transformer_options
        if (type(x) is not torch.Tensor or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2
                or _split(mod_segments, x.size(0)) is None or (len(mod_segments) == 2) != image_model
                or attention is not None
                or not torch.is_inference_mode_enabled() or torch.compiler.is_compiling()
                or torch.is_autocast_enabled("cuda") or type(opts) is not dict
                or opts.get("patches") or opts.get("patches_replace") or opts.get("optimized_attention_override")
                or core._mod_scale_shift is not native or core._mod_row is not row or core._mod_gate is not gate
                or type(module).forward is not original.__func__ or module.training or module._compiled_call_impl
                or _has_hooks(module) or _has_hooks(module.norm1) or _has_hooks(module.norm2)):
            return original(x, t_emb, mod_segments, rope_freqs, opts, attention)
        s1, m1, g1, s2, m2, g2 = module.adaln_proj(t_emb)
        h = _apply(module.norm1(x), s1, m1, mod_segments, native, checked, audit)
        attn = module.attn(h, rope_freqs=rope_freqs, transformer_options=opts)
        x = _apply(x, g1, attn, mod_segments, gate, checked, audit, gate=True)
        del attn, h  # Release the packed attention buffers before the MLP.
        h = _apply(module.norm2(x), s2, m2, mod_segments, native, checked, audit)
        return _apply(x, g2, module.mlp(h), mod_segments, gate, checked, audit, gate=True)

    return block
