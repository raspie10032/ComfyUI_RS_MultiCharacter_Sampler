# SPDX-License-Identifier: GPL-3.0-only
"""Accelerate the eager SiTU activation of dense MOSS blocks."""
from contextlib import nullcontext
from functools import lru_cache, wraps
from types import FunctionType, MethodType, SimpleNamespace
import logging
import sys

import torch

from .gate_patterns import _is_native_binding, kernel_errors
from .krea2_boost import _source_signature

log = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def _tables(device):
    # Each operand has only 65536 representable values. Compute the rounded
    # subexpressions with this device's PyTorch implementation.
    prefetch = sys.modules.get("comfy.model_prefetch")
    with getattr(prefetch, "pause_malloc_graph", nullcontext)():
        x = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        gate = 4.0 * torch.tanh(x / 4.0) * torch.sigmoid(x)
        hidden = 25.0 * torch.tanh(x / 25.0)
    ready = torch.cuda.Event()
    ready.record(torch.cuda.current_stream(device))
    return gate, hidden, ready


def _native_situ(ops):
    # inspect.getsource follows __wrapped__. Keep extension hooks on the native route.
    if getattr(ops, "INPUT_ACT_EAGER", {}).get("situ") is not getattr(ops, "_situ_eager", None):
        return False
    for name, signature in (("_situ_eager", "3f8348a85e31e1182f8cecb3"),
                            ("_eager_input_act", "7eb9c88e46e5a02f295345db"),
                            ("linear_input_act", "f372639604975aeefc434aad")):
        fn = getattr(ops, name, None)
        if type(fn) is not FunctionType or hasattr(fn, "__wrapped__") or _source_signature(fn) != signature:
            return False
    return True


class MossSiTU:
    def __init__(self, audit):
        self.checked = {}
        self.devices = {}
        self.audit = audit

    def apply(self, linear, x, op):
        from comfy import ops
        native = ops.linear_input_act
        if (op != "situ" or type(x) is not torch.Tensor or x.dtype != torch.bfloat16
                or not x.is_cuda or not x.is_contiguous() or x.is_neg() or x.ndim != 3
                or x.size(-1) % 2 or not 131072 <= x.numel() < 2**31
                or not torch.is_inference_mode_enabled() or torch.compiler.is_compiling()
                or torch.is_autocast_enabled("cuda") or ops.comfy.model_management.in_training
                or type(getattr(linear, "weight", None)) not in (torch.nn.Parameter, torch.Tensor)
                or linear.weight.dtype != torch.bfloat16 or isinstance(linear, getattr(ops, "CombinedLinear", ()))
                or not _native_situ(ops)):
            return native(linear, x, op)
        key = x.device, tuple(x.shape)
        verified = self.checked.get(key)
        with torch.cuda.device(x.device):
            if verified is False or torch.cuda.is_current_stream_capturing():
                return native(linear, x, op)
            ops.run_every_op()
            try:
                from .moss_situ_cuda import launch
                gate, hidden, ready = _tables(x.device)
                stream = torch.cuda.current_stream(x.device)
                stream.wait_event(ready)
                gate.record_stream(stream)
                hidden.record_stream(stream)
                out = x.new_empty((*x.shape[:-1], x.size(-1) // 2))
                launch(x, gate, hidden, out)
                if verified is None:
                    reference = ops._situ_eager(x)
                    self.checked[key] = torch.equal(reference.view(torch.int16), out.view(torch.int16))
                    if not self.checked[key]:
                        out = reference
            except torch.cuda.OutOfMemoryError:
                raise
            except kernel_errors() as error:
                self.checked[key] = False
                log.warning("MOSS SiTU using native path on %s (%s)", key, error)
                return native(linear, x, op)
        if self.audit is not None and self.checked.get(key):
            self.audit("moss_dense_situ")
        return linear(out)


def build_moss_situ_forward(module, fusion=None, original=None):
    moss = sys.modules.get("comfy.ldm.moss_image.model")
    if type(module) is not getattr(moss, "Block", None):
        return None
    fn = moss.Block.forward
    original = module.forward if original is None else original
    projections = getattr(module, "proj", None)
    if not isinstance(projections, torch.nn.ModuleDict) or "ffn_down" not in projections:
        return None
    weight = getattr(projections["ffn_down"], "weight", None)
    if (not _is_native_binding(original, module, fn) or hasattr(fn, "__wrapped__")
            or _source_signature(fn) != "2d3a786a50cd45baf229679e"
            or type(weight) not in (torch.nn.Parameter, torch.Tensor)
            or weight.dtype != torch.bfloat16):
        return None
    if fusion is None:
        return original

    # SiTU-only fallback for reference paths, callbacks and other devices.
    local_ops = SimpleNamespace(ops=SimpleNamespace(linear_input_act=fusion.apply))
    env = {**fn.__globals__, "comfy": local_ops}
    patched = MethodType(FunctionType(fn.__code__, env, fn.__name__, fn.__defaults__), module)
    helpers = ("modulate", "attention", "residual")

    @wraps(original)
    def forward(*args, **kwargs):
        if (module.training or any(fn.__globals__[name] is not env[name] for name in helpers)
                or torch.compiler.is_compiling()):
            return original(*args, **kwargs)
        from .moss_blackwell import dense_forward
        result = dense_forward(fusion, moss, module, *args, **kwargs)
        if result is not None:
            return result
        return patched(*args, **kwargs)

    return forward
