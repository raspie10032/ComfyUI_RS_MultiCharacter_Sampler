# SPDX-License-Identifier: GPL-3.0-only
"""BF16 MOSS sampling on SM120. Keep Comfy's weight residency and patch lifecycle."""
from contextlib import nullcontext

import torch

from . import portable_cuda
from .anima_boost_blackwell import _dynamic_lora
from .gate_patterns import _has_hooks, kernel_errors
from .krea2_boost import _native_linears, _source_signature
from .moss_generic import _MossBoost, _native_core
from .moss_situ import _native_situ, _tables
from .universal_boost import _precision


class _DenseBoost(_MossBoost):
    """Report only this sample's calls, even when an upstream model is reused."""
    def __init__(self, device, audit):
        super().__init__(device, {})
        self.active = True
        self.report = audit

    def count(self, key):
        super().count(key)
        if self.report is not None and key in ("up_situ_calls", "gated_residual_calls", "unmasked_flash_calls"):
            self.report("moss_bf16_" + key)


def _eligible(linear, ops):
    cls = type(linear)
    return (cls in (ops.manual_cast.Linear, ops.disable_weight_init.Linear)
            and _native_linears(linear) and not _has_hooks(linear)
            and not getattr(linear, "comfy_force_forward", False)
            and not getattr(linear, "comfy_force_cast_weights", False)
            and "cast_weight" not in vars(linear)
            and not (linear.weight_function or linear.bias_function)
            and (not getattr(linear, "weight_lowvram_function", None) or _dynamic_lora(linear))
            and not getattr(linear, "bias_lowvram_function", None)
            and linear.bias is None and type(linear.weight) in (torch.Tensor, torch.nn.Parameter)
            and linear.weight.dtype == torch.bfloat16
            and not hasattr(cls.forward, "__wrapped__")
            and hasattr(cls, "forward_comfy_cast_weights")
            and not hasattr(cls.forward_comfy_cast_weights, "__wrapped__")
            and _source_signature(cls.forward) == "68b279943f57e33ad01eb4ee"
            and _source_signature(cls.forward_comfy_cast_weights) == "3fea69d4d1cfe5c98a5ebfa7")


def _valid(t, device):
    return (type(t) in (torch.Tensor, torch.nn.Parameter) and t.dtype == torch.bfloat16
            and t.device == device and not t.is_neg() and t.is_contiguous() and t.data_ptr() % 16 == 0)


def _project(state, ops, linear, y, x=None, scale=None):
    situ = x is None
    name = "up_situ" if situ else "gated_residual"
    if not _valid(y, state.device) or y.ndim != 3:
        return None
    shape = (16384, 3072) if situ else (3072, y.size(-1))
    if situ:
        if y.size(-1) != 3072:
            return None
    elif (y.size(-1) not in (3072, 8192) or not _valid(x, state.device)
          or x.shape != (*y.shape[:2], 3072)
          or type(scale) is not torch.Tensor or scale.shape != (x.size(0), 1, 3072)
          or scale.dtype != x.dtype or scale.device != x.device or scale.is_neg() or scale.stride(-1) != 1):
        return None
    key = (name, y.shape, None if situ else scale.stride(), _precision(),
           torch.are_deterministic_algorithms_enabled())
    verified = state.exact.get(key)
    if verified is False:
        return None

    # Dynamic VRAM applies the LoRA here. Never read a low-VRAM weight directly
    # or retain a pointer after the cast context releases the offload stream.
    ops.run_every_op()
    cast = (ops.CastBiasWeightContext(linear, y, offloadable=True) if linear.comfy_cast_weights
            else nullcontext((linear.weight, None)))
    with cast as (weight, bias):
        if bias is not None or not _valid(weight, state.device) or weight.shape != shape:
            return None
        try:
            from .moss_situ_cuda import project
            if situ:
                gate, hidden, ready = _tables(y.device)
                stream = torch.cuda.current_stream(y.device)
                stream.wait_event(ready)
                gate.record_stream(stream)
                hidden.record_stream(stream)
                result = y.new_empty((*y.shape[:-1], 8192))
                project(y, weight, result, gate=gate, hidden=hidden)
            else:
                # MOSS owns x outside the allocation graph and updates it in place.
                # Test a new layout in scratch storage before allowing aliasing.
                result = x if verified else torch.empty_like(x)
                project(y, weight, result, residual=x, scale=scale)
        except torch.cuda.OutOfMemoryError:
            raise
        except kernel_errors() + (AttributeError, TypeError, ValueError, KeyError):
            state.exact[key] = False
            state.count(name + "_fallbacks")
            return None
        if verified is None:
            projected = torch.nn.functional.linear(y, weight)
            if situ:
                reference = ops._situ_eager(projected)
                state.verify(key, reference, result)
                return reference
            reference = torch.addcmul(x, projected, scale)
            if state.verify(key, reference, result) and torch.equal(x.view(torch.uint8), reference.view(torch.uint8)):
                # A zero gate cannot establish the rounding of the projection.
                del state.exact[key]
            return x.copy_(reference)
        state.count(name + "_calls")
        return result


def dense_forward(fusion, core, block, x, mod, pe, transformer_options=None,
                  ref=None, ref_kv=None, kv_out=None, mask=None, *, regional=None):
    options = transformer_options or {}
    if (type(x) is not torch.Tensor or not x.is_cuda or not _valid(x, x.device)
            or x.ndim != 3 or x.shape[0] not in (1, 2) or x.shape[2] != 3072
            or not 2600 <= x.shape[1] < 6500 or block.num_heads != 24
            or block.training or torch.compiler.is_compiling()
            or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda")
            or ref is not None or ref_kv is not None or kv_out is not None or mask is not None
            or options.get("patches") or options.get("patches_replace") or options.get("callbacks")
            or (regional is None and "optimized_attention_override" in options) or _has_hooks(block)
            or torch.version.hip or portable_cuda.prefer_ptx()
            or torch.cuda.get_device_capability(x.device) != (12, 0)):
        return None

    from comfy import ops
    from comfy.ldm.modules.attention import attention_pytorch
    proj = block.proj
    if (ops.comfy.model_management.in_training or not _native_core(core) or not _native_situ(ops)
            or not hasattr(ops, "CastBiasWeightContext")
            or not all(name in proj and _eligible(proj[name], ops) for name in ("o", "ffn_up_gate", "ffn_down"))):
        return None
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        if regional is not None:
            # The routing callback owns spatial attention. Only fuse projections.
            state = regional
        elif x.device not in fusion.devices:
            state = _DenseBoost(x.device, fusion.audit)
            fusion.devices[x.device] = state
        else:
            state = fusion.devices[x.device]
        if (regional is None and state.advanced and core.optimized_attention is attention_pytorch
                and getattr(attention_pytorch, "container_function", None) is None
                and block.comfy_attention.function is None):
            options = dict(options, optimized_attention_override=state.fitq_attention)

        y = core.modulate(x, block.norm1, mod, 0, None)
        if block.fused_qkv:
            q, k, v = proj["qkv"](y).chunk(3, dim=-1)
        else:
            q, k, v = proj["q"](y), proj["k"](y), proj["v"](y)
        del y
        out = core.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads,
                             block.comfy_attention, options)
        del q, k, v
        if _project(state, ops, proj["o"], out, x, mod[2]) is None:
            x = core.residual(x, proj["o"](out), mod, 2, None)
        del out
        y = core.modulate(x, block.norm2, mod, 3, None)
        up, down = proj["ffn_up_gate"], proj["ffn_down"]
        gated = _project(state, ops, up, y)
        if gated is None:
            apply = ops.linear_input_act if regional is not None else fusion.apply
            return core.residual(x, apply(down, up(y), "situ"), mod, 5, None)
        del y
        # Preserve the interruption check normally performed by linear_input_act.
        ops.run_every_op()
        result = _project(state, ops, down, gated, x, mod[5])
        if result is None:
            return core.residual(x, down(gated), mod, 5, None)
        return result
