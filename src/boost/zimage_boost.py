# SPDX-License-Identifier: GPL-3.0-only
"""Exact pointwise fusions for the BF16 NextDiT blocks used by Z-Image."""

from functools import wraps
import logging
import sys

import torch

from .gate_patterns import _has_hooks, _has_method_override, _is_native_binding, kernel_errors
from .krea2_boost import _source_signature


log = logging.getLogger(__name__)
_BLOCK = "9f0ef4ba1d7a42cb410134d4"
_MODULATE = "bf2f60408bafbbbdacaa8a06"
_APPLY_GATE = "24a30d4b97eff60c8f28284a"
_CLAMP = "e2fa9d9f2276d7c900378ce1"
_FFN = "24739d04ef772788fa997546"
_SWIGLU = "e7ab6a7e4f068ce709de3778"


def _native_pointwise(branch, vector, residual):
    if residual is None:
        return branch * (1 + vector.unsqueeze(1))
    return residual + vector.unsqueeze(1) * branch


class ZImagePointwise:
    def __init__(self, audit=None):
        self.verified = {}
        self.audit = audit

    def __call__(self, branch, vector, residual=None):
        if (type(branch) is not torch.Tensor or type(vector) is not torch.Tensor
                or not branch.is_cuda or branch.dtype != torch.bfloat16 or vector.dtype != branch.dtype
                or branch.layout != torch.strided or vector.layout != torch.strided
                or vector.device != branch.device or branch.ndim != 3 or not branch.is_contiguous()
                or vector.shape != (branch.size(0), branch.size(-1)) or vector.stride(-1) != 1
                or vector.stride(0) * (branch.size(0) - 1) + branch.size(-1) >= 2**31
                or not 262144 <= branch.numel() < 2**31 or branch.size(-1) > 16384
                or branch.is_neg() or vector.is_neg() or torch.is_autocast_enabled("cuda")
                or not torch.is_inference_mode_enabled() or torch.compiler.is_compiling()):
            return _native_pointwise(branch, vector, residual)
        if residual is not None and (type(residual) is not torch.Tensor or residual.shape != branch.shape
                or residual.dtype != branch.dtype or residual.device != branch.device or not residual.is_contiguous()
                or residual.layout != torch.strided or residual.is_neg()):
            return _native_pointwise(branch, vector, residual)

        key = (residual is not None, branch.device, branch.shape, vector.stride(0))
        verified = self.verified.get(key)
        with torch.cuda.device(branch.device):
            if verified is False or torch.cuda.is_current_stream_capturing():
                return _native_pointwise(branch, vector, residual)
            try:
                from .zimage_boost_cuda import launch
                out = torch.empty_like(branch)
                launch(branch, vector, residual, out)
                if verified is None:
                    reference = _native_pointwise(branch, vector, residual)
                    self.verified[key] = torch.equal(out.view(torch.int16), reference.view(torch.int16))
                    if not self.verified[key]:
                        return reference
            except torch.cuda.OutOfMemoryError:
                raise
            except kernel_errors() as error:
                self.verified[key] = False
                log.debug("RS Z-Image pointwise kernel unavailable for %s (%s)", key, error)
                out = None
                return _native_pointwise(branch, vector, residual)
        if self.audit is not None:
            self.audit("zimage_scale" if residual is None else "zimage_gated_residual")
        return out


def _eligible(x, module):
    return (type(x) is torch.Tensor and x.dtype == torch.bfloat16 and x.is_cuda
            and torch.is_inference_mode_enabled() and not torch.compiler.is_compiling()
            and not module.training and not module._compiled_call_impl and not _has_hooks(module)
            and not torch.is_autocast_enabled("cuda"))


def build_zimage_forward(module, *, original=None, product=None, pointwise=None):
    core = sys.modules.get("comfy.ldm.lumina.model")
    kind = type(module)
    if kind not in (getattr(core, "FeedForward", None), getattr(core, "JointTransformerBlock", None)):
        return None
    native = kind.forward
    original = module.forward if original is None else original
    if not _is_native_binding(original, module, native) or _source_signature(getattr(core, "clamp_fp16", None)) != _CLAMP:
        return None
    clamp = core.clamp_fp16

    if kind is core.FeedForward:
        helper = kind._forward_silu_gating
        if (_source_signature(native) != _FFN or _source_signature(helper) != _SWIGLU
                or _has_method_override(module, "_forward_silu_gating")):
            return None

        @wraps(original)
        def ffn(x):
            if (product is None or not _eligible(x, module) or kind.forward is not native
                    or core.clamp_fp16 is not clamp or kind._forward_silu_gating is not helper
                    or _has_method_override(module, "_forward_silu_gating")):
                return original(x)
            # Both projections run and their hooks see the original inputs/outputs.
            down, apply_swiglu = module.w2, module._forward_silu_gating
            gate, value = module.w1(x), module.w3(x)
            if (type(gate) is torch.Tensor and type(value) is torch.Tensor
                    and gate.dtype == value.dtype == torch.bfloat16):
                return down(product(value, gate, "silu"))
            return down(apply_swiglu(gate, value))
        return ffn

    if (not module.modulation or _source_signature(native) != _BLOCK
            or _source_signature(core.modulate) != _MODULATE or _source_signature(core.apply_gate) != _APPLY_GATE):
        return None
    modulate, apply_gate = core.modulate, core.apply_gate

    @wraps(original)
    def block(x, x_mask, freqs_cis, adaln_input=None, timestep_zero_index=None, transformer_options=native.__defaults__[-1]):
        options = transformer_options
        if (pointwise is None or not _eligible(x, module) or adaln_input is None or not module.modulation
                or timestep_zero_index is not None or type(options) is not dict or options.get("patches")
                or options.get("patches_replace") or options.get("optimized_attention_override")
                or kind.forward is not native or core.clamp_fp16 is not clamp
                or core.modulate is not modulate or core.apply_gate is not apply_gate):
            return original(x, x_mask, freqs_cis, adaln_input, timestep_zero_index, options)

        scale_msa, gate_msa, scale_mlp, gate_mlp = module.adaLN_modulation(adaln_input).chunk(4, dim=1)
        # Materialize tanh before the branch, in native order. Keep the RMSNorm
        # calls, including native reduction, cast, dynamic offload and LoRA hooks.
        gate = gate_msa.unsqueeze(1).tanh().squeeze(1)
        branch = module.attention_norm2(clamp(module.attention(
            pointwise(module.attention_norm1(x), scale_msa), x_mask, freqs_cis, transformer_options=options)))
        x = pointwise(branch, gate, x)
        gate = gate_mlp.unsqueeze(1).tanh().squeeze(1)
        branch = module.ffn_norm2(clamp(module.feed_forward(pointwise(module.ffn_norm1(x), scale_mlp))))
        return pointwise(branch, gate, x)
    return block
