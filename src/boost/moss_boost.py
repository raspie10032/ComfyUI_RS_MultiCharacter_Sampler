# SPDX-License-Identifier: GPL-3.0-only
"""Bit-checked native kernels and compact regional bias for MOSS Image."""

from contextlib import contextmanager

import torch

from . import portable_cuda
from .anima_boost_cuda import _capturing, supports_bundled_cuda_platform


def _layout(tensor):
    return tensor.shape, tensor.stride(), tensor.dtype, tensor.device


def _sdpa_settings(original):
    return (original, torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.math_sdp_enabled(),
            torch.backends.cuda.mem_efficient_sdp_enabled(), torch.backends.cuda.cudnn_sdp_enabled(),
            torch.are_deterministic_algorithms_enabled())


class MossAttentionBoost:
    def __init__(self, device, audit):
        self.audit = audit
        self.device = torch.device(device)
        self.layouts = {}
        self.backend = None
        self.advanced = self.active = False
        self.exact = {}
        if (self.device.type != 'cuda' or not torch.cuda.is_available() or torch.version.hip
                or (capability := torch.cuda.get_device_capability(self.device))[0] < 8):
            audit['fallback_reason'] = 'requires NVIDIA CUDA with hardware BF16 (SM 8.0 or newer)'
            return
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.advanced = supports_bundled_cuda_platform()
        if self.advanced and portable_cuda.use_ptx(portable_cuda.arch_number(capability)):
            audit['kernel_route'] = 'ptx'

        from comfy.ldm.modules.attention import attention_pytorch
        self.backend = getattr(attention_pytorch, '__wrapped__', attention_pytorch)

    def supports(self, original, q):
        if self.backend is None:
            return False
        if original is not self.backend:
            self.audit['fallback_reason'] = 'requires ComfyUI PyTorch SDPA'
            return False
        if q.device != self.device or q.dtype != torch.bfloat16 or not torch.is_inference_mode_enabled():
            self.audit['fallback_reason'] = 'requires BF16 CUDA inference on the sampling device'
            return False
        return True

    def count(self, key):
        self.audit[key] = self.audit.get(key, 0) + 1

    def verify(self, key, reference, actual):
        inputs = (reference, actual) if isinstance(reference, tuple) else ((reference,), (actual,))
        equal = all(a.shape == b.shape and a.dtype == b.dtype
                    and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                    for a, b in zip(*inputs, strict=True))
        self.exact[key] = equal
        self.count("kernel_checks_passed" if equal else "kernel_checks_failed")
        return equal

    @contextmanager
    def forward_scope(self, routing, model, x, options):
        options = options or {}
        wrappers = options.get("wrappers", {})
        patcher = getattr(routing.base_model, "current_patcher", None)
        if (not self.advanced or x.device != self.device or x.dtype != torch.bfloat16
                or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda")
                or type(model).__module__ != "comfy.ldm.moss_image.model"
                or model is not routing.reference_dm or routing.grid_groups is None
                or routing.pose_runtime is not None or routing.reference_latents
                or getattr(routing, "token_lora", None) is not None or getattr(routing, "redux_references", ())
                or options.get("patches") or options.get("patches_replace") or options.get("callbacks")
                or wrappers.get("apply_model") or any(
                    key != "rs_multicharacter" or len(items) != 1
                    for key, items in wrappers.get("diffusion_model", {}).items())
                or patcher is None or patcher.current_hooks is not None or patcher.forced_hooks is not None
                or getattr(patcher, "weight_wrapper_patches", None)
                or getattr(patcher, "object_patches", None) or getattr(patcher, "object_patches_backup", None)
                or patcher.model_options.get("model_function_wrapper") or _capturing(x.device)):
            yield
            return
        from .moss_boost_projection import projection_scope

        self.active = True
        try:
            with projection_scope(routing, model):
                yield
        finally:
            self.active = False

    def kernel_attention(self, original, q, k, v, heads, mask, **kwargs):
        if (not self.active or (q.is_cuda and _capturing(q.device)) or kwargs.get("skip_reshape") or kwargs.get("skip_output_reshape")
                or kwargs.get("enable_gqa") or kwargs.get("scale") is not None):
            return None
        key = ("attention", _sdpa_settings(original), heads, *map(_layout, (q, k, v)),
               _layout(mask) if mask is not None else None)
        verified = self.exact.get(key)
        if verified is False:
            return None
        try:
            from . import moss_boost_attention as kernels
            if mask is not None:
                candidate = kernels.masked_attention(q, k, v, heads, mask)
            else:
                if verified is None:
                    if (heads != 24 or q.ndim != 3 or q.shape[-1] != 3072 or q.shape[1] < 768
                            or k.shape[-1] != 3072 or v.shape[-1] != 3072
                            or not hasattr(torch, "_fused_sdp_choice")
                            or portable_cuda.prefer_ptx() or torch.cuda.get_device_capability(q.device) != (12, 0)):
                        self.exact[key] = False
                        return None
                    operands = (t.unflatten(-1, (24, 128)).transpose(1, 2) for t in (q, k, v))
                    if torch._fused_sdp_choice(*operands) != 1:
                        self.exact[key] = False
                        return None
                candidate = kernels.unmasked_attention(q, k, v, heads)
        except torch.cuda.OutOfMemoryError:
            raise
        except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            self.exact[key] = False
            self.count("attention_kernel_fallbacks")
            return None
        if candidate is None:
            self.exact[key] = False
            return None
        if verified is None:
            dense = mask.contiguous() if mask is not None else None
            reference = original(q, k, v, heads, mask=dense, **kwargs)
            if not self.verify(key, reference, candidate):
                return reference
        self.count("masked_flash_calls" if mask is not None else "unmasked_flash_calls")
        return candidate

    def attention(self, original, q, k, v, heads, mask, **kwargs):
        layout = (_sdpa_settings(original), *map(_layout, (q, k, v, mask)),
                  heads, kwargs.get('scale'), kwargs.get('enable_gqa'),
                  kwargs.get('skip_reshape'), kwargs.get('skip_output_reshape'))
        verified = self.layouts.get(layout)
        if verified is False or (verified is None and q.is_cuda and _capturing(q.device)):
            self.audit['dense_fallback_calls'] += 1
            return original(q, k, v, heads, mask=mask.contiguous(), **kwargs)
        if verified is None:
            dense = original(q, k, v, heads, mask=mask.contiguous(), **kwargs)
            try:
                compact = original(q, k, v, heads, mask=mask, **kwargs)
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, NotImplementedError):
                matches = False
            else:
                matches = torch.equal(dense.contiguous().view(torch.int16),
                                      compact.contiguous().view(torch.int16))
            self.layouts[layout] = matches
            self.audit['verified_layouts' if matches else 'rejected_layouts'] += 1
            if not matches:
                self.audit['dense_fallback_calls'] += 1
                self.audit['fallback_reason'] = 'compact SDPA failed the dense-mask bit check'
                return dense
        else:
            try:
                compact = original(q, k, v, heads, mask=mask, **kwargs)
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, NotImplementedError):
                self.layouts[layout] = False
                self.audit['rejected_layouts'] += 1
                self.audit['dense_fallback_calls'] += 1
                self.audit['fallback_reason'] = 'compact SDPA became unavailable for this layout'
                return original(q, k, v, heads, mask=mask.contiguous(), **kwargs)
        self.audit['compact_attention_calls'] += 1
        return compact
