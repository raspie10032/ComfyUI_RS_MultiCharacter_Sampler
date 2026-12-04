# SPDX-License-Identifier: GPL-3.0-only
"""Compact regional bias for MOSS using ComfyUI's PyTorch SDPA kernel."""
import torch


class MossAttentionBoost:
    def __init__(self, device, audit):
        self.audit = audit
        self.device = torch.device(device)
        self.layouts = {}
        self.backend = None
        if (self.device.type != 'cuda' or not torch.cuda.is_available() or torch.version.hip
                or torch.cuda.get_device_capability(self.device)[0] < 8):
            audit['fallback_reason'] = 'requires NVIDIA CUDA with hardware BF16 (SM 8.0 or newer)'
            return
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

    def attention(self, original, q, k, v, heads, mask, **kwargs):
        layout = (q.device, q.dtype, q.shape, q.stride(), k.shape, k.stride(), v.stride(),
                  mask.shape, heads, kwargs.get('scale'), kwargs.get('enable_gqa'),
                  kwargs.get('skip_reshape'), kwargs.get('skip_output_reshape'))
        verified = self.layouts.get(layout)
        if verified is False:
            self.audit['dense_fallback_calls'] += 1
            return original(q, k, v, heads, mask=mask.contiguous(), **kwargs)
        if verified is None:
            dense = original(q, k, v, heads, mask=mask.contiguous(), **kwargs)
            try:
                compact = original(q, k, v, heads, mask=mask, **kwargs)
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
            except (RuntimeError, NotImplementedError):
                self.layouts[layout] = False
                self.audit['rejected_layouts'] += 1
                self.audit['dense_fallback_calls'] += 1
                self.audit['fallback_reason'] = 'compact SDPA became unavailable for this layout'
                return original(q, k, v, heads, mask=mask.contiguous(), **kwargs)
        self.audit['compact_attention_calls'] += 1
        return compact
