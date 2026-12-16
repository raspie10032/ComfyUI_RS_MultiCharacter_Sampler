# SPDX-License-Identifier: GPL-3.0-only
"""Share the expensive part of duplicate Cosmos CFG rows within one block."""

import torch

from .anima_attention import sdpa_configuration
from .anima_cosmos import COSMOS, EXTERNAL

_CONDITION = 'rs_cosmos_cfg_condition'


def stock_cosmos(net, options):
    """Called under sample_text_kv's hook and sampler guards, once per sample."""
    wrappers = options.get('wrappers', {}).get('diffusion_model', {})
    if (net is None or not hasattr(net, 'blocks')
            or set(wrappers) not in ({COSMOS, 'rs_anima_boost'}, {EXTERNAL, 'rs_anima_boost'})
            or any(len(w) != 1 for w in wrappers.values())):
        return False
    from comfy.ldm.cosmos import predict2
    from comfy.ldm.modules import attention

    if getattr(predict2, 'optimized_attention', None) is not attention.attention_pytorch:
        return False
    for block in net.blocks:
        if not getattr(block.forward, 'rs_anima_boost', False):
            return False
        for attn in (block.self_attn, block.cross_attn):
            if (type(attn) is not predict2.Attention or attn.attn_op is not predict2.torch_attention_op
                    or not hasattr(attn, 'comfy_attention') or getattr(attn.comfy_attention, 'function', None) is not None
                    or 'compute_qkv' in vars(attn) or 'compute_attention' in vars(attn)):
                return False
        for layer in block.modules():
            if layer is block:
                continue
            if (any(k in vars(layer) for k in ('forward', 'forward_comfy_cast_weights', 'cast_weight'))
                    or getattr(layer, 'comfy_force_forward', False) or getattr(layer, 'weight_function', None)
                    or getattr(layer, 'bias_function', None) or getattr(layer, 'weight_lowvram_function', None)):
                return False
    return True


def same_rows(*tensors):
    # BF16 comparison must preserve signed zero and NaN payloads.
    return bool(torch.stack([t[0].view(torch.int16).eq(t[1].view(torch.int16)).all()
                             for t in tensors]).all())


class CosmosCFG:
    """Validate a one-row block against the unmodified two-row ComfyUI block."""

    def __init__(self, audit=None, *, last_block=None):
        self.verified = {}
        self.padded = set()
        self.audit = audit
        self.last_block = last_block

    @staticmethod
    def shared_view(x):
        # A zero batch stride means both rows address the same bytes.
        return x.ndim == 5 and x.shape[:2] == (2, 2) and x.stride(0) == 0 and x[:1].is_contiguous()

    def _count(self, event):
        if self.audit is not None:
            self.audit[event] = self.audit.get(event, 0) + 1

    def run(self, compute, native, block, x, emb, context, offset, options, bundled):
        if (x.shape[:2] != (2, 2) or emb.shape != (2, 1, 2048)
                or tuple(options.get('cond_or_uncond', ())) not in ((0, 1), (1, 0))
                or options.get('rs_reference_frame') or options.get('optimized_attention_override') is not None
                or not isinstance(context, torch.Tensor) or context.ndim != 3 or context.shape[0] != 2
                or offset is None or offset.shape != (2, 1, 6144)
                or x.dtype != torch.bfloat16 or x.is_neg() or not (x.is_contiguous() or self.shared_view(x))
                or any(t.dtype != torch.bfloat16 or t.device != x.device or not t.is_contiguous() or t.is_neg()
                       for t in (context, emb, offset))
                or (x.is_cuda and (torch.cuda.current_device() != x.device.index
                                   or torch.cuda.is_current_stream_capturing()))):
            return compute(x, context)

        # The unpatched block stack reads the same three conditioning tensors
        # throughout one forward. _mark_diffusion_call creates fresh options
        # for every call, including changes to scheduled prompts. Reuse the
        # view itself so TextKV.select also runs just once per forward.
        condition = options.get(_CONDITION)
        if (condition is None or condition[0] is not context
                or condition[1] is not emb or condition[2] is not offset):
            caption = context[:1] if same_rows(context, emb, offset) else None
            options[_CONDITION] = (context, emb, offset, caption)
        else:
            caption = condition[3]
        if caption is None:
            return compute(x, context)

        key = (block, x.device, x.shape, context.shape, bundled, sdpa_configuration(),
               torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
               getattr(torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction_split_k', None))
        checked = self.verified.get(key)
        if checked is False:
            return native()
        if x.stride(0) and not torch.equal(x[0].view(torch.int16), x[1].view(torch.int16)):
            return compute(x, context)

        # Both frames stay together. On the first call return the unmodified
        # block even if the trial passed. No reference activations are cached.
        def trial(padded):
            if padded:
                return compute(x[:1], caption, padded=True).expand_as(x)
            return compute(x[:1], caption).expand_as(x)

        rows = x[0].numel() // x.shape[-1]
        layout = key[1:]
        padded = checked == "padded" or (checked is None and layout in self.padded)
        if checked is None:
            expected = native()
            try:
                result = trial(padded)
                matches = torch.equal(result.view(torch.int16), expected.view(torch.int16))
                if not matches and not padded and x.is_cuda and rows >= 2048 and rows % 1024:
                    del result
                    result = trial(True)
                    matches = torch.equal(result.view(torch.int16), expected.view(torch.int16))
                    if matches:
                        padded = True
                        self.padded.add(layout)
                        self._count('cosmos_cfg_padded')
            except torch.OutOfMemoryError:
                # Only the probe needs both outputs at once. Keep the completed
                # native result and skip further probes for this block/layout.
                self.verified[key] = False
                self._count('cosmos_cfg_probe_oom')
                return expected
            self.verified[key] = "padded" if matches and padded else matches
            self._count('cosmos_cfg_verified' if matches else 'cosmos_cfg_rejected')
            return expected
        result = trial(padded)
        self._count('cosmos_cfg_shared')
        # Only the guarded block stack sees a read-only expanded view. Restore
        # the original batch layout before the output head or any native block.
        if self.last_block is not None and block is not self.last_block:
            return result
        return result.contiguous()
