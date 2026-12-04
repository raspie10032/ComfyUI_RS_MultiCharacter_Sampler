# SPDX-License-Identifier: GPL-3.0-only
"""Bundled SM120 Anima kernels with stock PyTorch fallbacks."""

from functools import lru_cache
import logging
from struct import Struct
from weakref import ref

import torch
from torch.nn import functional as F
from torch.nn.modules import module as nn_module

from . import anima_boost_cuda as cuda
from .routing import sdpa

log = logging.getLogger(__name__)
TOKENS = (1849, 2809, 4096)
_LOAD_ERRORS = (AttributeError, KeyError, OSError, RuntimeError)
_ffn_args = Struct("<6Q")
_rope_args = Struct("<5Q")
_flags_args = Struct("<3Q2i2Q")
_masked_args = Struct("<6Q4i2Q")
_flash_args = Struct("<4Q4i2Q")


def _bf16(tensor, like, shape):
    return (tensor is not None and tensor.shape == shape and tensor.device == like.device
            and tensor.dtype == torch.bfloat16 and tensor.is_contiguous() and tensor.data_ptr() % 16 == 0)


def _plain(module, types):
    return (type(module) in types and 'forward' not in vars(module)
            and 'forward_comfy_cast_weights' not in vars(module)
            and not (module._forward_hooks or module._forward_pre_hooks)
            and not (module.weight_function or module.bias_function)
            and not getattr(module, 'weight_lowvram_function', None)
            and not getattr(module, 'comfy_force_forward', False))


def _same(left, right):
    return torch.equal(left.view(torch.int16), right.view(torch.int16))


def sdpa_configuration():
    backends = torch.backends.cuda
    priority_order = getattr(torch._C, '_get_sdp_priority_order', None)
    fa3_enabled = getattr(torch._C, '_get_fa3_sdp_enabled', None)
    return (backends.flash_sdp_enabled(), backends.mem_efficient_sdp_enabled(),
            backends.math_sdp_enabled(), backends.cudnn_sdp_enabled(),
            None if fa3_enabled is None else fa3_enabled(),
            () if priority_order is None else tuple(priority_order()))


@lru_cache(maxsize=8)
def _gelu_table(stream):
    # The table is initialized asynchronously on this stream.
    codes = torch.arange(65536, device=stream.device, dtype=torch.int32).to(torch.int16)
    return F.gelu(codes.view(torch.bfloat16))


class BlackwellBlockBoost:
    def __init__(self, device):
        self.device = device
        self.verified = {}

    def _key(self, op, inputs, *layers):
        return (op, inputs.device, inputs.shape, *map(type, layers),
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)

    def supports(self, x):
        return (x.device == self.device and x.shape[0] in (1, 2) and x.shape[1] == 1
                and x.shape[2] * x.shape[3] in TOKENS
                and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks)
                and not torch.cuda.is_current_stream_capturing())

    def _accept(self, key, equal):
        self.verified[key] = equal
        if not equal:
            log.warning("RS Anima Boost: using native %s after a BF16 mismatch", key[0])
        return equal

    def qkv(self, module, query, rope, options, core, count):
        batch, tokens, width = query.shape
        if (type(module) is not core.Attention or not module.is_selfattn
                or any(name in vars(module) for name in ('forward', 'compute_qkv', 'compute_attention'))
                or module._forward_hooks or module._forward_pre_hooks
                or (module.n_heads, module.head_dim, width) != (16, 128, 2048)
                or not _bf16(query, query, (batch, tokens, 2048))
                or rope is None or rope.shape != (1, tokens, 1, 64, 2, 2)
                or rope.dtype != torch.float32 or not rope.is_contiguous()
                or rope.device != query.device or rope.data_ptr() % 16):
            return None
        ops = core.comfy.ops
        projectors = (module.q_proj, module.k_proj)
        norms = (module.q_norm, module.k_norm)
        value_norm = module.v_norm
        if (not all(_plain(layer, (ops.disable_weight_init.Linear, ops.manual_cast.Linear))
                    for layer in (*projectors, module.v_proj))
                or not all(_plain(norm, (ops.disable_weight_init.RMSNorm, ops.manual_cast.RMSNorm))
                           and norm.eps == 1e-6 and norm.bias is None
                           and _bf16(norm.weight, query, (128,)) for norm in norms)
                or type(value_norm) is not torch.nn.Identity or 'forward' in vars(value_norm)
                or value_norm._forward_hooks or value_norm._forward_pre_hooks):
            return None
        key = self._key('Q/K RoPE', query, *projectors, *norms)
        checked = self.verified.get(key)
        if checked is False:
            return None
        try:
            results = []
            for layer, norm in zip(projectors, norms, strict=True):
                # Comfy can reuse its cast buffer on the next layer.
                ops.run_every_op()
                with ops.CastBiasWeightContext(layer, query, offloadable=True) as (weight, bias):
                    if bias is not None or not _bf16(weight, query, (2048, 2048)):
                        return None
                    output = torch.empty_like(query)
                    args = _rope_args.pack(norm.weight.data_ptr(), rope.data_ptr(), output.data_ptr(), 0, 0)
                    cuda.blackwell_tma(query, weight, f"tma-qk-rope-{batch}-{tokens}", output, args)
                    results.append(output.unflatten(-1, (16, 128)))
            results.append(module.v_norm(module.v_proj(query).unflatten(-1, (16, 128))))
            if not checked:
                native = module.compute_qkv(query, rope_emb=rope, transformer_options=options)
                if not self._accept(key, all(_same(a, b) for a, b in zip(results, native, strict=True))):
                    return native
            if count is not None:
                count('qk_rope', tokens)
            return tuple(results)
        except _LOAD_ERRORS as error:
            self.verified[key] = False
            log.warning("RS Anima Boost: using native Q/K RoPE (%s)", error)
            return None

    def feed_forward(self, module, inputs, residual, gate, core, count):
        batch, _, height, width, _ = inputs.shape
        tokens = height * width
        if (type(module) is not core.GPT2FeedForward or 'forward' in vars(module)
                or module._forward_hooks or module._forward_pre_hooks
                or not _bf16(inputs, inputs, (batch, 1, height, width, 2048))
                or not _bf16(residual, inputs, inputs.shape)
                or gate.shape != (batch, 1, 1, 1, 2048) or gate.device != inputs.device or gate.dtype != inputs.dtype):
            return None
        gelu = module.activation
        if (type(gelu) is not torch.nn.GELU or gelu.approximate != 'none' or 'forward' in vars(gelu)
                or gelu._forward_hooks or gelu._forward_pre_hooks):
            return None
        ops = core.comfy.ops
        if not all(_plain(layer, (ops.disable_weight_init.Linear, ops.manual_cast.Linear))
                   for layer in (module.layer1, module.layer2)):
            return None

        def project(layer, values, epilogue, n, k, table=None, skip=None, scale=None):
            part = 'ffn_up' if epilogue == 1 else 'ffn_down'
            key = self._key(part, values, layer)
            checked = self.verified.get(key)
            if checked is False:
                return None
            try:
                ops.run_every_op()
                with ops.CastBiasWeightContext(layer, values, offloadable=True) as (weight, bias):
                    if bias is not None or not _bf16(weight, values, (n, k)):
                        return None
                    out = values.new_empty((*values.shape[:-1], n))
                    args = _ffn_args.pack(*(t.data_ptr() if t is not None else 0
                                           for t in (out, table, skip, scale)), 0, 0)
                    cuda.blackwell_tma(values, weight, f"tma-ffn-{epilogue}-{batch}-{tokens}", out, args)
                    if not checked:
                        native = F.linear(values, weight)
                        native = gelu(native) if epilogue == 1 else torch.addcmul(skip, scale, native)
                        if not self._accept(key, _same(out, native)):
                            return None
            except _LOAD_ERRORS as error:
                self.verified[key] = False
                log.warning("RS Anima Boost: using native %s (%s)", part, error)
                return None
            if count is not None:
                count(part, tokens)
            return out

        table = _gelu_table(torch.cuda.current_stream(inputs.device))
        up = project(module.layer1, inputs, 1, 8192, 2048, table=table)
        if up is None:
            return None
        out = project(module.layer2, up, 2, 2048, 8192, skip=residual, scale=gate.contiguous())
        return out if out is not None else torch.addcmul(residual, gate, module.layer2(up))


class BlackwellTextAttention:
    def __init__(self, device, audit):
        self.device = device
        self.audit = audit
        self.verified = {}
        self.padding = {}

    def clear(self):
        self.padding.clear()

    def _flags(self, k, v, stream):
        parts = k.shape[1] // 32
        flags = torch.empty((16, parts), dtype=torch.int32, device=k.device)
        cuda._load_kernel(k.device, "120", f"text-tile-flags-{parts}")(
            (parts, 16, 1), stream,
            _flags_args.pack(k.data_ptr(), v.data_ptr(), flags.data_ptr(), k.stride(1), v.stride(1), 0, 0))
        return flags

    def _zero_tail(self, k, v, stream):
        storages = k.untyped_storage(), v.untyped_storage()
        key = (k.data_ptr(), v.data_ptr(), k.stride(), v.stride(), stream,
               None if k.is_inference() else k._version, None if v.is_inference() else v._version)
        cached = self.padding.get(key)
        if cached is not None and all(r() is s for r, s in zip(cached[:2], storages, strict=True)):
            return cached[2]
        padded = not self._flags(k, v, stream)[:, 2:].any().item()
        if len(self.padding) >= 128:
            self.padding.clear()
        self.padding[key] = (*map(ref, storages), padded)
        return padded

    def attend(self, q, k, v, bias=None):
        masked = bias is not None
        keys = 1024 if masked else 512
        if (q.device != self.device or q.shape[1] == 0 or q.shape[0] != 1 or q.shape[2:] != (16, 128)
                or k.shape != (1, keys, 16, 128) or v.shape != k.shape
                or any(t.device != q.device or t.dtype != torch.bfloat16 or t.stride(-1) != 1
                       or t.stride(2) != 128 or t.stride(1) % 8 or t.data_ptr() % 16 for t in (q, k, v))
                or masked and not _bf16(bias, q, (1, keys))
                or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled()
                or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
            return sdpa(q, k, v, bias)
        key = (q.device, q.shape, k.shape, q.stride(), k.stride(), v.stride(), masked, sdpa_configuration())
        checked = self.verified.get(key)
        if checked is False:
            return sdpa(q, k, v, bias)
        try:
            if not checked:
                qt, kt, vt = (t.transpose(1, 2) for t in (q, k, v))
                if torch._fused_sdp_choice(qt, kt, vt, attn_mask=bias) != (2 if masked else 1):
                    self.verified[key] = False
                    return sdpa(q, k, v, bias)
            with torch.cuda.device(q.device):
                stream = torch.cuda.current_stream(q.device).cuda_stream
                n = q.shape[1]
                out = q.new_empty((1, n, 2048))
                common = (n, q.stride(1), k.stride(1), v.stride(1), 0, 0)
                if masked:
                    flags = self._flags(k, v, stream)
                    name = "text-attention-masked"
                    args = _masked_args.pack(*(t.data_ptr() for t in (q, k, v, bias, out, flags)), *common)
                else:
                    if not self._zero_tail(k, v, stream):
                        return sdpa(q, k, v)
                    name = "text-attention-flash"
                    args = _flash_args.pack(*(t.data_ptr() for t in (q, k, v, out)), *common)
                cuda._load_kernel(q.device, "120", name)(((n + 63) // 64, 16, 1), stream, args)
            if not checked:
                native = sdpa(q, k, v, bias)
                self.verified[key] = _same(out, native)
                if not self.verified[key]:
                    log.warning("RS Anima Boost: using native text attention after a BF16 mismatch (%s)", name)
                    return native
        except _LOAD_ERRORS as error:
            self.verified[key] = False
            log.warning("RS Anima Boost: using native text attention (%s)", error)
            return sdpa(q, k, v, bias)
        counter = 'text_masked_calls' if masked else 'text_flash_calls'
        self.audit[counter] = self.audit.get(counter, 0) + 1
        return out
