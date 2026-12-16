# SPDX-License-Identifier: GPL-3.0-only
"""Bundled Anima projection and text attention kernels with stock PyTorch fallbacks."""

from functools import lru_cache
import logging
from struct import Struct
from weakref import ref

import torch
from torch.nn import functional as F
from torch.nn.modules import module as nn_module

from . import anima_boost_cuda as cuda, portable_cuda
from .anima_attention import sdpa_configuration
from .routing import sdpa

log = logging.getLogger(__name__)
TOKENS = (1849, 2809, 4096)
MAX_RUNTIME_FFN_TOKENS = 16384
_LOAD_ERRORS = (AttributeError, KeyError, OSError, RuntimeError)
_ffn_args = Struct("<6Q")
_runtime_ffn_args = Struct("<4Qi4x2Q")
_rope_args = Struct("<5Q")
_flags_args = Struct("<3Q2i2Q")
_masked_args = Struct("<6Q4i2Q")
_flash_args = Struct("<4Q4i2Q")


def _bf16(tensor, like, shape):
    return (tensor is not None and tensor.shape == shape and tensor.device == like.device
            and tensor.dtype == torch.bfloat16 and not tensor.is_neg()
            and tensor.is_contiguous() and tensor.data_ptr() % 16 == 0)


def _plain(module, types, *, allow_dynamic=False):
    return (type(module) in types and 'forward' not in vars(module)
            and 'forward_comfy_cast_weights' not in vars(module)
            and not (module._forward_hooks or module._forward_pre_hooks)
            and not (module.weight_function or module.bias_function)
            and (not getattr(module, 'weight_lowvram_function', None)
                 or (allow_dynamic and _dynamic_lora(module)))
            and not getattr(module, 'comfy_force_forward', False))


def _dynamic_lora(layer):
    # ModelPatcherDynamic resolves its patch inside CastBiasWeightContext.
    # Only consume the current weight while pinned, never cache it across calls.
    if (not getattr(layer, 'comfy_cast_weights', False) or getattr(layer, '_v', None) is None
            or layer.bias is not None or type(layer.weight) not in (torch.Tensor, torch.nn.Parameter)
            or layer.weight.device.type != 'cpu' or layer.weight.dtype != torch.bfloat16
            or getattr(layer, 'bias_lowvram_function', None)):
        return False
    try:
        from comfy.model_patcher import LowVramPatch
    except ImportError:
        return False
    return type(layer.weight_lowvram_function) is LowVramPatch


def can_pack_key_norm(module, ops):
    # Normalizing K alongside its projection moves it ahead of V and Q norm.
    # Do not reorder across hooks or custom operations that could mutate K.
    norms = (ops.disable_weight_init.RMSNorm, ops.manual_cast.RMSNorm)
    linears = (ops.disable_weight_init.Linear, ops.manual_cast.Linear)
    return (_plain(module.v_proj, linears) and _plain(module.q_norm, norms) and _plain(module.k_norm, norms)
            and all('cast_weight' not in vars(layer) and getattr(layer, 'weight_lowvram_function', None) is None
                    for layer in (module.v_proj, module.q_norm, module.k_norm)))


def _same(left, right):
    return torch.equal(left.view(torch.int16), right.view(torch.int16))


@lru_cache(maxsize=32)
def resolve_mma_tie(device, configuration, variant):
    """Check the actual PTX variants on dense data when sparse inputs tie.

    Only the decision is retained. A private generator leaves the user's
    sampling stream intact. On some GPUs both variants round identically.
    """
    with torch.cuda.device(device), torch.inference_mode():
        text = variant == "text-attention-masked"
        stream = torch.cuda.current_stream(device).cuda_stream
        rng = torch.Generator(device=device).manual_seed(704729)
        capability = torch.cuda.get_device_capability(device)
        arch = portable_cuda.arch_number(capability)
        for n in (512, 1024):
            keys = 1024 if text else n - int(variant == "tail")
            queries = n if text else keys
            def sample(shape):
                return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=rng)

            q = sample((1, queries, 16, 128))
            k, v = sample((2, 1, keys, 16, 128)).unbind()
            prior = sample((1, keys))
            inputs = tuple(t.transpose(1, 2) for t in (q, k, v))
            if torch._fused_sdp_choice(*inputs, attn_mask=prior) != 2:
                return None
            native = sdpa(q, k, v, prior)
            if text:
                flags = torch.ones((16, 32), device=device, dtype=torch.int32)
                out = q.new_empty((1, queries, 2048))
                args = _masked_args.pack(*(t.data_ptr() for t in (q, k, v, prior, out, flags)),
                                         queries, q.stride(1), k.stride(1), v.stride(1), 0, 0)
            else:
                cells = torch.zeros(queries, device=device, dtype=torch.int32)
            matches = []
            for suffix in ("", "-mma8"):
                if text:
                    cuda._load_kernel(device, arch, variant + suffix)(((queries + 63) // 64, 16, 1), stream, args)
                else:
                    out = cuda.masked_attention(*inputs, cells, prior, capability, variant=variant + suffix)
                if _same(out, native):
                    matches.append(suffix)
            if len(matches) < 2:
                return matches[0] if matches else None
    # Both variants matched the actual input and two independent dense runs.
    return ""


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
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                getattr(torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction_split_k', None))

    def supports(self, x, *, allow_runtime_ffn=False):
        tokens = x.shape[1] * x.shape[2] * x.shape[3]
        return (x.device == self.device and x.shape[0] in (1, 2)
                and (tokens in TOKENS or allow_runtime_ffn and TOKENS[0] <= tokens <= MAX_RUNTIME_FFN_TOKENS)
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
                or rope.dtype != torch.float32 or rope.is_neg() or not rope.is_contiguous()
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
        batch, frames, height, width, _ = inputs.shape
        tokens = frames * height * width
        if (type(module) is not core.GPT2FeedForward or 'forward' in vars(module)
                or module._forward_hooks or module._forward_pre_hooks
                or not _bf16(inputs, inputs, (batch, frames, height, width, 2048))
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
            if scale is not None and not _bf16(scale, values, gate.shape):
                return None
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
                    pointers = tuple(t.data_ptr() if t is not None else 0 for t in (out, table, skip, scale))
                    if tokens in TOKENS:
                        name = f"tma-ffn-{epilogue}-{batch}-{tokens}"
                        cuda.blackwell_tma(values, weight, name, out, _ffn_args.pack(*pointers, 0, 0))
                    else:
                        name = f"tma-ffn-runtime-{epilogue}"
                        args = _runtime_ffn_args.pack(*pointers, tokens, 0, 0)
                        cuda.blackwell_tma(values, weight, name, out, args, image_tokens=tokens)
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
                count(part if tokens in TOKENS else f'{part}_runtime', tokens)
            return out

        table = _gelu_table(torch.cuda.current_stream(inputs.device))
        up = project(module.layer1, inputs, 1, 8192, 2048, table=table)
        if up is None:
            return None
        out = project(module.layer2, up, 2, 2048, 8192, skip=residual, scale=gate.contiguous())
        return out if out is not None else torch.addcmul(residual, gate, module.layer2(up))


class AdaFeedForward:
    """Check the Ada FFN projections against the native BF16 operations."""

    def __init__(self, device, capability=None):
        self.capability = capability
        self.device = device
        self.verified = {}
        self.tuned = capability == (8, 9) and not portable_cuda.prefer_ptx()

    def supports(self, x):
        tokens = x.shape[1] * x.shape[2] * x.shape[3]
        # The projection kernel specializes POSITIVE_COUNT to a multiple of 16.
        return (x.device == self.device and x.shape[0] in (1, 2)
                and 1536 <= tokens <= 16384 and tokens % 16 == 0
                and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks)
                and not torch.cuda.is_current_stream_capturing())

    def activate(self, module, inputs, core, count):
        if (type(module) is not core.GPT2FeedForward or 'forward' in vars(module)
                or module._forward_hooks or module._forward_pre_hooks
                or inputs.ndim != 5 or inputs.shape[-1] != 2048
                or not _bf16(inputs, inputs, inputs.shape)):
            return None
        layer, gelu = module.layer1, module.activation
        ops = core.comfy.ops
        if (type(gelu) is not torch.nn.GELU or gelu.approximate != 'none' or 'forward' in vars(gelu)
                or gelu._forward_hooks or gelu._forward_pre_hooks
                or not _plain(layer, (ops.disable_weight_init.Linear, ops.manual_cast.Linear), allow_dynamic=self.tuned)):
            return None
        tokens = inputs.shape[1] * inputs.shape[2] * inputs.shape[3]
        key = (inputs.shape, type(layer), torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
               getattr(torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction_split_k', None))
        checked = self.verified.get(key)
        if checked is False:
            return None
        try:
            ops.run_every_op()
            with ops.CastBiasWeightContext(layer, inputs, offloadable=True) as (weight, bias):
                if bias is not None or not _bf16(weight, inputs, (8192, 2048)):
                    return None
                table = _gelu_table(torch.cuda.current_stream(inputs.device))
                # Run the reference first so its linear temporary can be reused by the fused output.
                if not checked:
                    native = gelu(F.linear(inputs, weight))
                out = cuda.project(inputs, weight, kind='ffn_up', table=table,
                                   capability=self.capability or torch.cuda.get_device_capability(inputs.device),
                                   ada_ffn=self.tuned and tokens % 1024 == 0)
                if not checked:
                    self.verified[key] = _same(out, native)
                    if not self.verified[key]:
                        log.warning('RS Anima Boost: using native Ada FFN after a BF16 mismatch')
                        return None
        except _LOAD_ERRORS as error:
            self.verified[key] = False
            log.warning('RS Anima Boost: using native Ada FFN (%s)', error)
            return None
        if count is not None:
            count('ada_ffn_up', tokens)
        return out

    def down(self, module, up, residual, gate, core, count):
        tokens = up.shape[1] * up.shape[2] * up.shape[3]
        if not self.tuned or tokens % 1024 or up.shape[-1] != 8192:
            return None
        layer = module.layer2
        ops = core.comfy.ops
        # A sliced modulation triplet has a row stride of 3 * 2048 for CFG batches.
        if gate.shape == (2, 1, 1, 1, 2048) and gate.stride(0) == 6144:
            gate = gate.contiguous()
        if (not _plain(layer, (ops.disable_weight_init.Linear, ops.manual_cast.Linear), allow_dynamic=self.tuned)
                or not _bf16(gate, up, (up.shape[0], 1, 1, 1, 2048))
                or not _bf16(residual, up, (*up.shape[:-1], 2048))):
            return None
        key = (up.shape, type(layer), torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
               getattr(torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction_split_k', None))
        checked = self.verified.get(key)
        if checked is False:
            return None
        try:
            ops.run_every_op()
            with ops.CastBiasWeightContext(layer, up, offloadable=True) as (weight, bias):
                if bias is not None or not _bf16(weight, up, (2048, 8192)):
                    return None
                out = cuda.project(up, weight, kind='ffn_down', capability=self.capability,
                                   residual=residual, gate=gate, ada_ffn=True)
                if not checked:
                    native = torch.addcmul(residual, gate, F.linear(up, weight))
                    self.verified[key] = _same(out, native)
                    if not self.verified[key]:
                        log.warning('RS Anima Boost: using native Ada FFN down after a BF16 mismatch')
                        return native
        except _LOAD_ERRORS as error:
            self.verified[key] = False
            log.warning('RS Anima Boost: using native Ada FFN down (%s)', error)
            return None
        if count is not None:
            count('ada_ffn_down', tokens)
        return out


class RegionalTextAttention:
    def __init__(self, device, audit):
        self.device = device
        self.arch = cuda._arch(device)
        self.portable = portable_cuda.use_ptx(self.arch, anima=True, name="text-attention-masked")
        self.audit = audit
        self.verified = {}
        self.padding = {}

    def clear(self):
        self.padding.clear()

    def _flags(self, k, v, stream):
        parts = k.shape[1] // 32
        flags = torch.empty((16, parts), dtype=torch.int32, device=k.device)
        cuda._load_kernel(k.device, self.arch, f"text-tile-flags-{parts}")(
            (parts, 16, 1), stream,
            _flags_args.pack(k.data_ptr(), v.data_ptr(), flags.data_ptr(), k.stride(1), v.stride(1), 0, 0))
        return flags

    def _zero_tail(self, k, v, stream):
        first = 1 if self.arch == "89" else 2
        # Inference tensors can change in place without a version counter.
        if k.is_inference() or v.is_inference():
            return not self._flags(k, v, stream)[:, first:].any().item()
        storages = k.untyped_storage(), v.untyped_storage()
        key = (k.data_ptr(), v.data_ptr(), k.stride(), v.stride(), stream, k._version, v._version)
        cached = self.padding.get(key)
        if cached is not None and all(r() is s for r, s in zip(cached[:2], storages, strict=True)):
            return cached[2]
        padded = not self._flags(k, v, stream)[:, first:].any().item()
        if len(self.padding) >= 128:
            self.padding.clear()
        self.padding[key] = (*map(ref, storages), padded)
        return padded

    def attend(self, q, k, v, bias=None, *, native=None, entry=None, count=None):
        if native is None:
            native = sdpa
        masked = bias is not None
        # The SM89 variant is validated only for the stock single-caption path.
        if not masked and ((self.arch != "120" and not (self.arch == "89" and entry is not None))
                           or portable_cuda.prefer_ptx()):
            return native(q, k, v, bias)
        keys = 1024 if masked else 512
        if (q.device != self.device or q.shape[1] == 0 or q.shape[0] != 1 or q.shape[2:] != (16, 128)
                or k.shape != (1, keys, 16, 128) or v.shape != k.shape
                or any(t.device != q.device or t.dtype != torch.bfloat16 or t.stride(-1) != 1
                       or t.is_neg() or t.stride(2) != 128 or t.stride(1) % 8 or t.data_ptr() % 16 for t in (q, k, v))
                or masked and not _bf16(bias, q, (1, keys))
                or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled()
                or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
            return native(q, k, v, bias)
        key = (q.device, q.shape, k.shape, q.stride(), k.stride(), v.stride(), masked, sdpa_configuration())
        checked = self.verified.get(key)
        if checked is False:
            return native(q, k, v, bias)
        try:
            if not checked:
                qt, kt, vt = (t.transpose(1, 2) for t in (q, k, v))
                if torch._fused_sdp_choice(qt, kt, vt, attn_mask=bias) != (2 if masked else 1):
                    self.verified[key] = False
                    return native(q, k, v, bias)
            with torch.cuda.device(q.device):
                stream = torch.cuda.current_stream(q.device).cuda_stream
                n = q.shape[1]
                if not masked and not self._zero_tail(k, v, stream):
                    # Dense captions need just one failed probe per text entry.
                    if entry is not None:
                        entry.skip_short_attention = True
                    return native(q, k, v, bias)
                out = q.new_empty((1, n, 2048))
                common = (n, q.stride(1), k.stride(1), v.stride(1), 0, 0)
                if masked:
                    flags = self._flags(k, v, stream)
                    name = "text-attention-masked"
                    args = _masked_args.pack(*(t.data_ptr() for t in (q, k, v, bias, out, flags)), *common)
                else:
                    name = "text-attention-flash"
                    args = _flash_args.pack(*(t.data_ptr() for t in (q, k, v, out)), *common)
                grid = ((n + 63) // 64, 16, 1)
                if checked:
                    cuda._load_kernel(q.device, self.arch, checked)(grid, stream, args)
                else:
                    reference = native(q, k, v, bias)
                    matches = []
                    for variant in ((name, name + "-mma8") if self.portable else (name,)):
                        cuda._load_kernel(q.device, self.arch, variant)(grid, stream, args)
                        if _same(out, reference):
                            matches.append(variant)
                    if not matches:
                        self.verified[key] = False
                        log.warning("RS Anima Boost: using native text attention after a BF16 mismatch (%s)", name)
                        return reference
                    if len(matches) == 2:
                        suffix = resolve_mma_tie(q.device, key[-1], name)
                        if suffix is None:
                            self.verified[key] = False
                            return reference
                        self.verified[key] = name + suffix
                    else:
                        self.verified[key] = matches[0]
                    out = reference
        except _LOAD_ERRORS as error:
            self.verified[key] = False
            log.warning("RS Anima Boost: using native text attention (%s)", error)
            return native(q, k, v, bias)
        if count is not None:
            count('ada_flash' if checked else 'ada_flash_check', n)
        counter = 'text_masked_calls' if masked else 'text_flash_calls'
        self.audit[counter] = self.audit.get(counter, 0) + 1
        return out
