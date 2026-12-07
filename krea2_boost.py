# SPDX-License-Identifier: GPL-3.0-only
"""Bit-checked CUDA fast paths for the native Krea 2 regional sampler."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, partial, wraps
from hashlib import sha256
import inspect
from io import StringIO
import textwrap
from threading import Lock
import tokenize
from zipfile import BadZipFile

import torch
from torch.nn import functional as F

from .anima_boost_cuda import supports_bundled_cuda_platform
from .token_lora import TokenRegionalLora, caption_constants, selected_caption_affinity


_ACTIVE = ContextVar('rs_krea2_boost', default=None)
_FORWARD_LOCK = Lock()
_KERNEL_ERRORS = (AttributeError, BadZipFile, ImportError, KeyError, NotImplementedError,
                  OSError, RuntimeError, TypeError, ValueError)

# These methods are replaced with specialized forwards. A changed native
# implementation must be reviewed before its replacement can be selected.
_KREA_METHODS = (
    ('SingleStreamDiT', '_forward', '821f078ae64aef12ff900fc5'),
    ('SingleStreamBlock', 'forward', '448fb98713ef85aa9536a9f7'),
    ('Attention', 'forward', '5cdd847b6d2397a145038e87'),
    ('SwiGLU', 'forward', '67861a76eba26316da9f54bb'),
    ('LastLayer', 'forward', 'e5523b69f537046f0746d7b9'),
    ('QKNorm', 'forward', 'e915602e5c3e3527c6f18986'),
    ('RMSNorm', 'forward', 'bc46cb8e0766fb2e48d85205'),
)
_LINEAR_FORWARD = 'c96c6dfa6a0e300ef18f474d'


@lru_cache(maxsize=64)
def _source_signature(method):
    try:
        code = textwrap.dedent(inspect.getsource(method))
        tokens = tuple((token.type, token.string) for token in tokenize.generate_tokens(StringIO(code).readline)
                       if token.type not in (tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER))
    except (OSError, TypeError, tokenize.TokenError):
        return None
    return sha256(repr(tokens).encode()).hexdigest()[:24]


def _plain(module, expected=None):
    return ((expected is None or type(module) is expected)
            and not module.training and 'forward' not in vars(module)
            and not module._forward_hooks and not module._forward_pre_hooks)


def _layout(tensor):
    return tensor.shape, tensor.stride(), tensor.dtype, tensor.device, tensor.data_ptr() % 16


def _same_bits(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def capture_grouped(router, q, k, grid):
    def affinity(query, keys, lengths, spans, constants):
        if sum(lengths) != keys.shape[1]:
            raise ValueError('Token LoRA caption layout has changed.')
        heads, groups = caption_constants(query.device, query.shape[2], spans) if constants is None else constants
        keys = torch.cat([keys[:, start:stop] for start, stop in spans], dim=1)
        kv_heads = heads // (query.shape[2] // keys.shape[2])
        return selected_caption_affinity(query.index_select(2, heads), keys.index_select(2, kv_heads), groups)

    router.capture(q, k, grid, affinity=affinity)


class KreaBoost:
    def __init__(self, device, audit):
        self.audit = audit
        self.device = torch.device(device)
        self.verified = {}
        self.geometry = {}
        self.core = None

        if (self.device.type != 'cuda' or torch.version.hip or not torch.cuda.is_available()
                or not supports_bundled_cuda_platform()
                or torch.cuda.get_device_capability(self.device) not in ((8, 9), (12, 0))):
            audit['fallback_reason'] = 'requires 64-bit Linux or Windows and NVIDIA CUDA SM 8.9 or 12.0'
            return
        if self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        try:
            from comfy.ldm.krea2 import model as core
            from comfy.ldm.modules.attention import attention_pytorch
            from comfy.quant_ops import QuantizedTensor
            from . import krea2_boost_cuda as kernels
        except ImportError:
            audit['fallback_reason'] = 'requires a compatible ComfyUI Krea 2 runtime'
            return
        if not all(_source_signature(getattr(getattr(core, cls, None), method, None)) == expected
                   for cls, method, expected in _KREA_METHODS):
            audit['fallback_reason'] = 'Krea 2 implementation has changed in this ComfyUI version'
            return
        self.core, self.kernels, self.quant_tensor = core, kernels, QuantizedTensor
        self.sdpa = getattr(attention_pytorch, '__wrapped__', attention_pytorch)

    def count(self, key, amount=1):
        self.audit[key] = self.audit.get(key, 0) + amount

    def _try(self, op, layout, native, candidate, *, reference_first=False):
        key = (op, layout)
        verified = self.verified.get(key)
        if verified is False:
            return native()
        reference = native() if verified is None and reference_first else None
        try:
            out = candidate()
        except _KERNEL_ERRORS as error:
            self.audit.setdefault('kernel_fallback_reason', str(error))
            self.verified[key] = False
            return native() if reference is None else reference
        if out is None:
            return native() if reference is None else reference
        if verified is None:
            if reference is None:
                reference = native()
            values = zip(reference, out, strict=True) if isinstance(reference, tuple) else ((reference, out),)
            verified = self.verified[key] = all(_same_bits(a, b) for a, b in values)
            self.count('bit_checks_passed' if verified else 'bit_checks_failed')
            if not verified:
                return reference
        self.count(op)
        return out

    def affine(self, norm, x, scale, shift):
        native = lambda: (1 + scale) * norm(x) + shift
        if not _plain(norm, self.core.RMSNorm) or not isinstance(norm.scale, torch.Tensor):
            return native()
        return self._try('norm_affine_calls', (*map(_layout, (x, norm.scale, scale, shift)), norm.eps),
                         native, lambda: self.kernels.norm_affine(norm, x, scale, shift))

    def residual(self, x, gate, raw):
        return self._try('residual_calls', tuple(map(_layout, (x, gate, raw))), lambda: x + gate * raw,
                         lambda: self.kernels.gated_residual(x, gate, raw))

    def _block(self, block, original, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options=None):
        if timestep_zero_index is not None:
            return original(x, vec, freqs, mask, timestep_zero_index, transformer_options)
        options = transformer_options or {}
        prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
        pre = self.affine(block.prenorm, x, prescale, preshift)
        x = self.residual(x, pregate, block.attn(pre, freqs, mask, transformer_options=options))
        del pre
        post = self.affine(block.postnorm, x, postscale, postshift)
        return self.residual(x, postgate, block.mlp(post))

    def _output(self, layer, original, x, tvec):
        scale, shift = layer.modulation(tvec)
        return layer.linear(self.affine(layer.norm, x, scale, shift))

    def _linear_supported(self, linear, token_forward):
        return (not linear.training and not (linear._forward_hooks or linear._forward_pre_hooks)
                and _source_signature(type(linear).forward) == _LINEAR_FORWARD
                and getattr(linear, 'quant_format', None) == 'float8_e4m3fn'
                and getattr(linear, 'layout_type', None) == 'TensorCoreFP8E4M3Layout'
                and getattr(linear, 'input_scale', None) is None
                and getattr(linear, 'pre_quant_scale', None) is None
                and 'forward_comfy_cast_weights' not in vars(linear) and '_forward' not in vars(linear)
                and not getattr(linear, 'comfy_force_cast_weights', False)
                and (token_forward or not ('forward' in vars(linear) or getattr(linear, 'comfy_force_forward', False)))
                and not linear._full_precision_mm and not (linear.weight_function or linear.bias_function))

    def _project(self, x, *linears):
        if x.dtype != torch.bfloat16 or x.ndim != 3 or not x.is_contiguous():
            return tuple(linear(x) for linear in linears)
        targets = []
        for linear in linears:
            wrapper = vars(linear).get('forward')
            token = (isinstance(wrapper, partial)
                     and getattr(wrapper.func, '__func__', None) is TokenRegionalLora.linear
                     and not wrapper.keywords and len(wrapper.args) == 4
                     and getattr(wrapper.args[0], '__func__', None) is type(linear).forward
                     and getattr(wrapper.args[0], '__self__', None) is linear)
            reuse = self._linear_supported(linear, token)
            targets.append((linear, wrapper if token else None, reuse))
        if sum(reuse for _, _, reuse in targets) < 2:
            return tuple(linear(x) for linear in linears)

        operands = None
        outputs = []
        input_layout = _layout(x)
        for linear, wrapper, reuse in targets:
            if not reuse:
                outputs.append(linear(x))
                continue
            base = wrapper.args[0] if wrapper is not None else linear

            def candidate():
                nonlocal operands
                if operands is None:
                    operands = self.quant_tensor.from_float(x.flatten(0, 1), 'TensorCoreFP8E4M3Layout', scale=None)
                return base(operands).reshape(*x.shape[:-1], linear.out_features)

            key = (input_layout, type(linear), linear.out_features, linear.bias is None)
            result = self._try('shared_fp8_calls', key, lambda: base(x), candidate)
            if wrapper is not None:
                # The adapter still consumes BF16 x and is applied once.
                result = wrapper.func(lambda _: result, *wrapper.args[1:], x)
            outputs.append(result)
        return tuple(outputs)

    def _ffn(self, layer, original, x):
        gate, up = self._project(x, layer.gate, layer.up)
        out = self._try('swiglu_calls', tuple(map(_layout, (gate, up))), lambda: F.silu(gate).mul_(up),
                        lambda: self.kernels.swiglu(gate, up))
        return layer.down(out)

    def _attention(self, layer, original, x, freqs=None, mask=None, transformer_options=None):
        options = transformer_options or {}
        if options.get('patches') or options.get('patches_replace'):
            return original(x, freqs, mask, transformer_options=options)
        q, k, v = self._project(x, layer.wq, layer.wk, layer.wv)
        gate = layer.gate(x)
        q = q.unflatten(-1, (layer.heads, layer.headdim)).transpose(1, 2)
        k, v = (t.unflatten(-1, (layer.kvheads, layer.headdim)).transpose(1, 2) for t in (k, v))

        def native():
            normed = layer.qknorm(q, k)
            return normed if freqs is None else self.core.apply_rope(*normed, freqs)

        def rotary():
            q_rotated = self.kernels.norm_rotary(qnorm, q, freqs)
            k_rotated = self.kernels.norm_rotary(knorm, k, freqs)
            if q_rotated is not None and k_rotated is not None:
                return q_rotated, k_rotated
            return None

        qnorm, knorm = layer.qknorm.qnorm, layer.qknorm.knorm
        if (x.dtype == torch.bfloat16 and freqs is not None and _plain(layer.qknorm, self.core.QKNorm)
                and all(_plain(norm, self.core.RMSNorm) for norm in (qnorm, knorm))):
            q, k = self._try('norm_rope_calls', (*map(_layout, (q, k, freqs, qnorm.scale, knorm.scale)),
                                                qnorm.eps, knorm.eps), native, rotary)
        else:
            q, k = native()
        route = getattr(options.get('optimized_attention_override'), '__self__', None)
        grouped = (getattr(route, 'krea_boost', None) is self and route.state is not None
                   and 'block_index' in options and options.get('cond_or_uncond') == [0])
        if not grouped and layer.kvheads != layer.heads:
            k, v = (t.repeat_interleave(layer.heads // layer.kvheads, dim=1) for t in (k, v))
        containers = tuple(self.core.AttentionTensorContainer(t) for t in (q, k, v))
        del q, k, v
        out = self.core.optimized_attention_masked(
            *containers, layer.heads, mask=mask, skip_reshape=True,
            preferred_attention=layer.comfy_attention, transformer_options=options)
        if x.dtype == torch.float16:
            return layer.wo(out * F.sigmoid(gate))
        gated = self._try('attention_gate_calls', tuple(map(_layout, (out, gate))), lambda: out * F.sigmoid(gate),
                          lambda: self.kernels.attention_gate(out, gate))
        return layer.wo(gated)

    def supports_compact_bias(self, original, q):
        return (_ACTIVE.get() is self and original is self.sdpa and q.device == self.device
                and q.dtype == torch.float16)

    @staticmethod
    def _attention_layout(q, k, v, heads, mask, kwargs):
        backends = torch.backends.cuda
        sdp = (backends.flash_sdp_enabled(), backends.mem_efficient_sdp_enabled(),
               backends.math_sdp_enabled(), backends.cudnn_sdp_enabled(),
               torch.are_deterministic_algorithms_enabled())
        return (heads, *map(_layout, (q, k, v)), _layout(mask) if mask is not None else None,
                sdp, kwargs.get('scale'), kwargs.get('skip_output_reshape'))

    def regional_attention(self, original, q, k, v, heads, mask, *, grouped, compact_bias, **kwargs):
        def native(bias):
            if grouped:
                keys, values = (t.repeat_interleave(heads // t.shape[1], dim=1) for t in (k, v))
            else:
                keys, values = k, v
            return original(q, keys, values, heads, mask=bias, **kwargs)

        gqa = grouped and original is self.sdpa and kwargs.get('skip_reshape')

        def grouped_attention():
            return original(q, k, v, heads, mask=mask, **{**kwargs, 'enable_gqa': True})

        if compact_bias and mask is not None and not mask.is_contiguous():
            layout = self._attention_layout(q, k, v, heads, mask, kwargs)
            dense = lambda: native(mask.contiguous())
            # Check each compact variant against the original dense, expanded path.
            key = ('compact_gqa_calls', layout)
            if gqa and self.verified.get(key) is not False:
                result = self._try(key[0], layout, dense, grouped_attention, reference_first=True)
                if self.verified.get(key):
                    self.count('compact_bias_calls')
                    self.count('gqa_calls')
                return result
            return self._try('compact_bias_calls', layout, dense, lambda: native(mask), reference_first=True)
        if gqa:
            layout = self._attention_layout(q, k, v, heads, mask, kwargs)
            return self._try('gqa_calls', layout, lambda: native(mask), grouped_attention)
        return native(mask)

    def _positions(self, module, original, positions):
        key = (_layout(positions), torch.cuda.current_stream(positions.device))
        previous = self.geometry.get(key)
        if previous is not None and _same_bits(previous[0], positions):
            self.count('rope_cache_hits')
            return previous[1]
        result = original(positions)
        self.geometry[key] = positions.clone(), result
        return result

    @contextmanager
    def forward_scope(self, routing, model, x, options):
        wrappers = options.get('wrappers', {})
        patcher = getattr(routing.base_model, 'current_patcher', None)
        torch_modules = torch.nn.modules.module
        if self.core is None:
            yield
            return
        if x.dtype == torch.float16:
            if routing.state is None:
                yield
                return
            attention = self.core.optimized_attention_masked
            if getattr(attention, '__wrapped__', attention) is not self.sdpa:
                self.audit.setdefault('fallback_reason', 'FP16 region boost requires ComfyUI PyTorch SDPA')
                yield
                return
            if not routing.dense_bias_exceeds_cache(x.element_size()):
                self.count('fp16_dense_bias_forwards')
                yield
                return
        if (x.device != self.device or x.dtype not in (torch.bfloat16, torch.float16)
                or not torch.is_inference_mode_enabled()
                or torch.is_autocast_enabled('cuda') or torch.cuda.is_current_stream_capturing()
                or type(model) is not self.core.SingleStreamDiT or model is not routing.reference_dm
                or not _plain(model) or '_forward' in vars(model)
                or torch_modules._global_forward_hooks or torch_modules._global_forward_pre_hooks
                or routing.pose_runtime is not None or routing.reference_latents
                or options.get('patches') or options.get('patches_replace') or options.get('callbacks')
                or wrappers.get('apply_model') or any(key != 'rs_multicharacter' or len(items) != 1
                    for key, items in wrappers.get('diffusion_model', {}).items())
                or patcher is None or patcher.current_hooks is not None or patcher.forced_hooks is not None
                or getattr(patcher, 'weight_wrapper_patches', None)
                or getattr(patcher, 'object_patches', None) or getattr(patcher, 'object_patches_backup', None)
                or patcher.model_options.get('model_function_wrapper')):
            self.audit.setdefault('fallback_reason', 'requires native BF16 or FP16 Krea 2 inference without active model hooks')
            yield
            return

        if not _FORWARD_LOCK.acquire(blocking=False):
            yield
            return
        token = _ACTIVE.set(self)
        installed = []

        def bind(module, expected, replacement):
            if not _plain(module, expected):
                return
            original = module.forward
            accelerated = partial(replacement, module, original)

            @wraps(original)
            def wrapped(*args, **kwargs):
                run = accelerated if _ACTIVE.get() is self else original
                return run(*args, **kwargs)

            installed.append((module, wrapped))
            module.forward = wrapped

        try:
            fused = x.dtype == torch.bfloat16
            for block in model.blocks:
                if fused:
                    bind(block, self.core.SingleStreamBlock, self._block)
                bind(block.attn, self.core.Attention, self._attention)
                if fused:
                    bind(block.mlp, self.core.SwiGLU, self._ffn)
            if fused:
                bind(model.last, self.core.LastLayer, self._output)
                bind(model.pe_embedder, self.core.EmbedND, self._positions)
            yield
        finally:
            for module, wrapped in reversed(installed):
                if vars(module).get('forward') is wrapped:
                    vars(module).pop('forward')
            _ACTIVE.reset(token)
            _FORWARD_LOCK.release()
