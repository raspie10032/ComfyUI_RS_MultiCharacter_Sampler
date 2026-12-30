# SPDX-License-Identifier: GPL-3.0-only
"""Fused image projections and replayable caption affinity for one RS job."""

import logging
import math
from functools import partial

import torch
from torch.nn import functional as F

from .anima_boost_cuda import _capturing
from .token_lora import caption_affinity, caption_constants, prepare_factors, selected_caption_affinity


log = logging.getLogger(__name__)
TOKEN_BOOST_KEY = "rs_anima_token_boost"
_PROJECTION_SHAPES = {'qkv': (2048, 2048), 'output': (2048, 2048),
                      'ffn_up': (8192, 2048), 'ffn_down': (2048, 8192)}


def supports_image_tokens(tokens):
    # Anima's patch grid uses 16x16 image pixels per token. Include the
    # standard RS node's 1536x768 canvas.
    return 3072 <= tokens <= 4608 and tokens % 16 == 0


def _short_affinity(q, k, groups, *, out):
    if k.shape[1] > 128:
        return selected_caption_affinity(q, k, groups, out=out)
    keys = k.transpose(1, 2).float().transpose(-1, -2)
    logits = (q.transpose(1, 2).float() @ keys) * (1 / math.sqrt(q.shape[-1]))
    exp = (logits - logits.amax(dim=-1, keepdim=True)).exp()
    # Keep the original projection geometry for each 256-query reduction.
    mass = torch.cat([part.contiguous() @ groups for part in exp.split(256, dim=2)], dim=2)
    return torch.mean(mass / mass.sum(-1, keepdim=True).clamp_min(1e-12), 1, out=out)


class TokenBoost:
    def __init__(self, router, capability, audit):
        self.router = router
        self.capability = capability
        self.audit = audit
        self.regional = capability in ((8, 9), (12, 0))
        self.verified = {}
        self.graphs = {}
        self.gelu = None
        self.graph_failed = False

    def clear(self):
        self.graphs.clear()
        self.gelu = None

    def _factors(self, layer, x):
        binding = vars(layer).get('forward')
        state = self.router.active
        if (state is None or len(state['positive']) != 1 or x.shape[0] != len(state['kinds'])):
            return None
        positive = state['positive'][0]
        if binding is None:
            if layer.comfy_force_forward:
                return None
            return (), positive
        if (not isinstance(binding, partial) or binding.func != self.router.linear
                or binding.keywords or len(binding.args) != 4):
            return None
        original, adapters, role, parent = binding.args
        if (getattr(original, '__func__', None) is not type(layer).forward
                or role != 'image' or len(adapters) > 2):
            return None

        factors = []
        image = x[positive:positive + 1]
        for name, adapter in adapters:
            if (getattr(adapter, 'rs_mc_is_lokr', False) or getattr(adapter, 'rs_mc_offset', None) is not None
                    or adapter.weights[0].shape != (layer.out_features, 32)
                    or adapter.weights[1].shape != (32, layer.in_features)
                    or not adapter.weights[0].is_contiguous()):
                return None
            key = (id(adapter), x.device, x.dtype)
            prepared = self.router.prepared.get(key)
            if prepared is None:
                prepared = self.router.prepared[key] = prepare_factors(adapter, x)
            weights = self.router.coefficients(name, role, parent, image)
            up, down, alpha = prepared.weights[:3]
            scale = 1. if alpha is None else alpha / down.shape[0]
            factors.append((down, weights * scale, up))
        projections = self._down_projections(image, [down for down, _, _ in factors])
        return tuple((low * scale, up) for low, (_, scale, up) in zip(projections, factors)), positive

    def _slot_down(self, x, matrices, key):
        # Wider GEMMs can select a different reduction. Keep unfamiliar
        # geometries separate and verify each new grouping before reuse.
        width = x.shape[-1]
        group = 1
        if x.numel() // width == 4096 and width in (2048, 8192):
            if self.capability == (8, 9):
                group = 8 if width == 2048 else 4
            elif width == 2048:
                group = 10
        if group == 1:
            return [F.linear(x, w) for w in matrices]
        lows = []
        for i in range(0, len(matrices), group):
            chunk = matrices[i:i + group]
            if len(chunk) == 1:
                lows.append(F.linear(x, chunk[0]))
            else:
                lows.extend(F.linear(x, torch.cat(chunk)).chunk(len(chunk), dim=-1))
        if key not in self.verified:
            separate = torch.cat([F.linear(x, w) for w in matrices], dim=-1)
            if not torch.equal(torch.cat(lows, dim=-1).view(torch.int16), separate.view(torch.int16)):
                raise RuntimeError('BF16 grouped down projection differs from native operators')
        return lows

    def slot_delta(self, adapters, role, parent, x, base):
        """Apply the positive row's updates in order, before any post-hooks."""
        if (not self.regional or not 3 <= len(adapters) <= 10 or role not in ('image', 'text')
                or not x.is_cuda or x.dtype != torch.bfloat16 or base.dtype != x.dtype
                or x.device != base.device or x.shape[0] != 1 or not x.is_contiguous()
                or x.data_ptr() % 16 or x.is_neg() or torch.is_grad_enabled()
                or torch.is_autocast_enabled('cuda') or torch.compiler.is_compiling()
                or x.shape[-1] not in (1024, 2048, 8192) or base.shape[-1] not in (2048, 8192)
                or base.shape[:-1] != x.shape[:-1] or not base.is_contiguous()
                or not 0 < x.numel() // x.shape[-1] <= 16384):
            return None
        ranks = tuple(adapter.weights[1].shape[0] for _, adapter in adapters
                      if not getattr(adapter, 'rs_mc_is_lokr', False)
                      and getattr(adapter, 'rs_mc_offset', None) is None
                      and adapter.weights[1].ndim == 2)
        if len(ranks) != len(adapters) or any(r not in (8, 16, 32, 64, 128) for r in ranks):
            return None
        # Tiny GEMVs and SM120 rank-64 wide FFNs can use a different
        # native reduction. Avoid relying on a zero first update to detect it.
        if max(ranks) > 32 and x.numel() // x.shape[-1] < 16:
            return None
        # Split around native rank-64 updates on SM120 instead of discarding
        # all eligible neighbours. Never reorder the additions.
        split = self.capability == (12, 0) and 64 in ranks and base.shape[-1] == 8192
        if split and not any(64 not in ranks[i:i+3] for i in range(len(ranks) - 2)):
            return None
        key = ('slots', role, x.device, x.shape, base.shape, ranks,
               torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        if self.verified.get(key) is False:
            return None
        from .anima_boost_cuda import slot_updates

        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                return None
        parts = []
        for (name, adapter), rank in zip(adapters, ranks):
            if (adapter.weights[0].shape != (base.shape[-1], rank)
                    or adapter.weights[1].shape != (rank, x.shape[-1])):
                return None
            ident = (id(adapter), x.device, x.dtype)
            prepared = self.router.prepared.get(ident)
            if prepared is None:
                prepared = self.router.prepared[ident] = prepare_factors(adapter, x)
            up, down, alpha = prepared.weights[:3]
            if not down.is_contiguous() or down.data_ptr() % 16 or down.is_neg():
                return None
            weights = self.router.coefficients(name, role, parent, x)
            parts.append((down, weights * (1. if alpha is None else alpha / rank), up))
        try:
            # Only rank-32 downs have a verified grouped reduction.
            matrices = [down for down, _, _ in parts if down.shape[0] == 32]
            grouped = iter(self._slot_down(x, matrices, key) if matrices else ())
            factors = []
            for down, scale, up in parts:
                low = next(grouped) if down.shape[0] == 32 else F.linear(x, down)
                factors.append((low * scale, up))
            # Apply alpha at native rank. Pad only the operands of the up
            # projection and keep the original factors for the reference.
            inputs = factors
            if min(ranks) < 32:
                inputs = [(F.pad(h, (0, 32 - rank)), F.pad(w, (0, 32 - rank))) if rank < 32 else (h, w)
                          for (h, w), rank in zip(factors, ranks)]
            if split:
                result, start, calls, wide = base, 0, 0, 0
                for i, rank in enumerate((*ranks, None)):
                    if rank not in (64, None):
                        continue
                    if i - start >= 3:
                        result = slot_updates(result, inputs[start:i])
                        calls += 1
                        wide += int(128 in ranks[start:i])
                    else:
                        for hidden, up in factors[start:i]:
                            result = result + F.linear(hidden, up)
                    if rank == 64:
                        result = result + F.linear(*factors[i])
                    start = i + 1
            else:
                result = slot_updates(base, inputs)
                calls, wide = 1, int(max(ranks) > 32)
            if key not in self.verified:
                expected = base
                for hidden, up in factors:
                    expected = expected + F.linear(hidden, up)
                if not torch.equal(result.view(torch.int16), expected.view(torch.int16)):
                    raise RuntimeError('BF16 slot update differs from native operators')
                self.verified[key] = True
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, ValueError, KeyError, OSError) as error:
            self.verified[key] = False
            log.warning('RS Anima Boost: using native slot updates for %s (%s)', key, error)
            return None
        self.audit['slot_update_calls'] = self.audit.get('slot_update_calls', 0) + calls
        if wide:
            self.audit['slot_wide_calls'] = self.audit.get('slot_wide_calls', 0) + wide
        return result

    def _down_projections(self, image, matrices):
        # Keep the wide SM120 FFN projection on the original reduction path.
        if (len(matrices) == 2 and self.regional
                and (self.capability == (8, 9) or image.shape[-1] == 2048)
                and all(w.is_contiguous() and w.data_ptr() % 16 == 0 for w in matrices)):
            key = ('paired', image.device, image.shape, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
            if self.verified.get(key) is not False:
                pair = F.linear(image, torch.cat(matrices)).chunk(2, dim=-1)
                if key not in self.verified:
                    expected = tuple(F.linear(image, w) for w in matrices)
                    self.verified[key] = all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                                             for a, b in zip(expected, pair))
                    if not self.verified[key]:
                        return expected
                self.audit['paired_down_calls'] = self.audit.get('paired_down_calls', 0) + 1
                return pair
        return tuple(F.linear(image, w) for w in matrices)

    def project(self, layer, x, kind, *, activation=None, residual=None, gate=None, inside_forward=False):
        from comfy import ops

        out_width, in_width = _PROJECTION_SHAPES[kind]
        tokens = x.numel() // (x.shape[0] * x.shape[-1])
        if (not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16
                or x.shape[-1] != in_width or not supports_image_tokens(tokens)
                or type(layer) not in (ops.disable_weight_init.Linear, ops.manual_cast.Linear)
                or (layer._forward_hooks and not inside_forward) or layer._forward_pre_hooks
                or layer.weight_function or layer.bias_function
                or (residual is not None and (residual.shape != (*x.shape[:-1], out_width)
                    or not residual.is_contiguous() or residual.dtype != x.dtype or gate.dtype != x.dtype
                    or gate.shape != (*x.shape[:2], 1, 1, out_width)))):
            return None
        binding = vars(layer).get('forward')
        adapter_count = len(binding.args[1]) if (isinstance(binding, partial) and binding.func == self.router.linear
                                                 and len(binding.args) == 4) else 0
        key = (kind, x.device, x.shape, x.stride(), self.router.active['kinds'], adapter_count,
               torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        if self.verified.get(key) is False:
            return None

        if adapter_count > 2 or _capturing(x.device):
            return None
        ops.run_every_op()
        with ops.CastBiasWeightContext(layer, x, offloadable=True) as (weight, bias):
            if (bias is not None or weight is None or weight.device != x.device
                    or weight.dtype != x.dtype or not weight.is_contiguous() or weight.data_ptr() % 16
                    or weight.shape != (out_width, in_width)):
                return None
            ready = self._factors(layer, x)
            if ready is None:
                return None
            factors, positive = ready
            try:
                from .anima_boost_cuda import project

                if activation is not None and self.gelu is None:
                    codes = torch.arange(65536, device=x.device, dtype=torch.int32).to(torch.int16)
                    self.gelu = activation(codes.view(torch.bfloat16))
                output = project(x, weight, kind=kind, capability=self.capability,
                                 table=self.gelu if activation is not None else None,
                                 factors=factors, positive=positive, residual=residual,
                                 gate=gate.contiguous() if gate is not None else None)
                if key not in self.verified:
                    expected = F.linear(x, weight)
                    for hidden, up in factors:
                        row = expected[positive:positive + 1]
                        row.copy_(row + F.linear(hidden, up))
                    if activation is not None:
                        expected = activation(expected)
                    if residual is not None:
                        expected = torch.addcmul(residual, gate, expected)
                    if not torch.equal(output.view(torch.int16), expected.view(torch.int16)):
                        raise RuntimeError('BF16 output differs from native operators')
                    self.verified[key] = True
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as error:
                self.verified[key] = False
                log.warning('RS Anima Boost: using native %s on %s (%s)', kind, x.device, error)
                return None
        self.router.audit['adapter_calls'] += len(factors)
        self.audit[f'{kind}_calls'] += 1
        return output

    def attention(self, module, x, context, rope, options, core, *, text_kv=None):
        if (type(module) is not core.Attention or module.n_heads != 16 or module.head_dim != 128
                or module._forward_hooks or module._forward_pre_hooks
                or any(name in vars(module) for name in ('forward', 'compute_qkv', 'compute_attention'))):
            return module(x, context, rope_emb=rope, transformer_options=options)

        def project(layer, inputs, kind='qkv'):
            if self.regional and layer._forward_hooks and not layer._forward_pre_hooks:
                # SnapRef adds its delta in a post-hook. Let Module.__call__
                # run that hook once, after TokenRegionalLora.linear.
                state = self.router.active
                if 'hooked_projection' in state:
                    return layer(inputs)
                state['hooked_projection'] = (layer, self, kind)
                try:
                    return layer(inputs)
                finally:
                    del state['hooked_projection']
            output = self.project(layer, inputs, kind)
            return layer(inputs) if output is None else output

        if context is None:
            context = x
        q = project(module.q_proj, x).unflatten(-1, (16, 128))
        k, v = ((project(layer, context) if text_kv is None
                 else text_kv.project(layer, context, project, core.comfy.ops)).unflatten(-1, (16, 128))
                for layer in (module.k_proj, module.v_proj))
        v = module.v_norm(v)
        if module.is_selfattn and rope is not None:
            with core.comfy.ops.CastBiasWeightContext(module.q_norm, q, offloadable=True) as (q_scale, _), \
                    core.comfy.ops.CastBiasWeightContext(module.k_norm, k, offloadable=True) as (k_scale, _):
                q, k = core.comfy.quant_ops.ck.rms_rope_split_half(q, k, rope, q_scale, k_scale, module.q_norm.eps)
        else:
            q, k = module.q_norm(q), module.k_norm(k)
        tensors = tuple(core.AttentionTensorContainer(t) for t in (q, k, v))
        del q, k, v
        output = module.attn_op(*tensors, transformer_options=options, preferred_attention=module.comfy_attention)
        return module.output_dropout(project(module.output_proj, output, 'output'))

    def feed_forward(self, module, x, residual, gate, core):
        activation = module.activation
        if (type(module) is not core.GPT2FeedForward or 'forward' in vars(module)
                or module._forward_hooks or module._forward_pre_hooks
                or type(activation) is not torch.nn.GELU or activation.approximate != 'none'
                or 'forward' in vars(activation) or activation._forward_hooks or activation._forward_pre_hooks):
            return torch.addcmul(residual, gate, module(x).to(residual.dtype))

        hidden = self.project(module.layer1, x, 'ffn_up', activation=activation)
        if hidden is None:
            hidden = activation(module.layer1(x))
        output = self.project(module.layer2, hidden, 'ffn_down', residual=residual, gate=gate)
        return torch.addcmul(residual, gate, module.layer2(hidden).to(residual.dtype)) if output is None else output

    def affinity(self, q, k, lengths, spans, constants):
        if (self.graph_failed or not q.is_cuda or q.device != k.device or q.dtype != torch.bfloat16 or k.dtype != q.dtype
                or q.shape[0] != 1 or not supports_image_tokens(q.shape[1])
                or sum(lengths) != k.shape[1] or any(start >= stop for start, stop in spans)
                or torch.get_default_dtype() != torch.float32 or not torch.is_inference_mode_enabled()
                or torch.compiler.is_compiling() or torch.is_autocast_enabled('cuda')):
            return caption_affinity(q, k, lengths, spans, constants)
        with torch.cuda.device(q.device):
            if torch.cuda.is_current_stream_capturing():
                return caption_affinity(q, k, lengths, spans, constants)
            stream = torch.cuda.current_stream(q.device)
            key = (stream, q.shape, k.shape, q.stride(), k.stride(), tuple(lengths), tuple(spans),
                   torch.get_default_dtype(), torch.get_float32_matmul_precision())
            entry = self.graphs.get(key)
            if entry is None and len(self.graphs) >= 2:
                return caption_affinity(q, k, lengths, spans, constants)
            try:
                if entry is None:
                    heads, groups = caption_constants(q.device, q.shape[2], spans)
                    indices = torch.tensor([i for start, stop in spans for i in range(start, stop)], device=k.device)
                    query = q.new_empty((q.shape[0], q.shape[1], heads.numel(), q.shape[-1]))
                    selected = k.new_empty((k.shape[0], indices.numel(), k.shape[2], k.shape[-1]))
                    keys = k.new_empty((k.shape[0], indices.numel(), heads.numel(), k.shape[-1]))
                    # Keep the replay output in an allocation that can be released outside capture.
                    value = q.new_empty((q.shape[0], q.shape[1], len(spans)), dtype=torch.float32)
                    torch.index_select(q, 2, heads, out=query)
                    torch.index_select(k, 1, indices, out=selected)
                    torch.index_select(selected, 2, heads, out=keys)
                    compute = _short_affinity if self.regional else selected_caption_affinity
                    capture_stream = torch.cuda.Stream(device=q.device)
                    capture_stream.wait_stream(stream)
                    with torch.cuda.stream(capture_stream):
                        compute(query, keys, groups, out=value)
                    stream.wait_stream(capture_stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode='thread_local'):
                        compute(query, keys, groups, out=value)
                    graph.replay()
                    expected = caption_affinity(q, k, lengths, spans, constants)
                    if not torch.equal(value.view(torch.int32), expected.view(torch.int32)):
                        raise RuntimeError('FP32 caption affinity differs from native operators')
                    self.graphs[key] = (graph, value, heads, indices, query, selected, keys, groups)
                else:
                    graph, value, heads, indices, query, selected, keys, _groups = entry
                    torch.index_select(q, 2, heads, out=query)
                    torch.index_select(k, 1, indices, out=selected)
                    torch.index_select(selected, 2, heads, out=keys)
                    graph.replay()
                result = value.clone()
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, TypeError) as error:
                self.graph_failed = True
                self.graphs.clear()
                log.warning('RS Anima Boost: using native caption affinity on %s (%s)', q.device, error)
                return caption_affinity(q, k, lengths, spans, constants)
        self.audit['affinity_calls'] += 1
        return result
