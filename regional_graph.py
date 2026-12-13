# SPDX-License-Identifier: GPL-3.0-only
"""Sample-local CUDA graph for the repeated, pure Q/K/V routing inside a U-Net."""
import logging
import math
import torch

from .routing import BoxGroups, route_cross, sdpa
from .universal_boost import count, current, _pause

log = logging.getLogger(__name__)


def _plan(groups, lengths):
    cells = groups.cells if isinstance(groups, BoxGroups) else [((i,), ids) for i, ids in enumerate(groups)]
    offsets = [lengths[0]]
    for n in lengths[1:]:
        offsets.append(offsets[-1] + n)
    return [(tuple((offsets[i], offsets[i+1]) for i in slots), ids) for slots, ids in cells]


class _Cross:
    # Only static addresses and the token partition survive a replay. Real
    # diffusion inputs and all schedule-dependent values are copied each time.
    def __init__(self, tensors, groups, lengths, kinds, prior, gain, stream):
        self.inputs = [t.clone() for t in tensors]
        self.cells = _plan(groups, lengths)
        self.kinds = tuple(kinds)
        self.common = lengths[0]
        # Multiplying by a device scalar changes rounding for non-representable
        # gains. Apply the Python scalar in the original op before each replay.
        self.scale_values(gain)
        self.prior = tensors[0].new_empty(())
        self.schedule = None
        self.update(prior, gain)
        self.graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device=stream.device)
        side.wait_stream(stream)
        try:
            with torch.cuda.stream(side):
                self.compute()
                self.graph.capture_begin(capture_error_mode='thread_local')
                try:
                    self.output = self.compute()
                finally:
                    self.graph.capture_end()
        finally:
            stream.wait_stream(side)

    def scale_values(self, gain):
        if gain != 1.:
            self.inputs[2][:, self.common:].mul_(gain)

    def update(self, prior, gain):
        if self.schedule != (prior, gain):
            self.prior.fill_(-math.inf if prior == 0. else math.log(prior / self.common))
            self.schedule = prior, gain

    def compute(self):
        q, k, v = self.inputs
        n = self.common
        result = q.new_empty((*q.shape[:2], q.shape[2] * q.shape[3]))
        for i, kind in enumerate(self.kinds):
            qb, kb, vb = (part[i:i+1] for part in (q, k, v))
            if kind == 1:
                result[i:i+1] = sdpa(qb, kb[:, :n], vb[:, :n])
                continue
            for slices, ids in self.cells:
                if not slices:
                    result[i:i+1, ids] = sdpa(qb[:, ids], kb[:, :n], vb[:, :n])
                    continue
                keys = torch.cat([kb[:, :n], *(kb[:, a:b] for a, b in slices)], 1)
                values = torch.cat([vb[:, :n], *(vb[:, a:b] for a, b in slices)], 1)
                bias = q.new_empty((1, keys.shape[1]))
                bias[:, :n].copy_(self.prior)
                offset = n
                for a, b in slices:
                    bias[:, offset:offset + b-a] = math.log(1. / (len(slices) * (b-a)))
                    offset += b-a
                result[i:i+1, ids] = sdpa(qb[:, ids], keys, values, bias)
        return result

    def replay(self, tensors, prior, gain):
        self.update(prior, gain)
        for dst, src in zip(self.inputs, tensors):
            dst.copy_(src)
        self.scale_values(gain)
        self.graph.replay()
        return self.output.clone()


def regional_cross(q, k, v, groups, lengths, kinds, prior, gain):
    def native():
        return route_cross(q, k, v, groups, lengths, kinds, weights=(prior, 1.), character_gain=gain)

    cache = current()
    tensors = q, k, v
    if (cache is None or not q.is_cuda or k.shape != v.shape or q.shape[0] != k.shape[0]
            or q.shape[2:] != k.shape[2:] or sum(lengths) != k.shape[1] or len(kinds) != q.shape[0]
            or len(lengths) != len(groups) + 1 or any(n <= 0 for n in lengths)
            or any(kind not in (0, 1) for kind in kinds) or not (1 <= gain <= 3 and 0 <= prior <= 1)
            or q.device != cache.stream.device or not torch.is_inference_mode_enabled()
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
            or torch.is_autocast_enabled('cuda') or torch.cuda.current_stream(q.device) != cache.stream
            or q.dtype not in (torch.float16, torch.bfloat16)
            or any(type(t) is not torch.Tensor or not t.is_contiguous() or t.is_neg() or t.dtype != q.dtype
                   or t.device != q.device for t in tensors)):
        return native()
    partition = tuple(groups.cells) if isinstance(groups, BoxGroups) else tuple(groups)
    from .anima_boost_blackwell import sdpa_configuration
    key = (partition, tuple(lengths), tuple(kinds), q.shape, k.shape, q.dtype, sdpa_configuration(),
           torch.are_deterministic_algorithms_enabled())
    entry = cache.graphs.get(key)
    if entry is False:
        return native()
    if entry is None:
        # Allow native SDPA to initialise for every layout before capture.
        if len(cache.graphs) < 8:
            cache.graphs[key] = True
        return native()
    if entry is True:
        expected = native()
        cache.graphs[key] = False
        estimate = 5 * sum(t.nbytes for t in tensors) + 8 * 1024**2
        if (estimate + cache.reserved > cache.budget or len(getattr(groups, 'cells', groups)) > 16
                or not torch.backends.cuda.mem_efficient_sdp_enabled()):
            count('graph_skips')
            return expected
        try:
            with torch.cuda.device(q.device), _pause():
                entry = _Cross(tensors, groups, lengths, kinds, prior, gain, cache.stream)
                result = entry.replay(tensors, prior, gain)
                if torch.equal(result.view(torch.int16), expected.view(torch.int16)):
                    cache.graphs[key] = entry
                    cache.reserved += estimate
                    count('graph_captures')
                else:
                    count('graph_mismatches')
        except RuntimeError as error:
            count('graph_fallbacks')
            log.warning("RS regional graph unavailable (%s)", error)
        return expected
    count('graph_replays')
    return entry.replay(tensors, prior, gain)
