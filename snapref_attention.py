# SPDX-License-Identifier: Apache-2.0
"""Adapted from ArcAnima/SnapRef 17f91ee, comfyui_nodes/snapref.
Extracted attention and CFG slicing for RS. See SNAPREF-CODE-LICENSE.
"""
import torch
import torch.nn.functional as F

def _lse_attention(q, k, v):
    """Fused attention with its log-sum-exp. q, k, v [B, H, S, D] -> out [B, H, S, D] (input dtype), lse [B, H, S, 1]."""
    if not (q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)):
        raise RuntimeError("no fused kernel")
    try:
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)[:2]
    except (RuntimeError, AttributeError):
        out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, False)[:2]
    return out, lse.float()[..., :q.shape[2], None]


def _lse_shared(q, kr, vr, lse_fn=None):
    """Run lse_fn(q, kr, vr) for q [n, H, S, D] against one shared reference K/V [1, H, R, D].
    Folds the n batch rows into the query length [1, H, n*S, D] so kr/vr are never expanded or copied per row."""
    if lse_fn is None:
        lse_fn = _lse_attention
    n, H, S, D = q.shape
    if n == 1:
        return lse_fn(q, kr, vr)
    o, l = lse_fn(q.transpose(0, 1).reshape(1, H, n * S, D), kr, vr)
    return o.reshape(H, n, S, D).transpose(0, 1), l.reshape(H, n, S, 1).transpose(0, 1)


_merge_unavailable = False


def _try_merge(parts, maximum, q):
    global _merge_unavailable
    if (_merge_unavailable or not q.is_cuda or torch.version.hip or torch.is_grad_enabled()
            or q.numel() < 1048576 or len(parts) > 9):
        return None
    try:
        from .snapref_merge import merge
        return merge(parts, maximum, q.dtype)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        import logging
        logging.getLogger(__name__).warning("SnapRef merge unavailable, using Torch", exc_info=True)
        _merge_unavailable = True
        return None


def _weighted_attention(q, k_t, v_t, kv_ref, sizes, biases):
    """softmax over [K_ref_1 + b_1; ...; K_ref_n + b_n; K_t] without materialising a mask: the target keys plus the
    references with b = 0 form one group, every other reference its own group; each group goes through the fused
    kernel, then the groups are merged by their log-sum-exp. q, k_t, v_t [B, S, H, D]; kv_ref the concatenated
    reference (k, v) [1, sum(sizes), H, D]. Returns [B, S, H * D]."""
    k_r, v_r = kv_ref
    B, S, H, D = q.shape
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    zero = [i for i, b in enumerate(biases) if b == 0.0]
    if zero:
        k0 = torch.cat([k_r[:, starts[i]:starts[i] + sizes[i]].expand(B, -1, -1, -1).to(q.dtype) for i in zero] + [k_t], dim=1)
        v0 = torch.cat([v_r[:, starts[i]:starts[i] + sizes[i]].expand(B, -1, -1, -1).to(q.dtype) for i in zero] + [v_t], dim=1)
    else:
        k0, v0 = k_t, v_t
    qh = q.transpose(1, 2)
    try:
        parts = [(0.0, *_lse_attention(qh, k0.transpose(1, 2), v0.transpose(1, 2)))]
        for i, b in enumerate(biases):
            if b != 0.0:
                kr_i = k_r[:, starts[i]:starts[i] + sizes[i]].to(q.dtype).transpose(1, 2)
                vr_i = v_r[:, starts[i]:starts[i] + sizes[i]].to(q.dtype).transpose(1, 2)
                parts.append((b, *_lse_shared(qh, kr_i, vr_i)))
    except RuntimeError:   # CPU / fp32 / no fused kernel: one masked SDPA over all keys
        return _masked_attention(q, k_t, v_t, kv_ref, sizes, biases)
    m = torch.stack([lse + b for b, _, lse in parts]).amax(dim=0)
    merged = _try_merge(parts, m, q)
    if merged is not None:
        return merged
    num, den = 0.0, 0.0
    for b, out, lse in parts:
        w = torch.exp(lse + b - m)
        num = num + w * out.float()
        den = den + w
    out = (num / den).to(q.dtype)
    return out.transpose(1, 2).reshape(B, S, H * D)


def _rows_attention(q, k_t, v_t, kv_ref, sizes, biases, rows, row_biases=None, sel=None, row_biases_t=None):
    """One call for a batch where only some rows read the reference (cond reads it, uncond does not): plain
    attention over the target keys for every row, plus the reference groups merged by log-sum-exp into the rows
    that read them. Rows without the reference get exactly the plain attention. row_biases: optional extra log bias
    per selected row, added to every reference group of that row (Fidelity: uncond rows at log(1 - f))."""
    B, S, H, D = q.shape
    qh, kt, vt = q.transpose(1, 2), k_t.transpose(1, 2), v_t.transpose(1, 2)
    try:
        out_t, lse_t = _lse_attention(qh, kt, vt)
    except RuntimeError:
        return _masked_attention(q, k_t, v_t, kv_ref, sizes, biases, rows, row_biases)
    if sel is None or sel.device != q.device:
        sel = torch.as_tensor(rows, dtype=torch.long, device=q.device)
    k_r, v_r = kv_ref
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    all_rows = len(rows) == B and list(rows) == list(range(B))
    qs = qh if all_rows else qh.index_select(0, sel)
    parts = [(0.0, out_t if all_rows else out_t.index_select(0, sel), lse_t if all_rows else lse_t.index_select(0, sel))]
    for i, b in enumerate(biases):
        kr = k_r[:, starts[i]:starts[i] + sizes[i]].to(q.dtype).transpose(1, 2)
        vr = v_r[:, starts[i]:starts[i] + sizes[i]].to(q.dtype).transpose(1, 2)
        parts.append((b, *_lse_shared(qs, kr, vr)))
    if row_biases is not None:
        extra = row_biases_t if (row_biases_t is not None and row_biases_t.device == q.device) else \
            torch.as_tensor(row_biases, device=q.device, dtype=torch.float32).view(-1, 1, 1, 1)
        parts = [parts[0]] + [(b + extra, o, lse) for b, o, lse in parts[1:]]   # target group stays at 0
    m = torch.stack([(lse + b).expand_as(parts[0][2]) for b, _, lse in parts]).amax(dim=0)
    if all_rows:
        merged = _try_merge(parts, m, q)
        if merged is not None:
            return merged
    num, den = 0.0, 0.0
    for b, o, lse in parts:
        w = torch.exp(lse + b - m)
        num, den = num + w * o.float(), den + w
    if all_rows:
        out = num / den
    else:
        out = out_t.float().clone()
        out.index_copy_(0, sel, num / den)
    return out.to(q.dtype).transpose(1, 2).reshape(B, S, H * D)


def _masked_attention(q, k_t, v_t, kv_ref, sizes, biases, rows=None, row_biases=None):
    """Reference implementation (and fallback) of _weighted_attention: SDPA with an additive key mask.

    rows: only these batch rows read the reference; row_biases: extra log bias per row in rows.
    Off CUDA the mask holds no -inf: MPS returns NaN (a black image) for -inf in an additive mask, although no
    query row is ever fully masked here. So off CUDA the keys are not padded, and rows that do not read the
    reference run as a separate plain call over the target keys. On CUDA nothing changes: keys are padded to a
    multiple of 16 (aligned mask rows for the memory-efficient kernel) and masked with -inf."""
    B, S, H, D = q.shape
    if rows is not None and not q.is_cuda:
        rows = list(rows)
        others = [r for r in range(B) if r not in rows]
        if others:
            out = q.new_empty(B, S, H * D)
            if rows:
                sel = torch.as_tensor(rows, device=q.device)
                out[sel] = _masked_attention(q[sel], k_t[sel], v_t[sel], kv_ref, sizes, biases,
                                             list(range(len(rows))), row_biases)
            o = torch.as_tensor(others, device=q.device)
            plain = F.scaled_dot_product_attention(q[o].transpose(1, 2), k_t[o].transpose(1, 2), v_t[o].transpose(1, 2))
            out[o] = plain.transpose(1, 2).reshape(len(others), S, H * D)
            return out
    k_r, v_r = kv_ref
    k = torch.cat([k_r.expand(B, *k_r.shape[1:]).to(q.dtype), k_t], dim=1).transpose(1, 2)
    v = torch.cat([v_r.expand(B, *v_r.shape[1:]).to(q.dtype), v_t], dim=1).transpose(1, 2)
    n = k.shape[2]
    pad = (-n) % 16 if q.is_cuda else 0
    if pad:
        k, v = F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
    mask = torch.zeros(B if rows is not None else 1, 1, 1, n + pad, device=q.device, dtype=q.dtype)
    start = 0
    for size, bias in zip(sizes, biases):
        mask[..., start:start + size] = bias
        start += size
    if rows is not None:
        selected = torch.zeros(B, device=q.device, dtype=torch.bool)
        selected[rows] = True
        mask[~selected, ..., :start] = float("-inf")
        if row_biases is not None:
            mask[rows, ..., :start] += torch.as_tensor(row_biases, device=q.device, dtype=q.dtype).view(-1, 1, 1, 1)
    if pad:
        mask[..., n:] = float("-inf")
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, attn_mask=mask.expand(B, H, S, n + pad))
    return out.transpose(1, 2).reshape(B, S, H * D)


def _chunk_tensor(value, sl, batch):
    return value[sl] if torch.is_tensor(value) and value.ndim and value.shape[0] == batch else value


def _chunk_kwargs(kwargs: dict, sl: slice, batch: int, chunk: int, chunks: int) -> dict:
    """The diffusion-model kwargs of one cond/uncond chunk of a split call. Extra conds arrive with the full
    batch (e.g. ppm NegPip's c_ppm_negpip_mask, [B, 512, 1]); passing them unsliced makes the inner wrappers
    see two rows for a one-row call (KSampler error with older ppm, NegPip silently skipped with newer)."""
    out = {}
    for key, value in kwargs.items():
        if key == "transformer_options" and isinstance(value, dict):
            value = dict(value)
            for name in ("cond_or_uncond", "uuids"):
                seq = value.get(name)
                if isinstance(seq, (list, tuple)) and len(seq) == chunks:
                    value[name] = [seq[chunk]]
            if "sigmas" in value:
                value["sigmas"] = _chunk_tensor(value["sigmas"], sl, batch)
        elif isinstance(value, (list, tuple)) and value and all(torch.is_tensor(v) for v in value):
            value = type(value)(_chunk_tensor(v, sl, batch) for v in value)
        else:
            value = _chunk_tensor(value, sl, batch)
        out[key] = value
    return out
