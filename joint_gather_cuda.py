# SPDX-License-Identifier: GPL-3.0-only
"""Gather the three contiguous per-region inputs in a single launch."""
import triton
import triton.language as tl


@triton.jit
def _pack(Q, K, V, IQ, IK, G, OQ, OK, OV, nq, nk, q_pitch, k_pitch, v_pitch,
          q_head, k_head, v_head, q_rows, D: tl.constexpr, TILE: tl.constexpr,
          GAIN: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    if row < q_rows:
        i = tl.load(IQ + row % nq)
        ptr = Q + i * q_pitch + (row // nq).to(tl.int64) * q_head
        tl.store(OQ + row * D + col, tl.load(ptr + col))
    else:
        r = row - q_rows
        j = r % nk
        i = tl.load(IK + j)
        head = (r // nk).to(tl.int64)
        kp = K + i * k_pitch + head * k_head
        vp = V + i * v_pitch + head * v_head
        key = tl.load(kp + col)
        value = tl.load(vp + col)
        if GAIN:
            value = value.to(tl.float32) * tl.load(G + j).to(tl.float32)
        tl.store(OK + r * D + col, key)
        tl.store(OV + r * D + col, value)


def launch(q, k, v, queries, keys, gain, axis):
    nq, nk = queries.numel(), keys.numel()
    width = q.shape[-1]
    th = min(512, width & -width)
    qrows = nq * (q.shape[1] if axis == 2 else 1)
    krows = nk * (k.shape[1] if axis == 2 else 1)
    outputs = (q.new_empty((*q.shape[:axis], nq, width)), k.new_empty((*k.shape[:axis], nk, width)),
               v.new_empty((*v.shape[:axis], nk, width)))
    _pack[(qrows + krows, width // th)](
        q, k, v, queries, keys, gain, *outputs, nq, nk,
        q.stride(axis), k.stride(axis), v.stride(axis), q.stride(1), k.stride(1), v.stride(1),
        qrows, width, th, gain is not None, num_warps=1 if th <= 128 else 4)
    return outputs
