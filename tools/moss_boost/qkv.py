# SPDX-License-Identifier: GPL-3.0-only
"""Compile the INT8 QKV, RMSNorm and RoPE kernel for MOSS Image."""

import triton
import triton.language as tl


@triton.jit
def _halves(x, rows: tl.constexpr, heads: tl.constexpr, half: tl.constexpr):
    return tl.split(x.reshape((rows, heads, 2, half)).permute((0, 1, 3, 2)))


@triton.jit
def _rope_pair(a, b, row, lane, freqs, n, weight, inv,
               offset: tl.constexpr, symmetric: tl.constexpr):
    index = lane + offset
    lo = tl.load(weight + index)
    hi = tl.load(weight + index + 64)
    a = ((a * inv) * lo).to(tl.bfloat16).to(tl.float32)
    b = ((b * inv) * hi).to(tl.bfloat16).to(tl.float32)
    ptr = freqs + (row[:, None, None] * 64 + index) * 4
    valid = row[:, None, None] < n
    f0, f2 = tl.load(ptr, valid, 0), tl.load(ptr + 2, valid, 0)
    if symmetric:
        f1, f3 = -f2, f0
    else:
        f1, f3 = tl.load(ptr + 1, valid, 0), tl.load(ptr + 3, valid, 0)
    return tl.fma(f0, a, f1 * b), tl.fma(f2, a, f3 * b)


@triton.jit
def _caption_pair(a, b, row, lane, angles,
                  image, BOUNDARIES: tl.constexpr, end0, end1):
    caption = tl.full(row.shape, -1, tl.int32)
    if len(BOUNDARIES) == 0:
        caption = tl.where((row >= image) & (row < end0), 0, caption)
        caption = tl.where((row >= end0) & (row < end1), 1, caption)
    else:
        for i in tl.static_range(len(BOUNDARIES) - 1):
            if i == 0:
                caption = tl.where((row >= image) & (row < BOUNDARIES[i]), i, caption)
            else:
                caption = tl.where((row >= BOUNDARIES[i - 1]) & (row < BOUNDARIES[i]), i, caption)
    active = (caption[:, None, None] >= 0) & (lane >= 16)
    ptr = angles + caption[:, None, None] * 32 + lane - 16
    cosine = tl.load(ptr, active, 1.)
    sine = tl.load(ptr + 16, active, 0.)
    low, high = a.to(tl.bfloat16).to(tl.float32), b.to(tl.bfloat16).to(tl.float32)
    return tl.where(active, low * cosine - high * sine, a), tl.where(active, high * cosine + low * sine, b)


@triton.jit(do_not_specialize=["row_count", "caption_end0", "caption_end1", "runtime_image"])
def _qkv(ad, wd, xs, ws, wq, wk, f, q, k, v, M: tl.constexpr,
         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
         GROUP: tl.constexpr, STAGES: tl.constexpr, angles=None,
         IMAGE: tl.constexpr = 0, BOUNDARIES: tl.constexpr = (), query_order=None,
         row_count=0, caption_end0=0, caption_end1=0, runtime_image=0,
         symmetric_rope: tl.constexpr = False, pointer_inputs: tl.constexpr = False):
    if M:
        rows = M
    else:
        rows = row_count
    row_tiles = tl.cdiv(rows, BM)
    NT: tl.constexpr = 9216 // BN
    NH: tl.constexpr = BN // 128
    tile = tl.program_id(0)
    band = tile // (GROUP * NT)
    first = band * GROUP
    group_rows = tl.minimum(row_tiles - first, GROUP)
    within = tile % (GROUP * NT)
    row = (first + within % group_rows) * BM
    col = (within // group_rows) * BN
    total = tl.full((BM, BN), 0, tl.int32)
    ri = row + tl.arange(0, BM)
    ci = col + tl.arange(0, BN)
    ki = tl.arange(0, BK)
    for step in tl.range(3072 // BK, num_stages=STAGES):
        if pointer_inputs:
            a = tl.load(ad + ri[:, None] * 3072 + (step * BK + ki)[None, :],
                        ri[:, None] < rows, 0)
            b = tl.load(wd + ci[:, None] * 3072 + (step * BK + ki)[None, :])
        else:
            a = ad.load([row, step * BK])
            b = wd.load([col, step * BK])
        total = tl.dot(a, b.T, total)
    ri = row + tl.arange(0, BM)
    ci = col + tl.arange(0, BN)
    sr = tl.load(xs + ri, ri < rows, 0)
    sc = tl.load(ws + ci)
    value = ((total.to(tl.float32) * sr[:, None]) * sc[None, :]).to(tl.bfloat16)

    if col < 6144:
        left, right = _halves(value.to(tl.float32), BM, NH, 64)
        a, b = _halves(left, BM, NH, 32)
        c, d = _halves(right, BM, NH, 32)
        sums = tl.fma(a, a, 0.)
        sums = tl.fma(b, b, sums)
        sums = tl.fma(c, c, sums)
        sums = tl.fma(d, d, sums)
        for half in tl.static_range(4, -1, -1):
            u, z = _halves(sums, BM, NH, 1 << half)
            sums = u + z
        inv = tl.rsqrt(tl.fma(sums, 0.0078125, 1.e-6))
        lane = tl.arange(0, 32)[None, None, :]
        weight = wq if col < 3072 else wk
        ar, cr = _rope_pair(a, c, ri, lane, f, rows, weight, inv, 0, symmetric_rope)
        br, dr = _rope_pair(b, d, ri, lane, f, rows, weight, inv, 32, symmetric_rope)
        if angles is not None:
            image = IMAGE if IMAGE else runtime_image
            if row + BM > image:
                ar, cr = _caption_pair(ar, cr, ri, lane, angles, image, BOUNDARIES,
                                       caption_end0, caption_end1)
        if query_order is not None:
            store_row = tl.load(query_order + ri, (ri < rows) & (col < 3072), 0)
            store_row = tl.where(col < 3072, store_row, ri)
        else:
            store_row = ri
        base = store_row[:, None, None] * 3072 + col % 3072 + tl.arange(0, NH)[None, :, None] * 128 + lane
        dest = q if col < 3072 else k
        bounds = ri[:, None, None] < rows
        tl.store(dest + base, ar, bounds)
        tl.store(dest + base + 32, br, bounds)
        tl.store(dest + base + 64, cr, bounds)
        tl.store(dest + base + 96, dr, bounds)
    else:
        tl.store(v + ri[:, None] * 3072 + ci[None, :] - 6144, value, ri[:, None] < rows)
