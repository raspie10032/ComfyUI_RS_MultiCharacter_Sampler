"""Fused MXFP8 MOSS FFN up/gate projection, SiTU and activation packing."""

import torch
import triton
import triton.language as tl

from .producer8 import store_pack


@triton.jit
def _paired(
    X, XS, WS,
    W,
    H,
    U,
    GAINS,
    PAIR,
    Y,
    V, S, BAD,
    T,
    M,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    PANEL: tl.constexpr,
    R: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    # A tile contains equally many value and gate columns. Combine both
    # panels into one tensor-core dot so X only needs to be loaded once.
    pm = (pid // (16384 // BN * GM)) * GM + pid % GM
    pn = (pid // GM) % (16384 // BN)
    if pm * BM >= M:
        return
    i = pm * BM + tl.arange(0, BM)
    j = tl.arange(0, BN)
    cols = pn * (BN // 2) + j // (PANEL * 2) * PANEL + j % PANEL + j // PANEL % 2 * 8192
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for t in range(0, 3072 // BK):
        x = tl.load(X + i[:, None] * 3072 + t * BK + k[None, :], i[:, None] < M, 0.0)
        w = tl.load(W + cols[:, None] * 3072 + t * BK + k[None, :])
        # Native SWIZZLE_32_4_4 scale offsets for 24 panels of 128 columns.
        z = tl.arange(0,4)
        ix = (i//128*24+t)*512+i%32*16+i//32%4*4
        iw = (cols//128*24+t)*512+cols%32*16+cols//32%4*4
        xs = tl.load(XS+ix[:,None]+z[None,:])
        ws = tl.load(WS+iw[:,None]+z[None,:])
        acc = tl.dot_scaled(x,xs,"e4m3",tl.trans(w),ws,"e4m3",acc)
    if GAINS is not None:
        acc = acc * tl.load(GAINS + cols)[None, :]
    base = acc.to(tl.bfloat16)
    pair = base
    paired_values = tl.reshape(pair, (BM, BN // (2 * PANEL), 2, PANEL))
    v, g = tl.split(tl.reshape(tl.permute(paired_values, (0, 1, 3, 2)), (BM, BN // 2, 2)))
    vv = tl.load(T + v.to(tl.uint16, bitcast=True).to(tl.int32))
    gg = tl.load(T + g.to(tl.uint16, bitcast=True).to(tl.int32) + 65536)
    jj = pn * (BN // 2) + tl.arange(0, BN // 2)
    val = (vv.to(tl.float32) * gg.to(tl.float32)).to(tl.bfloat16)

    if V is not None:
        store_pack(val, V, S, BAD, i, pn * (BN // 2), M, 8192, BM, BN // 2)


def run(a, b, h, u, table, scale, gains=None, *, bad=None):
    m = h.shape[0]
    pair = None
    y = None
    p = None
    if bad is not None:
        from .producer8 import buffers
        p = buffers(h, 8192, bad)
    _paired[(triton.cdiv(m, 1024) * 8 * 128,)](
        a.values, a.scales.view(torch.uint8), b.scales.view(torch.uint8), b.values,
        h, u, gains, pair, y, p.values if p else None, p.scales.view(torch.uint8) if p else None,
        bad, table, m, 128, 128, 128, 8, 64, 32, scale,
        num_warps=4, num_stages=2, enable_fp_fusion=False)
    return (pair, y, p) if p else (pair, y)
