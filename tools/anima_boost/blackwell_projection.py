# SPDX-License-Identifier: GPL-3.0-only
"""BF16 TMA projections with stock Anima epilogues."""

import triton
import triton.language as tl


@triton.jit
def _gemm(X, W, Y, Gelu, Residual, Gate, image_tokens,
          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
          TOKENS: tl.constexpr, GROUP: tl.constexpr, EPILOGUE: tl.constexpr, STAGES: tl.constexpr,
          BATCH_GRID: tl.constexpr):
    if BATCH_GRID:
        batch = tl.program_id(1)
        rows = image_tokens
    else:
        batch = 0
        rows = M
    mt = (rows + TM - 1) // TM
    nt: tl.constexpr = triton.cdiv(N, TN)
    tile = tl.program_id(0)
    group = tile // (GROUP * nt)
    group_start = group * GROUP
    group_m = tl.minimum(mt - group_start, GROUP)
    m = group_start + (tile % (GROUP * nt)) % group_m
    n = (tile % (GROUP * nt)) // group_m
    acc = tl.full((TM, TN), 0, tl.float32)
    for i in tl.range(0, triton.cdiv(K, TK), num_stages=STAGES):
        a = X.load([batch * rows + m * TM, i * TK])
        b = W.load([n * TN, i * TK])
        acc = tl.dot(a, b.T, acc)
    y = acc.to(tl.bfloat16)
    r = m * TM + tl.arange(0, TM)
    c = n * TN + tl.arange(0, TN)
    address = (batch * rows + r[:, None]) * N + c[None, :]
    valid = r[:, None] < rows
    if EPILOGUE == 1:
        y = tl.load(Gelu + y.to(tl.uint16, bitcast=True).to(tl.int32))
    if EPILOGUE == 2:
        if BATCH_GRID:
            gate = tl.load(Gate + batch * N + c[None, :]).to(tl.float32)
        else:
            gate = tl.load(Gate + (r[:, None] // TOKENS) * N + c[None, :], valid, 0).to(tl.float32)
        residual = tl.load(Residual + address, valid, 0).to(tl.float32)
        y = tl.fma(gate, y.to(tl.float32), residual).to(tl.bfloat16)
    tl.store(Y + address, y, valid)


@triton.jit
def gemm(X, W, Y, Gelu, Residual, Gate,
         M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
         TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
         TOKENS: tl.constexpr, GROUP: tl.constexpr, EPILOGUE: tl.constexpr, STAGES: tl.constexpr):
    _gemm(X, W, Y, Gelu, Residual, Gate, 0, M, N, K, TM, TN, TK, TOKENS, GROUP, EPILOGUE, STAGES, False)


@triton.jit
def runtime_ffn(X, W, Y, Gelu, Residual, Gate, image_tokens,
                N: tl.constexpr, K: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
                GROUP: tl.constexpr, EPILOGUE: tl.constexpr, STAGES: tl.constexpr):
    # Each grid row owns one CFG item. Mask the last tile even when its input
    # descriptor can read across the boundary into the next item.
    _gemm(X, W, Y, Gelu, Residual, Gate, image_tokens,
          0, N, K, TM, TN, TK, 0, GROUP, EPILOGUE, STAGES, True)


@triton.jit
def exact_rsqrt(x):
    return tl.inline_asm_elementwise("rsqrt.approx.ftz.f32 $0, $1;", constraints="=f,f",
                                     args=[x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def rope_head(y, Scale, Freq, row, m_tile: tl.constexpr, TOKENS: tl.constexpr,
              EPS: tl.constexpr):
    values = y.to(tl.float32)
    lanes_first = values.reshape((m_tile,4,32)).permute(0,2,1)
    even, odd = tl.split(lanes_first.reshape((m_tile,32,2,2)))
    v0, v2 = tl.split(even)
    v1, v3 = tl.split(odd)
    # Match ComfyKitchen: four values per lane, then a 32-lane reduction.
    squared = tl.fma(v1,v1,v0*v0)
    squared = tl.fma(v2,v2,squared)
    squared = tl.fma(v3,v3,squared)
    lanes = tl.arange(0,32)
    for distance in tl.static_range(5):
        other = tl.broadcast_to((lanes ^ (16 >> distance))[None, :], (m_tile,32))
        squared = squared + tl.gather(squared, other, axis=1)
    inv = exact_rsqrt(tl.fma(squared, 1/128., EPS))
    inv = tl.broadcast_to(inv[:,None,:], (m_tile,4,32)).reshape((m_tile,128))
    scale = tl.load(Scale + tl.arange(0,128)).to(tl.float32)
    normalized = ((values * inv) * scale[None, :]).to(tl.bfloat16).to(tl.float32)
    lo, hi = tl.split(normalized.reshape(m_tile, 2, 64).permute(0,2,1))
    angle = Freq + (row[:,None] % TOKENS)*256 + tl.arange(0,64)[None,:]*4
    c0, s0, s1, c1 = (tl.load(angle), tl.load(angle+1), tl.load(angle+2), tl.load(angle+3))
    out_lo = tl.fma(c0, lo, s0 * hi).to(tl.bfloat16)
    out_hi = tl.fma(s1, lo, c1 * hi).to(tl.bfloat16)
    return tl.join(out_lo,out_hi).permute(0,2,1).reshape((m_tile,128))


@triton.jit
def norm_projection(X, W, Scale, Freq, Out, M: tl.constexpr,
                    TOKENS: tl.constexpr, TM: tl.constexpr, TK: tl.constexpr,
                    STAGES: tl.constexpr, EPS: tl.constexpr, GROUP: tl.constexpr):
    mt: tl.constexpr = triton.cdiv(M,TM)
    p = tl.program_id(0)
    first_row = (p // (GROUP * 16)) * GROUP
    group = tl.minimum(mt - first_row, GROUP)
    m = first_row + (p % (GROUP*16)) % group
    h = (p % (GROUP*16)) // group
    acc = tl.full((TM,128),0,tl.float32)
    for index in tl.range(0, 2048//TK, num_stages=STAGES):
        a = X.load([m*TM,index*TK])
        b = W.load([h*128,index*TK])
        acc = tl.dot(a, b.T, acc)
    row = m*TM + tl.arange(0,TM)
    val = acc.to(tl.bfloat16)
    val = rope_head(val, Scale, Freq, row, TM, TOKENS, EPS)
    tl.store(Out + row[:,None]*2048 + h*128 + tl.arange(0,128)[None,:], val, (row<M)[:,None])
