# SPDX-License-Identifier: GPL-3.0-only
"""BF16 projection with ordered LoRA updates, GELU, or a gated residual."""
import triton
import triton.language as tl


@triton.jit
def _project(
    X, W, Table, A0, B0, A1, B1, Residual, Gate, Y, M, SPATIAL, POSITIVE_START, POSITIVE_COUNT,
    N: tl.constexpr, K: tl.constexpr,
    RM: tl.constexpr, RN: tl.constexpr, RK: tl.constexpr, GELU: tl.constexpr,
    DIFFS: tl.constexpr, RANK: tl.constexpr, GATED: tl.constexpr, TAIL: tl.constexpr, ADA_FFN: tl.constexpr,
):
    group_m: tl.constexpr = 1 if ADA_FFN else 8
    pid = tl.program_id(0)
    nm = tl.cdiv(POSITIVE_COUNT if TAIL else M, RM)
    nn: tl.constexpr = tl.cdiv(N, RN)
    group = pid // (group_m * nn)
    first_m = group * group_m
    span = tl.minimum(nm - first_m, group_m)
    row_start = (first_m + (pid % (group_m * nn)) % span) * RM
    if TAIL:
        batch_start = tl.program_id(1) * POSITIVE_COUNT
        row_start += batch_start
        row_end = batch_start + POSITIVE_COUNT
    else:
        row_end = M
    row = row_start + tl.arange(0, RM)
    col = ((pid % (group_m * nn)) // span) * RN + tl.arange(0, RN)
    red = tl.arange(0, RK)
    accum = tl.full((RM, RN), 0., tl.float32)
    for block in range(tl.cdiv(K, RK)):
        inner = block * RK + red
        x = tl.load(X + row[:, None]*K + inner[None, :], row[:, None] < row_end, other=0)
        w = tl.load(W + col[None, :]*K + inner[:, None], col[None, :] < N, other=0)
        accum = tl.dot(x, w, accum)
    intermediate = accum.to(tl.bfloat16)
    if DIFFS > 0:
        pos = row - POSITIVE_START
        # Aligned batch rows mean each CTA is entirely positive or negative.
        if (row_start >= POSITIVE_START) & (row_start < POSITIVE_START + POSITIVE_COUNT):
            rank = tl.arange(0, RANK)
            early = tl.load(A0 + pos[:, None] * RANK + rank[None, :], row[:, None] < row_end, 0)
            up = tl.load(B0 + col[None, :] * RANK + rank[:, None], col[None, :] < N, other=0)
            d0 = tl.dot(early, up).to(tl.bfloat16)
            intermediate = (intermediate.to(tl.float32) + d0.to(tl.float32)).to(tl.bfloat16)
            if DIFFS > 1:
                early = tl.load(A1 + pos[:, None] * RANK + rank[None, :], row[:, None] < row_end, 0)
                up = tl.load(B1 + col[None, :] * RANK + rank[:, None], col[None, :] < N, other=0)
                d1 = tl.dot(early, up).to(tl.bfloat16)
                intermediate = (intermediate.to(tl.float32) + d1.to(tl.float32)).to(tl.bfloat16)
    if GELU:
        index = intermediate.to(tl.uint16, bitcast=True).to(tl.int32)
        intermediate = tl.load(Table + index)
    if GATED:
        valid = (row[:, None] < row_end) & (col[None, :] < N)
        if ADA_FFN:
            # Whole image tiles and a single modulation row per sample.
            gate = tl.load(Gate + (row_start // SPATIAL) * N + col[None, :]).to(tl.float32)
        else:
            gate = tl.load(Gate + (row[:, None] // SPATIAL) * N + col[None, :], valid, 0).to(tl.float32)
        residual = tl.load(Residual + row[:, None] * N + col[None, :], valid, 0).to(tl.float32)
        intermediate = tl.fma(gate, intermediate.to(tl.float32), residual).to(tl.bfloat16)
    tl.store(Y + row[:, None]*N + col[None, :], intermediate, (row[:, None] < row_end) & (col[None, :] < N))
