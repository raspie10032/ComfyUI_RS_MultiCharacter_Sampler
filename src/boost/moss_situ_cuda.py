# SPDX-License-Identifier: GPL-3.0-only
"""Fuse MOSS's two BF16 soft caps and gate multiplication into one memory pass."""
import triton
import triton.language as tl


@triton.jit
def _situ(X, GATE_TABLE, HIDDEN_TABLE, OUT, width: tl.constexpr, elements, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    packed = (index // width) * (width * 2) + index % width
    hidden = tl.load(X + packed, index < elements, other=0)
    gate = tl.load(X + packed + width, index < elements, other=0)
    hidden_code = hidden.to(tl.uint16, bitcast=True).to(tl.int32)
    gate_code = gate.to(tl.uint16, bitcast=True).to(tl.int32)
    left = tl.load(GATE_TABLE + gate_code).to(tl.float32)
    right = tl.load(HIDDEN_TABLE + hidden_code).to(tl.float32)
    tl.store(OUT + index, left * right, index < elements)


def launch(x, gate, hidden, out):
    elements = out.numel()
    _situ[(triton.cdiv(elements, 512),)](x, gate, hidden, out, out.size(-1), elements, BLOCK=512)


@triton.jit
def _projection(X, W, OUT, RESIDUAL, SCALE, GATE, HIDDEN, rows, scale_stride,
                K: tl.constexpr, N: tl.constexpr, SITU: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0)
    batch = tl.program_id(1)
    col_tile = (pid // GROUP) % (N // BN)
    row_tile = pid // ((N // BN) * GROUP) * GROUP + pid % GROUP
    if row_tile * BM >= rows:
        return
    row = row_tile * BM + tl.arange(0, BM)
    i = batch * rows + row
    j = tl.arange(0, BN)
    if SITU:
        # One tile contains corresponding columns of both projection halves.
        col = col_tile * (BN // 2) + j % (BN // 2) + (j // (BN // 2)) * (N // 2)
    else:
        col = col_tile * BN + j
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0., tl.float32)
    for t in range(K // BK):
        a = tl.load(X + i[:, None] * K + t * BK + k[None, :], row[:, None] < rows, 0.)
        w = tl.load(W + col[:, None] * K + t * BK + k[None, :])
        acc = tl.dot(a, tl.trans(w), acc)

    # Keep the BF16 rounding point of the original linear before the epilogue.
    projected = acc.to(tl.bfloat16)
    if SITU:
        value, gate = tl.split(tl.permute(tl.reshape(projected, (BM, 2, BN // 2)), (0, 2, 1)))
        left = tl.load(GATE + gate.to(tl.uint16, bitcast=True).to(tl.int32)).to(tl.float32)
        right = tl.load(HIDDEN + value.to(tl.uint16, bitcast=True).to(tl.int32)).to(tl.float32)
        dst = col_tile * (BN // 2) + tl.arange(0, BN // 2)
        tl.store(OUT + i[:, None] * (N // 2) + dst[None, :], left * right, row[:, None] < rows)
    else:
        offset = i[:, None] * N + col[None, :]
        scale = tl.load(SCALE + batch * scale_stride + col).to(tl.float32)
        x = tl.load(RESIDUAL + offset, row[:, None] < rows, 0.).to(tl.float32)
        tl.store(OUT + offset, projected.to(tl.float32) * scale[None, :] + x, row[:, None] < rows)


def project(x, weight, out, *, residual=None, scale=None, gate=None, hidden=None):
    batch, rows, k = x.shape
    n = weight.size(0)
    group = 4 if k == 8192 else 8
    grid = (triton.cdiv(rows, 128 * group) * group * (n // 128), batch)
    _projection[grid](x, weight, out, residual, scale, gate, hidden, rows,
                      scale.stride(0) if scale is not None else 0,
                      k, n, residual is None, 128, 128, 64, group,
                      num_warps=4, num_stages=2, enable_fp_fusion=False)
