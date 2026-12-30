# SPDX-License-Identifier: GPL-3.0-only
"""Combine BF16 NextDiT scale or gated residual operations with native rounding."""

import triton
import triton.language as tl


@triton.jit
def _pointwise(BRANCH, VECTOR, RESIDUAL, OUT, width: tl.constexpr, tokens, vector_stride,
               WITH_RESIDUAL: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offset = row * width + col
    valid = col < width
    branch = tl.load(BRANCH + offset, valid, other=0).to(tl.float32)
    vector = tl.load(VECTOR + (row // tokens) * vector_stride + col, valid, other=0).to(tl.float32)
    if WITH_RESIDUAL:
        product = (vector * branch).to(tl.bfloat16).to(tl.float32)
        result = tl.load(RESIDUAL + offset, valid, other=0).to(tl.float32) + product
    else:
        scale = (1.0 + vector).to(tl.bfloat16).to(tl.float32)
        result = branch * scale
    tl.store(OUT + offset, result, valid)


def launch(branch, vector, residual, out):
    batch, tokens, width = branch.shape
    tile = min(1024, triton.next_power_of_2(width))
    grid = (batch * tokens, triton.cdiv(width, tile))
    _pointwise[grid](branch, vector, branch if residual is None else residual, out, width, tokens,
                     vector.stride(0), residual is not None, TILE=tile, num_warps=4, enable_fp_fusion=False)
