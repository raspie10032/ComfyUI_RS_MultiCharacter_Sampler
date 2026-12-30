# SPDX-License-Identifier: GPL-3.0-only
"""Optional Triton kernel for rounded multiply followed by in-place residual addition."""

import triton
import triton.language as tl


@triton.jit
def _gated_residual(X, BRANCH, GATE, OUT, tokens, width: tl.constexpr,
                    gate_batch_stride, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    batch = tl.program_id(2)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    offset = (batch * tokens + row) * width + col
    valid = col < width
    residual = tl.load(X + offset, valid, other=0)
    branch = tl.load(BRANCH + offset, valid, other=0)
    gate = tl.load(GATE + batch * gate_batch_stride + col, valid, other=0)
    # PyTorch materializes the product in its original storage dtype before add_.
    product = (branch.to(tl.float32) * gate.to(tl.float32)).to(branch.dtype)
    result = residual.to(tl.float32) + product.to(tl.float32)
    tl.store(OUT + offset, result, valid)


def launch(x, branch, gate, out):
    batch, tokens, width = x.shape
    block = min(1024, triton.next_power_of_2(width))
    grid = (triton.cdiv(width, block), tokens, batch)
    _gated_residual[grid](x, branch, gate, out, tokens, width, gate.stride(0),
                          BLOCK=block, num_warps=4, enable_fp_fusion=False)
