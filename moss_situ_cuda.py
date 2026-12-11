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
