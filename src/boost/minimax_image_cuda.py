# SPDX-License-Identifier: GPL-3.0-only
"""MiniMax H3 packed-stream modulation, including eager BF16 rounding."""

import triton
import triton.language as tl


@triton.jit
def _modulate(H, VECTOR, OTHER, OUT, ends, IDS: tl.constexpr,
              width: tl.constexpr, GATE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    mask = col < width
    index = row * width + col
    mod_row = tl.full((), IDS[0], tl.int32)
    for i in tl.static_range(len(IDS) - 1):
        mod_row = tl.where(row < ends[i], mod_row, IDS[i + 1])
    param = mod_row * (6 * width) + col
    x = tl.load(H + index, mask, other=0.).to(tl.float32)
    v = tl.load(VECTOR + param, mask, other=0.).to(tl.bfloat16).to(tl.float32)
    if GATE:
        branch = tl.load(OTHER + index, mask, other=0.).to(tl.float32)
        result = tl.fma(branch, v, x)
    else:
        scale = tl.load(OTHER + param, mask, other=0.).to(tl.bfloat16).to(tl.float32)
        factor = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
        result = (x * factor).to(tl.bfloat16).to(tl.float32) + v
    tl.store(OUT + index, result, mask)


def launch(h, vector, other, out, split, gate):
    rows, width = h.shape
    ends, ids = split if isinstance(split, tuple) else ((split,), (1, 0))
    _modulate[(rows, triton.cdiv(width, 1024))](
        h, vector, other, out, ends, ids, width, gate, TILE=1024, num_warps=4, enable_fp_fusion=False)
