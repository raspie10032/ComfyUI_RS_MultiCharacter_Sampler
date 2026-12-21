# SPDX-License-Identifier: GPL-3.0-only
"""SM89 and SM120 cross-attention for the zero padding produced by Anima."""

import triton
import triton.language as tl
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@g.jit
def _split_columns(x, rows: gl.constexpr, width: gl.constexpr):
    return gl.split(x.reshape(rows, 2, width // 2).permute(0, 2, 1))


@triton.jit
def check_text_tiles(K, V, Flags, KS, VS, PARTS: tl.constexpr):
    piece = tl.program_id(0)
    head = tl.program_id(1)
    offsets = tl.arange(0, 4096)
    row = piece * 32 + offsets // 128
    col = head * 128 + offsets % 128
    k = tl.load(K + row * KS + col)
    v = tl.load(V + row * VS + col)
    nonzero = tl.sum(((k != 0) | (v != 0)).to(tl.int32), 0)
    if PARTS == 0:
        tl.store(Flags + piece * 16 + head, nonzero)
    else:
        tl.store(Flags + head * PARTS + piece, nonzero)


@g.jit
def cross_zero_tiles(Q, K, V, Mask, O, Flags, N, QS, KS, VS,
                     ORDER: gl.constexpr, CONSTRAINTS: gl.constexpr, WARPS: gl.constexpr):
    _cross(Q, K, V, Mask, O, Flags, None, N, QS, KS, VS, ORDER, CONSTRAINTS, WARPS, False)


@g.jit
def cross_indexed(Q, K, V, Mask, O, Flags, Plan, N,
                  ORDER: gl.constexpr, CONSTRAINTS: gl.constexpr, WARPS: gl.constexpr):
    _cross(Q, K, V, Mask, O, Flags, Plan, N, 2048, 2048, 2048, ORDER, CONSTRAINTS, WARPS, True)


@g.jit
def _cross(Q, K, V, Mask, O, Flags, Plan, N, QS, KS, VS,
           ORDER: gl.constexpr, CONSTRAINTS: gl.constexpr, WARPS: gl.constexpr, INDEXED: gl.constexpr):
    head = gl.program_id(1)
    rows: gl.constexpr = 16 * WARPS
    width: gl.constexpr = 128
    if INDEXED:
        # Each block owns one disjoint group of image rows and one or two
        # character banks. Bank 0 is always the shared caption.
        plan = Plan + gl.program_id(0) * (rows + 2)
        first_bank = gl.load(plan + rows)
        second = gl.load(plan + rows + 1)
        tiles = gl.where(second == 0, 8, 12)
        Mask = Mask + gl.where(second == 0, 0, 1024)
    else:
        tiles = 8
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[WARPS, 1],
                                                 instr_shape=[16, 8])
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mma, 2)
    image: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [WARPS, 1], [1, 0])
    key: gl.constexpr = gl.BlockedLayout([8, 1], [8, 4], [1, WARPS], [0, 1])
    bases: gl.constexpr = ((16, 0), (32, 0)) if WARPS == 4 else ((16, 0),)
    order: gl.constexpr = gl.DistributedLinearLayout(
        [[0, 1], [0, 8], [0, 16], [0, 32], [0, 64], [8, 0]],
        [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]], bases, [], [rows, width],
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, order)
    single: gl.constexpr = gl.DistributedLinearLayout(
        [[8, 0]], [[0, 0], [0, 0], [1, 0], [2, 0], [4, 0]], bases, [], [rows, 1],
    )
    qi = gl.program_id(0) * rows + gl.arange(0, rows, layout=gl.SliceLayout(1, image))
    qd = gl.arange(0, 128, layout=gl.SliceLayout(0, image))
    kn = gl.arange(0, 128, layout=gl.SliceLayout(0, key))
    kd = gl.arange(0, 64, layout=gl.SliceLayout(1, key))
    vi = gl.arange(0, 64, layout=gl.SliceLayout(1, image))
    cols = gl.arange(0, 128, layout=gl.SliceLayout(0, order))
    if INDEXED:
        qi = gl.load(plan + gl.arange(0, rows, layout=gl.SliceLayout(1, image)))
    q = gl.load(Q + head * 128 + qi[:, None] * QS + qd[None, :], qi[:, None] < N, 0)
    q0, q1 = _split_columns(gl.convert_layout(q, order), rows, 128)
    q0, q1 = gl.convert_layout(q0, dot_a), gl.convert_layout(q1, dot_a)
    keys = K + head * 128 + kn[None, :] * KS + kd[:, None]
    values = V + head * 128 + vi[:, None] * VS + qd[None, :]
    zeros = gl.full((rows, width), 0.0, gl.float32, mma)
    numerator = zeros
    denominator = gl.full((rows,), 0.0, gl.float32, row_layout)
    previous = gl.full((rows,), float("-inf"), gl.float32, row_layout)
    for tile in range(tiles):
        if INDEXED:
            bank = gl.where(tile < 4, 0, gl.where(tile < 8, first_bank, second))
            start = bank * 512 + (tile % 4) * 128
            flag = Flags + head + (start // 32) * 16
            active = (gl.load(flag) | gl.load(flag + 16) | gl.load(flag + 32) | gl.load(flag + 48)) != 0
        else:
            start = tile * 128
            flag = Flags + head * 32 + tile * 4
            active = (gl.load(flag) | gl.load(flag + 1) | gl.load(flag + 2) | gl.load(flag + 3)) != 0
        logits = gl.full((rows, width), 0.0, gl.float32, order)
        if active:
            k0 = gl.convert_layout(gl.load(keys + start * KS), dot_b)
            k1 = gl.convert_layout(gl.load(keys + start * KS + 64), dot_b)
            dots = mma_v2(q1, k1, mma_v2(q0, k0, zeros))
            logits = gl.convert_layout(dots, order) * 0.08838834764831845
        bias = gl.load(Mask + tile * 128 + cols).to(gl.float32)
        logits = (logits + bias[None, :]) * 1.4426950408889634
        maximum = gl.maximum(previous, gl.max(logits, 1))
        working_max = gl.where(maximum == float("-inf"), 0.0, maximum)
        factor = gl.where(maximum == previous, 1.0, gl.exp2(previous - working_max))
        weights = gl.exp2(logits - working_max[:, None])
        carried = gl.broadcast((denominator * factor)[:, None], weights)[0]
        reduced = gl.inline_asm_elementwise(ORDER, CONSTRAINTS, [weights, carried],
                                             dtype=gl.float32, is_pure=True, pack=32)
        first = gl.full((rows, 1), 0, gl.int32, single)
        denominator = gl.convert_layout(gl.gather(reduced, first, 1).reshape(rows), row_layout)
        numerator *= gl.convert_layout(factor, gl.SliceLayout(1, mma))[:, None]
        if active:
            p0, p1 = _split_columns(weights.to(gl.bfloat16), rows, 128)
            v0 = gl.convert_layout(gl.load(values + start * VS), dot_b)
            v1 = gl.convert_layout(gl.load(values + (start + 64) * VS), dot_b)
            numerator = mma_v2(gl.convert_layout(p0, dot_a), v0, numerator)
            numerator = mma_v2(gl.convert_layout(p1, dot_a), v1, numerator)
        previous = maximum
    inverse = gl.div_rn(1., gl.where(denominator == 0., 1., denominator))
    output = numerator * gl.convert_layout(inverse, gl.SliceLayout(1, mma))[:, None]
    output = gl.convert_layout(output.to(gl.bfloat16), image)
    gl.store(O + (qi[:, None] * 16 + head) * 128 + qd[None, :], output, qi[:, None] < N)


def flash_reduction(width):
    # Each lane accumulates a quarter of the padding before the active tile.
    count = width // 4
    padding = "0f42f00000" if width == 32 else "0f42e00000"  # 120 or 112
    lines = ["{ .reg .f32 partial, tmp;", f"fma.rn.f32 partial, ${count*2}, {padding}, ${count};"]
    lines.extend(f"add.rn.f32 partial, partial, ${count+i};" for i in range(1, count))
    for delta in (2, 1):
        lines.append(f"shfl.sync.bfly.b32 tmp, partial, {delta}, 31, -1;")
        lines.append("add.rn.f32 partial, partial, tmp;")
    lines.extend(f"mov.f32 ${i}, partial;" for i in range(count))
    return "\n".join([*lines, "}"])


@g.jit
def flash_pad(Q, K, V, O, N, QS, KS, VS, WIDTH: gl.constexpr, WARPS: gl.constexpr,
              SUM: gl.constexpr, CONSTRAINTS: gl.constexpr):
    LOG_SCALE: gl.constexpr = 0.127517431912735
    head = gl.program_id(1)
    rows: gl.constexpr = WARPS*16
    mma: gl.constexpr = gl.NVMMADistributedLayout([2,0],[WARPS,1],[16,8])
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mma, 2)
    image: gl.constexpr = gl.BlockedLayout([1,8],[4,8],[WARPS,1],[1,0])
    key: gl.constexpr = gl.BlockedLayout([8,1],[8,4],[1,WARPS],[0,1])
    bases: gl.constexpr = ((16,0),(32,0)) if WARPS == 4 else ((16,0),)
    regs: gl.constexpr = [[0,1],[0,8],[0,16],[8,0]] if WIDTH == 32 else [[0,1],[0,8],[0,16],[0,32],[8,0]]
    layout: gl.constexpr = gl.DistributedLinearLayout(
        regs,
        [[0,2],[0,4],[1,0],[2,0],[4,0]], bases, [], [rows,WIDTH])
    qlayout: gl.constexpr = gl.DistributedLinearLayout(
        [[0,1],[0,8],[0,16],[0,32],[0,64],[8,0]],
        [[0,2],[0,4],[1,0],[2,0],[4,0]], bases, [], [rows,128])
    single: gl.constexpr = gl.DistributedLinearLayout(
        [[8,0]],[[0,0],[0,0],[1,0],[2,0],[4,0]],bases,[],[rows,1])
    qi = gl.program_id(0)*rows+gl.arange(0,rows,layout=gl.SliceLayout(1,image))
    qd = gl.arange(0,128,layout=gl.SliceLayout(0,image))
    kn = gl.arange(0,WIDTH,layout=gl.SliceLayout(0,key))
    kd = gl.arange(0,64,layout=gl.SliceLayout(1,key))
    vi = gl.arange(0,WIDTH,layout=gl.SliceLayout(1,image))
    q = gl.load(Q+head*128+qi[:,None]*QS+qd[None,:],qi[:,None]<N,0)
    q0,q1 = _split_columns(gl.convert_layout(q,qlayout),rows,128)
    keys = K+head*128+kn[None,:]*KS+kd[:,None]
    vals = V+head*128+vi[:,None]*VS+qd[None,:]
    k0 = gl.convert_layout(gl.load(keys),dot_b)
    k1 = gl.convert_layout(gl.load(keys+64),dot_b)
    a0 = gl.convert_layout(q0,dot_a)
    a1 = gl.convert_layout(q1,dot_a)
    accumulator = gl.full((rows,WIDTH),0.,gl.float32,mma)
    scores = gl.convert_layout(mma_v2(a1,k1,mma_v2(a0,k0,accumulator)),layout)
    maximum = gl.maximum(gl.max(scores,1),0.)
    max_scaled = maximum * LOG_SCALE
    logits = scores * LOG_SCALE - max_scaled[:, None]
    if WIDTH == 32:
        # Keep subnormal weights, including their effect on signed BF16 zero.
        p = gl.inline_asm_elementwise("ex2.approx.f32 $0, $1;", "=f,f", [logits],
                                      dtype=gl.float32, is_pure=True, pack=1)
    else:
        p = gl.exp2(logits)
    zero_weight = gl.exp2(-max_scaled)
    carried = gl.broadcast(zero_weight[:, None], p)[0]
    reduced = gl.inline_asm_elementwise(SUM,CONSTRAINTS,[p,carried],
                                         dtype=gl.float32,is_pure=True,pack=WIDTH//4)
    idx = gl.full((rows,1),0,gl.int32,single)
    denominator = gl.gather(reduced,idx,1).reshape(rows)
    v = gl.convert_layout(gl.load(vals),dot_b)
    numerator = mma_v2(gl.convert_layout(p.to(gl.bfloat16),dot_a),v,
                      gl.full((rows,128),0.,gl.float32,mma))
    scale = gl.div_rn(1., denominator)
    final = numerator * gl.convert_layout(scale,gl.SliceLayout(1,mma))[:,None]
    out = gl.convert_layout(final.to(gl.bfloat16),image)
    gl.store(O+(qi[:,None]*16+head)*128+qd[None,:],out,qi[:,None]<N)
