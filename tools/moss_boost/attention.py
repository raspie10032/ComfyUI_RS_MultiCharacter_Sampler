# SPDX-License-Identifier: GPL-3.0-only
"""Gluon source for the offline MOSS BF16 masked attention cubins."""

from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma


def _sum_ptx(fold_previous=False):
    # The reference sums 16 probabilities per lane in order, then reduces
    # the four lane totals. Preserve each intervening FP32 rounding.
    initial = "fma.rn.f32 acc, $32, $48, $16;" if fold_previous else "mov.f32 acc, $16;"
    lines = ["{ .reg .f32 acc;", initial]
    lines.extend(f"add.rn.f32 acc, acc, ${16 + i};" for i in range(1, 16))
    lines.extend(f"mov.f32 ${i}, acc;" for i in range(16))
    return "\n".join([*lines, "}"])


TILE_SUM = _sum_ptx()
SUM_CONSTRAINTS = ",".join(["=f"] * 16 + ["f"] * 16)
FLASH_SUM = _sum_ptx(fold_previous=True)
FLASH_CONSTRAINTS = ",".join(["=f"] * 16 + ["f"] * 48)
def _quad_sum(first, second):
    return f"""{{
    .reg .b32 other;
    .reg .f32 acc;
    shfl.sync.bfly.b32 other, $1, {first}, 31, -1;
    add.rn.f32 acc, $1, other;
    shfl.sync.bfly.b32 other, acc, {second}, 31, -1;
    add.rn.f32 $0, acc, other;
}}"""


QUAD_SUM = _quad_sum(1, 2)
FLASH_QUAD_SUM = _quad_sum(2, 1)


@g.jit
def _masked_softmax(scores, denominator, previous, numerator,
                    ROWS: gl.constexpr, PACKED: gl.constexpr, PICK: gl.constexpr,
                    MMA: gl.constexpr, SUM: gl.constexpr, CONSTRAINTS: gl.constexpr):
    log2e: gl.constexpr = 1.4426950216293334961
    scaled = scores * log2e
    maximum = gl.maximum(previous, gl.max(scores, 1) * log2e)
    safe = gl.where(maximum == -float("inf"), 0.0, maximum)
    factor = gl.exp2(previous - safe)
    weights = gl.exp2(scaled - safe[:, None])
    packed = gl.convert_layout(weights.reshape((ROWS, 8, 4, 2)).permute((0, 2, 1, 3))
                               .reshape((ROWS, 4, 16)), PACKED)
    summed = gl.inline_asm_elementwise(SUM, CONSTRAINTS, [packed], dtype=gl.float32,
                                      is_pure=True, pack=16)
    first = gl.full((ROWS, 4, 1), 0, gl.int32, PICK)
    sum_tile = gl.convert_layout(gl.gather(summed, first, 2).reshape((ROWS, 4)),
                                 gl.SliceLayout(2, PACKED))
    factor_per_lane = gl.broadcast(
        gl.convert_layout(factor, gl.SliceLayout(1, gl.SliceLayout(2, PACKED)))[:, None],
        denominator,
    )[0]
    denominator = gl.fma(denominator, factor_per_lane, sum_tile)
    numerator *= gl.convert_layout(factor, gl.SliceLayout(1, MMA))[:, None]
    return maximum, denominator, weights.to(gl.bfloat16), numerator


@g.jit
def _flash_softmax(scores, denominator, previous, numerator,
                   ROWS: gl.constexpr, PACKED: gl.constexpr, PICK: gl.constexpr,
                   MMA: gl.constexpr, SUM: gl.constexpr, CONSTRAINTS: gl.constexpr):
    # The unmasked PyTorch Flash kernel visits keys in reverse order and
    # folds the preceding denominator into the first sum with an FMA.
    log_scale: gl.constexpr = 0.127517431912735
    maximum = gl.maximum(previous, gl.max(scores, 1))
    factor = gl.exp2((previous - maximum) * log_scale)
    weights = gl.exp2(scores * log_scale - (maximum * log_scale)[:, None])
    packed = gl.convert_layout(weights.reshape((ROWS, 8, 4, 2)).permute((0, 2, 1, 3))
                               .reshape((ROWS, 4, 16)), PACKED)
    factor_per_lane = gl.broadcast(
        gl.convert_layout(factor, gl.SliceLayout(1, gl.SliceLayout(2, PACKED)))[:, None],
        denominator,
    )[0]
    carried = gl.broadcast(denominator[:, :, None], packed)[0]
    decay = gl.broadcast(factor_per_lane[:, :, None], packed)[0]
    summed = gl.inline_asm_elementwise(SUM, CONSTRAINTS, [packed, carried, decay],
                                      dtype=gl.float32, is_pure=True, pack=16)
    first = gl.full((ROWS, 4, 1), 0, gl.int32, PICK)
    denominator = gl.convert_layout(gl.gather(summed, first, 2).reshape((ROWS, 4)),
                                    gl.SliceLayout(2, PACKED))
    numerator *= gl.convert_layout(factor, gl.SliceLayout(1, MMA))[:, None]
    return maximum, denominator, weights.to(gl.bfloat16), numerator


@g.jit
def _copy(buffer, ptr, mask=None):
    async_copy.async_load(buffer, ptr, mask=mask, cache_modifier=".cg")
    async_copy.commit_group()


@g.jit
def _tma_read(desc, buffer, barrier, start, head, valid=True):
    mbarrier.expect(barrier, desc.nbytes_per_cta, pred=valid)
    tma.async_load(desc, [start, head], barrier, buffer, pred=valid)


@g.jit
def flash_moss_tma(
    Q, KD, VD, O, BIAS, QN, KN, QH, QS,
    ROWS: gl.constexpr, WARPS: gl.constexpr, WARP_BASES: gl.constexpr, REGS: gl.constexpr,
    PACKED_WARPS: gl.constexpr, PACKED_REGS: gl.constexpr,
    SUM: gl.constexpr, CONSTRAINTS: gl.constexpr, SHUFFLE: gl.constexpr,
    MASKED: gl.constexpr, CHUNK: gl.constexpr,
):
    tile, head = gl.program_id(0), gl.program_id(1)
    MMA: gl.constexpr = gl.NVMMADistributedLayout([2, 0], [WARPS, 1], [16, 8])
    DA: gl.constexpr = gl.DotOperandLayout(0, MMA, 2)
    DB: gl.constexpr = gl.DotOperandLayout(1, MMA, 2)
    IMAGE: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [WARPS, 1], [1, 0])
    ORDER: gl.constexpr = gl.DistributedLinearLayout(
        ((0, 1), (0, 8), (0, 16), (0, 32), (8, 0)) + REGS,
        ((0, 2), (0, 4), (1, 0), (2, 0), (4, 0)), WARP_BASES, (), (ROWS, 64),
    )
    ROW: gl.constexpr = gl.SliceLayout(1, ORDER)
    PACKED: gl.constexpr = gl.DistributedLinearLayout(
        ((0, 0, 1), (0, 0, 2), (0, 0, 4), (0, 0, 8), (8, 0, 0)) + PACKED_REGS,
        ((0, 1, 0), (0, 2, 0), (1, 0, 0), (2, 0, 0), (4, 0, 0)),
        PACKED_WARPS, (), (ROWS, 4, 16),
    )
    PICK: gl.constexpr = gl.DistributedLinearLayout(
        ((8, 0, 0),) + PACKED_REGS,
        ((0, 1, 0), (0, 2, 0), (1, 0, 0), (2, 0, 0), (4, 0, 0)),
        PACKED_WARPS, (), (ROWS, 4, 1),
    )
    SINGLE: gl.constexpr = gl.DistributedLinearLayout(
        ((8, 0),) + REGS, ((0, 0), (0, 0), (1, 0), (2, 0), (4, 0)),
        WARP_BASES, (), (ROWS, 1),
    )
    qrow = tile * ROWS + gl.arange(0, ROWS, layout=gl.SliceLayout(1, IMAGE))
    depth = gl.arange(0, 128, layout=gl.SliceLayout(0, IMAGE))
    score_col = gl.arange(0, 64, layout=gl.SliceLayout(0, ORDER))
    last = (KN - 1) // 64


    first_key = 0 if MASKED else last * 64
    keys = gl.allocate_shared_memory(gl.bfloat16, (1, 64, 128), KD.layout)
    values = gl.allocate_shared_memory(gl.bfloat16, (1, 64, 128), VD.layout)
    key_barriers = mbarrier.allocate_mbarrier(batch=1)
    value_barriers = mbarrier.allocate_mbarrier(batch=1)
    for j in gl.static_range(1):
        mbarrier.init(key_barriers.index(j), count=1)
        _tma_read(KD, keys.index(j), key_barriers.index(j), first_key, head * 128, True)
    for j in gl.static_range(1):
        mbarrier.init(value_barriers.index(j), count=1)
        _tma_read(VD, values.index(j), value_barriers.index(j), first_key, head * 128, True)

    if MASKED:
        Q_LAYOUT: gl.constexpr = gl.to_linear_layout(DA, (ROWS, 128))
        tile_rows = tile * ROWS + gl.arange(0, ROWS, layout=gl.SliceLayout(1, Q_LAYOUT))
        channels = gl.arange(0, 128, layout=gl.SliceLayout(0, Q_LAYOUT))
        q = gl.load(Q + head * QH + tile_rows[:, None] * QS + channels[None, :],
                    tile_rows[:, None] < QN, 0)
        query_regs = gl.convert_layout(q, DA)
    else:
        q = gl.load(Q + head * QH + qrow[:, None] * QS + depth[None, :],
                    qrow[:, None] < QN, 0)
        q_smem = gl.allocate_shared_memory(
            gl.bfloat16, (ROWS, 128), gl.SwizzledSharedLayout(8, 1, 8, [1, 0]), q,
        )
    zeros = gl.full((ROWS, 64), 0.0, gl.float32, MMA)
    numerator = gl.full((ROWS, 128), 0.0, gl.float32, MMA)
    maximum = gl.full((ROWS,), -float("inf"), gl.float32, ROW)
    denominator = gl.full((ROWS, 4), 0.0, gl.float32, gl.SliceLayout(2, PACKED))

    for step in range(last + 1):
        start = step * 64 if MASKED else (last - step) * 64
        next_start = start + 64 if MASKED else start - 64
        key, val = keys.index(0), values.index(0)
        kb, vb = key_barriers.index(0), value_barriers.index(0)
        mbarrier.wait(kb, step & 1, deps=(key,))
        if MASKED:
            scores = mma_v2(query_regs, key.permute((1, 0)).load(DB), zeros)
        else:
            scores = zeros
            for i in gl.static_range(128 // CHUNK):
                q_part = q_smem.slice(i * CHUNK, CHUNK, dim=1).load(DA)
                k_part = key.slice(i * CHUNK, CHUNK, dim=1).permute((1, 0)).load(DB)
                scores = mma_v2(q_part, k_part, scores)
        gl.barrier()
        _tma_read(KD, key, kb, next_start, head * 128, step < last)
        scores = gl.convert_layout(scores, ORDER)
        col = score_col + start
        if MASKED:
            bias = gl.load(BIAS + col, col < KN, 0.0).to(gl.float32)
            scores = gl.fma(scores, 0.0883883461356163, bias[None, :])
            scores = gl.where(col[None, :] < KN, scores, -float("inf"))
            mbarrier.wait(vb, step & 1, deps=(val,))
            value_regs = val.load(DB)
            gl.barrier()
            _tma_read(VD, val, vb, next_start, head * 128, step < last)
            maximum, denominator, p, numerator = _masked_softmax(
                scores, denominator, maximum, numerator, ROWS, PACKED, PICK, MMA, SUM, CONSTRAINTS,
            )
        else:
            if step == 0:
                scores = gl.where(col[None, :] < KN, scores, -float("inf"))
            mbarrier.wait(vb, step & 1, deps=(val,))
            value_regs = val.load(DB)
            maximum, denominator, p, numerator = _flash_softmax(
                scores, denominator, maximum, numerator, ROWS, PACKED, PICK, MMA, SUM, CONSTRAINTS,
            )
        numerator = mma_v2(gl.convert_layout(p, DA), value_regs, numerator)
        if not MASKED:
            gl.barrier()
            _tma_read(VD, val, vb, next_start, head * 128, step < last)
    for j in gl.static_range(1):
        mbarrier.invalidate(key_barriers.index(j))
    for j in gl.static_range(1):
        mbarrier.invalidate(value_barriers.index(j))

    sums = gl.inline_asm_elementwise(
        SHUFFLE, "=f,f", [denominator], dtype=gl.float32, is_pure=True, pack=1,
    )
    i = gl.full((ROWS, 1), 0, gl.int32, SINGLE)
    total = gl.gather(sums, i, 1).reshape((ROWS,))
    if MASKED:
        inverse = gl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;", "=f,f", [total], dtype=gl.float32, is_pure=True, pack=1,
        )
    else:
        inverse = gl.div_rn(1.0, total)
    output = numerator * gl.convert_layout(inverse, gl.SliceLayout(1, MMA))[:, None]
    output = gl.convert_layout(output.to(gl.bfloat16), IMAGE)
    gl.store(O + (qrow[:, None] * 24 + head) * 128 + depth[None, :],
             output, qrow[:, None] < QN)

@g.jit
def flash_moss_ada(
    Q, K, V, O, BIAS, QN, KN, QH, QS, KH, KS, VH, VS,
    ROWS: gl.constexpr, WARPS: gl.constexpr, WARP_BASES: gl.constexpr, REGS: gl.constexpr,
    PACKED_WARPS: gl.constexpr, PACKED_REGS: gl.constexpr,
    SUM: gl.constexpr, CONSTRAINTS: gl.constexpr, SHUFFLE: gl.constexpr,
):
    tile, head = gl.program_id(0), gl.program_id(1)
    MMA: gl.constexpr = gl.NVMMADistributedLayout([2, 0], [WARPS, 1], [16, 8])
    DA: gl.constexpr = gl.DotOperandLayout(0, MMA, 2)
    DB: gl.constexpr = gl.DotOperandLayout(1, MMA, 2)
    IMAGE: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [WARPS, 1], [1, 0])
    ORDER: gl.constexpr = gl.DistributedLinearLayout(
        ((0, 1), (0, 8), (0, 16), (0, 32), (8, 0)) + REGS,
        ((0, 2), (0, 4), (1, 0), (2, 0), (4, 0)), WARP_BASES, (), (ROWS, 64),
    )
    ROW: gl.constexpr = gl.SliceLayout(1, ORDER)
    PACKED: gl.constexpr = gl.DistributedLinearLayout(
        ((0, 0, 1), (0, 0, 2), (0, 0, 4), (0, 0, 8), (8, 0, 0)) + PACKED_REGS,
        ((0, 1, 0), (0, 2, 0), (1, 0, 0), (2, 0, 0), (4, 0, 0)),
        PACKED_WARPS, (), (ROWS, 4, 16),
    )
    PICK: gl.constexpr = gl.DistributedLinearLayout(
        ((8, 0, 0),) + PACKED_REGS,
        ((0, 1, 0), (0, 2, 0), (1, 0, 0), (2, 0, 0), (4, 0, 0)),
        PACKED_WARPS, (), (ROWS, 4, 1),
    )
    SINGLE: gl.constexpr = gl.DistributedLinearLayout(
        ((8, 0),) + REGS, ((0, 0), (0, 0), (1, 0), (2, 0), (4, 0)),
        WARP_BASES, (), (ROWS, 1),
    )
    qrow = tile * ROWS + gl.arange(0, ROWS, layout=gl.SliceLayout(1, IMAGE))
    depth = gl.arange(0, 128, layout=gl.SliceLayout(0, IMAGE))
    score_col = gl.arange(0, 64, layout=gl.SliceLayout(0, ORDER))
    last = (KN - 1) // 64


    key_buffer = gl.allocate_shared_memory(
        gl.bfloat16, (64, 128), gl.SwizzledSharedLayout(8, 1, 8, [1, 0]),
    )
    value_buffer = gl.allocate_shared_memory(
        gl.bfloat16, (64, 128), gl.SwizzledSharedLayout(8, 1, 8, [1, 0]),
    )
    kv_rows = gl.arange(0, 64, layout=gl.SliceLayout(1, IMAGE))
    key_ptr = K + head * KH + kv_rows[:, None] * KS + depth[None, :]
    value_ptr = V + head * VH + kv_rows[:, None] * VS + depth[None, :]
    first = 0
    _copy(key_buffer, key_ptr + first * KS, kv_rows[:, None] + first < KN)
    _copy(value_buffer, value_ptr + first * VS, kv_rows[:, None] + first < KN)

    Q_LAYOUT: gl.constexpr = gl.to_linear_layout(DA, (ROWS, 128))
    tile_rows = tile * ROWS + gl.arange(0, ROWS, layout=gl.SliceLayout(1, Q_LAYOUT))
    channels = gl.arange(0, 128, layout=gl.SliceLayout(0, Q_LAYOUT))
    q = gl.load(Q + head * QH + tile_rows[:, None] * QS + channels[None, :],
                tile_rows[:, None] < QN, 0)
    query_regs = gl.convert_layout(q, DA)
    zeros = gl.full((ROWS, 64), 0.0, gl.float32, MMA)
    numerator = gl.full((ROWS, 128), 0.0, gl.float32, MMA)
    maximum = gl.full((ROWS,), -float("inf"), gl.float32, ROW)
    denominator = gl.full((ROWS, 4), 0.0, gl.float32, gl.SliceLayout(2, PACKED))

    for step in range(last + 1):
        start = step * 64
        next_start = start + 64
        async_copy.wait_group(1)
        gl.barrier()
        scores = mma_v2(query_regs, key_buffer.permute((1, 0)).load(DB), zeros)
        gl.barrier()
        _copy(key_buffer, key_ptr + next_start * KS,
              (step < last) & (kv_rows[:, None] + next_start < KN))
        scores = gl.convert_layout(scores, ORDER)
        col = score_col + start
        bias = gl.load(BIAS + col, col < KN, 0.0).to(gl.float32)
        scores = gl.fma(scores, 0.0883883461356163, bias[None, :])
        scores = gl.where(col[None, :] < KN, scores, -float("inf"))
        async_copy.wait_group(1)
        gl.barrier()
        value_regs = value_buffer.load(DB)
        gl.barrier()
        _copy(value_buffer, value_ptr + next_start * VS,
              (step < last) & (kv_rows[:, None] + next_start < KN))
        maximum, denominator, p, numerator = _masked_softmax(
            scores, denominator, maximum, numerator, ROWS, PACKED, PICK, MMA, SUM, CONSTRAINTS,
        )
        numerator = mma_v2(gl.convert_layout(p, DA), value_regs, numerator)
    async_copy.wait_group(0)

    sums = gl.inline_asm_elementwise(
        SHUFFLE, "=f,f", [denominator], dtype=gl.float32, is_pure=True, pack=1,
    )
    i = gl.full((ROWS, 1), 0, gl.int32, SINGLE)
    total = gl.gather(sums, i, 1).reshape((ROWS,))
    inverse = gl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [total], dtype=gl.float32, is_pure=True, pack=1,
    )
    output = numerator * gl.convert_layout(inverse, gl.SliceLayout(1, MMA))[:, None]
    output = gl.convert_layout(output.to(gl.bfloat16), IMAGE)
    gl.store(O + (qrow[:, None] * 24 + head) * 128 + depth[None, :],
             output, qrow[:, None] < QN)
