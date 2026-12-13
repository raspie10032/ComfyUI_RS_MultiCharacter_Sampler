# SPDX-License-Identifier: GPL-3.0-only
"""BF16 masked attention with the PyTorch efficient SDPA reduction order."""

import re

from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2


def _reduction(interleaved=False):
    # Each lane holds eight keys per 32-key sub-tile. Preserve the
    # reference serial adds, XOR-1/2 exchanges, and carry between sub-tiles.
    width = 32
    lines = ['{', '.reg .f32 t, acc;', '.reg .b32 peer;', f'mov.f32 acc, ${width*2};']
    groups = range(4)
    if interleaved:
        lines[1:1] = ['.reg .f32 sum<4>;', '.reg .b32 neighbor<4>;']
        for group in groups:
            first = width + 8 * group
            lines.append(f'add.rn.f32 sum{group}, ${first}, ${first+1};')
        for offset in range(2, 8):
            for group in groups:
                value = width + 8 * group + offset
                lines.append(f'add.rn.f32 sum{group}, sum{group}, ${value};')
        for offset in (1, 2):
            for group in groups:
                lines.append(f'shfl.sync.bfly.b32 neighbor{group}, sum{group}, {offset}, 31, 0xffffffff;')
            for group in groups:
                lines.append(f'add.rn.f32 sum{group}, sum{group}, neighbor{group};')
        for group in groups:
            lines.append(f'add.rn.f32 acc, acc, sum{group};')
    else:
        for group in range(4):
            first = width + 8 * group
            lines.append(f'add.rn.f32 t, ${first}, ${first+1};')
            for i in range(first + 2, first + 8):
                lines.append(f'add.rn.f32 t, t, ${i};')
            for offset in (1, 2):
                lines.append(f'shfl.sync.bfly.b32 peer, t, {offset}, 31, 0xffffffff;')
                lines.append('add.rn.f32 t, t, peer;')
            lines.append('add.rn.f32 acc, acc, t;')
    lines.extend(f'mov.f32 ${i}, acc;' for i in range(width))
    lines.append('}')
    return '\n'.join(lines)


@g.jit
def _split_columns(x, ROWS: gl.constexpr):
    return gl.split(x.reshape(ROWS, 2, 64).permute((0, 2, 1)))


@g.jit
def _masked_attention(
    Q, K, V, Cells, Priors, Out,
    N, QB, QH, QS, KB, KH, KS, VB, VH, VS, PS,
    H: gl.constexpr, SCALE: gl.constexpr, WARPS: gl.constexpr, FULL_TILE: gl.constexpr,
    WARP_BASES: gl.constexpr, REDUCTION: gl.constexpr, CONSTRAINTS: gl.constexpr,
    SPLIT_OPERANDS: gl.constexpr,
):
    tile, head, batch = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    width: gl.constexpr = 128
    rows: gl.constexpr = 16 * WARPS
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[WARPS, 1],
                                                 instr_shape=[16, 8])
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mma, 2)
    image: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [WARPS, 1], [1, 0])
    key: gl.constexpr = gl.BlockedLayout([8, 1], [8, 4], [1, WARPS], [0, 1])
    ordered: gl.constexpr = gl.DistributedLinearLayout(
        [[0, 1], [0, 8], [0, 16], [0, 32], [0, 64], [8, 0]],
        [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]], WARP_BASES, [], [rows, width],
    )
    query_row = tile * rows + gl.arange(0, rows, layout=gl.SliceLayout(1, image))
    query_depth = gl.arange(0, width, layout=gl.SliceLayout(0, image))
    key_column = gl.arange(0, width, layout=gl.SliceLayout(0, key))
    operand_width: gl.constexpr = 64 if SPLIT_OPERANDS else width
    key_depth = gl.arange(0, operand_width, layout=gl.SliceLayout(1, key))
    value_row = gl.arange(0, operand_width, layout=gl.SliceLayout(1, image))
    prior_row = tile * rows + gl.arange(0, rows, layout=gl.SliceLayout(1, ordered))
    prior_column = gl.arange(0, width, layout=gl.SliceLayout(0, ordered))
    query_ptr = Q + batch * QB + head * QH + query_row[:, None] * QS + query_depth[None, :]
    if SPLIT_OPERANDS and FULL_TILE:
        cell = gl.load(Cells + prior_row)
        q = gl.load(query_ptr)
    else:
        cell = gl.load(Cells + prior_row, prior_row < N, 0)
        q = gl.load(query_ptr, query_row[:, None] < N, 0)
    if SPLIT_OPERANDS:
        query_parts = _split_columns(gl.convert_layout(q, ordered), rows)
    else:
        q = gl.convert_layout(q, dot_a)
    key_ptr = K + batch * KB + head * KH + key_column[None, :] * KS + key_depth[:, None]
    value_ptr = V + batch * VB + head * VH + value_row[:, None] * VS + query_depth[None, :]
    previous_max = gl.full((rows,), float('-inf'), gl.float32, gl.SliceLayout(1, ordered))
    denominator = gl.full((rows,), 0., gl.float32, gl.SliceLayout(1, ordered))
    numerator = gl.full((rows, width), 0., gl.float32, mma)
    zeros = gl.full((rows, width), 0., gl.float32, mma)

    for tile_start in range(gl.cdiv(N, width)):
        start = tile_start * width
        key_mask = key_column[None, :] + start < N
        if SPLIT_OPERANDS:
            # The score tile still covers 128 keys. Slice only the contraction axis
            # so fewer BF16 operands stay live during each tensor-core operation.
            scores = zeros
            for part in gl.static_range(2):
                ptr = key_ptr + start * KS + part * operand_width
                k = gl.load(ptr) if FULL_TILE else gl.load(ptr, key_mask, 0)
                scores = mma_v2(gl.convert_layout(query_parts[part], dot_a),
                                gl.convert_layout(k, dot_b), scores)
        else:
            k = gl.load(key_ptr + start * KS, key_mask, 0)
            if not FULL_TILE:
                value = gl.load(value_ptr + start * VS, value_row[:, None] + start < N, 0)
            scores = mma_v2(q, gl.convert_layout(k, dot_b), zeros)
        prior_ptr = Priors + cell[:, None] * PS + prior_column[None, :] + start
        # Split and staged variants receive a -inf padded prior. This avoids
        # per-element predicates on the 128 bias values in the inner loop.
        if SPLIT_OPERANDS:
            prior = gl.load(prior_ptr)
        else:
            prior = gl.load(prior_ptr, prior_column[None, :] + start < N, float('-inf'))
        scores = (gl.convert_layout(scores, ordered) * SCALE + prior.to(gl.float32)) * 1.4426950408889634
        maximum = gl.maximum(previous_max, gl.max(scores, 1))
        working_max = gl.where(maximum == float('-inf'), 0., maximum)
        factor = gl.where(maximum == previous_max, 1., gl.exp2(previous_max - working_max))
        weights = gl.exp2(scores - working_max[:, None])
        carry = gl.broadcast((denominator * factor)[:, None], weights)[0]
        reduced = gl.inline_asm_elementwise(REDUCTION, CONSTRAINTS, [weights, carry],
                                            dtype=gl.float32, is_pure=True, pack=32)
        row_layout: gl.constexpr = gl.DistributedLinearLayout(
            [[8, 0]], [[0, 0], [0, 0], [1, 0], [2, 0], [4, 0]], WARP_BASES, [], [rows, 1],
        )
        first = gl.full((rows, 1), 0, gl.int32, row_layout)
        denominator = gl.convert_layout(gl.gather(reduced, first, 1).reshape(rows), gl.SliceLayout(1, ordered))
        numerator *= gl.convert_layout(factor, gl.SliceLayout(1, mma))[:, None]
        weights_bf16 = weights.to(gl.bfloat16)
        if SPLIT_OPERANDS:
            probabilities = _split_columns(weights_bf16, rows)
            for part in gl.static_range(2):
                value_start = start + part * operand_width
                ptr = value_ptr + value_start * VS
                value = gl.load(ptr) if FULL_TILE else gl.load(ptr, value_row[:, None] + value_start < N, 0)
                numerator = mma_v2(gl.convert_layout(probabilities[part], dot_a),
                                   gl.convert_layout(value, dot_b), numerator)
        else:
            if FULL_TILE:
                value = gl.load(value_ptr + start * VS)
            numerator = mma_v2(gl.convert_layout(weights_bf16, dot_a),
                               gl.convert_layout(value, dot_b), numerator)
        previous_max = maximum

    inverse = gl.div_rn(1., gl.where(denominator == 0., 1., denominator))
    result = numerator * gl.convert_layout(inverse, gl.SliceLayout(1, mma))[:, None]
    result = gl.convert_layout(result.to(gl.bfloat16), image)
    gl.store(Out + ((batch * N + query_row[:, None]) * H + head) * width + query_depth[None, :],
             result, query_row[:, None] < N)


@g.jit
def _enqueue(buffer, pointers, mask=None):
    async_copy.async_load(buffer, pointers, mask=mask, cache_modifier=".cg")
    async_copy.commit_group()


@g.jit
def _async_attention(
    Q, K, V, Mask, Priors, O,
    N, QB, QH, QS, KB, KH, KS, VB, VH, VS, PS,
    H: gl.constexpr,
    SCALE: gl.constexpr, QM: gl.constexpr, NW: gl.constexpr,
    ASM: gl.constexpr, CONSTRAINTS: gl.constexpr, WARP_BASES: gl.constexpr,
):
    tile = gl.program_id(0)
    head = gl.program_id(1)
    batch = gl.program_id(2)
    width: gl.constexpr = 128
    v_rows: gl.constexpr = 64
    # The host restricts this kernel to N >= 128, so the initial K tile is full.
    last_tile = gl.cdiv(N, width) - 1
    mma: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[NW, 1], instr_shape=[16, 8],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mma, 2)
    src_a: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    src_k: gl.constexpr = gl.BlockedLayout([8, 1], [8, 4], [1, NW], [0, 1])
    key_layout: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [0, 1])
    value_layout: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
    ordered: gl.constexpr = gl.DistributedLinearLayout(
        [[0, 1], [0, 8], [0, 16], [0, 32], [0, 64], [8, 0]],
        [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]],
        WARP_BASES,
        [], [QM, width],
    )

    query_row = tile * QM + gl.arange(0, QM, layout=gl.SliceLayout(1, src_a))
    query_depth = gl.arange(0, width, layout=gl.SliceLayout(0, src_a))
    key_col = gl.arange(0, width, layout=gl.SliceLayout(0, src_k))
    key_depth = gl.arange(0, width, layout=gl.SliceLayout(1, src_k))
    value_row = gl.arange(0, v_rows, layout=gl.SliceLayout(1, src_a))
    value_depth = gl.arange(0, width, layout=gl.SliceLayout(0, src_a))
    kptr = K + batch * KB + head * KH + key_col[None, :] * KS + key_depth[:, None]
    vptr = V + batch * VB + head * VH + value_row[:, None] * VS + value_depth[None, :]
    prior_row = tile * QM + gl.arange(0, QM, layout=gl.SliceLayout(1, ordered))
    prior_col = gl.arange(0, width, layout=gl.SliceLayout(0, ordered))

    key_buffer = gl.allocate_shared_memory(gl.bfloat16, [width, width], key_layout)
    _enqueue(key_buffer, kptr)
    value_buffer0 = gl.allocate_shared_memory(gl.bfloat16, [v_rows, width], value_layout)
    value_buffer1 = gl.allocate_shared_memory(gl.bfloat16, [v_rows, width], value_layout)
    slot = gl.load(Mask + prior_row, prior_row < N, 0)
    q = gl.load(Q + batch * QB + head * QH + query_row[:, None] * QS + query_depth[None, :], query_row[:, None] < N, 0)
    q = gl.convert_layout(q, dot_a)
    last_max = gl.full((QM,), float("-inf"), gl.float32, gl.SliceLayout(1, ordered))
    denominator = gl.full((QM,), 0.0, gl.float32, gl.SliceLayout(1, ordered))
    numerator = gl.full((QM, width), 0.0, gl.float32, mma)
    zeros = gl.full((QM, width), 0.0, gl.float32, mma)

    for step in range(gl.cdiv(N, width)):
        start = step * width
        _enqueue(value_buffer0, vptr + start * VS, value_row[:, None] + start < N)
        async_copy.wait_group(1)
        gl.barrier()
        keys = key_buffer.load(dot_b)
        scores = mma_v2(q, keys, zeros)

        # All consumers have read K before this buffer is reused. Issuing a
        # valid wraparound copy on the last step keeps wait-group ages fixed.
        gl.barrier()
        next_step = gl.where(step == last_tile, 0, step + 1)
        # Load both halves of V before the softmax. Wait for V0, then V1,
        # leaving the next iteration's K transfer in flight.
        _enqueue(value_buffer1, vptr + (start + 64) * VS, value_row[:, None] + start + 64 < N)
        _enqueue(key_buffer, kptr + next_step * width * KS, key_col[None, :] + next_step * width < N)

        prior = gl.load(Priors + slot[:, None] * PS + prior_col[None, :] + start)
        scores = gl.convert_layout(scores, ordered) * SCALE + prior.to(gl.float32)
        scores = scores * 1.4426950408889634
        max_row = gl.maximum(last_max, gl.max(scores, 1))
        working_max = gl.where(max_row == float("-inf"), 0.0, max_row)
        factor = gl.where(max_row == last_max, 1.0, gl.exp2(last_max - working_max))
        weights = gl.exp2(scores - working_max[:, None])
        denominator = denominator * factor
        broadcast = gl.broadcast(denominator[:, None], weights)[0]
        reduced = gl.inline_asm_elementwise(
            ASM, CONSTRAINTS, [weights, broadcast], dtype=gl.float32, is_pure=True, pack=32,
        )
        row_layout: gl.constexpr = gl.DistributedLinearLayout(
            [[8, 0]], [[0, 0], [0, 0], [1, 0], [2, 0], [4, 0]],
            WARP_BASES, [], [QM, 1],
        )
        indices = gl.full((QM, 1), 0, gl.int32, row_layout)
        denominator = gl.convert_layout(
            gl.gather(reduced, indices, 1).reshape(QM), gl.SliceLayout(1, ordered),
        )
        numerator *= gl.convert_layout(factor, gl.SliceLayout(1, mma))[:, None]
        weights_bf16 = weights.to(gl.bfloat16)
        early, late = gl.split(weights_bf16.reshape(QM, 2, width // 2).permute((0, 2, 1)))
        async_copy.wait_group(2)
        gl.barrier()
        v0 = value_buffer0.load(dot_b)
        numerator = mma_v2(gl.convert_layout(early, dot_a), v0, numerator)
        async_copy.wait_group(1)
        gl.barrier()
        v1 = value_buffer1.load(dot_b)
        numerator = mma_v2(gl.convert_layout(late, dot_a), v1, numerator)
        gl.barrier()
        last_max = max_row

    async_copy.wait_group(0)
    denominator = gl.where(denominator == 0.0, 1.0, denominator)
    inverse = gl.div_rn(1.0, denominator)
    output = numerator * gl.convert_layout(inverse, gl.SliceLayout(1, mma))[:, None]
    output = gl.convert_layout(output.to(gl.bfloat16), src_a)
    gl.store(O + ((batch * N + query_row[:, None]) * H + head) * width + query_depth[None, :], output, query_row[:, None] < N)


_MMA16 = re.compile(r'mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.bf16\.bf16\.f32\s+'
                    r'({[^}]+}),\s*{([^}]+)},\s*{([^}]+)},\s*({[^}]+});')


def _split_mma(match):
    out, a, b, carry = match.groups()
    a0, a1, a2, a3 = (register.strip() for register in a.split(','))
    b0, b1 = (register.strip() for register in b.split(','))
    instruction = 'mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32'
    return (f'{instruction} {out}, {{{a0}, {a1}}}, {{{b0}}}, {carry};\n\t'
            f'{instruction} {out}, {{{a2}, {a3}}}, {{{b1}}}, {out};')
