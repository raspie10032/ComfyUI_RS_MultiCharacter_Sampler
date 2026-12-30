# SPDX-License-Identifier: GPL-3.0-only
"""One driver-JIT launch for regional Q/K/V gathers, including the optional value gain."""
import ctypes as ct
from struct import Struct
from threading import Lock

import torch

from .anima_boost_cuda import _Kernel, _check, _driver
from .gate_cuda import _get_context


_ARGS = Struct("=9Q13I")
_lock = Lock()
_kernels = {}


def _source(dtype, lanes):
    # The row width is a multiple of 128. Keep all copies bitwise, widening
    # only V and its gain for PyTorch's single, rounded FP32 multiply.
    vector = ".v4" if lanes == 4 else ""
    operand = "{%x0, %x1, %x2, %x3}" if lanes == 4 else "%x0"
    bf16 = dtype == torch.bfloat16
    gain = "mov.b32 %factor, {0, %g};" if bf16 else "cvt.f32.f16 %factor, %g;"
    multiply = []
    for i in range(lanes):
        widen = f"mov.b32 %f, {{0, %x{i}}};" if bf16 else f"cvt.f32.f16 %f, %x{i};"
        multiply.append(f"""
    {widen}
    mul.rn.f32 %f, %f, %factor;
    cvt.rn.{'bf16' if bf16 else 'f16'}.f32 %x{i}, %f;""")
    # Token counts and strides fit u32. Products of an index and an input
    # stride can exceed 32 bits, including for relatively small views.
    return f"""
.version 7.0
.target {'sm_80' if bf16 else 'sm_52'}
.address_size 64

.visible .entry gather(
    .param .u64 Q, .param .u64 K, .param .u64 V,
    .param .u64 IQ, .param .u64 IK, .param .u64 G,
    .param .u64 OQ, .param .u64 OK, .param .u64 OV,
    .param .u32 NQ, .param .u32 NK, .param .u32 QROWS, .param .u32 ROWS,
    .param .u32 D, .param .u32 QLEN, .param .u32 KLEN,
    .param .u32 QS, .param .u32 KS, .param .u32 VS,
    .param .u32 QH, .param .u32 KH, .param .u32 VH)
{{
    .reg .pred %query, %skip, %again;
    .reg .b32 %row, %r, %step, %qrows, %rows, %tile, %threads, %col, %d,
              %n, %limit, %id, %j, %head, %pitch, %stride, %flat;
    .reg .b64 %base, %ids, %dst, %addr, %i, %len, %column, %offset, %out_off, %gain;
    .reg .b16 %x<{lanes}>, %g;
    .reg .f32 %factor, %f;

    ld.param.u32 %qrows, [QROWS];
    ld.param.u32 %rows, [ROWS];
    ld.param.u32 %d, [D];
    mov.u32 %row, %ctaid.y;
    mov.u32 %step, %nctaid.y;
    mov.u32 %tile, %ctaid.x;
    mov.u32 %threads, %ntid.x;
    mov.u32 %col, %tid.x;
    mad.lo.u32 %col, %tile, %threads, %col;
    shl.b32 %col, %col, {lanes.bit_length() - 1};
    cvt.u64.u32 %column, %col;
ROW:
    setp.lt.u32 %query, %row, %qrows;
    @!%query bra KEY;
    mov.u32 %r, %row;
    ld.param.u64 %base, [Q];
    ld.param.u64 %ids, [IQ];
    ld.param.u64 %dst, [OQ];
    ld.param.u32 %n, [NQ];
    ld.param.u32 %limit, [QLEN];
    ld.param.u32 %pitch, [QS];
    ld.param.u32 %stride, [QH];
    bra COPY;
KEY:
    sub.u32 %r, %row, %qrows;
    ld.param.u64 %base, [K];
    ld.param.u64 %ids, [IK];
    ld.param.u64 %dst, [OK];
    ld.param.u32 %n, [NK];
    ld.param.u32 %limit, [KLEN];
    ld.param.u32 %pitch, [KS];
    ld.param.u32 %stride, [KH];
COPY:
    div.u32 %head, %r, %n;
    rem.u32 %j, %r, %n;
    mad.wide.u32 %addr, %j, 8, %ids;
    ld.global.u64 %i, [%addr];
    cvt.u64.u32 %len, %limit;
    setp.ge.u64 %skip, %i, %len;
    @%skip trap;
    cvt.u32.u64 %id, %i;
    mad.wide.u32 %offset, %id, %pitch, %column;
    mad.wide.u32 %offset, %head, %stride, %offset;
    mad.lo.u64 %addr, %offset, 2, %base;
    mad.lo.u32 %flat, %r, %d, %col;
    mul.wide.u32 %out_off, %flat, 2;
    add.u64 %dst, %dst, %out_off;
    ld.global{vector}.b16 {operand}, [%addr];
    st.global{vector}.b16 [%dst], {operand};
    @%query bra NEXT;
    ld.param.u64 %base, [V];
    ld.param.u64 %dst, [OV];
    ld.param.u32 %pitch, [VS];
    ld.param.u32 %stride, [VH];
    mad.wide.u32 %offset, %id, %pitch, %column;
    mad.wide.u32 %offset, %head, %stride, %offset;
    mad.lo.u64 %addr, %offset, 2, %base;
    add.u64 %dst, %dst, %out_off;
    ld.global{vector}.b16 {operand}, [%addr];
    ld.param.u64 %gain, [G];
    setp.eq.u64 %skip, %gain, 0;
    @%skip bra STORE;
    mad.wide.u32 %addr, %j, 2, %gain;
    ld.global.b16 %g, [%addr];
    {gain}
    {''.join(multiply)}
STORE:
    st.global{vector}.b16 [%dst], {operand};
NEXT:
    add.u32 %row, %row, %step;
    setp.lt.u32 %again, %row, %rows;
    @%again bra ROW;
    ret;
}}
""".encode("ascii")


def _kernel(context, dtype, lanes):
    key = context, dtype, lanes
    kernel = _kernels.get(key)
    if kernel is not None:
        return kernel
    with _lock:
        if key not in _kernels:
            driver = _driver()
            module = ct.c_void_p()
            source = _source(dtype, lanes)
            _check(driver.cuModuleLoadData, ct.byref(module), ct.c_char_p(source))
            try:
                _kernels[key] = _Kernel(driver, module, "gather", 128 // lanes, 0)
            except Exception:
                driver.cuModuleUnload(module)
                raise
        return _kernels[key]


def launch(q, k, v, queries, keys, gain, axis):
    """Inputs, device and active stream are validated by joint_gather.select."""
    nq, nk = queries.numel(), keys.numel()
    width = q.shape[-1]
    qrows = nq * (q.shape[1] if axis == 2 else 1)
    rows = qrows + nk * (k.shape[1] if axis == 2 else 1)
    inputs = q, k, v
    outputs = tuple(t.new_empty((*t.shape[:axis], n, width)) for t, n in zip(inputs, (nq, nk, nk)))
    strides = tuple(t.stride(dim) for dim in (axis, 1) for t in inputs)
    pointers = tuple(t.data_ptr() if t is not None else 0 for t in (*inputs, queries, keys, gain, *outputs))
    lanes = 4 if all(s % 4 == 0 for s in strides) and all(
        p % 8 == 0 for p in (*pointers[:3], *pointers[-3:])) else 1
    args = _ARGS.pack(*pointers, nq, nk, qrows, rows, width, q.shape[axis], k.shape[axis], *strides)
    context = ct.c_void_p()
    _check(_get_context(), ct.byref(context))
    stream = torch.cuda.current_stream(q.device)
    _kernel(context.value, q.dtype, lanes)((width // 128, min(rows, 65535), 1), stream.cuda_stream, args)
    return outputs
