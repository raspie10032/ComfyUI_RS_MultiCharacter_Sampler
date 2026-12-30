# SPDX-License-Identifier: GPL-3.0-only
"""Runtime-width gated products. The CUDA driver compiles the embedded PTX."""

import ctypes as ct
from functools import lru_cache
from struct import Struct
from threading import Lock

import torch

from .anima_boost_cuda import _Kernel, _bind_driver_function, _check, _driver


_THREADS = 128
_ARGS = Struct("=8Q")
_module_lock = Lock()
_kernels = {}


def _kernel_source(dtype, lanes):
    # Aligned rows use an eight-byte load/store per thread. A scalar variant
    # handles misaligned slices and odd widths without touching the next row.
    symbol = f"gate_{dtype}_{lanes}"
    def memory_operand(name):
        if lanes == 1:
            return f"%{name}0"
        return "{" + ", ".join(f"%{name}{i}" for i in range(lanes)) + "}"

    vector = f".v{lanes}" if lanes > 1 else ""
    math = []
    for i in range(lanes):
        math.append(f"""
    cvt.u32.u16 %code, %g{i};
    mad.wide.u32 %lookup_addr, %code, 2, %table;
    ld.global.b16 %a, [%lookup_addr];""")
        if dtype == "bf16":
            # Widen BF16 by placing its bits in the high half of an FP32 word.
            math.append(f"""
    mov.b32 %f, {{0, %a}};
    mov.b32 %v, {{0, %x{i}}};""")
        else:
            math.append(f"""
    cvt.f32.f16 %f, %a;
    cvt.f32.f16 %v, %x{i};""")
        math.append(f"""
    mul.rn.f32 %f, %v, %f;
    cvt.rn.{dtype}.f32 %x{i}, %f;""")
    source = f"""
.version 7.0
.target sm_80
.address_size 64

.visible .entry {symbol}(
    .param .u64 V, .param .u64 G, .param .u64 LUT, .param .u64 OUT,
    .param .u64 WIDTH, .param .u64 VS, .param .u64 GS, .param .u64 ROWS)
{{
    .reg .b64 %value, %gate, %table, %out, %width, %vs, %gs, %rows, %row,
              %column, %offset, %vp, %gp, %op, %lookup_addr, %row_step;
    .reg .b32 %tile, %thread, %code, %grid_rows;
    .reg .b16 %x<{lanes}>, %g<{lanes}>, %a;
    .reg .f32 %f, %v;
    .reg .pred %done, %again;

    ld.param.u64 %value, [V];
    ld.param.u64 %gate, [G];
    ld.param.u64 %table, [LUT];
    ld.param.u64 %out, [OUT];
    ld.param.u64 %width, [WIDTH];
    ld.param.u64 %vs, [VS];
    ld.param.u64 %gs, [GS];
    ld.param.u64 %rows, [ROWS];
    mov.u32 %tile, %ctaid.x;
    mov.u32 %thread, %tid.x;
    mul.wide.u32 %column, %tile, {_THREADS};
    cvt.u64.u32 %offset, %thread;
    add.u64 %column, %column, %offset;
    shl.b64 %column, %column, {lanes.bit_length() - 1};
    setp.ge.u64 %done, %column, %width;
    @%done ret;
    mov.u32 %grid_rows, %ctaid.y;
    cvt.u64.u32 %row, %grid_rows;
    mov.u32 %grid_rows, %nctaid.y;
    cvt.u64.u32 %row_step, %grid_rows;
ROW:
    mad.lo.u64 %offset, %row, %vs, %column;
    shl.b64 %offset, %offset, 1;
    add.u64 %vp, %value, %offset;
    mad.lo.u64 %offset, %row, %gs, %column;
    shl.b64 %offset, %offset, 1;
    add.u64 %gp, %gate, %offset;
    mad.lo.u64 %offset, %row, %width, %column;
    shl.b64 %offset, %offset, 1;
    add.u64 %op, %out, %offset;
    ld.global{vector}.b16 {memory_operand("x")}, [%vp];
    ld.global{vector}.b16 {memory_operand("g")}, [%gp];
    {''.join(math)}
    st.global{vector}.b16 [%op], {memory_operand("x")};
    add.u64 %row, %row, %row_step;
    setp.lt.u64 %again, %row, %rows;
    @%again bra ROW;
    ret;
}}
"""
    return symbol, source.encode("ascii")


@lru_cache(maxsize=1)
def _get_context():
    return _bind_driver_function(_driver(), "cuCtxGetCurrent", [ct.POINTER(ct.c_void_p)])


def _kernel(context, dtype, lanes):
    key = (context, dtype, lanes)
    kernel = _kernels.get(key)
    if kernel is not None:
        return kernel
    with _module_lock:
        if key not in _kernels:
            symbol, source = _kernel_source(dtype, lanes)
            driver = _driver()
            module = ct.c_void_p()
            _check(driver.cuModuleLoadData, ct.byref(module), ct.c_char_p(source))
            try:
                _kernels[key] = _Kernel(driver, module, symbol, _THREADS, 0)
            except Exception:
                driver.cuModuleUnload(module)
                raise
        return _kernels[key]


def launch(value, gate, lookup, out, width, value_row_stride, gate_row_stride, activation):
    """Write a contiguous output for validated same-device tensors with unit inner strides.

    The caller supplies the rounded activation table and owns eligibility checks.
    Any CUDA driver error propagates so the caller can restore the native path.
    """
    dtype = {torch.float16: "f16", torch.bfloat16: "bf16"}[value.dtype]
    rows = out.numel() // width
    if rows == 0:
        return
    pointers = (value.data_ptr(), gate.data_ptr(), lookup.data_ptr(), out.data_ptr())
    aligned = ((width | value_row_stride | gate_row_stride) % 4 == 0 and
               (pointers[0] | pointers[1] | pointers[3]) % 8 == 0)
    lanes = 4 if aligned else 1
    columns_per_block = _THREADS * lanes
    grid = ((width + columns_per_block - 1) // columns_per_block, min(rows, 65535), 1)
    arguments = _ARGS.pack(*pointers, width, value_row_stride, gate_row_stride, rows)
    with torch.cuda.device(value.device):
        stream = torch.cuda.current_stream(value.device)
        context = ct.c_void_p()
        _check(_get_context(), ct.byref(context))
        _kernel(context.value, dtype, lanes)(grid, stream.cuda_stream, arguments)
