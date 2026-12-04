# SPDX-License-Identifier: GPL-3.0-only
"""Build the shipped CUDA images offline with Triton 3.8 and CUDA 13 NVRTC.

Run this file from a build environment with the NVIDIA PyTorch wheel and Triton.
RS loads the images through the CUDA driver at runtime.
"""

import ctypes as ct
import json
import math
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from attention import _MMA16, _async_attention, _masked_attention, _reduction, _split_mma
from projection import _project


_pointer = ct.c_void_p
_int = ct.c_int


def _bind(library, signatures):
    for name, arguments in signatures.items():
        getattr(library, name).argtypes = arguments
        getattr(library, name).restype = _int


def _check(function, *arguments):
    status = function(*arguments)
    if status:
        raise RuntimeError(f"{function.__name__} returned {status}")


def compile_adaln(arch):
    nvrtc = ct.CDLL(f"libnvrtc.so.{torch.version.cuda.split('.')[0]}")
    _bind(nvrtc, {
        "nvrtcCreateProgram": [_pointer, ct.c_char_p, ct.c_char_p, _int, _pointer, _pointer],
        "nvrtcCompileProgram": [_pointer, _int, _pointer],
        "nvrtcGetProgramLogSize": [_pointer, _pointer],
        "nvrtcGetProgramLog": [_pointer, _pointer],
        "nvrtcGetCUBINSize": [_pointer, _pointer],
        "nvrtcGetCUBIN": [_pointer, _pointer],
        "nvrtcDestroyProgram": [_pointer],
    })
    source = Path(__file__).with_name("adaln.cu").read_bytes()
    program = _pointer()
    _check(nvrtc.nvrtcCreateProgram, ct.byref(program), source, b"adaln.cu", 0, None, None)
    try:
        options = (ct.c_char_p * 2)(f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++17")
        if nvrtc.nvrtcCompileProgram(program, len(options), options):
            length = ct.c_size_t()
            _check(nvrtc.nvrtcGetProgramLogSize, program, ct.byref(length))
            log = ct.create_string_buffer(length.value)
            _check(nvrtc.nvrtcGetProgramLog, program, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        length = ct.c_size_t()
        _check(nvrtc.nvrtcGetCUBINSize, program, ct.byref(length))
        cubin = ct.create_string_buffer(length.value)
        _check(nvrtc.nvrtcGetCUBIN, program, cubin)
        return cubin.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ct.byref(program))


def compile_triton(fn, target, signature, constants, *, aligned=(), warps, stages):
    sig = dict(zip(fn.arg_names, signature, strict=False))
    sig.update(dict.fromkeys(constants, "constexpr"))
    if list(sig) != fn.arg_names:
        raise ValueError(f"Incorrect ABI for {fn.__name__}: {sig}")
    attrs = {(fn.arg_names.index(name),): [["tt.divisibility", alignment]] for name, alignment in aligned}
    source_type = GluonASTSource if fn.is_gluon() else ASTSource
    source = source_type(fn, sig, constants, attrs)
    options = dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    kernel = triton.compile(source, target=target, options=options)

    if fn is _masked_attention and target.arch == 120:
        # Match the eight-element BF16 accumulation order of efficient SDPA on SM 12.0.
        ptx, count = _MMA16.subn(_split_mma, kernel.asm["ptx"])
        if not count:
            raise RuntimeError("Expected BF16 MMA instructions in Anima attention PTX")
        with tempfile.TemporaryDirectory() as temporary:
            override = Path(temporary, "rs_anima_mma8.ptx")
            override.write_text(ptx)
            kernel = triton.compile(source, target=target, options={**options, "ir_override": str(override)})

    metadata = kernel.metadata
    if (metadata.num_ctas != 1 or metadata.global_scratch_size or metadata.profile_scratch_size
            or metadata.tensordesc_meta or metadata.launch_cooperative_grid or metadata.launch_pdl):
        raise RuntimeError(f"Unsupported CUDA launch ABI for {fn.__name__}")
    return kernel.asm["cubin"], dict(symbol=metadata.name, threads=warps * 32, shared=metadata.shared)


def attention_kernels(target):
    for variant in (("staged", "full", "tail") if target.arch == 89 else ("full", "tail")):
        warps = 8 if target.arch == 89 else 4
        common = dict(H=16, SCALE=1 / math.sqrt(128))
        bases = tuple((16 << index, 0) for index in range(warps.bit_length() - 1))
        constraints = ",".join(["=f"] * 32 + ["f"] * 64)
        sig = ("*bf16", "*bf16", "*bf16", "*i32", "*bf16", "*bf16") + ("i32",) * 11
        if variant == "staged":
            constants = dict(**common, QM=16 * warps, NW=warps, ASM=_reduction(interleaved=True),
                             CONSTRAINTS=constraints, WARP_BASES=bases)
            aligned = [(name, 16) for name in ("K", "V")]
            aligned += [(name, 8) for name in ("KB", "KH", "KS", "VB", "VH", "VS")]
            fn = _async_attention
        else:
            constants = dict(**common, WARPS=warps, FULL_TILE=(variant == "full"), WARP_BASES=bases,
                             REDUCTION=_reduction(), CONSTRAINTS=constraints)
            aligned = []
            fn = _masked_attention
        yield f"attention-{variant}", compile_triton(
            fn, target, sig, constants, aligned=aligned, warps=warps, stages=1,
        )


def projection_kernels(target):
    ada = target.arch == 89
    for kind, n, k in (("linear", 2048, 2048), ("ffn_up", 8192, 2048), ("ffn_down", 2048, 8192)):
        rows = 64 if not ada and kind == "ffn_up" else 128
        cols = 256 if ada and kind != "ffn_down" else 128
        wide_down = ada and kind == "ffn_down"
        for diffs in range(3):
            for tail in (False, True):
                constants = dict(N=n, K=k, RM=rows, RN=cols, RK=64 if wide_down else 32,
                                 GELU=kind == "ffn_up", DIFFS=diffs, RANK=32,
                                 GATED=kind == "ffn_down", TAIL=tail)
                name = f"projection-{kind}-{diffs}-{int(tail)}"
                sig = ("*bf16",) * 10 + ("i32",) * 4
                aligned = [(name, 16) for name in ("X", "W", "Y", "POSITIVE_COUNT")]
                if not tail:
                    aligned.append(("M", rows))
                yield name, compile_triton(
                    _project, target, sig, constants, aligned=aligned,
                    warps=8 if cols == 256 else 4, stages=3 if wide_down else 4,
                )


def main():
    if triton.__version__ != "3.8.0" or torch.version.cuda != "13.0":
        raise RuntimeError("Use Triton 3.8.0 and CUDA 13.0 to build the reference kernels")
    triton.knobs.compilation.disable_line_info = True
    output = Path(__file__).resolve().parents[2] / "anima_boost_kernels.zip"
    temporary = output.with_suffix(".tmp")
    manifest = {}
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as bundle:
            for arch in (86, 89, 120):
                target = GPUTarget("cuda", arch, 32)
                kernels = manifest[str(arch)] = {}
                bundle.writestr(f"{arch}/adaln.cubin", compile_adaln(arch))
                for build in (attention_kernels, projection_kernels):
                    for name, (cubin, metadata) in build(target):
                        bundle.writestr(f"{arch}/{name}.cubin", cubin)
                        kernels[name] = metadata
                        print(f"sm{arch} {name}", flush=True)
            bundle.writestr("manifest.json", json.dumps(manifest, sort_keys=True))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
