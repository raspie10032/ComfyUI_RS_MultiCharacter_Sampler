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
from blackwell_projection import gemm, norm_projection, runtime_ffn
from blackwell_text import check_text_tiles, cross_indexed, cross_zero_tiles, flash_pad, flash_reduction
from projection import _project, _slot_updates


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
    if sig.keys() != set(fn.arg_names):
        raise ValueError(f"Incorrect ABI for {fn.__name__}: {sig}")
    sig = {name: sig[name] for name in fn.arg_names}
    attrs = {(fn.arg_names.index(name),): [["tt.divisibility", alignment]] for name, alignment in aligned}
    source_type = GluonASTSource if fn.is_gluon() else ASTSource
    source = source_type(fn, sig, constants, attrs)
    options = dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    portable = target.arch == 80
    if portable:
        options["ptx_version"] = 87
    kernel = triton.compile(source, target=target, options=options)

    if fn in (_masked_attention, cross_zero_tiles, cross_indexed) and target.arch == 120:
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
            or metadata.launch_cooperative_grid or metadata.launch_pdl):
        raise RuntimeError(f"Unsupported CUDA launch ABI for {fn.__name__}")
    launch = dict(symbol=metadata.name, threads=warps * 32, shared=metadata.shared)
    if metadata.tensordesc_meta:
        if len(metadata.tensordesc_meta) != 2 or any(
                desc is None or len(desc["block_size"]) != 2 or desc["elem_type"] != 10
                or desc["fp4_padded"] or desc["is_im2col"] for desc in metadata.tensordesc_meta):
            raise RuntimeError(f"Unsupported BF16 tensor maps for {fn.__name__}")
        launch["tensor_maps"] = [dict(tile=desc["block_size"], swizzle=desc["swizzle"])
                                 for desc in metadata.tensordesc_meta]
    return (kernel.asm["ptx"].encode() if portable else kernel.asm["cubin"]), launch


def attention_kernels(target):
    variants = ("full", "tail")
    if target.arch in (80, 89):
        variants = ("staged-padded", *variants)
    elif target.arch == 120:
        variants += ("blackwell-full", "blackwell-padded-tail")
    warps = 8 if target.arch == 89 else 4
    common = dict(H=16, SCALE=1 / math.sqrt(128))
    bases = tuple((16 << index, 0) for index in range(warps.bit_length() - 1))
    constraints = ",".join(["=f"] * 32 + ["f"] * 64)
    sig = ("*bf16", "*bf16", "*bf16", "*i32", "*bf16", "*bf16") + ("i32",) * 11
    for variant in variants:
        if variant == "staged-padded":
            constants = dict(**common, QM=16 * warps, NW=warps, ASM=_reduction(interleaved=True),
                             CONSTRAINTS=constraints, WARP_BASES=bases)
            aligned = [(name, 16) for name in ("Q", "K", "V", "Priors", "O")]
            aligned += [(name, 8) for name in ("QB", "QH", "QS", "KB", "KH", "KS", "VB", "VH", "VS", "PS")]
            fn = _async_attention
        else:
            split = variant.startswith("blackwell-")
            full = variant.endswith("full")
            constants = dict(**common, WARPS=warps, FULL_TILE=full, WARP_BASES=bases,
                             REDUCTION=_reduction(interleaved=split), CONSTRAINTS=constraints,
                             SPLIT_OPERANDS=split)
            aligned = []
            if split:
                aligned = [(name, 16) for name in ("Q", "K", "V", "Priors", "Out")]
                aligned += [(name, 8) for name in ("QB", "QH", "QS", "KB", "KH", "KS", "VB", "VH", "VS", "PS")]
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
                                 GATED=kind == "ffn_down", TAIL=tail, ADA_FFN=False)
                name = f"projection-{kind}-{diffs}-{int(tail)}"
                sig = ("*bf16",) * 10 + ("i32",) * 4
                aligned = [(name, 16) for name in ("X", "W", "Y", "POSITIVE_COUNT")]
                if not tail:
                    aligned.append(("M", rows))
                yield name, compile_triton(
                    _project, target, sig, constants, aligned=aligned,
                    warps=8 if cols == 256 else 4, stages=3 if wide_down else 4,
                )


def ada_ffn_kernels(target):
    if target.arch != 89:
        return
    for kind, n, k, rows, cols in (("ffn_up", 8192, 2048, 256, 128), ("ffn_down", 2048, 8192, 128, 256)):
        constants = dict(N=n, K=k, RM=rows, RN=cols, RK=32, GELU=kind == "ffn_up",
                         DIFFS=0, RANK=32, GATED=kind == "ffn_down", TAIL=False, ADA_FFN=True)
        aligned = [(arg, 16) for arg in ("X", "W", "Y", "POSITIVE_COUNT")] + [("M", rows)]
        yield f"ada-{kind}", compile_triton(
            _project, target, ("*bf16",) * 10 + ("i32",) * 4, constants, aligned=aligned, warps=8, stages=3,
        )


def indexed_kernels(target):
    if target.arch not in (89, 120):
        return
    yield "text-index-flags", compile_triton(
        check_text_tiles, target, ("*bf16", "*bf16", "*i32", "i32", "i32"),
        dict(PARTS=0), aligned=(("K", 16), ("V", 16), ("KS", 8), ("VS", 8)), warps=4, stages=1,
    )
    warps = 4
    constants = dict(WARPS=warps, ORDER=_reduction(interleaved=True),
                     CONSTRAINTS=",".join(["=f"] * 32 + ["f"] * 64))
    yield "text-indexed", compile_triton(
        cross_indexed, target, ("*bf16",) * 5 + ("*i32", "*i32", "i32"), constants,
        aligned=[(arg, 16) for arg in ("Q", "K", "V", "Mask", "O")], warps=warps, stages=1,
    )


def text_kernels(target):
    if target.arch not in (80, 89, 120):
        return
    warps = 4
    for parts in ((16, 32) if target.arch in (89, 120) else (32,)):
        yield f"text-tile-flags-{parts}", compile_triton(
            check_text_tiles, target, ("*bf16", "*bf16", "*i32", "i32", "i32"),
            dict(PARTS=parts), aligned=(("K", 16), ("V", 16), ("KS", 8), ("VS", 8)),
            warps=warps, stages=1,
        )
    for name, fn in (("text-attention-masked", cross_zero_tiles), ("text-attention-flash", flash_pad)):
        if fn is flash_pad and target.arch == 80:
            continue
        width = 32 if target.arch == 89 else 64
        lengths = 32 if fn is cross_zero_tiles else width // 4
        constants = dict(WARPS=warps, CONSTRAINTS=",".join(["=f"] * lengths + ["f"] * (lengths * 2)))
        if fn is cross_zero_tiles:
            signature = ("*bf16",) * 5 + ("*i32",) + ("i32",) * 4
            constants["ORDER"] = _reduction(interleaved=True)
            pointers = ("Q", "K", "V", "Mask", "O")
        else:
            signature = ("*bf16",) * 4 + ("i32",) * 4
            constants.update(WIDTH=width, SUM=flash_reduction(width))
            pointers = ("Q", "K", "V", "O")
        aligned = [(arg, 16) for arg in pointers] + [(arg, 8) for arg in ("QS", "KS", "VS")]
        yield name, compile_triton(fn, target, signature, constants, aligned=aligned, warps=warps, stages=1)


def blackwell_kernels(target):
    if target.arch != 120:
        return
    warps = 4
    for batch in (1, 2):
        for tokens in (1849, 2809, 4096):
            rows = batch * tokens
            for epilogue, n, k in ((1, 8192, 2048), (2, 2048, 8192)):
                tm, tn, tk = (128, 128, 32) if epilogue == 1 and rows == 4096 else (64, 64, 64)
                sig = (f"tensordesc<bf16[{tm},{tk}]>", f"tensordesc<bf16[{tn},{tk}]>") + ("*bf16",) * 4
                constants = dict(M=rows, N=n, K=k, TM=tm, TN=tn, TK=tk,
                                 TOKENS=tokens, GROUP=8, EPILOGUE=epilogue, STAGES=3)
                yield f"tma-ffn-{epilogue}-{batch}-{tokens}", compile_triton(
                    gemm, target, sig, constants, aligned=(("Y", 16), ("Gelu", 16), ("Residual", 16), ("Gate", 16)),
                    warps=warps, stages=3,
                )
            tk = 32 if batch == 1 and tokens == 4096 else 64
            sig = (f"tensordesc<bf16[64,{tk}]>", f"tensordesc<bf16[128,{tk}]>", "*bf16", "*fp32", "*bf16")
            constants = dict(M=rows, TOKENS=tokens, TM=64, TK=tk, STAGES=3, EPS=1e-6, GROUP=8)
            yield f"tma-qk-rope-{batch}-{tokens}", compile_triton(
                norm_projection, target, sig, constants, aligned=(("Scale", 16), ("Freq", 16), ("Out", 16)),
                warps=warps, stages=3,
            )


def blackwell_runtime_ffn_kernels(target):
    if target.arch != 120:
        return
    for epilogue, n, k, tm in ((1, 8192, 2048, 64), (2, 2048, 8192, 128)):
        sig = (f"tensordesc<bf16[{tm},64]>", "tensordesc<bf16[64,64]>") + ("*bf16",) * 4 + ("i32",)
        constants = dict(N=n, K=k, TM=tm, TN=64, TK=64, GROUP=8, EPILOGUE=epilogue, STAGES=3)
        aligned = tuple((arg, 16) for arg in ("Y", "Gelu", "Residual", "Gate"))
        yield f"tma-ffn-runtime-{epilogue}", compile_triton(
            runtime_ffn, target, sig, constants, aligned=aligned, warps=4, stages=3,
        )


def slot_kernels(target):
    if target.arch in (89, 120):
        for name, mixed in (("slot-updates", False), ("slot-mixed", True)):
            yield name, compile_triton(
                _slot_updates, target, ("*bf16",) * 22 + ("i32",) * 3, dict(RM=64, RN=128, MIXED=mixed),
                aligned=[(arg, 16) for arg in _slot_updates.arg_names[:22]] + [("N", 8)],
                warps=4, stages=1,
            )


def main():
    if triton.__version__ != "3.8.0" or torch.version.cuda != "13.0":
        raise RuntimeError("Use Triton 3.8.0 and CUDA 13.0 to build the reference kernels")
    triton.knobs.compilation.disable_line_info = True
    output = Path(__file__).resolve().parents[2] / "src/boost/anima_boost_kernels.zip"
    temporary = output.with_suffix(".tmp")
    manifest = {}
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as bundle:
            for arch in (86, 89, 120):
                target = GPUTarget("cuda", arch, 32)
                kernels = manifest[str(arch)] = {}
                bundle.writestr(f"{arch}/adaln.cubin", compile_adaln(arch))
                for build in (attention_kernels, projection_kernels, ada_ffn_kernels, text_kernels, indexed_kernels,
                              blackwell_kernels, blackwell_runtime_ffn_kernels, slot_kernels):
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
