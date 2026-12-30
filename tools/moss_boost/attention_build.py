# SPDX-License-Identifier: GPL-3.0-only
"""Build the shipped MOSS masked attention cubins offline with Triton 3.8."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language import NVMMASharedLayout

from attention import (
    FLASH_CONSTRAINTS, FLASH_QUAD_SUM, FLASH_SUM, QUAD_SUM, SUM_CONSTRAINTS, TILE_SUM,
    flash_moss_ada, flash_moss_tma,
)


def compile_attention(arch, *, masked, chunk=64):
    warps = 4
    rows = 16 * warps
    warp_bases = ((16, 0), (32, 0))
    constants = dict(ROWS=rows, WARPS=warps, WARP_BASES=warp_bases, REGS=(),
                     PACKED_WARPS=tuple((*basis, 0) for basis in warp_bases), PACKED_REGS=(),
                     SUM=TILE_SUM if masked else FLASH_SUM,
                     CONSTRAINTS=SUM_CONSTRAINTS if masked else FLASH_CONSTRAINTS,
                     SHUFFLE=QUAD_SUM if masked else FLASH_QUAD_SUM)
    fn = flash_moss_ada if arch in (80, 89) else flash_moss_tma
    if arch == 120:
        constants.update(MASKED=masked, CHUNK=chunk)
    layout = NVMMASharedLayout(128, 16)
    descriptor = f"tensordesc<bf16[64,128],{layout!r}>"
    pointers = {"Q", "K", "V", "O", "BIAS"}
    signature = {name: ("constexpr" if name in constants else "*bf16" if name in pointers else
                        descriptor if name in {"KD", "VD"} else "i32") for name in fn.arg_names}
    alignment = pointers | {"QS", "QH", "KS", "KH", "VS", "VH"}
    attributes = {(index,): [["tt.divisibility", 16]] for index, name in enumerate(fn.arg_names)
                  if name in alignment}
    source = GluonASTSource(fn, signature, constants, attributes)
    options = dict(num_warps=warps, num_stages=3, enable_fp_fusion=False)
    if arch == 80:
        options["ptx_version"] = 87
    kernel = triton.compile(source, target=GPUTarget("cuda", arch, 32), options=options)
    metadata = kernel.metadata
    if (metadata.num_ctas != 1 or metadata.global_scratch_size or metadata.profile_scratch_size
            or metadata.launch_cooperative_grid or metadata.launch_pdl):
        raise RuntimeError(f"Unsupported CUDA launch ABI for sm_{arch}")
    if arch == 120:
        maps = metadata.tensordesc_meta
        if len(maps) != 2 or any(desc["block_size"] != [64, 64] or desc["swizzle"] != 3
                                 or desc["elem_type"] != 10 or desc["fp4_padded"] or desc["is_im2col"]
                                 for desc in maps):
            raise RuntimeError("Unsupported MOSS tensor map ABI")
    image = kernel.asm["ptx"].encode() if arch == 80 else kernel.asm["cubin"]
    return image, dict(symbol=metadata.name, threads=warps * 32, shared=metadata.shared)


def main():
    if triton.__version__ != "3.8.0":
        raise RuntimeError("Use Triton 3.8.0 to build the reference kernels")
    triton.knobs.compilation.disable_line_info = True
    output = Path(__file__).resolve().parents[2] / "src/boost/moss_boost_attention_kernels.zip"
    temporary = output.with_suffix(".tmp")
    try:
        manifest = {}
        with ZipFile(temporary, "w") as bundle:
            for arch, name, masked, chunk in ((89, "masked", True, 64), (120, "masked", True, 64),
                                               (120, "flash-32", False, 32), (120, "flash-64", False, 64)):
                image, metadata = compile_attention(arch, masked=masked, chunk=chunk)
                manifest[f"{arch}/{name}"] = metadata
                bundle.writestr(ZipInfo(f"{arch}/{name}.cubin"), image, compress_type=ZIP_DEFLATED)
            bundle.writestr(ZipInfo("manifest.json"), json.dumps(manifest, sort_keys=True),
                            compress_type=ZIP_DEFLATED)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
