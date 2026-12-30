# SPDX-License-Identifier: GPL-3.0-only
"""Build the MOSS projection bundle with Triton and an NVIDIA toolkit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from qkv import _qkv


ROOT = Path(__file__).resolve().parent
NATIVE = {
    "adaln": ("moss-adaln-warp.cu", "moss_adaln_warp", 256),
}
SITU = {
    "situ-table": ("build_situ_lut", 256),
    "situ-256": ("situ_256_1", 256),
    "situ-512": ("situ_512_1", 512),
}


def compile_qkv(arch, captions):
    ada = arch in (80, 89)
    options = dict(M=0, BM=128, BN=128, BK=64, GROUP=8 if captions else 4,
                   STAGES=3, IMAGE=0, BOUNDARIES=(), query_order=None,
                   symmetric_rope=False, pointer_inputs=ada)
    if not captions:
        options["angles"] = None
    args = {name: "constexpr" for name in options}
    args.update(ad="*i8" if ada else "tensordesc<i8[128,64]>",
                wd="*i8" if ada else "tensordesc<i8[128,64]>",
                xs="*fp32", ws="*fp32", wq="*bf16", wk="*bf16", f="*fp32",
                q="*bf16", k="*bf16", v="*bf16", row_count="i32",
                caption_end0="i32", caption_end1="i32", runtime_image="i32")
    if captions:
        args["angles"] = "*fp32"
    signature = {name: args[name] for name in _qkv.arg_names}
    attrs = {(i,): [["tt.divisibility", 16]]
             for i, name in enumerate(_qkv.arg_names) if args[name].startswith("*")}
    source = ASTSource(_qkv, signature, options, attrs)
    compiler = dict(num_warps=4, num_stages=3, enable_fp_fusion=False)
    if arch == 80:
        compiler["ptx_version"] = 87
    kernel = triton.compile(source, target=GPUTarget("cuda", arch, 32), options=compiler)
    meta = kernel.metadata
    if (meta.num_ctas != 1 or meta.global_scratch_size or meta.profile_scratch_size
            or meta.launch_cooperative_grid or meta.launch_pdl):
        raise RuntimeError("Unsupported MOSS QKV kernel ABI")
    launch = dict(symbol=meta.name, threads=128, shared=meta.shared)
    if not ada:
        launch["tensor_maps"] = [dict(tile=d["block_size"], swizzle=d["swizzle"])
                                 for d in meta.tensordesc_meta]
    return (kernel.asm["ptx"].encode() if arch == 80 else kernel.asm["cubin"]), launch


def compile_native(arch, source, compiler, headers, directory):
    cubin = directory / f"{arch}-{source}.cubin"
    subprocess.run([str(compiler), f"-arch=sm_{arch}", "-std=c++17", "-O3",
                    "--allow-unsupported-compiler", f"-I{headers}", "--cubin",
                    str(ROOT / source), "-o", str(cubin)], check=True)
    return cubin.read_bytes()


def main():
    triton.knobs.compilation.disable_line_info = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", type=Path, required=True)
    parser.add_argument("--kitchen-headers", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=8) as pool:
        directory = Path(tmp)
        archives = {}
        for arch in (89, 120):
            native = dict(NATIVE)
            if arch == 120:
                native.update({name: ("moss-situ-direct-butterfly-vector.cu", symbol, threads)
                               for name, (symbol, threads) in SITU.items()})
            compiled = {
                src: pool.submit(compile_native, arch, src, args.nvcc, args.kitchen_headers, directory)
                for src in {value[0] for value in native.values()}
            }
            archives[arch] = {
                **{name: (compiled[src], dict(symbol=symbol, threads=threads, shared=0))
                   for name, (src, symbol, threads) in native.items()},
                **{name: pool.submit(compile_qkv, arch, captions)
                   for name, captions in (("qkv", False), ("qkv-captions", True))},
            }
        output = ROOT.parents[1] / "src/boost/moss_boost_projection_kernels.zip"
        with ZipFile(directory / output.name, "w", ZIP_DEFLATED) as bundle:
            manifest = {}
            for arch, kernels in archives.items():
                manifest[arch] = {}
                for name, task in kernels.items():
                    if isinstance(task, tuple):
                        image, launch = task
                        data = image.result()
                    else:
                        data, launch = task.result()
                    bundle.writestr(f"{arch}/{name}.cubin", data)
                    manifest[arch][name] = launch
            bundle.writestr("manifest.json", json.dumps(manifest, indent=2))
        output.write_bytes((directory / output.name).read_bytes())


if __name__ == "__main__":
    main()
