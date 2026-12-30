# SPDX-License-Identifier: GPL-3.0-only
"""Build the optional CUDA driver-JIT bundle with nvcc 12.8 and Triton 3.8."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import triton
from triton.backends.compiler import GPUTarget

HERE = Path(__file__).resolve().parent


def triton_images():
    # Both standalone builders use a sibling module named attention.
    sys.path.insert(0, str(HERE / "anima_boost"))
    import build as anima
    sys.path.pop(0)
    sys.modules.pop("attention")
    sys.path.insert(0, str(HERE / "moss_boost"))
    import attention_build
    import build_projection
    sys.path.pop(0)
    target = GPUTarget("cuda", 80, 32)
    for build in (anima.attention_kernels, anima.projection_kernels, anima.text_kernels):
        for name, (image, launch) in build(target):
            yield "anima/" + name, image, launch
            # Efficient SDPA can use either BF16 contraction order. Both
            # instructions are available in compute_80, including on later SMs.
            if name.startswith("attention-") or name == "text-attention-masked":
                split, count = anima._MMA16.subn(anima._split_mma, image.decode())
                if not count:
                    raise RuntimeError(f"No BF16 MMA instructions in {name}")
                yield "anima/" + name + "-mma8", split.encode(), launch
    yield "moss/masked", *attention_build.compile_attention(80, masked=True)
    for captions in (False, True):
        name = "moss/qkv-captions" if captions else "moss/qkv"
        yield name, *build_projection.compile_qkv(80, captions)


def native_images(args, work):
    for name, source, options, launch in (
        ("anima/adaln", "anima_boost/adaln.cu", [], {}),
        ("krea/norm", "krea2_boost/norm.cu", ["--fmad=false"], {}),
        ("krea/pointwise", "krea2_boost/pointwise.cu", ["--fmad=false"], {}),
        ("moss/adaln", "moss_boost/moss-adaln-warp.cu", [f"-I{args.kitchen_headers}"],
         dict(symbol="moss_adaln_warp", threads=256, shared=0)),
    ):
        out = work / "kernel.ptx"
        subprocess.run([args.nvcc, "--ptx", "-arch=compute_80", "-std=c++17", "-O3", *options,
                        str(HERE / source), "-o", str(out)], check=True)
        yield name, out.read_bytes(), launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--kitchen-headers", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE.parent / "src/boost/portable_boost_kernels.zip")
    args = parser.parse_args()
    if triton.__version__ != "3.8.0":
        raise RuntimeError("Use Triton 3.8.0 to reproduce the kernel ABI")
    triton.knobs.compilation.disable_line_info = True
    manifest = {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        archive = work / "bundle.zip"
        with ZipFile(archive, "w") as bundle:
            for group in (native_images(args, work), triton_images()):
                for name, data, launch in group:
                    if (b"\n.target sm_80\n" not in data or b"\n.version 8.7\n" not in data
                            or b".file\t" in data or "tensor_maps" in launch):
                        raise RuntimeError(f"Unexpected PTX for {name}")
                    print(name, len(data), launch, flush=True)
                    bundle.writestr(ZipInfo(name + ".ptx"), data, compress_type=ZIP_DEFLATED)
                    manifest[name] = launch
            bundle.writestr(ZipInfo("manifest.json"), json.dumps(manifest, sort_keys=True),
                            compress_type=ZIP_DEFLATED)
        args.output.write_bytes(archive.read_bytes())


if __name__ == "__main__":
    main()
