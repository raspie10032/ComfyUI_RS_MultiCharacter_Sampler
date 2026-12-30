#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compile the SM89 and SM120 Krea 2 cubins and create the runtime bundle."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
ARCHITECTURES = ("89", "120")
GROUPS = ("norm", "pointwise")


def compile_cubin(nvcc, work, arch, group):
    target = work / f"{arch}-{group}.cubin"
    subprocess.run(
        [str(nvcc), "--cubin", "-std=c++17", f"-arch=sm_{arch}", "-O3", "--fmad=false",
         "-o", str(target), str(HERE / f"{group}.cu")],
        check=True,
    )
    return target.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc", help="CUDA 12.8 or later nvcc")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "src/boost/krea2_boost_kernels.zip")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="krea2-boost-") as directory, ThreadPoolExecutor() as executor:
        work = Path(directory)
        binaries = {
            f"{arch}/{group}.cubin": executor.submit(compile_cubin, args.nvcc, work, arch, group)
            for arch in ARCHITECTURES for group in GROUPS
        }
        images = {name: future.result() for name, future in binaries.items()}
    with ZipFile(args.output, "w") as bundle:
        for name, image in images.items():
            bundle.writestr(ZipInfo(name, (1980, 1, 1, 0, 0, 0)), image, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    main()
