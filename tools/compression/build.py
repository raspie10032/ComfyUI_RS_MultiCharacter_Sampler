# SPDX-License-Identifier: GPL-3.0-only
"""Rebuild portable PTX using nvcc. This script is only needed by maintainers."""
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

here = Path(__file__).resolve().parent
nvcc = sys.argv[1] if len(sys.argv) > 1 else "nvcc"
images = {}
for source in sorted(here.glob("*.cu")):
    images[source.stem] = subprocess.check_output(
        [nvcc, "-std=c++17", "-O3", "-allow-unsupported-compiler", "-arch=compute_80",
         "--ptx", source.name, "-o", "-"], cwd=here)
with ZipFile(here.parents[1] / "compression" / "kernels.zip", "w") as bundle:
    for name, image in images.items():
        if b".target sm_80" not in image or b".entry " not in image:
            raise ValueError(name)
        bundle.writestr(ZipInfo(name + ".ptx"), image, compress_type=ZIP_DEFLATED)
