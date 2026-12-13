# SPDX-License-Identifier: GPL-3.0-only
"""Driver-JIT images shared by NVIDIA GPUs with BF16 instructions.

The selected image is fixed for the process lifetime, like the loaded CUDA
modules and their verification caches. Never substitute a different SM cubin.
"""
from functools import lru_cache
import json
import os
from pathlib import Path
from zipfile import BadZipFile, ZipFile

BUNDLE = Path(__file__).with_name("portable_boost_kernels.zip")
_FORCE = os.environ.get("RS_BOOST_PORTABLE") == "1"


def prefer_ptx():
    """Test the portable route even on hardware with a tuned binary."""
    return _FORCE


def use_ptx(arch, *, anima=False, name=""):
    if prefer_ptx():
        return True
    if anima and arch == "86":
        # Keep existing AdaLN, base attention and LoRA kernels. Fill the
        # missing staged and text variants with the driver-JIT images.
        return name.startswith(("text-", "attention-staged-")) or name.endswith("-mma8")
    return arch not in ("89", "120")


@lru_cache(maxsize=None)
def image(name):
    """Retrieve PTX and matching launch parameters as a pair."""
    try:
        with ZipFile(BUNDLE) as bundle:
            data = bundle.read(name + ".ptx")
            info = json.loads(bundle.read("manifest.json"))[name]
        if (not isinstance(info, dict) or b"\n.target sm_80\n" not in data
                or b"\0" in data or b".address_size 64" not in data):
            raise ValueError("unexpected PTX target or metadata")
    except (OSError, BadZipFile, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid portable boost image {name}") from exc
    return data, info


def arch_number(capability):
    major, minor = capability
    return str(major * 10 + minor)
