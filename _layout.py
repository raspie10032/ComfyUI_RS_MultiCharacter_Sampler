# SPDX-License-Identifier: GPL-3.0-only
"""Keep the original package.module names for ComfyUI and third-party imports."""
from pathlib import Path

SOURCE_DIRS = (
    "core", "sampling", "lora", "reference", "boost",
    "detailer", "pose", "camera", "workspace",
)


def add_source_paths(package_path):
    # Prefer the installed sources over stale root files from a manual upgrade.
    # Only this package is affected. Never add these folders to sys.path.
    source = Path(__file__).resolve().parent / "src"
    package_path[:0] = [str(source / name) for name in SOURCE_DIRS]
