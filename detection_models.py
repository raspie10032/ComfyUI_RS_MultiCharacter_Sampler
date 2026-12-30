# SPDX-License-Identifier: GPL-3.0-only
"""Verify installed catalog detectors and fetch missing ones on execution."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from urllib.request import urlopen

from .errors import user_error
from .runtime_control import check_interrupted, is_interruption


DEFAULT_FILENAME = "Anzhc Face seg 640 v2 y8n.pt"
DEFAULT_SEGM = "segm/" + DEFAULT_FILENAME
CATALOG = json.loads((Path(__file__).with_name("detection_model_catalog.json")).read_text(encoding="utf-8"))
_download_lock = threading.Lock()


class _InstalledDetectorError(RuntimeError):
    pass


def _installed_path(folder_paths, name, category, filename):
    # Match Impact Subpack's lookup order, including additional model paths.
    return (folder_paths.get_full_path("ultralytics", name)
            or folder_paths.get_full_path(category, filename))


def _check_installed(path, spec):
    # Older releases are allowed only for this filename, never for downloads.
    versions = (spec, *spec.get("accepted_installed", ()))
    try:
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            expected = {v["sha256"] for v in versions if v["size"] == size}
            if expected:
                digest = hashlib.sha256()
                while chunk := stream.read(1024 * 1024):
                    check_interrupted()
                    digest.update(chunk)
                if digest.hexdigest() in expected:
                    return path
    except OSError as error:
        raise user_error("DETECTION_MODEL_READ", _InstalledDetectorError,
                         f"Cannot check the installed detector at {path}. {error}") from error
    raise user_error("DETECTION_MODEL_MISMATCH", _InstalledDetectorError,
                     f"Installed detector failed size/SHA-256 verification: {path}. "
                     "The file was left in place. Move it aside and queue again to download the catalog version.")


def ensure_detection_model(name, progress):
    if name not in CATALOG:
        return None  # User-installed models are resolved by Impact Subpack.
    import folder_paths

    spec = CATALOG[name]
    kind, filename = name.split("/", 1)
    category = "ultralytics_" + kind
    expected_size = spec["size"]

    while not _download_lock.acquire(timeout=0.1):
        check_interrupted()
    temporary = None
    try:
        check_interrupted()
        existing = _installed_path(folder_paths, name, category, filename)
        if existing is not None:
            return _check_installed(Path(existing), spec)
        roots = folder_paths.get_folder_paths(category)
        if not roots:
            raise RuntimeError("Install ComfyUI-Impact-Subpack and restart ComfyUI. / Impact-Subpack 설치 후 다시 시작해 주세요.")
        target = Path(roots[0]) / filename
        if target.is_file():
            return _check_installed(target, spec)
        target.parent.mkdir(parents=True, exist_ok=True)
        progress.report(f"Downloading {filename}: 0% (0 / {expected_size / 1024**2:.1f} MiB)", force=True)
        digest, received = hashlib.sha256(), 0
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".rs-mc-detector-", suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            with urlopen(spec["url"], timeout=30) as response:
                while True:
                    check_interrupted()
                    chunk = response.read(128 * 1024)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > expected_size:
                        raise ValueError("Unexpected model file size")
                    output.write(chunk)
                    digest.update(chunk)
                    progress.report(f"Downloading {filename}: {received / expected_size:.0%} ({received / 1024**2:.1f} / {expected_size / 1024**2:.1f} MiB)", min(received / expected_size, 0.999))
        check_interrupted()
        if received != expected_size or digest.hexdigest() != spec["sha256"]:
            raise ValueError("Model download verification failed (size/SHA-256)")
        # Another installer may have populated a higher-priority path while we downloaded.
        existing = _installed_path(folder_paths, name, category, filename)
        if existing or target.is_file():
            return _check_installed(Path(existing) if existing else target, spec)
        os.replace(temporary, target)
        temporary = None
        # Invalidate ComfyUI's file listing after installing the complete file.
        for category in (category, "ultralytics"):
            folder_paths.filename_list_cache.pop(category, None)
        progress.report(f"Downloaded: {filename}", 1, force=True)
        return target
    except _InstalledDetectorError:
        raise
    except Exception as error:
        if is_interruption(error):
            raise
        message = (f"Could not download {name}. Check the network and model folder permissions, then run again. "
                   f"You can also place the file in models/ultralytics/{kind}. "
                   f"({type(error).__name__}: {error})")
        raise user_error("DETECTION_MODEL_DOWNLOAD", RuntimeError, message) from error
    finally:
        try:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        finally:
            _download_lock.release()
