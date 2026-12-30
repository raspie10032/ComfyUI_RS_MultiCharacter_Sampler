# SPDX-License-Identifier: GPL-3.0-only
"""Check detector bytes before Impact loads them. Only fetch missing catalog files."""
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
from urllib.request import urlopen

from .detector_pt import LIMIT, scan_detector
from .errors import user_error
from .runtime_control import check_interrupted, is_interruption


DEFAULT_FILENAME = "Anzhc Face seg 640 v2 y8n.pt"
DEFAULT_SEGM = "segm/" + DEFAULT_FILENAME
CATALOG = json.loads((Path(__file__).with_name("detection_model_catalog.json")).read_text(encoding="utf-8"))
_download_lock = threading.Lock()
# Protected by _download_lock. Keep only successful content hashes, never file paths or weights.
_scanned = {}
_SCAN_CACHE_SIZE = 64


class _DetectorFileError(RuntimeError):
    pass


def _installed_path(folder_paths, name, category, filename):
    # Match Impact Subpack's lookup order, including additional model paths.
    return (folder_paths.get_full_path("ultralytics", name)
            or folder_paths.get_full_path(category, filename))


def _check_detector(path, spec, *, downloaded=False):
    # Older releases are allowed only for this filename, never for downloads.
    versions = [spec] if spec else []
    if spec and not downloaded:
        versions.extend(spec.get("accepted_installed", ()))
    try:
        flags = getattr(os, "O_NONBLOCK", 0)
        with open(path, "rb", opener=lambda name, mode: os.open(name, mode | flags)) as stream:
            info = os.fstat(stream.fileno())
            size = info.st_size
            if not stat.S_ISREG(info.st_mode) or not 0 < size <= LIMIT:
                raise OSError("Expected a regular detector file up to 512 MiB")
            expected = {v["sha256"] for v in versions if v["size"] == size}
            digest = hashlib.sha256()
            snapshot = io.BytesIO()
            if expected or spec is None:
                while chunk := stream.read(min(1024 * 1024, size + 1 - snapshot.tell())):
                    check_interrupted()
                    snapshot.write(chunk)
                    digest.update(chunk)
    except OSError as error:
        raise user_error("DETECTION_MODEL_READ", _DetectorFileError,
                         f"Cannot check the detector at {path}. {error}") from error
    sha = digest.hexdigest()
    if snapshot.tell() != size or (spec is not None and sha not in expected):
        if downloaded:
            raise ValueError("Model download verification failed (size/SHA-256)")
        raise user_error("DETECTION_MODEL_MISMATCH", _DetectorFileError,
                         f"Detector changed or failed size/SHA-256 verification: {path}. "
                         "The file was left in place. Check the path and obtain a trusted copy.")
    if sha not in _scanned:
        try:
            scan_detector(snapshot.getvalue())
        except Exception as error:
            if is_interruption(error):
                raise
            raise user_error("DETECTION_MODEL_SCAN", _DetectorFileError,
                             f"Static detector check failed for {path.name}: {error}. "
                             "Loading stopped. Check the model source and format.") from error
        if len(_scanned) >= _SCAN_CACHE_SIZE:
            del _scanned[next(iter(_scanned))]
        _scanned[sha] = None
    check_interrupted()
    return path


def ensure_detection_model(name, progress):
    spec = CATALOG.get(name)
    if spec is None:
        suffix = Path(name).suffix.lower()
        if suffix == ".onnx":
            return None
        if suffix not in (".pt", ".pth"):
            raise user_error("DETECTION_MODEL_SCAN", _DetectorFileError,
                             f"Unsupported detector format: {name}. Select .pt, .pth or .onnx.")
    import folder_paths

    kind, filename = name.split("/", 1)
    category = "ultralytics_" + kind

    while not _download_lock.acquire(timeout=0.1):
        check_interrupted()
    temporary = None
    try:
        check_interrupted()
        existing = _installed_path(folder_paths, name, category, filename)
        if existing is not None:
            return _check_detector(Path(existing), spec)
        if spec is None:
            raise user_error("DETECTION_MODEL_READ", _DetectorFileError,
                             f"Cannot locate {name} for static inspection. Refresh the model list.")
        expected_size = spec["size"]
        roots = folder_paths.get_folder_paths(category)
        if not roots:
            raise RuntimeError("Install ComfyUI-Impact-Subpack and restart ComfyUI. / Impact-Subpack 설치 후 다시 시작해 주세요.")
        target = Path(roots[0]) / filename
        if target.is_file():
            return _check_detector(target, spec)
        target.parent.mkdir(parents=True, exist_ok=True)
        progress.report(f"Downloading {filename}: 0% (0 / {expected_size / 1024**2:.1f} MiB)", force=True)
        received = 0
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
                    progress.report(f"Downloading {filename}: {received / expected_size:.0%} ({received / 1024**2:.1f} / {expected_size / 1024**2:.1f} MiB)", min(received / expected_size, 0.999))
        check_interrupted()
        if received != expected_size:
            raise ValueError("Unexpected model file size")
        _check_detector(temporary, spec, downloaded=True)
        # Another installer may have populated a higher-priority path while we downloaded.
        existing = _installed_path(folder_paths, name, category, filename)
        if existing or target.is_file():
            return _check_detector(Path(existing) if existing else target, spec)
        os.replace(temporary, target)
        temporary = None
        # Invalidate ComfyUI's file listing after installing the complete file.
        for category in (category, "ultralytics"):
            folder_paths.filename_list_cache.pop(category, None)
        progress.report(f"Downloaded: {filename}", 1, force=True)
        return target
    except _DetectorFileError:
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
