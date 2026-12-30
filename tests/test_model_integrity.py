# SPDX-License-Identifier: GPL-3.0-only
"""Exercise resolver and loader boundaries without network access or unpickling."""
import hashlib
import importlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
package = Path(__file__).resolve().parents[1].name
det = importlib.import_module(package + ".detection_models")
bundle = importlib.import_module(package + ".detector_bundle")
matting = importlib.import_module(package + ".snapref_matting")


def fingerprint(data):
    return dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())


class DetectorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / det.DEFAULT_FILENAME
        self.paths = SimpleNamespace(get_full_path=Mock(return_value=None),
                                     get_folder_paths=lambda category: [str(self.root)],
                                     filename_list_cache={"ultralytics": [], "ultralytics_segm": []})
        self.download = Mock(side_effect=AssertionError("Unexpected network access"))
        self.progress = Mock()
        spec = dict(**fingerprint(b"current"), url="mock", accepted_installed=[fingerprint(b"earlier")])
        for override in (patch.dict(sys.modules, {"folder_paths": self.paths}),
                         patch.dict(det.CATALOG, {det.DEFAULT_SEGM: spec}),
                         patch.object(det, "urlopen", self.download)):
            override.start()
            self.addCleanup(override.stop)

    def resolve(self):
        return det.ensure_detection_model(det.DEFAULT_SEGM, self.progress)

    def test_additional_paths_and_older_version(self):
        model = self.root / "other.pt"
        model.write_bytes(b"earlier")
        self.paths.get_full_path.side_effect = [None, str(model)]
        self.assertEqual(self.resolve(), model)
        self.assertEqual(self.paths.get_full_path.call_args_list,
                         [call("ultralytics", det.DEFAULT_SEGM), call("ultralytics_segm", det.DEFAULT_FILENAME)])
        self.download.assert_not_called()

    def test_mismatch_blocks_provider_even_when_another_copy_is_valid(self):
        self.target.write_bytes(b"current")
        other = self.root / "priority.pt"
        other.write_bytes(b"changed")
        self.paths.get_full_path.return_value = str(other)
        loader = Mock()
        with patch.object(bundle, "provider", return_value=lambda: loader), \
             patch.object(bundle, "available_models", return_value=([det.DEFAULT_SEGM], [])):
            with self.assertRaisesRegex(RuntimeError, "DETECTION_MODEL_MISMATCH"):
                bundle.RSMultiCharacterDetectionLoader().load()
        loader.doit.assert_not_called()
        self.download.assert_not_called()
        self.assertEqual(other.read_bytes(), b"changed")

    def test_export_provider_skips_pt_and_never_retries_a_failed_export(self):
        class ExportProvider:
            verified_entry = Mock(return_value={"export_sha256": "a" * 64})
            doit = Mock(return_value=("bbox", "segm"))

        loader = bundle.RSMultiCharacterDetectionLoader()
        with patch.object(bundle, "provider", return_value=ExportProvider), \
             patch.object(bundle, "available_models", return_value=([det.DEFAULT_SEGM], [])):
            result, = loader.load()
            self.assertEqual(result.segm_detector, "segm")
            ExportProvider.verified_entry.assert_called_once_with(det.DEFAULT_SEGM)
            ExportProvider.doit.side_effect = ValueError("wrong export")
            with self.assertRaisesRegex(ValueError, "wrong export"):
                loader.load()
            ExportProvider.doit.reset_mock()
            ExportProvider.verified_entry.return_value = {"export_sha256": "bad"}
            with self.assertRaisesRegex(ValueError, "export hash"):
                loader.load()
            ExportProvider.verified_entry.side_effect = ValueError("unknown detector")
            with self.assertRaisesRegex(ValueError, "unknown detector"):
                loader.load()
            ExportProvider.doit.assert_not_called()
        self.paths.get_full_path.assert_not_called()
        self.download.assert_not_called()

    def test_fallback_path_rechecks_after_replacement_and_truncation(self):
        self.target.write_bytes(b"current")
        self.assertEqual(self.resolve(), self.target)
        for data in (b"changed", b"cut"):
            self.target.write_bytes(data)
            with self.assertRaisesRegex(RuntimeError, "DETECTION_MODEL_MISMATCH"):
                self.resolve()
            self.assertEqual(self.target.read_bytes(), data)
        self.download.assert_not_called()

    def test_unreadable_path_is_not_a_download_error(self):
        self.paths.get_full_path.return_value = str(self.root / "gone.pt")
        with self.assertRaisesRegex(RuntimeError, "DETECTION_MODEL_READ"):
            self.resolve()
        self.download.assert_not_called()

    def test_custom_model_stays_with_provider(self):
        self.assertIsNone(det.ensure_detection_model("bbox/user.pt", self.progress))
        self.paths.get_full_path.assert_not_called()
        self.download.assert_not_called()

    def test_only_current_download_is_installed(self):
        for data in (b"earlier", b"partial payload", b"cut"):
            self.download.side_effect = [io.BytesIO(data)]
            with self.assertRaisesRegex(RuntimeError, "DETECTION_MODEL_DOWNLOAD"):
                self.resolve()
            self.assertEqual(list(self.root.iterdir()), [])
        self.download.side_effect = [io.BytesIO(b"current")]
        self.assertEqual(self.resolve().read_bytes(), b"current")
        self.assertEqual(self.paths.filename_list_cache, {})

    def test_file_appearing_during_transfer_is_preserved(self):
        def transfer(*args, **kwargs):
            self.target.write_bytes(b"changed")
            return io.BytesIO(b"current")
        self.download.side_effect = transfer
        with self.assertRaisesRegex(RuntimeError, "DETECTION_MODEL_MISMATCH"):
            self.resolve()
        self.assertEqual(list(self.root.iterdir()), [self.target])
        self.assertEqual(self.target.read_bytes(), b"changed")


class MattingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / matting.FILENAME
        self.ort, self.hub = Mock(), Mock()
        for override in (patch.dict(sys.modules, {"onnxruntime": self.ort, "huggingface_hub": self.hub}),
                         patch.dict(os.environ, SNAPREF_MOSS_ISNETIS="", SNAPREF_MOSS_NO_DOWNLOAD="",
                                    HF_HUB_OFFLINE=""),
                         patch.multiple(matting, _session=None, search_dirs=[tmp.name],
                                        MODEL_SIZE=5, MODEL_SHA256=fingerprint(b"valid")["sha256"])):
            override.start()
            self.addCleanup(override.stop)

    def test_local_override_checked_before_onnxruntime(self):
        os.environ["SNAPREF_MOSS_ISNETIS"] = str(self.model)
        for data in (b"other", b"v", b"valid+"):
            self.model.write_bytes(data)
            with self.assertRaisesRegex(matting.Unavailable, "SHA-256"):
                matting._get_session()
        self.ort.InferenceSession.assert_not_called()
        self.hub.hf_hub_download.assert_not_called()

    def test_local_verified_bytes_used_and_session_reused(self):
        self.model.write_bytes(b"valid")
        session = matting._get_session()
        self.assertIs(matting._get_session(), session)
        self.ort.InferenceSession.assert_called_once()
        self.assertEqual(self.ort.InferenceSession.call_args.args, (b"valid",))
        self.hub.hf_hub_download.assert_not_called()

    def test_pinned_download_checked_before_use(self):
        path = self.model.with_name("cache")
        path.write_bytes(b"other")
        self.hub.hf_hub_download.side_effect = [FileNotFoundError(), str(path)]
        with self.assertRaisesRegex(matting.Unavailable, "SHA-256"):
            matting._get_session()
        self.assertEqual(self.hub.hf_hub_download.call_args_list, [
            call(matting.REPO, matting.FILENAME, revision=matting.REVISION, local_files_only=True),
            call(matting.REPO, matting.FILENAME, revision=matting.REVISION)])
        self.ort.InferenceSession.assert_not_called()

    def test_no_download_when_offline(self):
        for flag in ("SNAPREF_MOSS_NO_DOWNLOAD", "HF_HUB_OFFLINE"):
            with patch.dict(os.environ, {flag: "1"}):
                download = self.hub.hf_hub_download
                download.reset_mock()
                download.side_effect = FileNotFoundError()
                with self.assertRaises(matting.Unavailable):
                    matting._get_session()
                download.assert_called_once_with(matting.REPO, matting.FILENAME,
                                                 revision=matting.REVISION, local_files_only=True)
