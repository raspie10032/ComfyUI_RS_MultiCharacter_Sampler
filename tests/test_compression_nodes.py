# SPDX-License-Identifier: GPL-3.0-only
"""Test the node boundary without starting ComfyUI or touching a GPU."""

import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from safetensors.torch import save_file
import torch


PACKAGE = (Path(__file__).resolve().parents[1] / "compression")
PKG = PACKAGE.parent.name + ".compression"
with patch.object(sys, "path", [str(PACKAGE.parent.parent), *sys.path]):
    package = importlib.import_module(PKG)
    nodes = importlib.import_module(f"{PKG}.nodes")


class NodeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.models = self.root / "models"
        self.packed = self.models / "rs_packed"
        self.source = self.models / "diffusion_models"
        self.source.mkdir(parents=True)
        self.paths = {"diffusion_models": [self.source]}
        self.loader = Mock()
        self.bar = Mock()
        self.check_abort = Mock()

        def register(folder, value):
            if Path(value) not in self.paths.setdefault(folder, []):
                self.paths[folder].append(Path(value))

        def files(folder):
            return sorted({str(p.relative_to(base)) for base in self.paths[folder]
                           for p in base.rglob("*") if p.is_file()})

        fake = {
            "folder_paths": SimpleNamespace(models_dir=self.models, add_model_folder_path=register,
                                            get_folder_paths=self.paths.get, get_filename_list=files),
            "comfy.utils": SimpleNamespace(ProgressBar=Mock(return_value=self.bar)),
            "comfy.model_management": SimpleNamespace(throw_exception_if_processing_interrupted=self.check_abort),
            f"{PKG}.loader": SimpleNamespace(load_packed=self.loader),
        }
        modules = patch.dict(sys.modules, fake)
        modules.start()
        self.addCleanup(modules.stop)
        self.convert = package.NODE_CLASS_MAPPINGS["RSPackDiffusionModel"]()
        self.load = package.NODE_CLASS_MAPPINGS["RSPackedDiffusionLoader"]()

    def make_source(self):
        path = self.source / "테스트" / "model.safetensors"
        path.parent.mkdir()
        save_file({"layers.0.proj.qkv.weight": torch.ones((16, 16), dtype=torch.float16)}, path)
        return str(path.relative_to(self.source))

    def test_combos_and_defaults(self):
        (self.source / "old.ckpt").touch()
        (self.source / ("other" + nodes.SUFFIX)).touch()
        model = self.make_source()
        self.assertEqual(self.convert.INPUT_TYPES()["required"]["unet_name"][1]["options"], [model])
        inputs = self.load.INPUT_TYPES()["required"]
        self.assertEqual(inputs["packed_name"], ("COMBO", {"options": []}))
        self.assertEqual(inputs["packed_name"][0], self.convert.RETURN_TYPES[0])
        self.assertEqual(self.load.RETURN_TYPES, ("MODEL",))
        self.assertEqual([inputs["slots"][1][k] for k in ("min", "default", "max")], [1, 2, 2])
        for key in ("host_cache_mb", "resident_mb"):
            self.assertEqual(inputs[key][1]["default"], 0)
        self.assertEqual(self.paths, {"rs_packed": [self.packed], "diffusion_models": [self.source]})
        self.assertFalse(self.packed.exists())

    def test_convert_connect_load_and_manual_selection(self):
        model = self.make_source()
        name, = self.convert.convert(model)
        self.assertEqual(name, "model" + nodes.SUFFIX)
        self.assertTrue((self.packed / name).is_file())
        self.bar.update_absolute.assert_called_once_with(1, 1)
        self.assertEqual(self.load.INPUT_TYPES()["required"]["packed_name"][1]["options"], [name])
        self.assertEqual(self.load.load(name, 1, 128, 512), (self.loader.return_value,))
        self.loader.assert_called_once_with(self.packed / name, 1, 128, 512, 0)
        self.load.load(name, 1, 128, 512, 256)
        self.loader.assert_called_with(self.packed / name, 1, 128, 512, 256)
        with self.assertRaises(FileExistsError):
            self.convert.convert(model)

    def test_collect_only_on_staged_load(self):
        name, = self.convert.convert(self.make_source())
        with patch.object(nodes.gc, "collect") as collect:
            self.load.load(name)
            collect.assert_not_called()
            self.load.load(name, after_positive=[], after_negative=[])
            collect.assert_called_once_with()
        self.loader.assert_called_with(self.packed / name, 2, 0, 0, 0)

    def test_deferred_vae_delegates_to_core(self):
        vae = package.NODE_CLASS_MAPPINGS["RSDeferredVAELoader"]()
        core = Mock()
        core.INPUT_TYPES.return_value = {"required": {"vae_name": (["one.safetensors"],)}}
        with patch.dict(sys.modules, {"nodes": SimpleNamespace(VAELoader=core)}):
            self.assertEqual(vae.INPUT_TYPES()["required"], {
                "after_sampling": ("LATENT",), "vae_name": (["one.safetensors"],)})
            with patch.object(nodes.gc, "collect") as collect:
                result = vae.load({"samples": object()}, "one.safetensors")
                collect.assert_called_once_with()
            core.return_value.load_vae.assert_called_once_with("one.safetensors")
            self.assertIs(result, core.return_value.load_vae.return_value)

    def test_extra_paths_take_priority_and_do_not_shadow(self):
        extra = self.root / "external"
        self.paths["rs_packed"] = [extra]
        model = self.make_source()
        name, = self.convert.convert(model)
        self.assertTrue((extra / name).is_file())
        self.assertFalse(self.packed.exists())
        self.load.load(name)
        self.loader.assert_called_once_with(extra / name, 2, 0, 0, 0)
        self.paths["rs_packed"] = [self.packed, extra]
        with self.assertRaises(FileExistsError):
            self.convert.convert(model)
        self.assertFalse(self.packed.exists())

    def test_native_loader_uses_original_and_tracks_its_identity(self):
        node = package.NODE_CLASS_MAPPINGS["RSNativeIntegerLoader"]()
        name = self.make_source()
        (self.source / ("other" + nodes.SUFFIX)).touch()
        self.assertEqual(node.INPUT_TYPES()["required"]["unet_name"][1]["options"], [name])
        self.assertEqual(node.load(name, 2, 3328, 1082), (self.loader.return_value,))
        self.loader.assert_called_once_with(self.source / name, 2, 3328, 1082, pipeline=True, native_integer=True)
        identity = node.IS_CHANGED(name)
        with (self.source / name).open("ab") as f:
            f.write(b"!")
        self.assertNotEqual(node.IS_CHANGED(name), identity)
        for invalid in ("../bad.safetensors", "other" + nodes.SUFFIX):
            with self.assertRaises(ValueError):
                node.load(invalid)
        self.assertFalse(self.packed.exists())

    def test_auto_reads_original_with_adaptive_cache(self):
        node = package.NODE_CLASS_MAPPINGS["RSAdaptiveIntegerLoader"]()
        name = self.make_source()
        self.assertEqual(node.INPUT_TYPES()["required"]["unet_name"][1]["options"], [name])
        self.assertEqual(node.load(name, 1, 7500, 2700, False), (self.loader.return_value,))
        self.loader.assert_called_once_with(self.source / name, 1, 7500, 2700, pipeline=False,
                                            native_integer=True, adaptive=True)
        self.assertFalse(self.packed.exists())

    def test_abort_leaves_no_output(self):
        self.check_abort.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.convert.convert(self.make_source())
        self.assertEqual(list(self.packed.iterdir()), [])

    def test_unsafe_names(self):
        for prefix in ("/tmp/", "../", "top/../", "top\\..\\", "C:\\", "\\\\host\\", "bad:"):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                self.load.load(prefix + "model" + nodes.SUFFIX)
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                self.convert.convert(prefix + "model.safetensors")
        with self.assertRaises(ValueError):
            self.load.load("ordinary.safetensors")
        with self.assertRaises(ValueError):
            self.convert.convert("already" + nodes.SUFFIX)
        with self.assertRaises(FileNotFoundError):
            self.load.load("missing" + nodes.SUFFIX)
        self.loader.assert_not_called()
        self.assertFalse(self.packed.exists())

    def test_file_change_invalidates_cached_loader(self):
        name, = self.convert.convert(self.make_source())
        self.assertIsNone(self.load.IS_CHANGED())
        identity = self.load.IS_CHANGED(name)
        self.assertEqual(self.load.IS_CHANGED(name), identity)
        with (self.packed / name).open("ab") as output:
            output.write(b"!")
        self.assertNotEqual(self.load.IS_CHANGED(name), identity)

    def test_directory_traversal_and_configured_model_link(self):
        self.packed.mkdir()
        external = self.root / ("external" + nodes.SUFFIX)
        external.touch()
        try:
            (self.packed / "escape").symlink_to(self.root, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            self.skipTest("Windows requires symlink privileges")
        with self.assertRaises(FileNotFoundError):
            self.load.load("escape/" + external.name)
        (self.packed / external.name).symlink_to(external)
        self.load.load(external.name)
        self.loader.assert_called_once_with(self.packed / external.name, 2, 0, 0, 0)
