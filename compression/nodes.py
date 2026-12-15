# SPDX-License-Identifier: GPL-3.0-only
"""ComfyUI adapters. Keep the package importable in CPU-only conversion tools."""

import gc
import os
from pathlib import Path, PureWindowsPath

from .archive import SUFFIX, PACKED_SUFFIXES


_PACKED = "rs_packed"
_CLIP = "rs_packed_clip"
_VAE = "rs_packed_vae"
_TARGETS = {"diffusion_models": _PACKED, "text_encoders": _CLIP, "vae": _VAE}
_SOURCE = "diffusion_models"
_CATEGORY = "RS/MultiCharacter/Compression Streaming"


def _roots(folder):
    import folder_paths

    if folder in _TARGETS.values():
        # Keep the user's extra_model_paths.yaml priority, including a configured
        # output volume. An unconfigured installation uses models/rs_packed.
        folder_paths.add_model_folder_path(folder, os.path.join(folder_paths.models_dir, folder))
    return [Path(p) for p in folder_paths.get_folder_paths(folder)]


def _matches(name, folder):
    if not isinstance(name, str) or not name or "\0" in name or ":" in name:
        return False
    relative = PureWindowsPath(name)
    if relative.anchor or ".." in relative.parts:
        return False
    if folder in _TARGETS.values():
        return name.lower().endswith(PACKED_SUFFIXES)
    return name.lower().endswith(".safetensors") and not name.lower().endswith(PACKED_SUFFIXES)


def _options(folder):
    import folder_paths

    _roots(folder)
    return [name for name in folder_paths.get_filename_list(folder) if _matches(name, folder)]


def _resolve(folder, name):
    if not _matches(name, folder):
        raise ValueError(f"Expected a relative {folder} filename")
    for root in _roots(folder):
        path = root / name
        # Permit the user's individual model symlinks and configured roots.
        # A directory link inside a model folder cannot expand the search area.
        if path.parent.resolve().is_relative_to(root.resolve()) and path.is_file():
            return path
    raise FileNotFoundError(f"No such model in {folder}: {name!r}")


def _convert(folder, source_name, delta):
    from comfy.model_management import throw_exception_if_processing_interrupted
    from comfy.utils import ProgressBar

    source = _resolve(folder, source_name)
    name = source.stem + SUFFIX
    roots = _roots(_TARGETS[folder])
    if any(os.path.lexists(root / name) for root in roots):
        raise FileExistsError(f"{name} already exists. Select it directly in the corresponding RS loader.")
    bar = ProgressBar(1)

    def progress(done, total):
        throw_exception_if_processing_interrupted()
        bar.update_absolute(done, total)

    if delta:
        from .delta import pack
        from .delta_loader import device
        pack(source, roots[0] / name, device(), progress=progress, diffusion=folder == _SOURCE)
    else:
        from .pack import pack
        pack(source, roots[0] / name, progress=progress)
    return (name,)


class _Component:
    CATEGORY = _CATEGORY
    FUNCTION = "load"
    FOLDER = None

    @classmethod
    def IS_CHANGED(cls, packed_name=None, **kwargs):
        if isinstance(packed_name, str):
            st = _resolve(cls.FOLDER, packed_name).stat()
            return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns
        return None

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"packed_name": ("COMBO", {"options": _options(cls.FOLDER)})}}


class RSPackedCLIPLoader(_Component):
    DESCRIPTION = "Restore a single text encoder from models/rs_packed_clip. Select the matching ComfyUI CLIP type."
    FOLDER = _CLIP
    RETURN_TYPES = ("CLIP",)

    @classmethod
    def INPUT_TYPES(cls):
        from nodes import CLIPLoader
        inputs = super().INPUT_TYPES()
        inputs["required"]["clip_type"] = CLIPLoader.INPUT_TYPES()["required"]["type"]
        return inputs

    def load(self, packed_name, clip_type):
        from .delta_loader import load_clip
        return (load_clip(_resolve(self.FOLDER, packed_name), clip_type),)


class RSPackedVAELoader(_Component):
    DESCRIPTION = "Restore a VAE from models/rs_packed_vae once at load time."
    FOLDER = _VAE
    RETURN_TYPES = ("VAE",)

    def load(self, packed_name):
        from .delta_loader import load_vae
        return (load_vae(_resolve(self.FOLDER, packed_name)),)


class _PackComponent:
    CATEGORY = _CATEGORY
    FUNCTION = "convert"
    OUTPUT_NODE = True
    RETURN_TYPES = ("COMBO",)
    RETURN_NAMES = ("packed_name",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source_name": ("COMBO", {"options": _options(cls.FOLDER)})}}

    def convert(self, source_name):
        return _convert(self.FOLDER, source_name, True)


class RSPackTextEncoder(_PackComponent):
    DESCRIPTION = "Create a verified .comp.safetensors copy in models/rs_packed_clip using NVIDIA CUDA (SM80+)."
    FOLDER = "text_encoders"


class RSPackVAE(_PackComponent):
    DESCRIPTION = "Create a verified .comp.safetensors copy in models/rs_packed_vae using NVIDIA CUDA (SM80+)."
    FOLDER = "vae"


class RSPackDiffusionModel:
    CATEGORY = _CATEGORY
    DESCRIPTION = (
        "Create a verified lossless .comp.safetensors copy in models/rs_packed. "
        "Run once, then select the result in RS Universal Compression Streaming. "
        "Existing files are never overwritten."
    )
    FUNCTION = "convert"
    OUTPUT_NODE = True
    RETURN_TYPES = ("COMBO",)
    RETURN_NAMES = ("packed_name",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": ("COMBO", {"options": _options(_SOURCE)})},
                "optional": {"method": (["CPU", "CUDA delta"], {"tooltip":
                    "CPU for supported floating point and integer models. CUDA delta for native integer "
                    "models with .comfy_quant tags on SM80+ and a driver supporting CUDA 13 PTX."})}}

    def convert(self, unet_name, method="CPU"):
        if method not in ("CPU", "CUDA delta"):
            raise ValueError("Unknown compression method")
        return _convert(_SOURCE, unet_name, method == "CUDA delta")


class RSPackedDiffusionLoader:
    CATEGORY = _CATEGORY
    DESCRIPTION = "Stream a verified RS model. CUDA delta uses automatic ComfyUI memory management. Cache, slot and pipeline settings apply only to CPU-packed models."
    FUNCTION = "load"
    RETURN_TYPES = ("MODEL",)

    @classmethod
    def IS_CHANGED(cls, packed_name=None, **kwargs):
        # Linked conversion nodes supply their own cache identity.
        if isinstance(packed_name, str):
            stat = _resolve(_PACKED, packed_name).stat()
            return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return None

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "packed_name": ("COMBO", {"options": _options(_PACKED)}),
            "slots": ("INT", {"default": 2, "min": 1, "max": 2,
                              "tooltip": "Use one buffer with pipeline off to minimize VRAM or two to overlap work."}),
            "host_cache_mb": ("INT", {"default": 0, "min": 0, "max": 1048576,
                                       "tooltip": "Pinned RAM in MiB for compressed groups left off the GPU."}),
            "resident_mb": ("INT", {"default": 0, "min": 0, "max": 1048576,
                                     "tooltip": "Decoded GPU weights in MiB. Allocated before packed_gpu_mb."}),
        }, "optional": {
            "packed_gpu_mb": ("INT", {"default": 0, "min": 0, "max": 1048576,
                                       "tooltip": "Keep compressed groups on the GPU during sampling (MiB). "
                                                  "Leave space for activations and decode buffers."}),
            "pipeline": ("BOOLEAN", {"default": False, "tooltip":
                "Keep the GPU cache warm between samples and prefetch from pinned RAM when fully cached. "
                "One slot with pipeline on is supported only for integer models and disables prefetch."}),
            "after_positive": ("CONDITIONING", {"tooltip": "Wait for positive text encoding before loading."}),
            "after_negative": ("CONDITIONING", {"tooltip": "Wait for negative text encoding before loading."}),
        }}

    def load(self, packed_name, slots=2, host_cache_mb=0, resident_mb=0, packed_gpu_mb=0,
             after_positive=None, after_negative=None, pipeline=False):
        path = _resolve(_PACKED, packed_name)
        from .delta import is_delta

        # With --cache-none the graph has dropped the encoder links. Reclaim
        # unreachable cycles only, without detaching other graphs' live models.
        if after_positive is not None or after_negative is not None:
            gc.collect()
        if is_delta(path):
            from .delta_loader import load_model
            return (load_model(path),)
        from .loader import load_packed
        options = {"pipeline": True} if pipeline else {}
        return (load_packed(path, slots, host_cache_mb, resident_mb, packed_gpu_mb, **options),)


class RSNativeIntegerLoader:
    CATEGORY = _CATEGORY
    DESCRIPTION = (
        "Stream compatible integer diffusion weights directly from the original safetensors. "
        "No conversion or extra model file. Increase pinned RAM to avoid repeated reads."
    )
    FUNCTION = "load"
    RETURN_TYPES = ("MODEL",)

    @classmethod
    def IS_CHANGED(cls, unet_name=None, **kwargs):
        if isinstance(unet_name, str):
            stat = _resolve(_SOURCE, unet_name).stat()
            return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return None

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "unet_name": ("COMBO", {"options": _options(_SOURCE), "tooltip":
                "Requires a supported .comfy_quant integer checkpoint in diffusion_models."}),
            "slots": ("INT", {"default": 2, "min": 1, "max": 2}),
            "host_cache_mb": ("INT", {"default": 0, "min": 0, "max": 1048576,
                                      "tooltip": "Pinned RAM cache for uncompressed blocks in MiB."}),
            "resident_mb": ("INT", {"default": 0, "min": 0, "max": 1048576,
                                    "tooltip": "GPU weight cache in MiB. Leave room for slots and activations."}),
            "pipeline": ("BOOLEAN", {"default": True, "tooltip":
                "Retain the GPU cache across samples. One slot saves VRAM and disables prefetch."}),
        }}

    def load(self, unet_name, slots=2, host_cache_mb=0, resident_mb=0, pipeline=True):
        path = _resolve(_SOURCE, unet_name)
        from .loader import load_packed
        return (load_packed(path, slots, host_cache_mb, resident_mb, pipeline=pipeline, native_integer=True),)


class RSAdaptiveIntegerLoader(RSNativeIntegerLoader):
    DESCRIPTION = (
        "Read the original integer checkpoint. Compress only enough off-GPU groups to fit "
        "the pinned RAM cache. If the raw groups fit or compression cannot close the gap, "
        "stream raw bytes. First load can be slower. Reserve VRAM for decode scratch."
    )

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"]["host_cache_mb"][1]["tooltip"] = (
            "Pinned weight cache in MiB. Zero disables compression. Allow additional space for temporary buffers.")
        return inputs

    def load(self, unet_name, slots=2, host_cache_mb=0, resident_mb=0, pipeline=True):
        path = _resolve(_SOURCE, unet_name)
        from .loader import load_packed
        return (load_packed(path, slots, host_cache_mb, resident_mb, pipeline=pipeline,
                            native_integer=True, adaptive=True),)


class RSDeferredVAELoader:
    CATEGORY = _CATEGORY
    DESCRIPTION = "Load the VAE after sampling. Use with --cache-none to reduce RAM overlap."
    FUNCTION = "load"
    RETURN_TYPES = ("VAE",)

    @classmethod
    def INPUT_TYPES(cls):
        from nodes import VAELoader

        return {"required": {"after_sampling": ("LATENT",),
                             "vae_name": VAELoader.INPUT_TYPES()["required"]["vae_name"]}}

    def load(self, after_sampling, vae_name):
        from nodes import VAELoader

        gc.collect()
        return VAELoader().load_vae(vae_name)
