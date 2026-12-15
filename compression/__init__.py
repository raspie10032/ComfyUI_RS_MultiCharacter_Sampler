# SPDX-License-Identifier: GPL-3.0-only
"""Inference-only compression nodes. GPU backends load on demand."""
from .nodes import (RSAdaptiveIntegerLoader, RSDeferredVAELoader, RSNativeIntegerLoader,
                    RSPackDiffusionModel, RSPackedDiffusionLoader, RSPackedCLIPLoader,
                    RSPackedVAELoader, RSPackTextEncoder, RSPackVAE)

NODE_CLASS_MAPPINGS = {
    "RSPackDiffusionModel": RSPackDiffusionModel,
    "RSPackedDiffusionLoader": RSPackedDiffusionLoader,
    "RSNativeIntegerLoader": RSNativeIntegerLoader,
    "RSAdaptiveIntegerLoader": RSAdaptiveIntegerLoader,
    "RSPackTextEncoder": RSPackTextEncoder,
    "RSPackVAE": RSPackVAE,
    "RSPackedCLIPLoader": RSPackedCLIPLoader,
    "RSPackedVAELoader": RSPackedVAELoader,
    "RSDeferredVAELoader": RSDeferredVAELoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RSPackDiffusionModel": "RS Pack Diffusion Model",
    "RSPackedDiffusionLoader": "RS Universal Compression Streaming",
    "RSNativeIntegerLoader": "RS Stream Native Integer Model",
    "RSAdaptiveIntegerLoader": "RS Stream Integer Model (Auto Cache)",
    "RSPackTextEncoder": "RS Pack Text Encoder",
    "RSPackVAE": "RS Pack VAE",
    "RSPackedCLIPLoader": "RS Load Packed Text Encoder",
    "RSPackedVAELoader": "RS Load Packed VAE",
    "RSDeferredVAELoader": "RS Load VAE After Sampling",
}
