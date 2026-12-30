# SPDX-License-Identifier: GPL-3.0-only
from ._layout import add_source_paths as _add_source_paths

_add_source_paths(__path__)

from .characters import RSMultiCharacterPrompts
from .pose_nodes import RSMultiCharacterPoseMasks
from .pose3d_node import RSMultiCharacterPose3D
from .pose_estimator import RSImageToPose3D
from .pose_adapter import RS3DPoseAdapter
from .interaction import RSMultiCharacterInteraction
from .character_builder import (RSMultiCharacterPrompt, RSMultiCharacterLoRA,
                                RSMultiCharacterPosition, RSMultiCharacterFinalize, RSMultiCharacterMask)
from .nodes import RSMultiCharacterSampler, RSMultiCharacterLoadImage
from .detailer import RSMultiCharacterDetailer
from .detector_bundle import RSMultiCharacterDetectionLoader
from .wd_tagger import RSMultiCharacterTaggerLoader
from .mask_drawing import RSMultiCharacterMaskDraw
from .snapref_controls import RSSnapRefMix, RSSnapRefGuidance
from .image_reference import RSMultiCharacterReference, RSAnimaSnapRefStyle
from .camera_control import RSCameraControl, RSAtelierSphereCameraControl, RSAnimaCameraMultiLoRA, RSUnifiedCameraControl
from .progressive import RSMultiCharacterProgressiveSampler
from .anima_ref_frame import RSAnimaReferenceAdapter, RSAnimaCharacterReference
from .anima_korean_text import RSAnimaKoreanTextLoader
from .anima_boost import RSAnimaBoost
from .anima_cosmos import RSAnimaCosmosReference
from .generic_boost import RSModelBoost
from .universal_boost import RSUniversalModelBoost
from . import compression

NODE_CLASS_MAPPINGS = {
    "RSSnapRefMix": RSSnapRefMix,
    "RSSnapRefGuidance": RSSnapRefGuidance,
    **compression.NODE_CLASS_MAPPINGS,
    "RSAnimaBoost": RSAnimaBoost,
    "RSAnimaCosmosReference": RSAnimaCosmosReference,
    "RSModelBoost": RSModelBoost,
    "RSUniversalModelBoost": RSUniversalModelBoost,
    "RSAnimaKoreanTextLoader": RSAnimaKoreanTextLoader,
    "RSImageToPose3D": RSImageToPose3D,
    "RS3DPoseAdapter": RS3DPoseAdapter,
    "RSMultiCharacterPose3D": RSMultiCharacterPose3D,
    "RSAnimaCharacterReference": RSAnimaCharacterReference,
    "RSAnimaReferenceAdapter": RSAnimaReferenceAdapter,
    "RSMultiCharacterProgressiveSampler": RSMultiCharacterProgressiveSampler,
    "RSUnifiedCameraControl": RSUnifiedCameraControl,
    "RSCameraControl": RSCameraControl,
    "RSAnimaCameraMultiLoRA": RSAnimaCameraMultiLoRA,
    "RSAtelierSphereCameraControl": RSAtelierSphereCameraControl,
    "RSMultiCharacterPoseMasks": RSMultiCharacterPoseMasks,
    "RSMultiCharacterInteraction": RSMultiCharacterInteraction,
    "RSMultiCharacterReference": RSMultiCharacterReference,
    "RSAnimaSnapRefStyle": RSAnimaSnapRefStyle,
    "RSMultiCharacterPrompt": RSMultiCharacterPrompt,
    "RSMultiCharacterLoRA": RSMultiCharacterLoRA,
    "RSMultiCharacterPosition": RSMultiCharacterPosition,
    "RSMultiCharacterMask": RSMultiCharacterMask,
    "RSMultiCharacterMaskDraw": RSMultiCharacterMaskDraw,
    "RSMultiCharacterFinalize": RSMultiCharacterFinalize,
    "RSMultiCharacterPrompts": RSMultiCharacterPrompts,
    "RSMultiCharacterSampler": RSMultiCharacterSampler,
    "RSMultiCharacterLoadImage": RSMultiCharacterLoadImage,
    "RSMultiCharacterDetailer": RSMultiCharacterDetailer,
    "RSMultiCharacterDetectionLoader": RSMultiCharacterDetectionLoader,
    "RSMultiCharacterTaggerLoader": RSMultiCharacterTaggerLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RSSnapRefMix": "RS SnapRef Mix (Anima / MOSS)",
    "RSSnapRefGuidance": "RS SnapRef Guidance (Anima)",
    **compression.NODE_DISPLAY_NAME_MAPPINGS,
    "RSAnimaBoost": "RS Anima Boost",
    "RSAnimaCosmosReference": "RS Anima Cosmos Reference",
    "RSModelBoost": "RS Model Boost",
    "RSUniversalModelBoost": "RS Universal Model Boost",
    "RSAnimaKoreanTextLoader": "RS Anima Korean Text Loader",
    "RSImageToPose3D": "RS Image to 3D Pose (Experimental)",
    "RS3DPoseAdapter": "RS 3D Pose Adapter (Krea2 / MOSS · Experimental)",
    "RSMultiCharacterPose3D": "RS 3D Pose Masks (Experimental)",
    "RSAnimaCharacterReference": "RS Anima Character Reference (Experimental)",
    "RSAnimaReferenceAdapter": "RS Anima Reference Frame (Experimental)",
    "RSMultiCharacterProgressiveSampler": "RS Progressive Resolution Sampler",
    "RSUnifiedCameraControl": "RS Unified Camera Control",
    "RSCameraControl": "RS Camera Control",
    "RSAnimaCameraMultiLoRA": "RS Anima Camera + Multi LoRA",
    "RSAtelierSphereCameraControl": "RS Camera Control · RS-CAMERA-CONTROL",
    "RSMultiCharacterPoseMasks": "RS OpenPose Masks (Experimental)",
    "RSMultiCharacterInteraction": "RS Character Interaction",
    "RSMultiCharacterReference": "RS Image Reference (Experimental · Not Recommended)",
    "RSAnimaSnapRefStyle": "RS SnapRef Style Reference (Anima · Experimental)",
    "RSMultiCharacterPrompt": "RS Character Prompt",
    "RSMultiCharacterLoRA": "RS Character LoRA",
    "RSMultiCharacterPosition": "RS Character Position",
    "RSMultiCharacterMask": "RS Character Mask",
    "RSMultiCharacterMaskDraw": "RS Character Mask Drawing",
    "RSMultiCharacterFinalize": "RS Finalize Character Pipe",
    "RSMultiCharacterPrompts": "RS MultiCharacter Prompts",
    "RSMultiCharacterSampler": "RS MultiCharacter Sampler (Hangeul)",
    "RSMultiCharacterLoadImage": "RS MultiCharacter Load Image",
    "RSMultiCharacterDetailer": "RS MultiCharacter Detailer",
    "RSMultiCharacterDetectionLoader": "RS Detection Combine Loader",
    "RSMultiCharacterTaggerLoader": "RS Character Tagger Loader",
}
from .pipe_compat import shared_pipe_inputs
from . import metadata_notice
from . import app_catalog
from . import app_wildcards

for node_class in NODE_CLASS_MAPPINGS.values():
    shared_pipe_inputs(node_class)

WEB_DIRECTORY = "./web"
__version__ = "1.5.5"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
