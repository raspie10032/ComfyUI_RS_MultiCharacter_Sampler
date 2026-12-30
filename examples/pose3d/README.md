# 3D pose workflows

Start with the [Anima 2B building pipe](anima-building-pipe.json). Open the JSON in ComfyUI, choose your local diffusion model, encoder and VAE, then set **pose_control** to **auto**. Connect **3D Pose Masks → Character Prompt → Finalize → Sampler**. Choose your own style LoRA or bypass the LoRA loader. This example used 768×1024, 30 steps and Euler ancestral with SGM uniform. [Current setup](../../docs/pose3d.md)

Each workflow has an API companion ending in `-api.json`. The [experiment archive](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.5.3/RS-MultiCharacter-v1.5.3-experiments.zip) includes the original generated PNGs with their embedded workflows. The examples below preserve earlier adapter connections for reproducing those runs.

## Anima 2B with a separate patch loader

Open [anima-native-pose.json](anima-native-pose.json) for the 14-node graph and native skinned scene.

Use an Anima-capable core that includes **ModelPatchLoader / AnimaLLLiteApply**. Select your installed Anima 2B diffusion model, Qwen 0.6B encoder and Qwen Image VAE. Download `anima_3dpose_outline_7000.safetensors` from [toyxyz/Anima_ControlNet-LLLite](https://huggingface.co/toyxyz/Anima_ControlNet-LLLite) into `ComfyUI/models/model_patches` (or an extra model-patch directory), refresh the model list and select it in Load Model Patch. The pose adapter is downloaded separately, not by this node.

The example uses a global `anima/RSCV5_Anima-final42330-comfy.safetensors` style LoRA at 0.9. Choose your own matching LoRA or bypass that loader. Model weights and the style LoRA are not included. No character LoRA or image reference is used. Change the scene through **Open 3D editor** and **Apply to node**; character numbers correspond to Prompt slots.

The graph has two paths.

- `building_pipe` → Character Prompt → Finalize → sampler `character_pipe`: numbered silhouettes and character ownership.
- `pose_image` → Apply Anima LLLite → sampler MODEL: learned pose guidance. Mask-only use does not need this adapter.

768×1024, 30 steps, CFG 4.5, Euler ancestral / SGM uniform, pose strength 1 throughout denoising. Keep the sampler/editor aspect ratios equal. This two-person raised-arm example demonstrates integration, not precise hand/contact control. [Setup and limitations](../../docs/pose3d.md) · [Component comparisons](../../docs/validation/pose3d-validation.md).

## Krea2 Turbo and MOSS pose adapters

Drag **[krea2-pose.json](krea2-pose.json)**, **[moss-native-pose.json](moss-native-pose.json)** or **[moss-regional-pose.json](moss-regional-pose.json)** onto ComfyUI. Each graph has 11 nodes and 12 links, including the two editable character captions. Select your installed matching diffusion model, text encoder and VAE. A current core with Krea2/MOSS support is required. The tested core was `5cc4b87`.

These older workflows use the final `scene_json` output of the 3D node. Connect it to **RS 3D Pose Adapter (Krea2 / MOSS · Experimental)** with the base MODEL and matching VAE. Connect the adapter's MODEL to the standard RS sampler. Keep `building_pipe` connected through Prompt and Finalize for character ownership. Existing 3D outputs keep their slot numbers. Missing adapter weights download on first actual use, with progress and checksum verification.

These examples use two adult women with different hair and clothing, no style/character LoRA and no pose words. The left person raises an arm. Krea2 uses 10 steps / CFG 1 / full pose interval; MOSS uses 50 steps / CFG 4 / pose interval 0–0.5. Both use 768×1024, seed 421030, Euler ancestral and SGM uniform. MOSS native retains learned color/depth pose control while converting numbered character masks to boxes. The regional example retains silhouette routing.

[Setup and limitations](../../docs/pose3d.md#krea2-turbo-and-moss-pose-adapters-experimental) · [Real generation comparison and validation](../../docs/validation/pose3d-krea-moss-validation.md).

For MOSS, start with the native example (`layout_method=moss_native`). New samplers can keep `auto`, which selects native JSON when the MOSS 3D pose adapter is active. Existing explicit choices are preserved.

This recommended path combines native caption/box layout
with trained color/depth pose guidance. The resident follow-up compares adapter
OFF/ON, a seated left person and swapped character captions at the same seed.
See the [four-image comparison](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/pose3d/moss-native-audit.jpg) and
[conditions and limitations](../../docs/validation/pose3d-krea-moss-validation.md#moss-native-json-follow-up-on-the-installed-resident).
Native mode converts silhouette masks to boxes; it does not use RS regional
boundary-strength routing. The seated sample follows the pose without creating
a chair, and style-LoRA-related extra-person failures are still unresolved.

## Genshin Impact workflows

For 1.0.10, use **[Krea 2: Jean and Eula](genshin-krea2-pose.json)** or
**[MOSS native: Jean and Eula](genshin-moss-native-pose.json)**. Open either JSON in ComfyUI to restore its 11 nodes, 12 links and 3D scene. These are the raised-arm, first-seed ON
results from the [36-image audit](../../docs/validation/pose3d-genshin-diverse-validation.md).
Select your matching installed models; there is no style/character LoRA.

[한국어 연결·사용 가이드](../../docs/pose3d-krea-moss-guide.ko.md) ·
[English setup](../../docs/pose3d.md#krea2-turbo-and-moss-pose-adapters-experimental).
