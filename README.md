# RS MultiCharacter Sampler

Regional prompting for ComfyUI. Give each character a prompt, an optional LoRA, and a region, then send them to one sampler. Set regions with points, boxes, masks or a 3D scene.

[한국어](README.ko.md) · [日本語](README.ja.md) · [Documentation](docs/README.md) · [Changelog](CHANGELOG.md) · [Releases](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md)

**[1.1.30 Hangeul](docs/release-1.1.30.md)** adds **SnapRef v2s PRE1** for Anima 2B and 2.9B. A shared style image can guide the full canvas on its own or alongside numbered character references. [Setup and usage](docs/image-reference.md#snapref-v2s-pre1-style-and-mix)

## Download a workflow

- **Two-character starter.** Set a common scene and two character prompts, then adjust their positions. [Anima workflow JSON](examples/modular/two-characters-anima.json) · [Setup](#start-with-a-workflow)
- **Korean lettering with Anima 2B.** Place Korean and English in separate text boxes. The sampler uses the beta Korean pack in the active Korean boxes and downloads it on the first run. [BBox workflow JSON](https://huggingface.co/raspie/RS-Anima-Korean-Text/resolve/main/RS-Anima-Korean-Text-BBox.json) · [Setup](docs/release-1.1.17.md)
- **Five-character all-in-one.** Set five numbered prompts with RS TIPO Native, add character LoRAs if needed, and edit the 3D scene. Generation uses one RS Progressive Resolution Sampler. The Anima 2B example uses LLLite to guide a five-person huddle viewed from below. [ZIP with English illustrated guide, workflow JSON and PNG](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5-EN.zip) · [Korean-labeled workflow JSON](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5.json)

For the five-character workflow, use a ComfyUI build with native Anima LLLite support, RS MultiCharacter Sampler 1.1.16, RS TIPO Native 0.2.15 and Impact Pack for the wildcard inputs. Extract the ZIP and open `guide.html` for the model setup and feature-by-feature screenshots. [RS TIPO Native](https://github.com/raspie10032/ComfyUI_RS_TIPO_Native/releases/tag/v0.2.15) · [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)

## Open the app screen — RS Workspace (experimental)

**Included with 1.1.0 and later. No separate app installation is needed.**

1. Install or update **RS MultiCharacter Sampler** in ComfyUI-Manager. Check that the installed package is **1.1.18 or later** for the translated controls. Git users can run `git pull --ff-only` inside this extension's folder.
2. **Restart the ComfyUI server**, then reopen its usual browser page and press **Ctrl+Shift+R** (macOS: **Cmd+Shift+R**).
3. Click **RS Workspace** at the **bottom right** of ComfyUI. You can also use **Edit → RS Model Workspace (Experimental)** where the frontend exposes extension commands.
4. Choose an installed model on the left. The app selects that model's loaders, starting settings and supported feature routes. Enter character prompts, adjust placement, then click **Generate**.
5. Click **Node graph** to return to the editable workflow. Opening the app from an ordinary workflow creates a separate tab and keeps your existing work.

RS Workspace follows the ComfyUI language setting. Menus, mask tools and workspace messages are available in English, Korean, Japanese, Simplified Chinese and Traditional Chinese. See the [English guide](docs/app-workspace.md). See the [complete Korean walkthrough](docs/app-workspace.ko.md) for wildcards, masks, 3D poses, camera, references, LoRAs, face detailing and saving. Missing files or unsupported feature combinations are shown before generation. Base models are installed separately.

**Prompt autocomplete:** a lightweight offline fallback is included. Enabled Custom Scripts AutoCompleter, Autocomplete-Plus and Autocomplete++ take priority in the original node textareas, including the app. See [autocomplete details](docs/app-workspace.md#prompt-autocomplete).

**No button?** Check the installed version, restart the server as well as refreshing the browser, and confirm the extension is enabled in ComfyUI's extension settings. Keep a single installation. If a reverse proxy is used, load ComfyUI through its normal working URL. [Troubleshooting](docs/app-workspace.md#opening-and-troubleshooting).

## What you can do

![Two-character Anima example without LoRA](examples/two-characters-result.png)

**Sampling.** RS uses ComfyUI's samplers and schedulers. Set `start_scale` below 1.0 in the progressive node to start smaller and upscale with Lanczos during sampling. Lower starting scales can save time at the cost of detail or changes in composition. [Progressive resolution](docs/progressive-resolution.md)

**Camera control:** [RS Unified Camera Control](docs/camera-control.md) can apply the merged LoRA alone, use the 42-view camera adapter, or add camera captions to shared RS/NAI contexts, with an interactive view editor. It supports random views and optional region zoom, rotation and flat-plane perspective; generated 3D pose remains model-dependent.

**Camera reference:** [Anima camera-tag helper](https://arca.live/b/aiart/179423561) / `ComfyUI-KR-Camera-Control` (credits `ComfyUI_bsk_UI` / 灰暗x). [Reference scope and notices](THIRD_PARTY_NOTICES.md#camera-control-references).

Thanks to **Larve_X** for sharing the Krea 2 character LoRA token-routing method and **Thomas_Shelby** for releasing SnapRef Moss PRE1. [Krea 2 original post](https://arca.live/b/aiart/190906450) · [SnapRef Moss original post](https://arca.live/b/aiart/190909611)

**3D placement and pose guidance (experimental).** Connect **RS 3D Pose Masks** before **Finalize** in the character pipe. The editor projects silhouettes into numbered character regions. With `pose_control=auto`, the sampler can also apply a learned pose adapter on Anima 2B (LLLite), Krea 2 Turbo (body keypoints) and MOSS-Image SFT (person colors and depth). Use `masks_only` to keep just the placement regions. This is also the fallback on models without a matching pose adapter, including Anima 2.9B and SDXL. [3D setup and limits](docs/pose3d.md#experimental-pose-adapter-path)

- Write a shared scene and separate character prompts, with up to **10 character/text regions**.
- Assign character LoRAs and edit placement with points, boxes, external masks or a numbered mask-painting canvas.
- Turn colored OpenPose PNG, JSON or `POSE_KEYPOINT` data into editable person masks.
- Detect and locally detail characters using their original prompts and matching LoRAs.
- Save PNG/WebP generation settings and restore them through the image loader.

Coordinates and masks guide prompt regions. Exact people counts, identity, poses and text spelling remain model-dependent. [Character image references](docs/image-reference.md) are also available as an **experimental, not recommended** option; prefer a matching character LoRA when available.

**Anima image references (experimental).** Choose SnapRef v2a, Reference Frame v2, or Role Ref KV v2/v3 in each numbered Image Reference node. These adapters support Anima 2B and 2.9B. On 2B, SnapRef and Reference Frame v2 also work with 3D pose LLLite. [Setup and limits](docs/image-reference.md#anima-reference-methods)

## Install or update

Find **RS MultiCharacter Sampler** in ComfyUI-Manager, or use the [Comfy Registry listing](https://registry.comfy.org/publishers/raspie10032/nodes/comfyui-rs-multicharacter-sampler). Package ID: `comfyui-rs-multicharacter-sampler`.

For Git installation, run this **inside `ComfyUI/custom_nodes`**:

```sh
git clone https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler.git
```

Update through Manager, or run `git pull --ff-only` inside an existing Git installation. **Restart ComfyUI and refresh the browser** after installing or updating. Keep one installation of this extension.

Python **3.11+**, Torch, NumPy and Pillow are required. Your ComfyUI core must natively support the selected model family. Supply the diffusion model, matching text encoder and VAE yourself. Missing `krea2` or `moss_image` choices in Load CLIP require a core/environment update. See [compatibility and tested versions](docs/compatibility.md).

Optional features have separate setup:

| Feature | Setup |
| --- | --- |
| Local detailer | Install **ComfyUI-Impact-Pack** and **ComfyUI-Impact-Subpack** through Manager, then install `requirements-detailer.txt` with ComfyUI's Python. SAM is optional. Selected missing detector/tagger catalog models download when executed. |
| Image references · experimental | Anima reference frames, Krea 2 Identity Edit v2 and native FLUX references (FLUX.1 needs Kontext), and SnapRef Moss PRE1 for MOSS-Image Base. Install `requirements-reference.txt`. Active references download weights; OFF/strength 0 loads none. [Backends and limits](docs/image-reference.md) |

## Start with a workflow

Load the [modular two-character Anima workflow](examples/modular/two-characters-anima.json), or choose your model in the table below. Use the UI JSON; files ending in `-api.json` are for API clients. The original [workflow PNG](examples/two-characters-workflow.png) can also be dropped onto the canvas.

1. Select the installed **MODEL, CLIP and VAE** in the loader nodes. For the Anima example, keep Load CLIP type `stable_diffusion`.
2. Connect STRING text nodes to **RS Character Prompt**, one character's appearance and action per numbered row. Write the scene, style and total person count in the sampler's common prompt; use its common negative prompt for exclusions.
3. Set **RS Character Position**. X/Y range from 0 to 1, with `(0, 0)` at the upper left. Match the same row numbers in Prompt, LoRA and Position.
4. Connect the building nodes to **RS Finalize Character Pipe**, then its `character_pipe` output to **RS MultiCharacter Sampler**. LoRA and Position are optional; the role nodes can be connected in any order before Finalize.
5. Choose **Model family preset → Apply preset**, check resolution and model-specific settings, then run. Presets copy sampling/regional values; choose models, LoRAs, prompts, layout, dimensions and seed separately.

Autosave writes to `output/RS_MultiCharacter/` as PNG, lossless WebP or lossy WebP. It stores generation information; use ComfyUI's ordinary **Save Image** if you also want the editing workflow embedded.

[Character building guide](docs/modular-characters.md) · [Preset values](docs/model-presets.md) · [Sampler/scheduler comparisons for Anima](docs/sampler-combinations.md)

## Models and examples

**RS NAI interoperability:** share character/context pipes, detection combine loaders and taggers with the updated RS NAI extension. Prompts and positions transfer; local masks/LoRAs and each backend's settings survive round trips. [Behavior and limits](docs/shared-nai-context.md).

These are example starting points, not universal quality settings. FLUX variants have separate workflows and sampling requirements.

| Model family | Workflow | Starting point and scope |
| --- | --- | --- |
| **Anima** | [Two characters](examples/modular/two-characters-anima.json) | Main example; matching encoder and Qwen Image VAE. Default sampler pair: Euler ancestral / SGM uniform. |
| **SDXL / Illustrious** | [Two characters](examples/two-characters-sdxl.json) · [Character LoRA](examples/character-lora/illustrious.json) | Load Checkpoint supplies MODEL/CLIP/VAE. Basic example: 30 steps, CFG 5.5, Euler ancestral / normal. [Tested derivatives and limits](docs/sdxl-validation.md) |
| **FLUX.1 / 2 / 3** | [Model-specific workflows](examples/flux) | Includes Dev, Schnell and Klein variants. [Variant matrix and validation](docs/flux-validation.md) |
| **Krea 2 Turbo** | [Two characters](examples/two-characters-krea2.json) · [Character LoRA](examples/character-lora/krea2.json) | 8 steps, CFG 1, Euler / simple; Qwen3-VL 4B (`krea2`) + Qwen Image VAE. Common negative has no effect at CFG 1. |
| **MOSS-Image SFT** | [Base](examples/two-characters-moss.json) · [8-step LoRA](examples/moss-8step/two-cfg3.json) | Base: 50 steps, CFG 3, Euler / simple; Qwen3.5 9B (`moss_image`) + Flux2 VAE. [8-step setup](docs/moss-8step.md) requires a separate acceleration LoRA. |
| **SD1.5 · experimental, unstable** | [Two characters](examples/two-characters-sd15.json) | Execution tested; people count and attribute separation are unstable. [Trial and limits](docs/sd15-validation.md) |

Krea 2 and MOSS regional support is experimental. MOSS uses ordinary ComfyUI CFG, without the official pipeline's negative-branch layer-22 skipping. [Assets and validation](docs/krea-moss-validation.md)

## Character LoRAs and adapters

Choose each character's file and model/CLIP strengths in **RS Character LoRA**. A standard ComfyUI LoRA loader before the sampler applies a global LoRA. The checkpoint, adapter architecture and dimensions must match.

- **Precision** is the default: independent predictions for each LoRA setting, with factor-only optimization where supported.
- **Normal** shares layer calculations for supported Anima/SDXL linear LoRAs using fixed region weights.
- **Token** shares layer calculations and weights adapter deltas by caption attention within each RS region. It supports matching linear adapters on Krea 2, Anima, MOSS and SDXL, plus compatible FLUX layers. If Token cannot be used and the selected reference method allows Precision, generation uses Precision and reports the reason. The choice can affect character detail and composition.
- Supported static formats include **LoRA, LoCon/Tucker, DoRA, LoHa/DoHa, LoKr/DoKr, GLoRA, OFT/BOFT, IA³ and matching diff/set patches**. Packed INT8/FP8 paths include partial Q/K/V LoRA on MOSS. Complex adapters can cost more time and temporary memory.

**GGUF:** connect the MODEL output of the separately installed **ComfyUI-GGUF** loader. Regional LoRAs preserve packed weights. On FLUX, Normal falls back to Precision. See [setup and verified scope](docs/gguf-compatibility.md).

**Native quantization:** packed FP8/INT8 regional LoRAs use the connected loader’s native operations across supported model families. Kernel availability and image quality depend on the quantized release, ComfyUI and GPU. See [formats, tests and limits](docs/quantization-compatibility.md).

**T-LoRA, GLoKr, other custom tensor types and shape-changing patches are outside the adapter path's supported scope.** Model/CLIP restrictions and numerical checks are documented in the [adapter format guide](docs/adapter-formats.md). See also [LoRA setup](docs/regional-lora.md), [mode comparisons](docs/shared-lora-experiment.md) and [tested character-LoRA combinations](docs/character-lora-matrix-20261021.md).

## Model Boost

Thanks to the author of the Blackwell FlashAttention 2 kernel patch. Their post inspired us to investigate bit-identical generation speedups in RS. [Original post](https://arca.live/b/hypernetworks/190995511)

Enable **Model Boost** in RS Workspace → Settings. The regular and progressive RS samplers choose the boost from the connected model family. The input keeps its `anima_boost` name for saved workflows and defaults to off. Boosts need no separate Triton or CUDA Toolkit installation or ComfyUI startup flag.

Connect **Load Diffusion Model (or Load Checkpoint) → RS Model Boost → KSampler** to use the operation-based boost. The node recognizes compatible GEGLU and SwiGLU implementations on the loaded denoiser and combines activation and multiplication into one CUDA kernel. It calls the original projections, uses FP16 or BF16 activations, and verifies the first result for each layout against PyTorch. It also selects the existing Anima boost or Krea 2 block kernels on supported configurations. Krea 2 can share FP8 input quantization between projections and fuse normalization, rotary embedding, and gated residual operations. The development build recognizes a gated residual expression used by FLUX.2. With Triton available it can fuse the multiply and addition while retaining the intermediate FP16 or BF16 rounding. The generic kernel targets NVIDIA SM 8.0+ and has been exercised on Linux with an RTX 5060 Ti. Small tensors and unmatched implementations use their original operations. In RS sampling, `routing_audit.generic_gate_calls` counts the actual fused calls.

Standard KSampler can also use the MOSS Image Base INT8 ConvRot projection kernels. On dense MOSS SFT BF16, a separate Triton kernel computes SiTU from two tables of native BF16 activations. Compatible Z-Image BF16 blocks can fuse scale modulation, SwiGLU and gated residual updates.

**Minimum for Anima Boost:** 64-bit Linux or Windows, CUDA PyTorch with a working NVIDIA driver, a bundled GPU architecture (SM 8.6, 8.9 or 12.0), and a compatible BF16 Anima model. Use ComfyUI **0.46.0 or newer** as the starting point. The published GPU tests ran on Linux with ComfyUI 0.46.0, PyTorch 2.14.0+cu130 and driver 620.70.06. Windows GPU execution is unverified. [Linux benchmark](docs/release-1.1.22.md)

The switch is available on RTX 20–50. **Acceleration may be unavailable on your GPU, driver or workflow.** Anima includes CUDA kernels for SM 8.6, 8.9 and 12.0. The RTX 4070 Ti SUPER and RTX 5060 Ti were tested on hardware. SM 8.6 (RTX 30) is build-tested only. RTX 20 uses standard sampling. Check `generation_info` to see which stages ran or why the boost fell back.

The Anima kernels fuse AdaLN and residual updates for compatible BF16 checkpoints with 28, 40 or 52 blocks of width 2048. Regional self-attention tries 3,072–6,144 image tokens on SM 8.6/8.9 and 1,849 or 2,204–6,144 on SM 12.0. Its first output for each tensor layout is checked against PyTorch efficient SDPA. Eligible Token LoRA workflows also fuse image Q/K/V, output and FFN projections and replay caption affinity using a CUDA Graph. Projection fusion supports 3,072–4,608 image tokens in multiples of 16, with up to two rank-32 additive LoRAs and one positive CFG row. `generation_info` records which kernels ran. Unsupported configurations, active image references or pose control, and dynamic Precision LoRA use the standard path.

On SM 12.0, the bundled Anima kernels also fuse Q/K projection with RMSNorm and RoPE, and FFN projection with GELU or the residual update. These kernels support 1,849, 2,809 and 4,096 image tokens with one or two CFG rows. Eligible regional text attention can skip empty K/V tiles. Each new path checks its first output against the existing implementation and falls back when the check fails.

**Krea 2** speeds up RS regional sampling on NVIDIA SM 8.9 and 12.0 with compatible ComfyUI Krea 2 code. With BF16 activations it can reuse FP8 projection inputs and fuse RMSNorm, RoPE and pointwise operations. With FP16 activations and ComfyUI PyTorch SDPA it can reuse compact regional masks and use grouped K/V when the dense mask exceeds the existing 64 MiB cache limit. The first optimized result is checked against the standard path. Enable **Model Boost** and check `routing_audit.krea_boost` in `generation_info`. Active references, pose controls and unsupported hooks use the standard path. [FP16 requirements and benchmarks](docs/release-1.1.27.md) · [FP8 scaled benchmarks](docs/release-1.1.25.md)

**MOSS-Image** accelerates RS regional sampling with bundled attention and ConvRot projection kernels, plus fused residual updates from comfy-kitchen. The kernel path requires 64-bit Linux or Windows, an NVIDIA CUDA GPU with SM 8.9 or 12.0, CUDA-enabled PyTorch with ComfyUI's PyTorch SDPA, and MOSS Image INT8 ConvRot with BF16 activations. ComfyUI 0.46.0 and comfy-kitchen 0.2.41 are the verified baseline on Linux. Windows GPU execution is unverified. In RS Workspace, enable **Use RS regional layout** and **Model Boost**. Regular and progressive sampling use the available kernels after their first bitwise comparison. Existing compact-mask acceleration is available on other NVIDIA GPUs with hardware BF16 (SM 8.0+). Native layout and active references or pose controls use the standard path. Check `routing_audit.moss_boost` in `generation_info` for actual execution.

Anima Boost reuses text K/V projections within a sampling run while the conditioning and projection weights match. RS records reuse in `generation_info` or the detailer's `region_report`.

For standard `KSampler`, connect `Load Diffusion Model → RS Anima Boost → KSampler` through the `MODEL` ports. The node enables fused AdaLN and residual updates along with text K/V reuse.

**RS MultiCharacter Detailer** has its own `anima_boost` switch, also available in RS Workspace Settings under Detailer. It accelerates AdaLN and residual updates during masked crop sampling. Each crop's `region_report` records whether a kernel ran. Crops with dynamic Precision LoRA use the standard path.

## Placement, masks and local detailing

Use **RS Character Position** to drag numbered points, boxes and masks. Use **RS Character Mask** for external MASK inputs, or **RS Character Mask Drawing** to paint over a display-only reference image. [Mask guide and examples](docs/character-masks.md)

For **two people plus a word**, use three slots: two `character` point regions and one `text` box region. Connect the literal word to the text row's STRING input and leave its LoRA at None. For an object, use a `character` box slot with an object description. Use `layout_method=regional`; MOSS native layout requires boxes for every region. [Mixed-layout examples](examples/epsilon) · [Object examples](examples/epsilon/objects) · [Layout guide](docs/regional-layout.md)

**RS OpenPose Masks (Experimental)** builds approximate person masks; it does not send a skeleton into the model. Optional body-part name guidance defaults OFF and supports Anima/SDXL. **RS Character Interaction** can delay separation decay outside overlapping regions on Anima/SDXL and experimental SD1.5. Exact joints and contact are not guaranteed. [Pose inputs, previews and limits](docs/openpose-mask-guides.md) · [Pose example](examples/openpose)

For local detailing, load the [generation + detailer workflow](examples/two-characters-detailer-anima.json). Connect the image, character pipe and same MODEL/CLIP/VAE to **RS MultiCharacter Detailer**, plus **RS Detection Combine Loader** and **RS Character Tagger Loader**. Start with face SEGM, WD ViT v3 and denoise **0.25**. Tagging selects an original character prompt; it does not append inferred tags. Check the reported character assignments. [Execution checks and limits](docs/detailer-validation.md)

## Restore generation settings

Open an original saved PNG/WebP in **RS MultiCharacter Load Image** and connect its character pipe to the sampler. Image prompts and characters replace the common prompt fields. Enable **use_image_settings** to also restore seed, dimensions and sampling/regional controls; disable it when applying a preset or using current widgets.

Model, LoRA, CLIP and VAE connections must be supplied explicitly. Metadata does not download or load those assets. Reference images must be reconnected. This is text-and-seed regeneration; the detailer separately performs masked img2img. NAI V4-style character captions can be imported, but their sampling settings cannot be replayed locally. [Metadata and restoration boundaries](docs/architecture.md)

**Anima reference-frame experiment:** [Connection and limits](docs/anima-reference-frame.md). This separate Anima-only adapter supports one global reference or independent numbered character references, while retaining regional prompts. It requires separately downloaded weights. Character reference separation is experimental and costs additional predictions.

## Node reference

UI labels and contextual help follow ComfyUI's English, Korean, Japanese, Simplified Chinese or Traditional Chinese locale.

| Nodes | Purpose |
| --- | --- |
| RS Character Prompt / LoRA / Position / Finalize Character Pipe | Build numbered character settings and the final sampler/detailer pipe. |
| RS Character Mask / Mask Drawing | Connect external masks or paint numbered regions. |
| RS 3D Pose Masks (Experimental) | Drop a single-person PNG/JPEG/WebP onto its **Image → 3D** panel: estimate, save the scene and open the 3D editor automatically. This replaces the node's scene. Import inside a group editor to replace only its selected person. A one-person scene uses the image's camera and crop; off-frame body parts are excluded. First use downloads SAM 3D Body (2.83 GB, separate [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE)); requires ComfyUI core SAM3DBody support. |
| RS OpenPose Masks (Experimental) / Character Interaction | Build pose-derived masks and adjust overlap separation. |
| RS Image Reference (Experimental · Not Recommended) | Associate an image reference with a character number. |
| RS MultiCharacter Sampler / Load Image | Generate and restore saved settings. |
| RS Progressive Resolution Sampler / RS Unified Camera Control | Sample with progressive resolution or set a camera view. |
| RS MultiCharacter Detailer / Detection Combine Loader / Character Tagger Loader | Detect, match and locally correct characters. |
| RS MultiCharacter Prompts · legacy | Combined input retained for existing workflows. Use the modular nodes for new workflows. |

## Limits and troubleshooting

- One image per execution, up to 10 input slots. Dense layouts and crossing props can duplicate or omit people, mix attributes or form panels. A single character owns the full canvas; moving its only point does not move the person.
- The regional sampler uses a common negative prompt. Per-character negative captions and scheduled text conditioning are unsupported by the sampler.
- SD2, inpainting/refiner checkpoints, FLUX Fill/Control and external ControlNet/attention patches are unsupported by the regional sampler. The optional image-reference feature has its own documented backends and limits.
- The sampler accepts **2–100 steps and CFG 1–20**. Presets do not identify the connected model or guarantee quality. Model-specific workflows are the best starting point.
- Restoration requires the original image metadata and matching assets/runtime. Social platforms can strip metadata. Autosave does not retain unrelated EXIF/GPS/camera data.
- For errors, include the extension/core versions, exact checkpoint and LoRA versions, workflow JSON and full traceback in an [issue](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/issues).

[Documentation and validation index](docs/README.md) separates generation trials, numerical adapter tests and CPU/CI compatibility checks.

## Development and license

With Torch, NumPy and Pillow installed, run from the repository root:

```sh
python -m unittest discover -s tests -p 'test_*.py' -v
node tests/test_ui.cjs
```

Set `RS_MC_TEST_COMFYUI` to a ComfyUI checkout for native integrations. See the [CI workflow](.github/workflows/tests.yml) for JavaScript UI tests and the core/OS matrix.

GPL-3.0-only. See [COPYING](COPYING), [third-party notices](THIRD_PARTY_NOTICES.md) and [source lineage](docs/source-lineage.json).
