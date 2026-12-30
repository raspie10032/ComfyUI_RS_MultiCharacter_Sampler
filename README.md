# RS MultiCharacter Sampler

Regional prompting for ComfyUI. Give each character a prompt, an optional LoRA, and a region, then send them to one sampler. Set regions with points, boxes, masks or a 3D scene.

[한국어](README.ko.md) · [日本語](README.ja.md) · [Documentation](docs/README.md) · [Changelog](CHANGELOG.md) · [Releases](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [Thanks to everyone using my code](#thanks-to-everyone-using-my-code)

**[1.5.5](docs/releases/release-1.5.5.md)** Regional LoRA fixes for GGUF and FP8 · FLUX.3 references with cached text · CUDA stream and memory handling

**[1.5.4](docs/releases/release-1.5.4.md)** Static checks for YOLO `.pt` and `.pth` detectors before loading · SHA-256 verification for catalog files

**[1.5.3](docs/releases/release-1.5.3.md)** SnapRef MOSS v4.1 · Independent character and style strengths · [Illustrated SnapRef guide](docs/snapref-mix.md)

[Workflows](examples/README.md) · [Source map](src/README.md) · [Experiments](docs/README.md#validation-reports)

<details>
<summary>Earlier highlights (1.1.31–1.3.0)</summary>

**[1.3.0](docs/releases/release-1.3.0.md)** Blend initial noise with a second seed using SLERP or linear interpolation. Strength defaults to zero.

**[1.2.9 Hangeul](docs/releases/release-1.2.9.md)** adds checked MOSS Image BF16 acceleration on NVIDIA SM120 with Triton. Enable Model Boost in your existing workflow.

**[1.2.8 Hangeul](docs/releases/release-1.2.8.md)** speeds up Anima token LoRAs across up to ten slots, including mixed ranks and SnapRef. Older workflows can run without SnapRef images when no reference is active.

**[1.2.7 Hangeul](docs/releases/release-1.2.7.md)** lets Anima Cosmos keep Boost on both CFG rows after a separate bitwise check if sharing fails. It also restores text K/V reuse for supported LoRAs, including INT8 Fast Stochastic.

**[1.2.6 Hangeul](docs/releases/release-1.2.6.md)** lets Anima Cosmos share work when both CFG inputs match with Comfy Kitchen INT8 attention enabled. This works with BF16 weights and supported INT8 models. Turbo at CFG 1 already runs one branch.

With **[1.2.5 Hangeul](docs/releases/release-1.2.5.md)**, look for `[RS Anima Boost]` in the ComfyUI console after sampling. One line shows which optimizations ran and why Cosmos may have skipped CFG sharing.

**[1.2.4 Hangeul](docs/releases/release-1.2.4.md)** lets Anima Cosmos share matching CFG inputs with dynamic VRAM and a standard LoRA, even without a text cache. With both prompts empty, a 1278 × 1600 coloring test on an RTX 4070 Ti SUPER took 18.80 s for 20 steps, down from 33.82 s in v1.2.3.

**[1.2.3 Hangeul](docs/releases/release-1.2.3.md)** speeds up BF16 Anima on NVIDIA Ada GPUs. With dynamic VRAM and a coloring LoRA, Anima Turbo ran 4.4–5.5% faster than v1.2.2 on an RTX 4070 Ti SUPER with empty or short prompts.

**[1.2.2 Hangeul](docs/releases/release-1.2.2.md)** adds [Anima Cosmos Reference](docs/anima-cosmos.md) for page coloring in KSampler and both RS samplers. Model Boost can share work when the two CFG inputs match. This release also speeds up SnapRef, Role K/V and Reference Frame.

**[1.2.1 Hangeul](docs/releases/release-1.2.1.md)** moves RS Workspace to the canvas context menu. Right-click an empty area of the canvas to open it. The bottom-right controls stay clear.

**[1.2.0 Hangeul](docs/releases/release-1.2.0.md)** adds [RS Universal Compression Streaming](docs/compression.md). Pack supported models into `.comp.safetensors` copies and stream them through the RS loader. Start with the [Krea 2 INT8 example](examples/compression/krea2-int8-2048.json).

**[1.1.33 Hangeul](docs/releases/release-1.1.33.md)** keeps Anima Model Boost active with compatible built-in Kitchen INT8 and SOL selectors. Try the 13 paired workflows, including two opt-in regional settings.

**[1.1.32 Hangeul](docs/releases/release-1.1.32.md)** adds Model Boost for compatible MOSS FITQ blocks and experimental MiniMax H3 modulation. See the four-model FITQ results and seven example workflows. FITQ checkpoints require [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ) separately.

**[1.1.31 Hangeul](docs/releases/release-1.1.31.md)** adds **RS Universal Model Boost** for KSampler and shared regional caches for RS sampling. Anima now supports [SnapRef v3](docs/image-reference.md#snapref-v3) with a two-character option and automatic adapter downloads.

</details>

## Download a workflow

- **Two-character starter.** Set a common scene and two character prompts, then adjust their positions. [Anima workflow JSON](examples/modular/two-characters-anima.json) · [Setup](#start-with-a-workflow)
- **Korean lettering with Anima 2B.** Place Korean and English in separate text boxes. The sampler uses the beta Korean pack in the active Korean boxes and downloads it on the first run. [BBox workflow JSON](https://huggingface.co/raspie/RS-Anima-Korean-Text/resolve/main/RS-Anima-Korean-Text-BBox.json) · [Setup](docs/releases/release-1.1.17.md)
- **Five-character all-in-one.** Set five numbered prompts with RS TIPO Native, add character LoRAs if needed, and edit the 3D scene. Generation uses one RS Progressive Resolution Sampler. The Anima 2B example uses LLLite to guide a five-person huddle viewed from below. [ZIP with English illustrated guide, workflow JSON and PNG](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5-EN.zip) · [Korean-labeled workflow JSON](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5.json)

For the five-character workflow, use a ComfyUI build with native Anima LLLite support, RS MultiCharacter Sampler 1.1.16, RS TIPO Native 0.2.15 and Impact Pack for the wildcard inputs. Extract the ZIP and open `guide.html` for the model setup and feature-by-feature screenshots. [RS TIPO Native](https://github.com/raspie10032/ComfyUI_RS_TIPO_Native/releases/tag/v0.2.15) · [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)

## Open the app screen — RS Workspace (experimental)

**Included with 1.1.0 and later. No separate app installation is needed.**

1. For the canvas context menu, install or update **RS MultiCharacter Sampler** to **1.2.1 or later** in ComfyUI-Manager. Git users can run `git pull --ff-only` inside this extension's folder.
2. **Restart the ComfyUI server**, then reopen its usual browser page and press **Ctrl+Shift+R** (macOS: **Cmd+Shift+R**).
3. Right-click an empty area of the canvas and choose **RS Model Workspace (Experimental)**. You can also find it under **Edit** on frontends that show extension commands.
4. Choose an installed model on the left. The app selects that model's loaders, starting settings and supported feature routes. Enter character prompts, adjust placement, then click **Generate**.
5. Click **Node graph** to return to the editable workflow. Opening the app from an ordinary workflow creates a separate tab and keeps your existing work.

RS Workspace follows the ComfyUI language setting. Menus, mask tools and workspace messages are available in English, Korean, Japanese, Simplified Chinese and Traditional Chinese. See the [English guide](docs/app-workspace.md). See the [complete Korean walkthrough](docs/app-workspace.ko.md) for wildcards, masks, 3D poses, camera, references, LoRAs, face detailing and saving. Missing files or unsupported feature combinations are shown before generation. Base models are installed separately.

**Prompt autocomplete:** a lightweight offline fallback is included. Enabled Custom Scripts AutoCompleter, Autocomplete-Plus and Autocomplete++ take priority in the original node textareas, including the app. See [autocomplete details](docs/app-workspace.md#prompt-autocomplete).

**Missing menu item?** Check the installed version, restart the server as well as refreshing the browser, and confirm the extension is enabled in ComfyUI's extension settings. Keep a single installation. If a reverse proxy is used, load ComfyUI through its normal working URL. [Troubleshooting](docs/app-workspace.md#opening-and-troubleshooting).

## What you can do

![Two-character Anima example without LoRA](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/two-characters-result.png)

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

**Anima image references (experimental).** Choose SnapRef, Reference Frame v2, or Role Ref KV v2/v3 in each numbered Image Reference node. These adapters support Anima 2B and 2.9B. On 2B, SnapRef and Reference Frame v2 also work with 3D pose LLLite. [Setup and limits](docs/image-reference.md#anima-reference-methods)

**[Anima Cosmos Reference](docs/anima-cosmos.md)** supports whole-page coloring. Connect VAE Encode to `cosmos_reference` on either RS sampler or use **RS Anima Cosmos Reference** with KSampler. The examples include Model Boost and require no external Cosmos node.

**[SnapRef v3](docs/image-reference.md#snapref-v3)** is available as `v3` (BF16) or `v3_fp8` on the sampler. RS downloads the selected file on first use. The default `auto` keeps v2a for numbered references and v2s PRE1 for shared style. Turning on **Two characters** with `auto` selects v3 BF16.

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

Load the [modular two-character Anima workflow](examples/modular/two-characters-anima.json), or choose your model in the table below. Use the UI JSON; files ending in `-api.json` are for API clients. The original [workflow PNG](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/two-characters-workflow.png) can also be dropped onto the canvas.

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
| **SDXL / Illustrious** | [Two characters](examples/basic/two-characters-sdxl.json) · [Character LoRA](examples/character-lora/illustrious.json) | Load Checkpoint supplies MODEL/CLIP/VAE. Basic example: 30 steps, CFG 5.5, Euler ancestral / normal. [Tested derivatives and limits](docs/validation/sdxl-validation.md) |
| **FLUX.1 / 2 / 3** | [Model-specific workflows](examples/flux) | Includes Dev, Schnell and Klein variants. [Variant matrix and validation](docs/validation/flux-validation.md) |
| **Krea 2 Turbo** | [Two characters](examples/basic/two-characters-krea2.json) · [Character LoRA](examples/character-lora/krea2.json) | 8 steps, CFG 1, Euler / simple; Qwen3-VL 4B (`krea2`) + Qwen Image VAE. Common negative has no effect at CFG 1. |
| **MOSS-Image SFT** | [Base](examples/basic/two-characters-moss.json) · [8-step LoRA](examples/moss-8step/two-cfg3.json) | Base: 50 steps, CFG 3, Euler / simple; Qwen3.5 9B (`moss_image`) + Flux2 VAE. [8-step setup](docs/moss-8step.md) requires a separate acceleration LoRA. |
| **SD1.5 · experimental, unstable** | [Two characters](examples/basic/two-characters-sd15.json) | Execution tested; people count and attribute separation are unstable. [Trial and limits](docs/validation/sd15-validation.md) |

Krea 2 and MOSS regional support is experimental. MOSS uses ordinary ComfyUI CFG, without the official pipeline's negative-branch layer-22 skipping. [Assets and validation](docs/validation/krea-moss-validation.md)

## Character LoRAs and adapters

Choose each character's file and model/CLIP strengths in **RS Character LoRA**. A standard ComfyUI LoRA loader before the sampler applies a global LoRA. The checkpoint, adapter architecture and dimensions must match.

- **Precision** is the default: independent predictions for each LoRA setting, with factor-only optimization where supported.
- **Normal** shares layer calculations for supported Anima/SDXL linear LoRAs using fixed region weights.
- **Token** shares layer calculations and weights adapter deltas by caption attention within each RS region. It supports matching linear adapters on Krea 2, Anima, MOSS and SDXL, plus compatible FLUX layers. If Token cannot be used and the selected reference method allows Precision, generation uses Precision and reports the reason. The choice can affect character detail and composition.
- Supported static formats include **LoRA, LoCon/Tucker, DoRA, LoHa/DoHa, LoKr/DoKr, GLoRA, OFT/BOFT, IA³ and matching diff/set patches**. Packed INT8/FP8 paths include partial Q/K/V LoRA on MOSS. Complex adapters can cost more time and temporary memory.

**GGUF:** connect the MODEL output of the separately installed **ComfyUI-GGUF** loader. Regional LoRAs preserve packed weights. On FLUX, Normal falls back to Precision. See [setup and verified scope](docs/gguf-compatibility.md).

**Native quantization:** packed FP8/INT8 regional LoRAs use the connected loader’s native operations across supported model families. Kernel availability and image quality depend on the quantized release, ComfyUI and GPU. See [formats, tests and limits](docs/quantization-compatibility.md).

**T-LoRA, GLoKr, other custom tensor types and shape-changing patches are outside the adapter path's supported scope.** Model/CLIP restrictions and numerical checks are documented in the [adapter format guide](docs/adapter-formats.md). See also [LoRA setup](docs/regional-lora.md), [mode comparisons](docs/validation/shared-lora-experiment.md) and [tested character-LoRA combinations](docs/validation/character-lora-matrix-20261021.md).

## Model Boost

Thanks to the author of the Blackwell FlashAttention 2 kernel patch. Their post inspired us to investigate bit-identical generation speedups in RS. [Original post](https://arca.live/b/hypernetworks/190995511)

**RS Universal Model Boost** selects shared optimizations for the operations in your model and adds compatible model-specific kernels. Choose one way to enable it.

[Anima KSampler example](examples/boost/universal-boost-ksampler-anima.json) · [API JSON](examples/boost/universal-boost-ksampler-anima-api.json)

| Model | Workflow | API | Steps | CFG |
|---|---|---|---:|---:|
| FLUX.2 Klein 4B | [JSON](examples/boost/universal-boost-ksampler-flux2-klein-4b.json) | [JSON](examples/boost/universal-boost-ksampler-flux2-klein-4b-api.json) | 4 | 1 |
| FLUX.3 Klein | [JSON](examples/boost/universal-boost-ksampler-flux3-klein.json) | [JSON](examples/boost/universal-boost-ksampler-flux3-klein-api.json) | 16 | 1 |
| MOSS Image Base INT8 | [JSON](examples/boost/universal-boost-ksampler-moss-image-base-int8.json) | [JSON](examples/boost/universal-boost-ksampler-moss-image-base-int8-api.json) | 50 | 3 |
| Krea 2 Genesis V2 | [JSON](examples/boost/universal-boost-ksampler-krea2-genesis-v2.json) | [JSON](examples/boost/universal-boost-ksampler-krea2-genesis-v2-api.json) | 8 | 1 |

These four examples use 1024×1024 and Euler/simple with one shared prompt in KSampler. Use the RS sampler to assign character regions. Select your local model files in the loaders if their names differ.

The Anima example uses Anima 2B at 768×768 with 10 steps, CFG 4, Euler and the `simple` scheduler. Select your local model, text encoder and VAE in their loaders if the names differ. For comparisons on existing workflows, keep your scheduler and warm up once before running both variants. The CPU and GPU can round noise levels (σ) differently when the model moves to the GPU.

- **RS MultiCharacter Sampler or Progressive Sampler** — Turn on **Model Boost** on the sampler or in RS Workspace → Settings. The switch defaults to **Standard** and keeps the input name `anima_boost` for existing workflows.
- **KSampler** — Connect **Load Checkpoint or Load Diffusion Model → RS Universal Model Boost → KSampler** through the `MODEL` ports. Existing **RS Model Boost** nodes use the same implementation. KSampler alone does not add RS character regions.

For a **Standard** comparison, feed the sampler the same `MODEL` without any upstream boost node and turn off the RS switch. The switch does not remove patches already applied to its input. Keep the seed, sampler, schedule, step count, conditioning and GPU fixed. To test bit identity, compare the latent bytes before VAE decoding.

### GPU support

**PyTorch regional cache** runs without GPU-specific instructions in the RS sampler. Model Boost selects it automatically on non-CUDA devices and ROCm. Anima reuses text masks. FLUX, MOSS and Krea 2 can reuse regional indices and attention plans. When a shared caption and the background select the same keys and values, RS can gather them once. Ordinary KSampler has no RS regions and gets no acceleration from this cache.

Your model and its PyTorch operations still need to support your device. Tests used small CPU tensors and full sampling on two NVIDIA GPUs. AMD and Apple GPUs remain untested. For diagnostics, set `RS_BOOST_TORCH_ONLY=1` before starting ComfyUI to skip specialized RS kernels. This takes precedence over `RS_BOOST_PORTABLE=1`. In `routing_audit.universal_boost`, `torch_regions` indicates activation. The reuse counters are `mask_hits`, `partition_hits`, `joint_plan_hits` and `background_kv_hits`.

The bundled **Anima, MOSS and Krea 2** kernels require 64-bit Linux or Windows, CUDA-enabled PyTorch and an NVIDIA GPU with hardware BF16 (SM 8.0 or newer). RS selects a kernel for each operation. The bundled kernels need no separate Triton or CUDA Toolkit installation.

| GPU compute capability | Default kernel selection |
|---|---|
| SM 8.9 and 12.0 | Precompiled kernels (`cubin`) tuned for the GPU. Some operations are exclusive to SM 12.0. |
| SM 8.6 | Anima uses existing cubins for AdaLN, basic self-attention and projections. Staged self-attention, masked text attention, MOSS and Krea 2 use PTX where available. |
| Other SM 8.0+ GPUs | The NVIDIA driver compiles the bundled PTX at runtime for supported operations. |

The portable bundle requires a driver that understands **PTX 8.7**. If the driver cannot compile a kernel or a bitwise check fails, RS can try another compatible kernel or use the standard operation. The first run can take longer while the driver compiles kernels and RS checks the results. For internal development and diagnostics only, setting `RS_BOOST_PORTABLE=1` before starting ComfyUI selects the PTX path even on GPUs with tuned kernels. Leave it unset for normal use.

**Hardware tested** on Linux includes the RTX 4070 Ti SUPER and RTX 5060 Ti only. Other GPUs and Windows GPU execution remain unverified. The [published Anima benchmark](docs/releases/release-1.1.22.md) used ComfyUI 0.46.0, PyTorch 2.14.0+cu130 and driver 620.70.06. Speed depends on the GPU, driver and workflow.

### Shared optimizations

Within one sampling call, RS can reuse regional masks and temporary buffers. Compatible cross-attention layers can also reuse text K/V projections when both the conditioning and the projection weights match. RS skips reuse when it cannot verify the weights or lacks free VRAM. Control inputs, hooks and custom model wrappers can disable individual paths.

RS regional sampling on FLUX, MOSS and Krea 2 reuses indices and masks across compatible blocks. On compatible CUDA devices, RS gathers the regional Q/K/V rows and scales V in a single launch. It tries Triton first, then a separate driver-compiled PTX kernel if Triton is unavailable. RS checks the first result for each layout and backend byte for byte against PyTorch and uses native operations on mismatch or insufficient memory. In `routing_audit.universal_boost`, `joint_gathers` counts successful fused calls and `joint_gathers_ptx` counts the PTX subset. Ordinary KSampler does not perform this regional operation.

The shared K/V cache requires at least 1,024 tokens. It shares a 192 MiB budget with masks, buffers and graph estimates for the current sample. Anima has its own cache. When the shared boost is active and at least 8 GiB of RAM is available, Anima SnapRef retains one verified adapter (up to 768 MiB) on the CPU for later requests. Reference images and GPU reference data are released after each request.

On **SD 1.5 and SDXL**, RS can capture repeated regional cross-attention in a CUDA Graph. It checks the first replay against the original output bit for bit. Each replay uses the current Q/K/V and schedule values. If capture or validation fails, RS keeps the original routing.

The shared GEGLU and SwiGLU kernels target NVIDIA SM 8.0+ with FP16 or BF16 activations. They keep the original projections, combine the activation and multiplication, and check the first result for each layout against PyTorch. Small tensors and unmatched implementations use their original operations. Bundled kernels need no separate Triton or CUDA Toolkit installation or ComfyUI startup flag.

In the RS sampler’s `generation_info`, open `routing_audit`. Under `universal_boost`, `mask_hits`, `buffer_hits`, `text_kv_hits` and `graph_replays` count actual reuse. A skip or fallback count alone does not indicate reuse. Check `generic_gate_calls` for fused operations and position reuse, and `anima_boost`, `krea_boost` or `moss_boost` for the corresponding model.

### Model-specific paths

Compatible **FLUX** blocks can reuse unchanged rotary position embeddings. With Triton available, RS can fuse the gated residual in FLUX.2 while retaining the intermediate FP16 or BF16 rounding. **Z-Image BF16** can use fused scale modulation, SwiGLU and gated residual updates. Standard KSampler can use **MOSS Image Base INT8 ConvRot** projection kernels. On dense MOSS SFT BF16, a Triton kernel computes SiTU from two tables of native BF16 activations.

**FLUX.3 Klein INT8 ConvRot** can quantize a shared QKV and MLP input once per block. Both projections keep their own matrix multiplication. This path checks the ComfyUI and comfy-kitchen implementations and the first output bytes for a given token count. It requires BF16, batch size one, 1,024–16,384 tokens and CUDA CUTLASS. Incompatible hooks, weight transforms and dynamic weight offloading keep the original projections.

**Anima** can fuse AdaLN and residual updates for compatible BF16 checkpoints with 28, 40 or 52 blocks of width 2048. Start with ComfyUI **0.46.0 or newer**. RS tries regional self-attention for 1,536–16,384 image tokens and checks the first output for each tensor layout against PyTorch efficient SDPA. Partial 128-key tiles pad only the bias rows. In this range the standard BF16 FFN can fuse its first projection with GELU for token counts divisible by 16 after a bitwise check. Masked regional text attention over 1,024 tokens can skip matrix products for empty K/V tiles.

Eligible **Anima Token LoRA** workflows also fuse image Q/K/V, output and FFN projections and replay caption affinity using a CUDA Graph. Projection fusion supports 3,072–4,608 image tokens in multiples of 16, with up to two rank-32 additive LoRAs and one positive CFG row. `generation_info` records which kernels ran. Role Ref KV, pose control and Precision LoRA on a dynamic model disable the Anima-specific block kernels.

**Anima SnapRef.** With **Model Boost** enabled on the RS sampler, SnapRef keeps its per-character reference attention. Eligible generation blocks can still use Anima kernels, and negative CFG rows can use regional self-attention. RS can reuse reference masks and omit multiplication by exactly 1 for BF16 SnapRef LoRA outputs. Token LoRA projection fusion stays off with SnapRef.

**Other Anima references.** Reference Frame can use compatible block kernels when the adapter hooks permit it. Role Ref KV retains its own normalization and reuses eligible text projections. [Cosmos Reference](docs/anima-cosmos.md) keeps both frames together and can share computation across identical CFG rows. See [reference optimizations](docs/image-reference.md#model-boost).

**Anima on SM 12.0** has additional tuned kernels for Q/K projection with RMSNorm and RoPE, FFN projection with GELU or the residual update, and unmasked 512-token text attention. Fixed-size projection kernels cover 1,849, 2,809 and 4,096 image tokens with one or two CFG rows. At other sizes from 1,849 to 16,384 image tokens, the FFN kernel uses the current token count and handles partial tiles. `RS Universal Model Boost` selects it automatically for eligible BF16 Anima in standard KSampler. These SM 12.0 specializations are unavailable in portable mode.

**Krea 2** requires compatible ComfyUI Krea 2 code. With BF16 activations it can reuse FP8 projection inputs and fuse RMSNorm, RoPE and pointwise operations. With FP16 activations and ComfyUI PyTorch SDPA it can reuse compact regional masks and use grouped K/V when the dense mask exceeds the existing 64 MiB cache limit. The first optimized result is checked against the standard path. Enable **Model Boost** and check `routing_audit.krea_boost` in `generation_info`. Active references, pose controls and unsupported hooks use the standard path. [FP16 requirements and benchmarks](docs/releases/release-1.1.27.md) · [FP8 scaled benchmarks](docs/releases/release-1.1.25.md)

**MOSS-Image** uses bundled masked attention and ConvRot projection kernels for RS regional sampling, plus fused residual updates from comfy-kitchen. The tuned unmasked attention kernel is exclusive to SM 12.0. For MOSS Image INT8 ConvRot, use BF16 activations and ComfyUI's PyTorch SDPA. ComfyUI 0.46.0 and comfy-kitchen 0.2.41 are the verified baseline on Linux. In RS Workspace, enable **Use RS regional layout** and **Model Boost**. Regular and progressive sampling use the available kernels after their first bitwise comparison. Compact masks can still work if a kernel is unavailable. Native image references and pose controls disable the regional MOSS kernels. SnapRef Moss PRE1 can reuse compatible regional operations without character LoRAs or pose controls. Native layout can use compatible ConvRot projection kernels. Check `routing_audit.moss_boost` in `generation_info` for actual execution.

Anima Boost reuses text K/V projections within a sampling run while the conditioning and projection weights match. When the full projections exceed the existing memory budget, RS can store one copy of the padding and reuse each projection only after verifying that the restored bits match the original. Compact entries share a 384 MiB limit within that budget, excluding temporary buffers. When caching raw keys with an inference-mode RMSNorm scale, RS reapplies the current scale to the packed keys and checks the first restored result against dense normalization. RS records reuse in `generation_info` or the detailer's `region_report`.

For Anima alone, the existing `RS Anima Boost` node also enables fused AdaLN and residual updates along with text K/V reuse in KSampler. Use one boost node per branch.

**RS MultiCharacter Detailer** has its own `anima_boost` switch. In RS Workspace, the Anima 2B profile exposes this switch under Settings → Detailer. It accelerates AdaLN and residual updates during masked crop sampling. Each crop's `region_report` records whether a kernel ran. Crops with dynamic Precision LoRA use the standard path.

## Placement, masks and local detailing

Use **RS Character Position** to drag numbered points, boxes and masks. Use **RS Character Mask** for external MASK inputs, or **RS Character Mask Drawing** to paint over a display-only reference image. [Mask guide and examples](docs/character-masks.md)

For **two people plus a word**, use three slots: two `character` point regions and one `text` box region. Connect the literal word to the text row's STRING input and leave its LoRA at None. For an object, use a `character` box slot with an object description. Use `layout_method=regional`; MOSS native layout requires boxes for every region. [Mixed-layout examples](examples/epsilon) · [Object examples](examples/epsilon/objects) · [Layout guide](docs/regional-layout.md)

**RS OpenPose Masks (Experimental)** builds approximate person masks; it does not send a skeleton into the model. Optional body-part name guidance defaults OFF and supports Anima/SDXL. **RS Character Interaction** can delay separation decay outside overlapping regions on Anima/SDXL and experimental SD1.5. Exact joints and contact are not guaranteed. [Pose inputs, previews and limits](docs/openpose-mask-guides.md) · [Pose example](examples/openpose)

For local detailing, load the [generation + detailer workflow](examples/detailer/two-characters-detailer-anima.json). Connect the image, character pipe and same MODEL/CLIP/VAE to **RS MultiCharacter Detailer**, plus **RS Detection Combine Loader** and **RS Character Tagger Loader**. Start with face SEGM, WD ViT v3 and denoise **0.25**. Tagging selects an original character prompt; it does not append inferred tags. Check the reported character assignments. [Execution checks and limits](docs/validation/detailer-validation.md)

## Restore generation settings

Open an original saved PNG/WebP in **RS MultiCharacter Load Image** and connect its character pipe to the sampler. The image supplies the characters and common positive prompt. The sampler combines its own negative prompt with the common negative from the image. Enable **use_image_settings** to also restore seed, dimensions and sampling/regional controls; disable it when applying a preset or using current widgets.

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
- If a character pipe supplies a slot negative, the sampler adds it to the common negative only within that slot’s mask. Leave the slot negative blank to use only the common negative. Scheduled text conditioning is unsupported.
- SD2, inpainting/refiner checkpoints, FLUX Fill/Control and external ControlNet/attention patches are unsupported by the regional sampler. The optional image-reference feature has its own documented backends and limits.
- The sampler accepts **1–10000 steps and CFG 0–100**. Presets do not identify the connected model or guarantee quality. Model-specific workflows are the best starting point.
- Restoration requires the original image metadata and matching assets/runtime. Social platforms can strip metadata. Autosave does not retain unrelated EXIF/GPS/camera data.
- For errors, include the extension/core versions, exact checkpoint and LoRA versions, workflow JSON and full traceback in an [issue](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/issues).

[Documentation and validation index](docs/README.md) separates generation trials, numerical adapter tests and CPU/CI compatibility checks.

## Thanks to everyone using my code

| Project | How it uses the sampler |
| --- | --- |
| [chang-nagato-meng/createpicture](https://github.com/chang-nagato-meng/createpicture) | [Sets separate prompts and LoRAs for two characters](https://github.com/chang-nagato-meng/createpicture/blob/c0789c4f8dc22d6c6ac5fe6eff068fb1a1440b3f/auto_gen.py#L585-L624) arranged side by side or vertically. |
| [BoltBlue121/dsh-moss-draw](https://github.com/BoltBlue121/dsh-moss-draw) | [MOSS-Image workflow for two characters](https://github.com/BoltBlue121/dsh-moss-draw/blob/f761c6854de74f70c47c23911d1faf4489cc65fc/plugin/templates/characters.json#L200-L261) with RS position and sampler nodes. |
| [loliRuriruri/gemmastudio](https://github.com/loliRuriruri/gemmastudio) | Places 2–6 characters from left to right in [Anima](https://github.com/loliRuriruri/gemmastudio/blob/476eeed56d5abcc94b41266abb8a0e734849fed5/asar_live/src/main.js#L2483-L2525) and [MOSS-Image](https://github.com/loliRuriruri/gemmastudio/blob/476eeed56d5abcc94b41266abb8a0e734849fed5/asar_live/src/moss-workflow.js#L153-L195). |
| [KeLuoVs/lu-lora-picker](https://github.com/KeLuoVs/lu-lora-picker) | [Applies a character LoRA to just one of two characters](https://github.com/KeLuoVs/lu-lora-picker/blob/903160c1977742edb53250ddfdb7c6f106d16ae3/lib/generate.js#L197-L226) with the progressive resolution sampler. |
| [guaideyak/ST-BaiBai-Image](https://github.com/guaideyak/ST-BaiBai-Image) | [Maps comic storyboard captions and boxes to RS slots](https://github.com/guaideyak/ST-BaiBai-Image/blob/c8242e425f3de5e9a664e063b3434f7b308aafc0/src/backends/rsLayout.ts#L137-L161) · [Anima workflow](https://github.com/guaideyak/ST-BaiBai-Image/blob/c8242e425f3de5e9a664e063b3434f7b308aafc0/examples/rs-multicharacter-anima-api.json#L112-L131) |
| [mhbzhy-lost/yugang](https://github.com/mhbzhy-lost/yugang) | [Two-character Anima 2.9B workflow](https://github.com/mhbzhy-lost/yugang/blob/80700a2e246ba0983d9b0716d4dd9d76a03dd360/src/tools/draw/backends/anima2.9b/multi.json#L286-L295) · [Patch extending the RS sampler for masked img2img](https://github.com/mhbzhy-lost/yugang/blob/80700a2e246ba0983d9b0716d4dd9d76a03dd360/experiments/anima-interaction-v1/patches/rs-img2img.patch#L167-L185) |

**Builds and assets**

- [nasburi/mugi-comfyui-video](https://github.com/nasburi/mugi-comfyui-video) · [Pins RS to a specific commit in its Docker image](https://github.com/nasburi/mugi-comfyui-video/blob/542ae7b769ffebbecbc9343d59fcfc7076095491/Dockerfile.rs#L17-L23) and [checks node registration in CI](https://github.com/nasburi/mugi-comfyui-video/blob/542ae7b769ffebbecbc9343d59fcfc7076095491/.github/workflows/build-rs.yml#L34-L51).
- [joykst96/comfyui-kludge](https://github.com/joykst96/comfyui-kludge) · [Looks for the MHR body mesh bundled with RS](https://github.com/joykst96/comfyui-kludge/blob/dba098377c20e664ff86b7f849fd9e00a9204d96/pose3d.py#L39-L42) as a fallback for 3D posing.

## Development and license

With Torch, NumPy and Pillow installed, run from the repository root:

```sh
python -m unittest discover -s tests -p 'test_*.py' -v
node tests/test_ui.cjs
```

Set `RS_MC_TEST_COMFYUI` to a ComfyUI checkout for native integrations. See the [CI workflow](.github/workflows/tests.yml) for JavaScript UI tests and the core/OS matrix.

GPL-3.0-only. See [COPYING](COPYING), [third-party notices](THIRD_PARTY_NOTICES.md) and [source lineage](docs/source-lineage.json).
