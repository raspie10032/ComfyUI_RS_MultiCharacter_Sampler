# Documentation / 문서 모음 / ドキュメント

[SnapRef Mix · 이미지 비교와 연결 순서 / Illustrated guide](snapref-mix.md)

- [Progressive resolution sampler](progressive-resolution.md) — Lanczos stage expansion, scale 0.5–1.0 and the existing character pipe.

[English README](../README.md) · [한국어 README](../README.ko.md) · [日本語 README](../README.ja.md) · [简体中文 README](../README.zh-CN.md) · [繁體中文 README](../README.zh-TW.md) · [Changelog](../CHANGELOG.md)

Start with your language's README for installation and a first workflow. This
index groups detailed guides and evidence by task. Release notes describe changes
at a particular version; current usage belongs in the feature guides below.

[1.1.1 release notes](release-1.1.1.md) · [Krea/MOSS 포즈 가이드](pose3d-krea-moss-guide.ko.md) · [Anima reference prediction optimization](anima-reference-prediction-optimization.md)

## Usage guides

| Task | Guide | Examples |
| --- | --- | --- |
| Open the app / 앱 화면 열기 | [RS Workspace: install, open and troubleshoot](app-workspace.md) · [한국어 전체 가이드](app-workspace.ko.md) | Model routing, wildcards, masks, 3D, camera, LoRA, references and detailing |
| Build character settings | [Modular Prompt / LoRA / Position / Finalize](modular-characters.md) | [Two-character Anima](../examples/modular/two-characters-anima.json) |
| Add camera captions | [Shared RS/NAI Camera Control](camera-control.md) | View/framing captions; optional region zoom, rotation and flat-plane perspective |
| Choose starting settings | [Model presets](model-presets.md) · [Anima sampler/scheduler comparisons](sampler-combinations.md) | [Model preset catalog](../web/model_presets.json) |
| Stream compressed models | [RS Universal Compression Streaming](compression.md) · [한국어 사용법](compression.ko.md) | [Krea 2 INT8 and Anima](../examples/compression/) |
| Use quantized models | [FP8/INT8 compatibility and limits](quantization-compatibility.md) · [GGUF setup](gguf-compatibility.md) | Use the matching model loader |
| Apply character LoRAs | [LoRA setup and cost](regional-lora.md) · [Normal/Precision modes](shared-lora-experiment.md) · [Adapter formats and limits](adapter-formats.md) | [Character LoRA](../examples/character-lora/README.md) |
| Place points, boxes, words or objects | [Regional layouts](regional-layout.md) · [Model-specific mixed settings](mixed-layout-tuning.md) | [Mixed layouts](../examples/epsilon/README.md) · [Objects](../examples/epsilon/objects/README.md) |
| Draw or import masks | [Character masks and placement](character-masks.md) | [Mask examples](../examples/character-masks/README.md) |
| Edit a 3D human rig | [3D editor and Anima/Krea/MOSS pose-adapter setup](pose3d.md) | [Workflow PNG](../examples/pose3d/anima-building-pipe.png) · [Component comparison](pose3d-validation.md) |
| Use 3D scene presets or import an image folder | [English](pose3d-presets.md) · [한국어](pose3d-presets.ko.md) · [日本語](pose3d-presets.ja.md) · [简体中文](pose3d-presets.zh-CN.md) · [繁體中文](pose3d-presets.zh-TW.md) | Fixed presets, random scenes and SAM 3D Body folder import |
| Color a page with Anima | [Cosmos Reference and Model Boost](anima-cosmos.md) | [KSampler](../examples/universal-boost-ksampler-anima-cosmos.json) · [RS regional colors](../examples/anima-cosmos-regional.json) |
| Try Anima reference alternatives | [2B/2.9B frames](anima-reference-frame.md) · [Role K/V](anima-role-kv.md) · [v2 cached references](anima-reference-v2.md) | Experimental; separate model/LoRA restrictions apply |
| Use pose-derived masks | [OpenPose inputs, previews and overlap controls](openpose-mask-guides.md) | [Pose examples](../examples/openpose/README.md) |
| Use MOSS acceleration | [MOSS 8-step LoRA setup](moss-8step.md) | [Two characters, CFG 3](../examples/moss-8step/two-cfg3.json) |
| Detail detected characters | [Behavior, execution and limits](detailer-validation.md) | [Generation + detailer](../examples/two-characters-detailer-anima.json) |
| Try image references · not recommended | [Backends, optional dependencies and limits](image-reference.md) | [Experiment report assets](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/tag/v0.2.5) |
| Restore image settings or inspect implementation | [Architecture and metadata](architecture.md) · [Source lineage](source-lineage.json) | [Workflow PNG](../examples/two-characters-workflow.png) |

## Validation reports

These reports have different scopes. A CPU integration or finite GPU forward does
not establish image quality; a small image trial does not establish a success
rate across prompts, seeds, checkpoints or adapters. See each report's settings
and limits before generalizing its result.

| Scope | Reports |
| --- | --- |
| Core/API compatibility and CI | [Compatibility snapshots](compatibility.md) · [CI workflow](../.github/workflows/tests.yml) |
| Node-page review and regression fixes | [comfy.icu: all 15 nodes, findings and verification](comfyicu-audit-20261025.md) |
| Initial Anima generation and metadata | [Original validation](validation.md) |
| SDXL and SD1.5 generation | [SDXL](sdxl-validation.md) · [SD1.5: unstable](sd15-validation.md) |
| Krea 2, MOSS and FLUX generation | [Krea 2 / MOSS](krea-moss-validation.md) · [MOSS acceleration](moss-8step.md) · [FLUX variant matrix](flux-validation.md) |
| Character-LoRA generation | [Initial per-character checks](regional-lora-validation.md) · [Anima factor-only path](regional-lora-bypass-validation.md) · [Cross-model combinations](character-lora-matrix-20261021.md) |
| Adapter algebra and quantized MOSS forwards | [Formats, numerical checks and boundaries](adapter-formats.md) |
| Normal/Precision comparison | [Shared LoRA experiment](shared-lora-experiment.md) |
| Mixed layouts and presets | [Epsilon trial](epsilon-validation.md) · [Mixed-layout tuning](mixed-layout-tuning.md) · [Objects](object-layout-validation.md) · [Preset UI checks](model-presets-validation.md) |
| Masks and pose controls | [Mask drawing/placement checks](release-0.2.4.md) · [Pose and metadata checks](release-1.0.0.md) · [OpenPose PNG correction](openpose-png-validation.md) |
| 3D pose through building pipes | [Anima GPU trial, UI import and regression checks](pose3d-building-pipe-validation.md) |
| Krea/MOSS trained 3D poses | [Integration checks](pose3d-krea-moss-validation.md) · [36-image diverse-pose audit](pose3d-genshin-diverse-validation.md) · [1.0.9 release checks](pose3d-1.0.9-release-validation.md) |
| Local detailing | [Execution, matching and pixel boundaries](detailer-validation.md) |

## Release history

[Krea 2 FP16 Model Boost (1.1.27)](release-1.1.27.md) · [Thin character mask fix (1.1.26)](release-1.1.26.md) · [Krea 2 Model Boost and Windows CUDA loader (1.1.25)](release-1.1.25.md) · [MOSS Model Boost on Ada and Blackwell (1.1.24)](release-1.1.24.md) · [Blackwell Anima Boost and RTX 5060 Ti results (1.1.23)](release-1.1.23.md) · [Anima and MOSS Model Boost (1.1.22)](release-1.1.22.md)

Use the [changelog index](../CHANGELOG.md) for versioned changes and the detailed
notes retained in this directory. [GitHub Releases](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases)
holds published packages and report attachments.
