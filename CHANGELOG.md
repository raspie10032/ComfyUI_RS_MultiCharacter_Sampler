# Changelog / 변경 기록 / 変更履歴

Release history lives here; the README describes current installation and usage.
Each linked note retains its validation scope and limitations. For all published
versions and downloadable assets, see [GitHub Releases](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases).

| Version | Main change | Details |
| --- | --- | --- |
| **1.5.5** | Restore regional LoRA effects on packed weights, fix FLUX.3 reference caching and improve CUDA and loader reliability. | [Sampling fixes and compatibility](docs/releases/release-1.5.5.md) |
| **1.5.4** | Check YOLO detector files before loading, verify catalog and SnapRef model hashes and reorganize sources and examples. | [Detector checks and compatibility](docs/releases/release-1.5.4.md) |
| **1.5.3** | Independent character and style strengths for SnapRef MOSS v4. | [Controls and migration](docs/releases/release-1.5.3.md) |
| **1.5.2** | Fuse MOSS MXFP8 scale restoration and BF16 conversion on Blackwell. | [Sampling benchmarks](docs/releases/release-1.5.2.md) |
| **1.5.1** | Fix Blackwell MXFP8 Full and FFN during SnapRef MOSS generation and reserve VRAM for reference banks. | [Setup and measurements](docs/releases/release-1.5.1.md) |
| **1.5.0** | SnapRef MOSS v4 character and style mixing, multi-character routing, FP8 adapter loading and opt-in Blackwell MXFP8. | [Setup and benchmarks](docs/releases/release-1.5.0.md) |
| **1.4.1** | SnapRef attention parity and lower mask memory use. | [1K and 2K results](docs/releases/release-1.4.1.md) |
| **1.4.0** | Weighted SnapRef groups and Anima guidance. | [Release](docs/releases/release-1.4.0.md) · [Examples](docs/snapref-mix.md) |
| **1.3.0** | Blend initial noise with a variation seed in both samplers. | [Usage and compatibility](docs/releases/release-1.3.0.md) |
| **1.2.9 Hangeul** | Add checked BF16 projection and SiTU kernels for MOSS Image on NVIDIA SM120. | [Compatibility and validation](docs/releases/release-1.2.9.md) |
| **1.2.8 Hangeul** | Accelerate mixed-rank Anima token LoRAs, reuse large regional masks and restore legacy SnapRef controls. | [Compatibility and measurements](docs/releases/release-1.2.8.md) |
| **1.2.7 Hangeul** | Keep verified two-row Boost when Anima Cosmos CFG sharing fails and reuse text K/V with supported LoRAs. | [Console counters, timings and checks](docs/releases/release-1.2.7.md) |
| **1.2.6 Hangeul** | Share matching Anima Cosmos CFG inputs with Comfy Kitchen INT8 attention and support compatible INT8 ConvRot models. | [Loader settings, timings and validation](docs/releases/release-1.2.6.md) |
| **1.2.5 Hangeul** | Report Anima Boost kernel counts and explain when Cosmos skips CFG sharing in one console line per sampler call. | [Console guide and validation](docs/releases/release-1.2.5.md) |
| **1.2.4 Hangeul** | Share matching Anima Cosmos CFG inputs with dynamic VRAM and standard LoRAs, even when the text cache cannot fit. | [Coloring timings and validation](docs/releases/release-1.2.4.md) |
| **1.2.3 Hangeul** | Speed up Anima on NVIDIA Ada with BF16 feed-forward kernels, dynamic VRAM LoRA support and short-prompt attention. | [Turbo timings and validation](docs/releases/release-1.2.3.md) |
| **1.2.2 Hangeul** | Add Anima Cosmos Reference for KSampler and RS sampling, share identical CFG work and optimize image references. | [Release notes and timings](docs/releases/release-1.2.2.md) |
| **1.2.1 Hangeul** | Move RS Workspace to the canvas context menu so the launcher no longer covers the bottom-right controls. | [Release notes](docs/releases/release-1.2.1.md) |
| **1.2.0 Hangeul** | Add RS Universal Compression Streaming, lossless diffusion, text encoder and VAE packing, native integer loaders and example workflows. | [Release notes](docs/releases/release-1.2.0.md) |
| **1.1.33 Hangeul** | Keep Anima Boost active with supported ComfyUI attention selectors. Add opt-in regional Kitchen INT8 and late SOL with 13 paired examples. | [Release notes](docs/releases/release-1.1.33.md) |
| **1.1.32 Hangeul** | Enable Model Boost for compatible MOSS FITQ blocks and add checked MiniMax H3 modulation. Include four-model FITQ benchmarks and workflows. | [Release notes](docs/releases/release-1.1.32.md) |
| **1.1.31 Hangeul** | Add Universal Model Boost, portable regional caching and SnapRef v3 for Anima. | [Release notes](docs/releases/release-1.1.31.md) |
| **1.1.30 Hangeul** | Add SnapRef v2s PRE1 shared style and Mix for Anima 2B and 2.9B. | [Release notes](docs/releases/release-1.1.30.md) |
| **1.1.29 Hangeul** | Import images from a local folder as personal 3D scene presets with SAM 3D Body. | [Release notes](docs/releases/release-1.1.29.md) |
| **1.1.28 Hangeul** | Add 800 G/S scene presets and random 3D pose and camera selection. | [Release notes](docs/releases/release-1.1.28.md) |
| **1.1.27 Hangeul** | Speed up large Krea 2 FP16 regional masks in regular and progressive sampling. | [Release notes and benchmarks](docs/releases/release-1.1.27.md) |
| **1.1.26 Hangeul** | Keep thin character masks through progressive downsampling. | [Release notes](docs/releases/release-1.1.26.md) |
| **1.1.25 Hangeul** | Add Krea 2 Model Boost and load bundled CUDA kernels on 64-bit Windows. | [Release notes and benchmarks](docs/releases/release-1.1.25.md) |
| **1.1.24 Hangeul** | Speed up MOSS Image INT8 ConvRot in regular and progressive RS regional sampling on Ada and Blackwell. | [Release notes and benchmarks](docs/releases/release-1.1.24.md) |
| **1.1.23 Hangeul** | Bundle faster Blackwell Anima attention and projection kernels for Model Boost. | [Release notes and benchmark](docs/releases/release-1.1.23.md) |
| **1.1.22 Hangeul** | Include Model Boost for Anima and MOSS, and restore detailer close-up img2img. | [Release notes and benchmark](docs/releases/release-1.1.22.md) |
| **1.1.21 Hangeul** | Add optional Token mode for character LoRAs and numbered SnapRef Moss PRE1 image references. | [Release notes](docs/releases/release-1.1.21.md) |
| **1.1.20 Hangeul** | Keep 2D fallback boxes editable while the 3D pose preview is unavailable. | [Release notes](docs/releases/release-1.1.20.md) |
| **1.1.19 Hangeul** | Fix 2D fallback box dragging and live coordinate previews in the all-in-one workflow. | [Release notes](docs/releases/release-1.1.19.md) |
| **1.1.18 Hangeul** | Use RS Workspace and its mask and 3D pose editors in five languages. Drawing the first mask stroke now refreshes the Generate button. | [Release notes](docs/releases/release-1.1.18.md) |
| **1.1.17 Hangeul** | Add regional Korean lettering for Anima 2B and download the beta pack on first use. | [Release notes](docs/releases/release-1.1.17.md) |
| **1.1.16 Hangeul** | Restrict local file readers to their configured directories and verify the PixAI loader configuration. | [Release notes](docs/releases/release-1.1.16.md) |
| **1.1.15 Hangeul** | Correct 3D pose and image reference guidance for Krea2 and MOSS in the sampler and RS Workspace. | [Release notes](docs/releases/release-1.1.15.md) |
| **1.1.14 Hangeul** | Add Anima LLLite pose presets, SnapRef v2a, 2.9B support for Reference Frame v2, and Role Ref KV v2/v3. | [Release notes](docs/releases/release-1.1.14.md) |
| **1.1.13 Hangeul** | Choose adult, teen or child body proportions per person in the 3D pose editor. | [Release notes](docs/releases/release-1.1.13.md) |
| **1.1.12 Hangeul** | Use one camera node for reference poses, trained camera views and camera prompts. Older nodes remain loadable under Legacy. | [Release notes](docs/releases/release-1.1.12.md) |
| **1.1.11 Hangeul** | Load the Anima camera and multi-character merge from Hugging Face on first use. | [Release notes](docs/releases/release-1.1.11.md) |
| **1.1.10 Hangeul** | Automatically load RS-CAMERA-CONTROL-v3 on Anima 2B. | [Release notes](docs/releases/release-1.1.10.md) |
| **1.1.9 Hangeul** | Apply the NAI camera's prompt processing when finalizing mixed RS/NovelAI workflows. | [Release notes](docs/releases/release-1.1.9.md) |
| **1.1.8 Hangeul** | Filter conflicting viewpoint cues and add visible subject details for Anima 2B and MOSS-Image. | [Release notes](docs/releases/release-1.1.8.md) |
| **1.1.7 Hangeul** | Add a 3D Orbit editor and select the correct camera LoRA for Anima 2B and MOSS-Image automatically. | [Release notes and guide](docs/releases/release-1.1.7.md) |
| **1.1.6 Hangeul** | Use RS-CAMERA-CONTROL-v2 in the Anima camera node and add the selected view's left/right tag automatically. | [Release notes](docs/releases/release-1.1.6.md) |
| **1.1.5 Hangeul** | Automatically filter face and gaze tags in rear and rear-diagonal views on the Anima camera node. | [Release notes](docs/releases/release-1.1.5.md) |
| **1.1.4 Hangeul** | Anima 2B camera-view LoRA with 42 trained views, left/right presets, and automatic Hugging Face download. | [Release notes](docs/releases/release-1.1.4.md) |
| **1.1.3 Hangeul** | Prompt autocomplete in RS Workspace and graph widgets, reuse enabled external providers, and optional local tag dictionaries. | [Release notes](docs/releases/release-1.1.3.md) |
| **1.1.2 Hangeul** | Fix RS Workspace snapshots of reactive workflow data: generation and model-setting persistence no longer rely on native structuredClone. | [Release notes](docs/releases/release-1.1.2.md) |
| **1.1.1 Hangeul** | 3D pose guidance inside the building pipe: automatic Anima 2B/Krea2/MOSS routing, no extra pose MODEL/VAE wiring, and app graph migration. | [Release notes](docs/releases/release-1.1.1.md) · [Validation](docs/validation/pose3d-building-pipe-validation.md) |
| **1.1.0 Hangeul** | Experimental RS Workspace app with model-aware routing, existing editors, wildcard prompts and saved workflow recovery. | [Release notes](docs/releases/release-1.1.0.md) · [App guide](docs/app-workspace.md) · [한국어](docs/app-workspace.ko.md) |
| **1.0.11 Hangeul** | Drop an image to estimate an editable 3D pose, preserve source crops, and select/randomize poses from a local library. | [Release notes](docs/releases/release-1.0.11.md) · [Usage](docs/pose3d.md) |
| **1.0.10 Hangeul** | Reissue corrected pose PNGs and older-core MOSS error guidance to Registry; align runtime and package versions. | [Release notes](docs/releases/release-1.0.10.md) |
| **1.0.9 Hangeul** | Experimental Krea 2 Turbo/MOSS trained 3D pose adapters, automatic MOSS native layout and Genshin workflow PNGs. | [Release notes](docs/releases/release-1.0.9.md) · [한국어 가이드](docs/pose3d-krea-moss-guide.ko.md) |
| **1.0.8 Hangeul** | Avoid algebraically cancelled Anima reference predictions while preserving independent character regions; guarded by exact guidance and CFG compatibility checks. | [Release notes](docs/releases/release-1.0.8.md) · [Validation and limitations](docs/validation/anima-reference-prediction-optimization.md) |
| **1.0.7 Hangeul** | Experimental skinned 3D pose/mask editor and native Anima 2B LLLite integration; selectable cached reference v2, Role K/V and pilot 2.9B adapters. | [Release notes](docs/releases/release-1.0.7.md) |
| **1.0.6 Hangeul** | Separate progressive resolution sampler: Lanczos expansion, start scale 0.5–1.0, existing character pipes and metadata. | [Release notes](docs/releases/release-1.0.6.md) |
| **1.0.5 Hangeul** | Shared RS/NAI contexts, interactive camera captions and order-independent building pipes; position editing through camera nodes. | [Release notes](docs/releases/release-1.0.5.md) |
| **1.0.4 Hangeul** | Compatibility improvements for some quantized models. | [Release notes](docs/releases/release-1.0.4.md) |
| **1.0.3 Hangeul** | MOSS native mask-to-box conversion and localized panel/tooltips. Main also adds Simplified/Traditional Chinese UI and READMEs. | [Release notes](docs/releases/release-1.0.3.md) |
| **1.0.2 Hangeul** | MOSS INT8/FP8 partial Q/K/V LoRA fix; static regional adapter compatibility and diagnostics. | [Release notes](docs/releases/release-1.0.2.md) · [Formats and validation](docs/adapter-formats.md) |
| **1.0.1 Hangeul** | Colored OpenPose PNG input for editable person masks. | [PNG fix and validation](docs/validation/openpose-png-validation.md) |
| **1.0.0 Hangeul** | OpenPose-derived masks, optional body-part name guidance and overlap separation controls. | [Release notes](docs/releases/release-1.0.0.md) |
| **0.2.6 Bieup / 비읍** | Krea 2 FP8 / MOSS INT8 character-LoRA `weight_scale` fix and tuned examples. | [Release notes](docs/releases/release-0.2.6.md) · [Generation matrix](docs/validation/character-lora-matrix-20261021.md) |
| **0.2.5 Mieum / 미음** | Experimental per-character image references; supported but not recommended. | [Release notes](docs/releases/release-0.2.5.md) · [Report assets](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/tag/v0.2.5) |
| **0.2.4 Rieul / 리을** | Numbered mask drawing, external masks and shared placement editor. | [Release notes](docs/releases/release-0.2.4.md) |
| **0.2.3 Digeut / 디귿** | Normal/Precision LoRA execution modes and localized contextual help. | [Release notes](docs/releases/release-0.2.3.md) |
| **0.2.2 Nieun / 니은** | Native FLUX.1/2/3 regional generation, detailing and variant-specific examples. | [Release notes](docs/releases/release-0.2.2.md) |
| **0.2.1 Giyeok Fix / 기역 픽스** | Shared STRING input for character/text rows and workflow migration. | [Release notes](docs/releases/release-0.2.1.md) |
| **0.2.0 Giyeok / 기역** | Separate Prompt, LoRA, Position and Finalize nodes. | [Release notes](docs/releases/release-0.2.0.md) |
| **0.1.7 Zeta Fix** | Anima character-LoRA application with dynamic VRAM. | [Release notes](docs/releases/release-0.1.7.md) |
| **0.1.6 Zeta** | Per-character LoRAs in generation and detailing. | [Release notes](docs/releases/release-0.1.6.md) |
| **0.1.5 Epsilon** | Mixed point/box layouts, literal text regions and model presets. | [Release notes](docs/releases/release-0.1.5.md) |
| **0.1.4 Delta** | MOSS-Image SFT 8-step LoRA workflows and generation comparisons. | [Release notes](docs/releases/release-0.1.4.md) |
| **0.1.3 Gamma** | SDXL on older cores and experimental, unstable SD1.5 generation. | [Release notes](docs/releases/release-0.1.3.md) |
| **0.1.2 Beta** | Local detailing, sampler inventory, SDXL, Krea 2 and MOSS generation. | [Release notes](docs/releases/release-0.1.2.md) |

This is an index of the repository's detailed release records. Versions without a
separate note are available in GitHub Releases. Current feature guides and other
validation reports are collected in the [documentation index](docs/README.md).
