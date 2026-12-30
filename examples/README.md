# Workflows / 워크플로 모음

[Start with two characters in Anima](modular/two-characters-anima.json) · [한국어 사용법](../README.ko.md) · [Setup and model requirements](../README.md#start-with-a-workflow)

Save the JSON file using **Download raw file** on GitHub, then open it on the ComfyUI canvas. Choose your installed model, encoder and VAE before queuing. Files ending in `-api.json` are prompts for API clients. The OpenPose folder also contains pose data.

처음이라면 [Anima 2인 예제](modular/two-characters-anima.json)를 내려받아 ComfyUI 캔버스에 놓으세요. 모델·인코더·VAE를 설치한 파일로 바꾸고 두 인물의 프롬프트와 위치를 조절하세요. `-api.json`은 API 요청용입니다.

## Choose a model / 모델별 예제

| Model | Workflow | Notes |
| --- | --- | --- |
| Anima | [Modular](modular/two-characters-anima.json) · [Legacy](basic/two-characters-anima.json) | Start with the separate Prompt, Position and Finalize nodes. The legacy graph uses the combined Prompts node. |
| SDXL / Illustrious | [Two characters](basic/two-characters-sdxl.json) · [LoRAs](character-lora/illustrious.json) | Choose your checkpoint in Load Checkpoint. |
| FLUX | [Dev, Schnell, Klein and FLUX 3](flux/) | Match the workflow to the [model variant](../docs/validation/flux-validation.md). |
| Krea 2 | [Turbo](basic/two-characters-krea2.json) · [LoRAs](character-lora/krea2.json) | [Model settings](../docs/model-presets.md) |
| MOSS | [Base workflow](basic/two-characters-moss.json) · [8-step](moss-8step/) | The short workflows require the [acceleration LoRA](../docs/moss-8step.md). |
| SD1.5 | [Two characters](basic/two-characters-sd15.json) | [Experimental results and limitations](../docs/validation/sd15-validation.md) |

## Choose a task / 기능별 예제

| Task | Workflows and inputs |
| --- | --- |
| Character LoRA | [Anima](zeta/two-character-loras-anima.json) · [Illustrious and Krea 2](character-lora/README.md) |
| Placement | [Points and boxes](epsilon/README.md) · [Two people and an object](epsilon/objects/README.md) · [Custom masks and input PNGs](character-masks/README.md) |
| Pose | [OpenPose input](openpose/README.md) · [3D pose workflows](pose3d/README.md) |
| Camera | [Anima camera control](camera/anima-camera-control.json) |
| References | [Color a page with Anima Cosmos](cosmos/anima-cosmos-regional.json) · [Setup](../docs/anima-cosmos.md) |
| Detailing | [Anima generation and local detailer](detailer/two-characters-detailer-anima.json) · [Detector file checks](../docs/architecture.md#detector-file-checks) |
| Progressive resolution | [Anima](progressive/two-characters-anima.json) · [Stage settings](../docs/progressive-resolution.md) |
| Inference speed and memory | [KSampler with Universal Boost](boost/) · [Compression and streaming](compression/) |

## Original PNGs and measurements / 원본 PNG와 측정값

[Download the v1.5.3 experiment archive](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.5.3/RS-MultiCharacter-v1.5.3-experiments.zip) · [Reports and checksums](../docs/README.md#validation-reports)

The editable graphs and API prompts embedded in nine PNGs are available here as JSON. The archive keeps the PNGs, comparison grids, measurements and the original reports. You can run the workflows without downloading the archive.
