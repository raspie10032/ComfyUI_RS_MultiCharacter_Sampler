# RS MultiCharacter Sampler 1.1.33 Hangeul · Anima attention

[13 workflow pairs · 워크플로 13쌍](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.33/RS-Anima-Attention-Workflows-v1.1.33.zip) · [Measurements · 검증 기록](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.33/Anima-Attention-Results-v1.1.33.json)

## 한국어

**Anima에서 ComfyUI 내장 노드로 Kitchen INT8이나 SOL을 선택해도 RS 모델 부스트가 함께 작동합니다.** 이전 버전에서는 내장 선택 노드를 연결하면 블록 가속을 건너뛰었습니다. 이제 지원하는 내장 선택 노드를 확인하면 어텐션은 ComfyUI에 맡기고 RS가 주변 정규화와 잔차 연산을 가속합니다. 인식하지 못한 패치가 있으면 기존 블록을 사용합니다. 업데이트만으로 어텐션 설정이 바뀌지는 않습니다.

1. RS를 업데이트하고 ComfyUI를 재시작하세요. 예제에는 [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ), [Spectrum Apply Anima](https://github.com/Nif00/ComfyUI-Spectrum-Anima/tree/7f277574575d9a481b8c86f94f5be976dc3cab51), [Anima FITQ](https://huggingface.co/IHaBiS/Anima-FITQ), 텍스트 인코더와 VAE가 필요합니다. 모델 가중치는 별도로 준비하세요.
2. 일반 KSampler에서는 ZIP의 `native/kitchen-FSB.json` 또는 `native/sol-FSB.json`을 여세요. 두 예제는 ComfyUI의 내장 선택 노드를 사용합니다. 선택 노드가 없는 환경에서는 `workflows/general-FSB.json`으로 시작하세요.
3. 5슬롯은 `workflows/regions5-FSB.json`이 기본입니다. 공간 INT8이나 후반 SOL을 시험할 때만 `configs/loras/`의 해당 `rs-anima-28-regional-*.safetensors` 파일을 `ComfyUI/models/loras/`로 복사하고 `configs/regions5-int8-FSB.json` 또는 `configs/regions5-sol-FSB.json`을 여세요. 두 설정 파일에는 어텐션 설정만 담겨 있습니다. 5슬롯용 파일을 일반 KSampler에 넣으면 적용 범위가 달라질 수 있습니다.
4. 같은 이름의 `-FS.json`은 부스트를 끈 비교용입니다. 두 파일에 같은 시드를 넣고 비교하세요. 어텐션이나 Spectrum 설정을 바꾸면 결과가 달라질 수 있습니다. ZIP 안의 `README.ko.md`에서 모델 경로와 각 예제의 설정값을 확인할 수 있습니다.

5슬롯 INT8은 영역 마스크를 유지합니다. 분리 강도가 모두 0이면 기존 마스크의 한 값을 모든 위치에서 참조하도록 최적화합니다. 샘플링 작업마다 메모리 배치별 첫 호출을 기존 INT8 결과와 바이트 단위로 비교합니다. 검사 결과가 다르거나 최적화가 지원되지 않는 메모리 배치에서는 기존 INT8 마스크를 사용합니다. 후반 SOL은 일반 분리와 배타적 분리 강도가 모두 0인 구간에서만 동작합니다. 두 설정 모두 텍스트 교차 어텐션은 RS가 처리합니다.

## English

**Anima Model Boost can now run alongside supported ComfyUI Kitchen INT8 and SOL selectors.** Previously a selected attention override could disable block acceleration. RS now leaves these attention calls with ComfyUI while accelerating the surrounding normalization and residual work. Unrecognized overrides keep the original block. Updating RS does not switch the selected attention backend.

Install the three linked dependencies above for the examples, supply the text encoder and VAE, and restart ComfyUI. The ZIP includes English and Korean guides, 26 UI graphs, their API equivalents and eight configuration files. No model weights are included. Open `native/kitchen-FSB.json` or `native/sol-FSB.json` for KSampler. The default five-slot graph is `workflows/regions5-FSB.json`. Compare an FS graph with its FSB partner at the same seed. Changing attention or Spectrum settings can change the image.

For regional sampling, copy the matching `rs-anima-28-regional-*.safetensors` file from `configs/loras/` into `ComfyUI/models/loras/`, then open the corresponding `configs/regions5-*-FSB.json`. Use these two files only with the regional graphs. INT8 keeps the regional mask. For zero bias, Boost tests a broadcast view against the standard INT8 output byte for byte on the first call per layout and job. Unsupported layouts or mismatches keep the standard mask. Late SOL runs only when both separation biases are inactive. RS retains text cross-attention.

## Requirements · 적용 범위

- Regional presets require a compatible ComfyUI and comfy-kitchen build, CUDA BF16 inference, 4,096 image tokens, 16 heads of width 128 and attention batch 1 or 2. Use plain regional sampling without pose, reference images, token LoRAs or other attention overrides. The five prompts specify regions and do not guarantee five faces.
- 영역 설정은 호환되는 ComfyUI 및 comfy-kitchen, CUDA BF16 추론, 4,096개 이미지 토큰, 16개 헤드, 헤드 차원 128, 어텐션 배치 1 또는 2에서 동작합니다. 예제처럼 포즈·참조 이미지·토큰 LoRA·별도 어텐션 패치 없이 사용하세요. 5슬롯은 입력 영역 수이며 생성된 얼굴 수는 달라질 수 있습니다.

## Sampling benchmarks · 샘플링 실측

RTX 4070 Ti SUPER 16 GB · ComfyUI 0.46.0 · PyTorch 2.14.0+cu130 · comfy-kitchen 0.2.41 · [FITQ 48b1eef](https://github.com/IHaBiS02/ComfyUI-FITQ/tree/48b1eef5985e3b29bc6d817f3e2ada1b14398109) · Dynamic VRAM · Anima Aesthetic v1.1 FITQ Balanced LDLQ · Spectrum defaults · 1024 × 1024 · batch 1 · Euler/simple · 24 steps · CFG 4.

| Same attention setting · 동일 어텐션 | Boost off | Boost on | Time saved | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| KSampler · Kitchen INT8 | 4.021 s | 3.739 s | 7.01% | 4/4 |
| KSampler · SOL τ 1.0 | 3.924 s | 3.620 s | 7.74% | 4/4 |
| RS 5 · regional Kitchen INT8 | 5.166 s | 4.534 s | 12.23% | 4/4 |
| RS 5 · late SOL τ 1.0 | 4.976 s | 4.077 s | 18.08% | 4/4 |

각 행은 같은 어텐션에서 **RS 모델 부스트 전체**를 끄고 켠 결과입니다. 예열 후 시드 734029~734032에서 실행 순서를 번갈아 바꾸고 두 조건의 중앙값으로 단축률을 계산했습니다. 스텝별 텐서 기록을 포함하며 모델 로딩, 텍스트 인코딩, VAE 디코딩은 제외했습니다. 5슬롯 INT8에서 마스크 최적화만의 효과는 이 표에서 분리할 수 없습니다.

Each row compares the whole RS Model Boost at a fixed attention setting. The time saved is computed from unrounded medians over four seeds (734029–734032), with counterbalanced order after warm-up. Sampling includes step tracing and excludes loading, prompt encoding and VAE decoding. The regional INT8 row measures the combined effect of Boost features, including mask handling.

## Output checks · 출력 검증

주요 4개 설정의 16쌍과 나머지 9개 예제의 단일 시드 검사까지 총 25쌍에서 스텝별 `x0`·`x` 텐서 1,200쌍, 최종 잠재값, 디코딩한 RGB 실수값과 8비트 픽셀의 SHA-256이 각각 일치했습니다. 서로 다른 어텐션 사이의 일치나 다른 실행 환경에서의 재현성은 보장하지 않습니다.

Across 16 pairs in the table and nine single-seed smoke checks, hashes matched for 1,200 step tensors and all 25 pairs of final latents, decoded RGB tensors and 8-bit pixels. These checks compare Boost off and on within each setting on the tested system. The attached JSON includes the timings, hashes and separate warm-up counters.
