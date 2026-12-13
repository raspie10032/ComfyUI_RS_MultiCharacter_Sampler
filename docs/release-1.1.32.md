# RS MultiCharacter Sampler 1.1.32 Hangeul · FITQ and Model Boost

[Workflows · 워크플로 7종](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.32/Nahida-Workflows.zip) · [Offline gallery and measurements · 원본 비교와 측정 기록](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.32/Nahida-Gallery.zip)

## 한국어

일반 KSampler에서 MOSS Image Base의 호환 FITQ 블록에도 모델 부스트를 적용합니다. FITQ가 양자화된 선형 연산을 계속 처리하며, 조건이 맞으면 RS가 어텐션을 최적화하고 FITQ의 잔차 융합을 호출합니다. MiniMax H3 Image의 변조와 게이트 연산을 위한 선택적 Triton 커널도 추가했습니다. 지원 조건을 벗어나거나 초기 비트 비교에 실패한 연산은 기본 경로로 처리합니다. Anima와 Krea 2는 기존 부스트와 FITQ를 함께 시험했습니다.

1. RS를 업데이트하세요. FITQ 모델을 쓰려면 [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ)와 모델 파일을 별도로 설치하고 ComfyUI를 재시작하세요. 모델 로더의 `weight_dtype`은 `default`로 둡니다.
2. 일반 생성은 **Load Diffusion Model → RS Universal Model Boost → KSampler** 순으로 MODEL을 연결하세요. RS 멀티캐릭터 샘플러에서는 로더를 바로 연결하고 내부 **Model Boost**를 켜세요.
3. 워크플로 ZIP에서 일반 JSON을 캔버스에 끌어 놓으세요. `-api.json`은 API용입니다. 로컬 폴더에 맞춰 모델·텍스트 인코더·VAE 파일을 다시 선택하세요. 갤러리 ZIP은 압축을 풀고 `index.html`을 열면 원본을 비교할 수 있습니다.

## English

MOSS Image Base with compatible FITQ projections can now use Model Boost in standard KSampler. FITQ retains its quantized linear layers. RS can select optimized attention and request fused residuals from FITQ. The new MiniMax H3 Image kernels use optional Triton for scale/shift and gated residuals. Unsupported operations and failed initial bit checks keep the native path. The existing Anima and Krea 2 paths were also tested with FITQ.

Install [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ) separately for FITQ weights and restart ComfyUI. Leave `weight_dtype` at `default`. Connect **Load Diffusion Model → RS Universal Model Boost → KSampler** or connect the loader directly to RS MultiCharacter Sampler and enable its internal **Model Boost**. Drop the UI JSON onto the canvas and reselect local model, encoder and VAE filenames as needed. Files ending in `-api.json` are for the API. Unzip the gallery and open `index.html` locally. No weights are included.

## FITQ benchmarks · 샘플링 실측

RTX 5060 Ti 16 GB · ComfyUI 0.46.0 · PyTorch 2.14.0+cu130 · [ComfyUI-FITQ 48b1eef](https://github.com/IHaBiS02/ComfyUI-FITQ/tree/48b1eef5985e3b29bc6d817f3e2ada1b14398109) · Dynamic VRAM · 1024×1024 · batch 1 · Euler/simple.

| FITQ checkpoint | Sampler | Steps | Boost off | Boost on | Time saved | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Anima Aesthetic 1.1 · Balanced LDLQ | KSampler | 24 | 16.683 s | 15.698 s | 5.90% | 4/4 |
| Krea 2 Turbo · Compact LDLQ | KSampler | 8 | 12.627 s | 10.846 s | 14.11% | 4/4 |
| MOSS Image Base · Balanced LDLQ | KSampler | 6 | 8.118 s | 7.832 s | 3.53% | 4/4 |
| MiniMax H3 Image · Compact GPTAQ | KSampler | 6 | 3.151 s | 3.153 s | −0.04% | 2/4 |
| MiniMax H3 Image · additional run | KSampler | 6 | 3.137 s | 3.087 s | 1.59% | 10/12 |
| Anima Aesthetic 1.1 | RS × 5 | 6 | 6.758 s | 5.201 s | 23.04% | 4/4 |
| Krea 2 Turbo | RS × 5 | 6 | 12.746 s | 9.547 s | 25.10% | 4/4 |
| MOSS Image Base | RS × 5 | 6 | 10.110 s | 9.577 s | 5.28% | 4/4 |

**측정 범위.** 릴리스 전 테스트 빌드에서 같은 FITQ 파일과 시드로 실행 순서를 교차했습니다. 예열 후 끔과 켬 각각의 중앙값으로 시간 단축률을 계산했습니다. 측정 구간과 스텝이 달라 같은 행 안에서 비교하세요. H3 Image는 차이가 작았습니다. MOSS 예시 이미지는 50스텝으로 생성했고 속도는 6스텝으로 측정했습니다.

**동일성.** 속도 측정 40쌍의 최종 잠재값이 각각 일치했습니다. 나히다 일러스트 7쌍에서는 스텝별 텐서 340개, 최종 잠재값, 디코딩한 RGB 실수값과 PNG 픽셀이 일치했습니다. 양자화 전 모델과의 일치 여부는 시험하지 않았습니다. H3는 재실행 시 VAE가 타일을 묶는 방식에 따라 같은 잠재값에서도 채널당 최대 1/255 차이가 발생했습니다. 5슬롯은 서로 다른 표정을 지정한 입력 수입니다. 실제 얼굴 수는 모델마다 달랐습니다.

**Method.** These pre-release measurements compare Boost off and on with the same FITQ weights and paired seeds. Runs alternated order after warm-up, with CUDA synchronization at both ends. Time saved is 100 × (1 − median on / median off). Compare within each row. Standard runs timed `KSampler.sample` and regional runs timed `comfy.sample.sample`. Initial checkpoint loading, text encoding and VAE decode are excluded. MOSS examples used 50 steps while timings used six. H3 Image gains were small. Video generation and regional H3 sampling remain unverified.

**Output checks.** Final latent hashes matched in all 40 timed pairs. Seven separate Nahida image pairs at seed 734029 matched across 340 per-step tensors, final latents, decoded float RGB and PNG pixels. Quantization fidelity against the original weights was outside this test. H3 VAE tile batching changed decoded RGB by up to 1/255 on a separate replay with identical latents. Five slots describe the input prompts. The number of generated faces varied by model.

Availability depends on the GPU and runtime. MOSS unmasked Flash Attention requires SM 12.0 and compatible PyTorch SDPA. Fused FITQ residuals require supported unmodified t4/t5 layers and a single batch lane. The H3 path requires compatible BF16 blocks and Triton. Existing workflows keep their settings.
