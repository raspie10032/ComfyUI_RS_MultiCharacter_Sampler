# RS MultiCharacter Sampler 1.1.22 Hangeul

## 모델 부스트

블랙웰용 FlashAttention 2 커널 패치 글을 보고, RS에도 출력 비트를 유지하는 가속 경로를 만들어 Anima와 MOSS에 적용했습니다. 실험의 계기를 만들어주신 원글 작성자께 감사드립니다.

https://arca.live/b/hypernetworks/190995511

**RS Workspace → 생성 설정 → 모델 부스트**를 켜세요. 노드 그래프에서는 **RS MultiCharacter Sampler** 또는 **RS Progressive Sampler**의 `anima_boost`를 켭니다. 스위치는 기본 꺼짐이며 연결한 모델에 따라 가속 경로를 선택합니다. 실행된 연산이나 기본 경로로 돌아간 사유는 `generation_info`에 표시됩니다.

기존 별도 실험판을 설치했다면 해당 폴더를 `custom_nodes` 바깥으로 옮긴 뒤 정식판만 설치해 ComfyUI를 재시작하세요. 두 설치본은 같은 노드 ID와 위젯 입력 이름을 사용하며, 저장한 워크플로는 정식판으로 열 수 있습니다.

### 최소 실행 조건

| 항목 | 필요한 환경 |
| --- | --- |
| 기본 | RS **1.1.22**, **Python 3.11 이상**, 해당 모델을 기본으로 로드할 수 있는 ComfyUI. 부스트는 **ComfyUI 0.46.0**을 사용 기준으로 안내합니다. |
| Anima | **Linux**, CUDA용 PyTorch와 정상 작동하는 NVIDIA 드라이버, **SM 8.6·8.9·12.0** GPU, 호환 **BF16 Anima**. AdaLN 커널 기준 폭 2048, 블록 28·40·52개가 대상입니다. |
| MOSS | 하드웨어 BF16을 지원하는 NVIDIA CUDA **SM 8.0 이상**, ComfyUI의 **PyTorch SDPA**, **RS 영역별 배치**. MOSS Image Base INT8 ConvRot에서 검증했습니다. |
| 실측 구성 | RTX **4070 Ti SUPER**·**5060 Ti**(각 16 GB), Linux, ComfyUI **0.46.0**, PyTorch **2.14.0+cu130**, NVIDIA **620.70.06**. |

Anima의 SM 8.6(RTX 30) 커널은 빌드까지 확인했습니다. RTX 20과 번들에 없는 Anima GPU 아키텍처는 기본 경로를 씁니다. **16 GB는 실측 환경**이며 필요한 VRAM은 모델·해상도·오프로딩 설정에 따라 달라집니다. Anima 커널을 패키지에 포함해 기존 CUDA ComfyUI 환경에서 스위치만 켜면 됩니다. 별도 Triton, CUDA Toolkit, 시작 플래그는 필요 없습니다.

### 실제로 바뀐 연산

- **Anima:** AdaLN과 앞 단계의 잔차 갱신을 한 커널로 묶습니다. 지역 셀프 어텐션은 영역별 바이어스를 압축해 전용 타일 커널로 계산하고, RTX 4070 Ti SUPER의 일부 형태에서는 다음 K·V 타일을 비동기로 가져옵니다. 한 생성 안에서 컨텍스트·CFG 행·투영 가중치가 일치하면 텍스트 K·V를 재사용합니다. 지역 어텐션은 SM 8.6·8.9에서 **3,072–6,144**, SM 12.0에서 **2,204–6,144** 이미지 토큰에 시도하고, 해당 형태의 첫 출력을 PyTorch 메모리 효율 SDPA와 비트 비교합니다.
- **Token LoRA:** 호환 Anima 2B의 이미지 Q/K/V·출력·FFN 투영과 캡션 점수에도 별도 가속 경로가 있습니다. 투영에는 **3,072–4,608 이미지 토큰**, 16의 배수, 양성 CFG 행 하나, 레이어당 rank 32 가산 LoRA 최대 두 개 등 추가 조건이 있습니다. 아래 192장 비교에는 LoRA를 사용하지 않았습니다.
- **MOSS:** 반복되는 마스크 행을 영역마다 한 번 만들고 확장 뷰를 기존 PyTorch SDPA에 넘깁니다. 같은 형태의 첫 출력을 연속 메모리 마스크의 출력과 비교합니다. RS Workspace에서 **RS 영역별 배치 사용**을 켜세요.
- **기본 경로:** 실행 환경, 텐서 형태 또는 비트 검사가 맞지 않으면 해당 연산은 기존 경로를 선택합니다. 활성 참조·포즈 제어, 동적 모델의 Precision LoRA 등 일부 조합은 가속을 제한합니다. 프로그레시브는 단계마다 해상도가 달라 어느 단계에서 커널이 실행됐는지 생성 정보에서 확인할 수 있습니다.
- **일반 KSampler와 디테일러:** `Load Diffusion Model → RS Anima Boost → KSampler`의 MODEL 연결과 디테일러의 독립 스위치는 AdaLN·잔차와 조건이 맞는 텍스트 K·V 재사용에 적용됩니다. **클로즈업 i2i**는 얼굴 중심으로 크롭을 다시 그려 `close_up`으로 내보냅니다.

### 192장 실생성

GPU별 독립 ComfyUI 인스턴스에서 한 이미지당 GPU 한 장을 사용했습니다. **6모델 × 2GPU × 4모드 × 4프롬프트·시드 세트**입니다. 동일 모델과 샘플러에서 프롬프트·시드를 고정하고 부스트만 바꿨습니다. 첫 세트는 예열과 출력 확인에 사용했고, 표의 속도는 나머지 세 실행의 중앙값입니다.

Anima는 **1024×1024, Euler·Simple, 16스텝, CFG 4**이며 Turbo는 **8스텝, CFG 1**입니다. MOSS는 **1536×1024, Euler·Simple, 8스텝, CFG 3.5**입니다. 번호별 박스 두 개를 겹쳤고, LoRA·참조·포즈·디테일러를 사용하지 않았습니다.

`it/s`는 전체 스텝 수를 GPU 동기화를 포함한 Euler 루프 시간 합계로 나눈 값입니다. **PNG 시간**은 RS 샘플러에 들어간 시점부터 VAE 디코딩과 이미지 저장 완료까지이며, 그 전에 실행한 모델 로더의 시간은 계측 범위 밖입니다. 각 칸은 **샘플링 속도 · PNG 저장 시간**입니다.

| GPU | 모델 | 일반 | 일반 + 부스트 | 프로그레시브 | 프로그레시브 + 부스트 |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 4070 Ti SUPER | Anima Base 1.0 | 2.40 it/s · 7.01초 | 3.15 it/s · 5.44초 | 3.28 it/s · 5.24초 | **3.89 it/s · 4.46초** |
| RTX 4070 Ti SUPER | Anima Aesthetic 1.1 | 2.40 it/s · 7.01초 | 3.14 it/s · 5.45초 | 3.27 it/s · 5.25초 | **3.88 it/s · 4.49초** |
| RTX 4070 Ti SUPER | Anima 2.9B | 1.69 it/s · 9.85초 | 2.18 it/s · 7.71초 | 2.30 it/s · 7.33초 | **2.68 it/s · 6.33초** |
| RTX 4070 Ti SUPER | Anima 3.8B | 1.30 it/s · 12.70초 | 1.67 it/s · 9.92초 | 1.77 it/s · 9.42초 | **2.07 it/s · 8.12초** |
| RTX 4070 Ti SUPER | Anima Turbo v1.2 | 4.76 it/s · 2.05초 | 6.02 it/s · 1.70초 | 6.15 it/s · 1.68초 | **7.25 it/s · 1.47초** |
| RTX 4070 Ti SUPER | MOSS Image Base INT8 ConvRot | 1.05 it/s · 8.75초 | 1.09 it/s · 8.49초 | 1.41 it/s · 6.85초 | **1.42 it/s · 6.80초** |
| RTX 5060 Ti | Anima Base 1.0 | 0.75 it/s · 21.71초 | 0.87 it/s · 18.93초 | 1.08 it/s · 15.43초 | **1.18 it/s · 14.06초** |
| RTX 5060 Ti | Anima Aesthetic 1.1 | 0.77 it/s · 21.40초 | 0.87 it/s · 18.95초 | 1.05 it/s · 15.77초 | **1.17 it/s · 14.17초** |
| RTX 5060 Ti | Anima 2.9B | 0.54 it/s · 30.43초 | 0.60 it/s · 27.12초 | 0.74 it/s · 22.24초 | **0.80 it/s · 20.43초** |
| RTX 5060 Ti | Anima 3.8B | 0.41 it/s · 39.37초 | 0.46 it/s · 35.02초 | 0.57 it/s · 28.78초 | **0.61 it/s · 26.58초** |
| RTX 5060 Ti | Anima Turbo v1.2 | 1.48 it/s · 5.95초 | 1.67 it/s · 5.33초 | 1.96 it/s · 4.60초 | **2.16 it/s · 4.25초** |
| RTX 5060 Ti | MOSS Image Base INT8 ConvRot | 0.43 it/s · 20.67초 | 0.46 it/s · 19.55초 | 0.60 it/s · 15.33초 | **0.63 it/s · 14.79초** |

부스트 ON/OFF **96/96쌍**에서 최종 latent, VAE 출력, 저장된 PNG RGB의 SHA-256이 모두 일치했습니다. 일반과 프로그레시브는 스텝별 해상도와 노이즈가 달라 두 방식 사이의 RGB 일치는 **0/48쌍**이었습니다. RTX 5060 Ti의 K·V 비동기 복사는 이 표와 배포판의 범위 밖인 후속 실험입니다.

[벤치마크 집계 CSV](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.22/model-boost-comparisons.csv) · [쌍별 결과 CSV](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.22/model-boost-paired-runs.csv) · [단계별 결과 CSV](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.22/model-boost-stages.csv)

## English

**Model Boost** is part of the regular RS package. Enable it in **RS Workspace → Settings**, or toggle `anima_boost` on the regular or progressive RS sampler. The switch defaults to off and routes by the connected model family. The sampling report lists the kernels that ran or the reason for using standard sampling.

**Anima minimum:** Linux, working CUDA PyTorch and NVIDIA driver, a GPU with a bundled kernel (SM 8.6, 8.9 or 12.0), and a compatible BF16 Anima checkpoint. Use ComfyUI 0.46.0 as the baseline. The RTX 4070 Ti SUPER and RTX 5060 Ti were tested on physical hardware. SM 8.6 is build-tested. Anima Boost falls back to standard sampling on RTX 20. The package includes precompiled kernels, so the runtime requires no separate Triton or CUDA Toolkit installation.

**MOSS minimum:** NVIDIA CUDA with hardware BF16 (SM 8.0 or higher), ComfyUI PyTorch SDPA and RS regional layout. MOSS Image Base INT8 ConvRot was measured. Match the regular or progressive sampler and compare the Boost switch alone when testing exactness.

**Migration:** move the standalone experimental edition outside `custom_nodes`, install the regular RS package, restart ComfyUI, and reload the browser. Existing workflows use the same node IDs. The `RS Anima Boost` MODEL node remains available for standard KSampler workflows, and the detailer includes its separate Boost toggle and restored close-up img2img output.
