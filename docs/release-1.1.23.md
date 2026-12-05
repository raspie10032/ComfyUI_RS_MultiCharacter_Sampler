# RS MultiCharacter Sampler 1.1.23 Hangeul

블랙웰용 FlashAttention 2 커널 패치 글을 보고 시작한 실험을 Anima의 지역 셀프 어텐션, 텍스트 어텐션, 투영 연산까지 확장했습니다. 실험의 계기를 만들어 주신 원글 작성자께 감사드립니다.

https://arca.live/b/hypernetworks/190995511

RTX 5060 Ti 16 GB **PCIe 4.0 ×4**에서 Base 1.0·Aesthetic 1.1·2.9B·3.8B·Turbo v1.2의 일반·프로그레시브 10개 조합 모두 스텝당 시간이 **20.9–25.5% 단축**됐습니다. 측정한 **30/30쌍**에서 최종 latent·VAE 출력·PNG RGB가 비트 단위로 일치했습니다. Turbo v1.2 일반은 **1.46 → 1.96 it/s**, 스텝당 시간 **25.5% 단축**이었습니다.

## 사용 조건

**RS Workspace → 생성 설정 → 모델 부스트**를 켭니다. 그래프에서는 일반 또는 프로그레시브 RS 샘플러의 `anima_boost`를 켭니다. 기본값은 꺼짐입니다. 커널이 패키지에 포함돼 있으며 지원 환경에서 별도 Triton, CUDA Toolkit, 시작 플래그 없이 실행할 수 있습니다.

새 경로는 **Linux, 정상 동작하는 NVIDIA 드라이버와 CUDA용 PyTorch, SM 12.0 GPU, 호환 BF16 Anima**에서 선택됩니다. ComfyUI **0.46.0 이상**을 기준으로 안내합니다. 실제 검증 환경은 RTX 5060 Ti 16 GB **PCIe 4.0 ×4**, ComfyUI 0.46.0, PyTorch 2.14.0+cu130, NVIDIA 620.70.06입니다.

## 커널과 적용 범위

- **지역 셀프 어텐션**은 SM 12.0에서 K·V 피연산자를 작은 타일로 읽어 스레드별 임시 저장 공간을 줄입니다. 1,849·2,809·4,096 이미지 토큰에서는 새 커널을 우선 사용합니다.
- **Q·K와 FFN 투영**은 Blackwell의 TMA를 사용합니다. Q·K 투영에 RMSNorm과 RoPE를 묶고, FFN 투영에 GELU 또는 게이트를 적용한 잔차 갱신을 묶습니다. 지원하는 지역 샘플링 경로에서 이미지 토큰 1,849·2,809·4,096개와 배치 1·2를 사용합니다.
- **텍스트 어텐션**은 조건에 맞는 BF16 텐서와 PyTorch SDPA 백엔드에서 빈 K·V 타일을 건너뜁니다. 같은 텍스트 조건의 K·V 투영은 한 생성 안에서 재사용합니다.
- **폴백**은 연산별로 적용됩니다. 텐서 형태·가중치·SDPA 조건이 맞지 않거나, 첫 출력의 비트 비교에 실패하거나, 커널을 불러올 수 없으면 기존 연산을 사용합니다. `generation_info`의 `routing_audit.anima_boost`에서 커널별 실행 횟수를 볼 수 있습니다.

지역 셀프 어텐션, Q·K·RoPE, FFN 상향·하향 투영은 측정한 부스트 ON 30회에서 모두 호출됐습니다. 텍스트 Flash 어텐션은 24/30회, 마스크 텍스트 어텐션은 30/30회 실행에서 호출됐습니다. 텍스트 K·V 투영 재사용은 Base 1.0·Aesthetic 1.1·Turbo v1.2에서 기록됐습니다. 세부 호출 횟수는 모델과 입력 크기에 따라 달라집니다. 일반 KSampler와 디테일러의 기존 모델 부스트 사용법은 [1.1.22 가이드](release-1.1.22.md)를 참고하세요.

## 실생성 비교

Base 1.0·Turbo v1.2는 12월 4일, Aesthetic 1.1·2.9B·3.8B는 12월 5일에 같은 v1.1.23 배포 커널로 측정했습니다. 1024×1024 px, Euler·Simple, 두 캐릭터 영역이 겹치는 조건으로 실행했습니다. Turbo v1.2는 8스텝·CFG 1, 나머지는 16스텝·CFG 4입니다. 프로그레시브는 688×688 → 848×848 → 1024×1024 px로 확대했습니다. LoRA·참조·포즈·디테일러는 끈 상태입니다. 모델·모드별 예열 뒤 프롬프트와 시드를 맞춘 부스트 끔/켬 세 쌍의 중앙값입니다. `it/s`는 총 스텝 수를 GPU 동기화를 포함한 Euler 루프 시간 합계로 나눴습니다. PNG 시간은 RS 샘플러 진입부터 SaveImage 완료까지입니다. 스텝당 시간 단축률은 반올림 전 속도에 `1 − (끔 it/s ÷ 켬 it/s)`를 적용했습니다.

| Anima 모델 | 모드 | 부스트 끔 → 켬 (it/s) | 스텝당 시간 단축 (%) | PNG 저장까지 (초) | 비트 일치 |
| --- | --- | ---: | ---: | ---: | ---: |
| Base 1.0 | 일반 | 0.75 → **1.00** | 24.3% | 21.72 → 16.58 | 3/3 |
| Base 1.0 | 프로그레시브 | 1.03 → **1.35** | 23.4% | 16.03 → 12.42 | 3/3 |
| Aesthetic 1.1 | 일반 | 0.77 → **1.02** | 24.5% | 21.37 → 16.28 | 3/3 |
| Aesthetic 1.1 | 프로그레시브 | 1.06 → **1.36** | 22.5% | 15.66 → 12.28 | 3/3 |
| 2.9B | 일반 | 0.53 → **0.70** | 23.2% | 30.45 → 23.49 | 3/3 |
| 2.9B | 프로그레시브 | 0.74 → **0.94** | 20.9% | 22.14 → 17.62 | 3/3 |
| 3.8B | 일반 | 0.41 → **0.54** | 23.1% | 39.35 → 30.41 | 3/3 |
| 3.8B | 프로그레시브 | 0.57 → **0.72** | 21.4% | 28.77 → 22.73 | 3/3 |
| Turbo v1.2 | 일반 | 1.46 → **1.96** | 25.5% | 6.02 → 4.61 | 3/3 |
| Turbo v1.2 | 프로그레시브 | 1.94 → **2.55** | 23.7% | 4.65 → 3.69 | 3/3 |

[5개 모델의 프롬프트·시드·출력 해시 (CSV)](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.23/blackwell-5060ti-five-model-paired-runs.csv) · [12월 4일 공개 측정 원본 (CSV)](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.23/blackwell-5060ti-paired-runs.csv)

## English

Model Boost includes SM 12.0 kernels for Anima regional self-attention, eligible text attention, fused Q/K projection with RMSNorm and RoPE, and fused feed-forward projections. On an **RTX 5060 Ti 16 GB at PCIe 4.0 ×4**, Base 1.0, Aesthetic 1.1, 2.9B, 3.8B and Turbo v1.2 took **20.9–25.5% less time per sampling step** across the ten regular and progressive configurations at 1024×1024 px. Each result is the median of three warmed-up runs per setting, with the same prompts and seeds in each pair. All **30/30 Boost off/on pairs** matched bitwise in the final latent, decoded VAE output and saved PNG RGB. [Per-prompt timings and output hashes](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.23/blackwell-5060ti-five-model-paired-runs.csv)

Enable **Model Boost** in RS Workspace settings or use `anima_boost` on the regular or progressive RS sampler. The bundled Blackwell kernels support compatible BF16 Anima on Linux with CUDA-enabled PyTorch, a working NVIDIA driver and an SM 12.0 GPU. ComfyUI 0.46.0 is the baseline. The kernels run without a separate Triton or CUDA Toolkit install. Each new path checks its first output against its reference implementation and falls back if the check fails.
