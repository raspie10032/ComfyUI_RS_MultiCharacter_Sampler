# RS MultiCharacter Sampler 1.1.23 Hangeul

블랙웰용 FlashAttention 2 커널 패치 글을 보고 시작한 실험을 Anima의 지역 셀프 어텐션, 텍스트 어텐션, 투영 연산까지 확장했습니다. 실험의 계기를 만들어 주신 원글 작성자께 감사드립니다.

https://arca.live/b/hypernetworks/190995511

RTX 5060 Ti 16 GB에서 Anima Turbo v1.2 일반 샘플링이 **1.46 → 1.96 it/s**로 빨라졌습니다. 같은 스텝을 처리하는 데 걸린 시간이 **25.5%** 줄었고, Anima Base 1.0과 Turbo v1.2의 일반·프로그레시브 비교 **12/12쌍**에서 최종 latent, VAE 출력, PNG RGB가 비트 단위로 일치했습니다.

## 사용 조건

**RS Workspace → 생성 설정 → 모델 부스트**를 켭니다. 그래프에서는 일반 또는 프로그레시브 RS 샘플러의 `anima_boost`를 켭니다. 기본값은 꺼짐입니다. 커널이 패키지에 포함돼 있으며 지원 환경에서 별도 Triton, CUDA Toolkit, 시작 플래그 없이 실행할 수 있습니다.

새 경로는 **Linux, 정상 동작하는 NVIDIA 드라이버와 CUDA용 PyTorch, SM 12.0 GPU, 호환 BF16 Anima**에서 선택됩니다. ComfyUI **0.46.0 이상**을 기준으로 안내합니다. 실제 검증 환경은 RTX 5060 Ti 16 GB **PCIe 4.0 ×4**, ComfyUI 0.46.0, PyTorch 2.14.0+cu130, NVIDIA 620.70.06입니다.

## 커널과 적용 범위

- **지역 셀프 어텐션**은 SM 12.0에서 K·V 피연산자를 작은 타일로 읽어 스레드별 임시 저장 공간을 줄입니다. 1,849·2,809·4,096 이미지 토큰에서는 새 커널을 우선 사용합니다.
- **Q·K와 FFN 투영**은 Blackwell의 TMA를 사용합니다. Q·K 투영에 RMSNorm과 RoPE를 묶고, FFN 투영에 GELU 또는 게이트를 적용한 잔차 갱신을 묶습니다. 지원하는 지역 샘플링 경로에서 이미지 토큰 1,849·2,809·4,096개와 배치 1·2를 사용합니다.
- **텍스트 어텐션**은 조건에 맞는 BF16 텐서와 PyTorch SDPA 백엔드에서 빈 K·V 타일을 건너뜁니다. 같은 텍스트 조건의 K·V 투영은 한 생성 안에서 재사용합니다.
- **폴백**은 연산별로 적용됩니다. 텐서 형태·가중치·SDPA 조건이 맞지 않거나, 첫 출력의 비트 비교에 실패하거나, 커널을 불러올 수 없으면 기존 연산을 사용합니다. `generation_info`의 `routing_audit.anima_boost`에서 커널별 실행 횟수를 볼 수 있습니다.

이 표의 실측 범위는 두 체크포인트와 RTX 5060 Ti 한 장입니다. 모델이나 해상도에 따라 새 커널이 적용되는 연산이 달라집니다. 일반 KSampler와 디테일러의 기존 모델 부스트 사용법은 [1.1.22 가이드](release-1.1.22.md)를 참고하세요.

## 실생성 비교

1024×1024, Euler·Simple에서 겹치는 두 캐릭터 영역을 사용했습니다. Base 1.0은 16스텝·CFG 4, Turbo v1.2는 8스텝·CFG 1이며, 프로그레시브는 688×688 → 848×848 → 1024×1024로 확대했습니다. LoRA·참조·포즈·디테일러를 사용하지 않았습니다. 모드별 예열 뒤 같은 프롬프트·시드의 부스트 끔/켬을 3쌍씩 비교하고, 샘플링 루프 `it/s`의 중앙값을 사용했습니다. 스텝당 시간 단축률은 `1 − (끔 it/s ÷ 켬 it/s)`입니다.

| Anima 모델 | 모드 | 부스트 끔 → 켬 (it/s) | 스텝당 시간 단축 | 비트 일치 |
| --- | --- | ---: | ---: | ---: |
| Turbo v1.2 | 일반 | 1.46 → **1.96** | **25.5%** | 3/3 |
| Base 1.0 | 일반 | 0.75 → **1.00** | **24.3%** | 3/3 |
| Turbo v1.2 | 프로그레시브 | 1.94 → **2.55** | **23.7%** | 3/3 |
| Base 1.0 | 프로그레시브 | 1.03 → **1.35** | **23.4%** | 3/3 |

[프롬프트·시드별 결과와 출력 해시 (CSV)](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.23/blackwell-5060ti-paired-runs.csv)

## English

Model Boost now includes SM 12.0 kernels for Anima regional self-attention, eligible text attention, fused Q/K projection with RMSNorm and RoPE, and fused feed-forward projections. On an RTX 5060 Ti 16 GB at **PCIe 4.0 ×4**, regular Anima Turbo v1.2 sampling rose from **1.46 to 1.96 it/s**, a **25.5% reduction in time per step**. All **12 measured Boost off/on pairs** matched bitwise in the final latent, decoded VAE output and saved PNG pixels.

Enable **Model Boost** in RS Workspace settings or use `anima_boost` on the regular or progressive RS sampler. The bundled Blackwell kernels support compatible BF16 Anima on Linux with CUDA-enabled PyTorch, a working NVIDIA driver and an SM 12.0 GPU. ComfyUI 0.46.0 is the baseline. The kernels run without a separate Triton or CUDA Toolkit install. Each new path checks its first output against its reference implementation and falls back if the check fails.
