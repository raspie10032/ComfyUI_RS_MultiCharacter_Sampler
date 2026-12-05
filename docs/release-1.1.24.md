# RS MultiCharacter Sampler 1.1.24 Hangeul · MOSS Boost

Blackwell용 FlashAttention 2 커널 패치 글을 보고 시작한 부스트 실험을 MOSS Image의 영역별 어텐션과 INT8 ConvRot까지 확장했습니다. 실험의 계기를 만들어 주신 원글 작성자께 감사드립니다.

https://arca.live/b/hypernetworks/190995511

## 사용 조건

RS Workspace의 **생성 설정 → 모델 부스트**와 **RS 영역별 배치 사용**을 켭니다. 그래프에서는 일반 또는 프로그레시브 RS 샘플러의 `anima_boost`를 켜고 `layout_method`를 `regional`로 설정합니다. 모델 부스트의 기본값은 꺼짐입니다.

- **GPU**는 Linux에서 동작하는 NVIDIA CUDA SM 8.9 또는 SM 12.0입니다. RTX 4070 Ti SUPER와 RTX 5060 Ti 16 GB에서 검증했습니다.
- **모델**은 BF16 활성값을 사용하는 MOSS Image Base INT8 ConvRot와 QKV가 합쳐진 블록입니다. 원래 MOSS 네이티브 배치와 활성 참조·포즈 조건에서는 기본 경로를 사용합니다.
- **런타임**은 MOSS를 실행할 수 있는 CUDA PyTorch와 ComfyUI의 PyTorch SDPA가 필요합니다. 검증 기준은 ComfyUI 0.46.0, comfy-kitchen 0.2.41, PyTorch 2.14.0+cu130, NVIDIA 드라이버 620.70.06입니다. RS에 사전 컴파일 커널을 포함했으며 Triton, CUDA Toolkit, 별도 시작 옵션 없이 사용할 수 있습니다.

## 실행 경로

- 영역별 마스크 어텐션은 BF16 마스크 한 행을 읽는 전용 커널을 씁니다. Blackwell에서는 PyTorch가 Flash SDPA를 선택하는 일부 마스크 없는 호출도 전용 커널을 사용할 수 있습니다.
- 조건을 만족하는 INT8 블록에서 RMS 변조와 ConvRot 양자화를 묶고, QKV 투영 뒤 Q·K 정규화와 RoPE를 같은 커널에서 처리합니다. 출력·FFN 하향 투영의 잔차 갱신은 설치된 comfy-kitchen의 INT8 에필로그를 사용합니다.
- 한 생성에서 같은 위치 인코딩과 재사용할 수 있는 지역 K·V를 다시 씁니다. 텐서 모양이 맞지 않거나 첫 출력의 비트 비교가 실패하면 해당 연산은 기존 경로를 사용합니다. 커널별 실행 횟수는 `generation_info`의 `routing_audit.moss_boost`에서 확인할 수 있습니다.

## 실생성 비교

MOSS Image Base INT8 ConvRot, Euler·Simple 8스텝·CFG 3.5에서 겹치는 두 캐릭터 영역을 사용했습니다. 프로그레시브는 시작 배율 0.67로 확대했습니다. LoRA·참조·포즈는 사용하지 않았습니다. **RTX 5060 Ti 16 GB는 PCIe 4.0 ×4**, RTX 4070 Ti SUPER는 PCIe 4.0 ×16으로 동작했습니다.

GPU·해상도·모드별로 예열한 뒤 같은 프롬프트와 시드로 부스트 끔/켬을 비교하고, 순서를 바꿔가며 잰 3쌍의 중앙값을 사용했습니다. 속도는 샘플링 루프의 초당 스텝 수(`it/s`)이고, PNG 시간은 샘플러 실행 시작부터 PNG 저장 완료까지의 초입니다.

| GPU | 해상도 (픽셀) | 모드 | 끔 (it/s) | 켬 (it/s) | it/s 증가 | PNG 저장까지 (초) | 비트 일치 (쌍) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4070 Ti SUPER | 1536×1024 | 일반 | 1.066 | **1.139** | **+6.9%** | 8.68 → 8.16 | 3/3 |
| RTX 4070 Ti SUPER | 1536×1024 | 프로그레시브 | 1.421 | **1.508** | **+6.2%** | 6.80 → 6.54 | 3/3 |
| RTX 4070 Ti SUPER | 1024×1024 | 일반 | 1.792 | **1.903** | **+6.2%** | 5.52 → 5.27 | 3/3 |
| RTX 4070 Ti SUPER | 1024×1024 | 프로그레시브 | 2.328 | **2.466** | **+5.9%** | 4.50 → 4.30 | 3/3 |
| RTX 5060 Ti 16 GB | 1536×1024 | 일반 | 0.416 | **0.499** | **+20.0%** | 21.31 → 18.10 | 3/3 |
| RTX 5060 Ti 16 GB | 1536×1024 | 프로그레시브 | 0.585 | **0.667** | **+14.0%** | 15.85 → 14.18 | 3/3 |
| RTX 5060 Ti 16 GB | 1024×1024 | 일반 | 0.783 | **0.863** | **+10.3%** | 12.05 → 11.15 | 3/3 |
| RTX 5060 Ti 16 GB | 1024×1024 | 프로그레시브 | 1.050 | **1.146** | **+9.1%** | 9.51 → 8.86 | 3/3 |

24/24쌍에서 최종 latent, VAE 출력, 저장 PNG의 RGB가 비트 단위로 일치했습니다. 수치는 이 배포 패키지에서 재측정한 값입니다.

[조건별 측정값과 출력 해시 (CSV)](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.24/moss-boost-paired-runs.csv)

## English

Model Boost now ships bundled MOSS Image INT8 ConvRot kernels for regular and progressive RS regional sampling. Enable **Model Boost** and **Use RS regional layout** in RS Workspace. The new paths use Linux, NVIDIA CUDA SM 8.9 or SM 12.0, BF16 activations and ComfyUI's PyTorch SDPA. The verified baseline is ComfyUI 0.46.0 with comfy-kitchen 0.2.41. The bundled CUDA kernels run without a separate Triton or CUDA Toolkit install. Each eligible path checks its first result and falls back to the existing operation if the bit check fails.

The table shows paired sampling throughput, time to save the PNG, and bitwise agreement for final latents, VAE outputs and saved RGB pixels. The **RTX 5060 Ti 16 GB ran at PCIe 4.0 ×4**.
