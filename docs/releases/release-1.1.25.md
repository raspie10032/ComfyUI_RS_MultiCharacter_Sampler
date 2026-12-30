# RS MultiCharacter Sampler 1.1.25 Hangeul · Krea 2 Boost

Blackwell용 FlashAttention 2 커널 패치 글을 보고 시작한 부스트 실험을 Krea 2의 정규화, 어텐션, FP8 투영까지 확장했습니다. 실험의 계기를 만들어 주신 원글 작성자께 감사드립니다.

https://arca.live/b/hypernetworks/190995511

## 사용 조건

RS Workspace에서 **생성 설정 → 모델 부스트**와 **RS 영역별 배치 사용**을 켭니다. 그래프에서는 일반 또는 프로그레시브 RS 샘플러의 `anima_boost`를 켜고 `layout_method`를 `regional`로 설정합니다. 모델 부스트의 기본값은 꺼짐입니다.

- **Krea 2**는 NVIDIA SM 8.9(Ada)·SM 12.0(Blackwell), CUDA PyTorch, BF16 활성값과 호환 ComfyUI Krea 2 구현이 필요합니다. See-Krea2 Genesis V2 FP8 scaled와 Krea 2 Turbo FP8 scaled를 검증했습니다.
- **GPU 검증 환경**은 64비트 Linux, ComfyUI 0.46.0, PyTorch 2.14.0+cu130, comfy-kitchen 0.2.41, NVIDIA 드라이버 620.70.06입니다. 그룹 쿼리 어텐션(GQA) 경로의 측정은 ComfyUI의 PyTorch SDPA에서 했습니다.
- **64비트 Windows**에서도 NVIDIA 드라이버의 CUDA 로더를 사용합니다. Anima·MOSS·Krea 2 내장 커널은 별도 Triton이나 CUDA Toolkit 설치 없이 로드합니다. Windows는 드라이버 호출과 폴백을 모의 검증했으며 GPU 실측은 Linux에서 했습니다.
- 활성 이미지 참조나 포즈 제어, 호환되지 않는 코어 구현과 훅, 지원 범위 밖의 텐서는 기본 경로를 사용합니다. 실행된 경로와 비트 검사 결과는 `generation_info`의 `routing_audit.krea_boost`에 기록합니다.

## 실행 경로

- 여러 Q·K·V 및 FFN 투영에 같은 BF16 입력이 들어오고 FP8 변환 조건이 맞으면 변환한 입력을 재사용합니다. Token LoRA는 기존 BF16 입력으로 계산합니다.
- RMSNorm과 AdaLN 변조, Q·K RMSNorm과 RoPE, SwiGLU·어텐션 게이트·잔차 갱신을 내장 CUDA 커널로 묶습니다. SiLU와 sigmoid는 현재 장치에서 PyTorch가 계산한 BF16 값을 사용합니다.
- 조건을 만족하는 RS 영역별 어텐션은 K·V 헤드를 복제하기 전에 그룹 쿼리 어텐션을 시도합니다. 위치 입력이 비트 단위로 같으면 그리드의 RoPE 값을 재사용합니다.
- 각 가속 연산은 처음 보는 텐서 배치에서 기본 연산의 결과와 비트를 비교합니다. 일치 확인을 통과한 배치에서 가속을 사용하고, 불일치나 로드 실패 시 해당 연산은 기본 구현으로 돌아갑니다.

## 실생성 비교

RTX 4070 Ti SUPER는 **PCIe 4.0 ×16**, RTX 5060 Ti 16 GB는 **PCIe 4.0 ×4**에서 동작했습니다. 1024×1024 픽셀, Euler · simple, 8스텝, CFG 1.0, 두 캐릭터의 Token LoRA를 사용했습니다. 프로그레시브는 688×688 → 848×848 → 1024×1024 픽셀로 확대했습니다. 같은 프롬프트·시드에서 모델 부스트를 끄고 켜 각각 예열 후 두 번씩 측정한 중앙값입니다. Genesis 일반의 범위는 두 시드의 중앙값을 나타냅니다. VAE 디코딩 전까지의 샘플링 구간을 GPU 동기화로 재고, 스텝 수를 이 시간으로 나눠 `it/s`를 계산했습니다.

| GPU | 모델 · 모드 | 부스트 끔 | 부스트 켬 | 샘플링 단축 |
| --- | --- | ---: | ---: | ---: |
| RTX 4070 Ti SUPER | See-Krea2 Genesis V2 FP8 scaled · 일반 | 0.822–0.834 it/s<br>9.59–9.74 s | **0.972–0.984 it/s<br>8.13–8.23 s** | **15.3–15.5%** |
| RTX 4070 Ti SUPER | See-Krea2 Genesis V2 FP8 scaled · 프로그레시브 | 1.025 it/s<br>7.80 s | **1.194 it/s<br>6.70 s** | **14.1%** |
| RTX 4070 Ti SUPER | Krea 2 Turbo FP8 scaled · 일반 | 0.830 it/s<br>9.64 s | **0.975 it/s<br>8.20 s** | **14.9%** |
| RTX 5060 Ti 16 GB | See-Krea2 Genesis V2 FP8 scaled · 일반 | 0.363–0.364 it/s<br>21.99–22.03 s | **0.410 it/s<br>19.51–19.53 s** | **11.2–11.4%** |
| RTX 5060 Ti 16 GB | See-Krea2 Genesis V2 FP8 scaled · 프로그레시브 | 0.451 it/s<br>17.72 s | **0.509 it/s<br>15.72 s** | **11.3%** |
| RTX 5060 Ti 16 GB | Krea 2 Turbo FP8 scaled · 일반 | 0.364 it/s<br>21.98 s | **0.408 it/s<br>19.63 s** | **10.7%** |

모든 부스트 켬 실행 **18/18회**에서 같은 GPU·조건의 기준 실행과 최종 latent, VAE 출력, PNG RGB가 비트 단위로 일치했습니다. 이 중 **2회**는 768×768 픽셀, CFG 2.5, 4스텝의 추가 검증입니다.

[개별 실행과 출력 해시 CSV](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.25/krea2-boost-paired-runs.csv)

## English

Model Boost adds bundled Krea 2 CUDA kernels to the regular and progressive RS regional samplers. Turn on **Model Boost** in RS Workspace or enable `anima_boost` on the sampler. Krea 2 uses compatible ComfyUI code, BF16 activations and NVIDIA SM 8.9 or SM 12.0. The boost reuses eligible FP8 inputs and RoPE geometry and tries fused normalization, pointwise operations and grouped attention. Each eligible operation checks its first result against the native path and uses native execution on a mismatch.

Bundled Anima, MOSS and Krea 2 kernels can load through the NVIDIA driver on 64-bit Linux and Windows. Windows driver loading and fallback were tested with mocks. Hardware benchmarks ran on Linux. The **RTX 5060 Ti 16 GB ran at PCIe 4.0 ×4**. The table reports iteration throughput and sampling time saved.

The 1,024 × 1,024 benchmarks reduced sampling time by **10.7–15.5%**. All **18/18** boost runs matched the unboosted latent, decoded image, and PNG RGB bytes on the same GPU.
