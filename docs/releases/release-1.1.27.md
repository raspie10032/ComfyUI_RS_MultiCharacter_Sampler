# RS MultiCharacter Sampler 1.1.27 Hangeul · Krea 2 FP16 Boost

Blackwell용 FlashAttention 2 커널 패치 글에서 시작한 부스트 실험을 Krea 2 고해상도 FP16 영역 어텐션까지 확장했습니다. 실험의 계기를 만들어 주신 원글 작성자께 감사드립니다.

https://arca.live/b/hypernetworks/190995511

RS Workspace에서 **생성 설정 → 모델 부스트**와 **RS 영역별 배치 사용**을 켜면 됩니다. 그래프에서는 일반 또는 프로그레시브 RS 샘플러의 `anima_boost`를 켜고 `layout_method`를 `regional`로 설정합니다.

FP16 활성값, 호환 ComfyUI Krea 2 구현, ComfyUI의 PyTorch SDPA, 64비트 Linux 또는 Windows, NVIDIA CUDA SM 8.9 또는 12.0이 필요합니다. 영역 마스크가 64 MiB를 넘는 경우 한 영역의 쿼리가 마스크 한 행을 공유합니다. 그룹 쿼리 어텐션을 쓸 수 있으면 K·V 헤드 복제도 줄입니다. 가속 경로의 첫 결과를 기존 밀집 마스크 경로와 비트 단위로 비교하고, 차이가 나면 기본 계산으로 돌아갑니다. 활성 참조나 포즈 제어, 미지원 훅은 기본 경로를 사용합니다.

## 실생성 비교

Krea 2 Turbo FP16, RTX 4070 Ti SUPER 16 GB, 2048×2048 px, Euler · simple, 8스텝, CFG 1.0. Linux에서 ComfyUI 0.46.0과 PyTorch 2.14.0+cu130으로 측정했습니다. 각 행은 같은 프롬프트·시드로 부스트를 끄고 켠 한 쌍입니다.

| 모드 | 샘플링 (초/장) | 샘플링 (it/s) | PNG 저장까지 (초/장) | 샘플링 단축 |
| --- | ---: | ---: | ---: | ---: |
| 일반 | 55.18 → **40.02** | 0.145 → **0.200** | 62.71 → **47.58** | **27.5%** |
| 프로그레시브 | 39.78 → **30.67** | 0.201 → **0.261** | 46.44 → **38.14** | **22.9%** |

두 쌍 모두 최종 latent, VAE 출력 텐서, PNG RGB 픽셀이 비트 단위로 일치했습니다. 1024×1024 프로그레시브에서는 마스크가 기존 캐시에 들어가 기본 경로로 처리됐습니다. Genesis V2 FP8 scaled도 기존 부스트 경로에서 일반·프로그레시브 4쌍의 비트 일치를 재확인했습니다. FP16 속도 수치는 위 GPU에서 측정했습니다. [FP8 scaled 사용 조건과 실측](release-1.1.25.md)

## English

Enable **Model Boost** and **Use RS regional layout** in RS Workspace. The regular and progressive RS samplers now support bit-checked compact regional masks and grouped attention for FP16 activations when the dense mask exceeds 64 MiB. This path requires compatible ComfyUI Krea 2 code, PyTorch SDPA, and NVIDIA CUDA SM 8.9 or 12.0 on 64-bit Linux or Windows.

The table shows paired measurements for Krea 2 Turbo FP16 at 2048×2048 on an RTX 4070 Ti SUPER 16 GB under Linux. Sampling time fell by **27.5%** in regular mode and **22.9%** in progressive mode. Boost on and off produced identical final latent, VAE output, and PNG RGB bytes in both pairs. Genesis V2 FP8 scaled passed four regression pairs on the existing boost path.
