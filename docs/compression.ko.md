# RS 범용 압축 스트리밍

[English](compression.md) · [1.2.0 실측 범위](releases/release-1.2.0.md)

모델이 커서 가중치를 자주 전송해야 할 때 쓰는 기능입니다. 입력 가중치의 비트열을 보존하면서 저장 공간과 전송량을 줄이는 것이 목적입니다. GPU 복원에도 시간이 들어갑니다. 이미 모델이 충분히 들어가는 환경에서는 오히려 느려질 수 있습니다. INT8 모델을 넣으면 그 INT8 값이 보존됩니다.

## 처음 사용하기

멀티캐릭터 샘플러를 업데이트하고 ComfyUI를 다시 시작한 뒤 **RS → MultiCharacter → Compression Streaming**에서 찾으세요. 별도 실험판을 설치했다면 일부 노드 ID가 같아 충돌할 수 있으니 한쪽만 켜세요. 예제는 로컬에 원본 가중치가 있다고 가정합니다. 배포본에는 모델이 들어 있지 않습니다.

1. 아래에서 압축 예제를 열고 보유한 원본을 선택합니다. 각 변환 노드는 독립적으로 실행됩니다. 이미 만든 구성 요소의 변환 노드는 빼고 한 번만 실행하세요.
2. 모델 목록을 새로 고치거나 ComfyUI를 다시 시작합니다. 생성 예제를 열고 각 파일을 선택합니다. `-api.json`은 API용입니다. 편집기에서는 그 표시가 없는 파일을 여세요.
3. **RS Universal Compression Streaming**의 MODEL 출력을 샘플러에 연결합니다. 본체만 압축했다면 기존 텍스트 인코더와 VAE 로더를 계속 쓸 수 있습니다. 압축 인코더를 쓸 때는 일반 CLIP 로더에서 쓰던 유형을 선택하세요. Krea 2 예제는 `krea2`입니다.
4. 생성할 때는 변환 노드를 다시 실행할 필요가 없습니다. 고정 시드 예제에서 새 결과를 보려면 시드를 바꾸세요.

| 예제 | 최초 압축 | 생성 |
| --- | --- | --- |
| Krea 2 Turbo INT8 | [본체·TE·VAE 압축](../examples/compression/krea2-int8-pack.json) | [2048², 타일 VAE](../examples/compression/krea2-int8-2048.json) |
| Anima Turbo | [본체 CPU 압축](../examples/compression/anima-pack.json) | [1024², 기본 TE·VAE](../examples/compression/anima-stream.json) |

| 구성 | 압축 노드 | 원본 폴더 | 결과 폴더 | 불러오는 노드 |
| --- | --- | --- | --- | --- |
| 본체 | RS Pack Diffusion Model | models/diffusion_models | models/rs_packed | RS Universal Compression Streaming |
| 텍스트 인코더 | RS Pack Text Encoder | models/text_encoders | models/rs_packed_clip | RS Load Packed Text Encoder |
| VAE | RS Pack VAE | models/vae | models/rs_packed_vae | RS Load Packed VAE |

`example.safetensors`를 변환하면 `example.comp.safetensors`가 생깁니다. 표준 safetensors 도구에서 파일 구조를 읽을 수 있으며, 원래 가중치로 쓰려면 표에 있는 전용 로더가 필요합니다. 파일명만 바꾸면 변환되지 않습니다. 원본은 그대로 남고, 서로 다른 하위 폴더의 동명 파일도 덮어쓰지 않습니다. 결과를 저장할 볼륨에는 압축본을 만들 여유 공간과 하드 링크 지원이 필요합니다. `extra_model_paths.yaml`에서 결과 폴더 이름을 키로 등록하면 각 목록의 첫 경로에 저장합니다. 외부에서 받은 모델은 배포자가 별도로 제공한 해시와 대조하세요. 내부 체크섬은 손상 검사에 쓰입니다.

## 방법 선택

- **CPU**는 본체 압축의 기본값입니다. Anima·Krea 2·MOSS Image의 지정된 BF16, FP16, scaled FP8 E4M3, 네이티브 정수 행렬을 처리합니다. MiniMax H3는 오디오가 없는 정수 Image 계열만 다룹니다. 변환 중 각 그룹의 복원 결과를 원본과 대조하고 나머지 텐서도 보관합니다. 생성에는 NVIDIA CUDA와 ComfyUI 파이썬 환경에 맞는 Triton이 필요합니다. 기존 호환 `.rs-packed.safetensors`도 읽습니다.
- **CUDA delta**는 지원하는 네이티브 정수 본체에 사용합니다. 모든 I8 행렬이 지원 범위에 들어가고 각 행렬은 256MiB 이하여야 합니다. SM80 이상 NVIDIA GPU 한 장과 CUDA 13 PTX를 읽을 수 있는 드라이버가 필요합니다. 로더가 원본 전체 SHA-256을 확인하고, 본체의 정수 행렬은 압축된 채 ComfyUI 메모리 관리에 맡겼다가 연산 직전에 복원합니다. Krea 2의 단일 스케일 INT8 경로는 실험 기준과 동일하게 FP32로 스케일을 반영하고 BF16으로 계산합니다. 다른 지원 형식에는 ComfyUI의 정수 연산자를 사용합니다. 기존 호환 `.rsdelta1`도 읽습니다.
- **TE와 VAE**는 CUDA delta로 압축합니다. 로딩 시 전체를 한 번 복원하므로 실행 중에는 일반 모델에 해당하는 메모리가 필요합니다. 텍스트 인코더는 단일 파일용입니다. 여러 인코더를 함께 쓰는 구성에서는 기존 로더를 사용하세요.

정수 본체에는 I8 가중치, 레이어별 `.comfy_quant` 태그와 스케일이 필요합니다. 인식하는 태그는 `int8_tensorwise`, `asym_w4a8_int8`, `w6a8_int8`, `convrot_w4a4`입니다. 모델 구조와 정렬 조건, ComfyUI의 연산자 지원도 맞아야 합니다. 일반 통합 체크포인트, GGUF Q4_0·Q4_K_M, FITQ I32 파일은 지원하지 않습니다. 실측 환경은 Linux, ComfyUI 0.46.0, `--disable-dynamic-vram`입니다.

## 메모리 조절과 사용 제한

- CPU 방식으로 만든 본체는 캐시 용량 0부터 시작하세요. `slots`는 전송 버퍼 수입니다. 메모리가 빠듯하면 1개에 `pipeline`을 끄세요. 2개와 파이프라인을 쓰고 GPU 밖의 그룹이 모두 고정 RAM에 들어가면 다음 그룹을 미리 보낼 수 있습니다. 슬롯 1개에서 파이프라인을 켜는 설정은 정수형만 지원합니다.
- `host_cache_mb`는 고정 RAM, `resident_mb`는 복원 상태로 유지할 GPU 가중치, `packed_gpu_mb`는 압축 상태로 유지할 GPU 가중치의 예산입니다. 단위는 MiB입니다. 복원 가중치부터 배정합니다. 활성값과 복원 버퍼 등의 공간은 별도로 남기세요. CUDA delta는 이 수동 설정의 영향을 받지 않습니다.
- **RS Stream Native Integer Model**은 지원하는 정수 원본을 직접 읽습니다. **RS Stream Integer Model (Auto Cache)**는 고정 RAM이 모자라고 압축으로 차이를 메울 수 있을 때 GPU 밖의 그룹을 메모리에서 압축합니다. 0이면 자동 압축이 꺼집니다. 두 방식 모두 새 파일을 만들지 않습니다.
- `after_positive`, `after_negative`에 조건을 연결하면 인코딩 이후에 본체를 불러옵니다. **RS Load VAE After Sampling**에 샘플 결과를 연결하면 샘플링 이후 일반 VAE를 불러올 수 있습니다. ComfyUI 캐시에 따라 이전 모델이 남을 수 있습니다.
- 스트리밍 본체는 추론 전용입니다. 직접 LoRA 적용, 가중치 패치, 병합, 일반 모델 내보내기를 차단합니다. 필요한 변경은 압축 전에 병합하세요. 캐릭터별로 가중치를 바꾸는 워크플로는 기존 로더를 사용하세요. 이 기능은 전역 어텐션 설정을 바꾸거나 모든 구성의 동시 상주를 강제하지 않습니다.
