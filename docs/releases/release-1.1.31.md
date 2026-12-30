# RS MultiCharacter Sampler 1.1.31 Hangeul · Universal Model Boost and SnapRef v3

## 한국어

- **RS 멀티캐릭터 샘플러와 프로그레시브 샘플러**에서 모델 부스트를 켜면 같은 생성 안에서 영역 마스크와 인덱스를 재사용합니다. FLUX·Anima·MOSS·Krea 2에서 호환되는 연산에 추가 가속을 적용합니다. 기존 워크플로의 기본 설정은 유지됩니다.
- **일반 KSampler**에서는 모델 로더와 KSampler 사이에 **RS 공통 모델 부스트**를 연결하세요. [Anima 예제](../../examples/boost/universal-boost-ksampler-anima.json)와 [모델별 설정](../../README.ko.md#모델-부스트)을 참고하세요.
- **Anima 2B·2.9B**에서 [SnapRef v3](../image-reference.md#snapref-v3)를 사용하려면 어댑터로 `v3` 또는 `v3_fp8`을 선택하세요. 2인 모드를 켜면 `auto`가 v3 BF16을 선택합니다. 끄면 기존 v2a·v2s 자동 선택을 유지합니다. 필요한 가중치는 처음 사용할 때 다운로드하고 SHA-256을 확인합니다. 가중치에는 [비상업적 라이선스](../../THIRD_PARTY_NOTICES.md#snapref-v3)가 적용됩니다.
- 업데이트 후 ComfyUI를 다시 시작하고 브라우저를 새로고침하세요. 기본 자동 선택을 권장합니다. GPU별로 사용할 수 있는 연산과 속도 차이가 있습니다.

## English

- **RS samplers** can reuse region masks, indices and attention plans during a sampling run. Enable Model Boost for compatible optimizations on FLUX, Anima, MOSS and Krea 2. Progressive sampling and compatible SnapRef operations can also use the boost.
- **KSampler** users can connect **RS Universal Model Boost** between the model loader and KSampler. The existing RS Model Boost node uses the same implementation. See the [workflow examples and setup](../../README.md#model-boost). Plain KSampler has no RS regions.
- **Anima 2B and 2.9B** now support [SnapRef v3](../image-reference.md#snapref-v3). Choose `v3` for BF16 or `v3_fp8` for scaled FP8 storage. With two-character mode enabled, `auto` selects v3 BF16. Otherwise it retains the v2a and v2s defaults. RS downloads the selected adapter on first use if missing and checks its SHA-256. The weights have a [non-commercial license](../../THIRD_PARTY_NOTICES.md#snapref-v3).
- Restart ComfyUI and refresh your browser after updating. The default dispatch uses compatible native or portable NVIDIA kernels when available. PyTorch regional caches can work without CUDA. Set `RS_BOOST_PORTABLE=1` to prefer PTX or `RS_BOOST_TORCH_ONLY=1` to skip custom acceleration kernels for diagnostics. PTX requires a compatible NVIDIA GPU and driver.

## Validation

The checks compare sampling with and without Model Boost **on the same GPU**. They cover the step latents, denoised predictions and final latent, using five regions at 1024 × 1024 and four steps. The test GPUs were an RTX 4070 Ti SUPER and an RTX 5060 Ti. Exact agreement in these tests does not establish identical output across GPUs, drivers, models or third-party patches. AMD and Apple GPU execution remains unverified.
