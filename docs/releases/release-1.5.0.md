# SnapRef MOSS v4 + Blackwell MXFP8

[이미지와 설정표 / Illustrated setup](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.5.0/docs/snapref-mix.md) · [Weights](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4)

**RS SnapRef Mix**에서 `moss_v4` 또는 `moss_v4_fp8`을 선택하세요. Mix 모드에서 A를 `char`, B를 `style`로 설정하면 A의 인물과 B의 화풍을 조합합니다. 기존 `moss` 워크플로는 PRE1을 유지합니다.

- Use MOSS-Image Base with Flux2 VAE. Choose Character, Style, Character & Style, Mix or Auto (Style).
- Connect up to eight images including batches. Enable `multi_character` for two to four distinct people. Use the same adapter precision across slots.
- RS reuses reference encoding and branch queries. The FP8 option loads separate adapter weights.

## Character & Style · RTX 4070 Ti SUPER

| Output | Upstream v4 | RS | Time saved | Byte-identical pairs |
|---|---:|---:|---:|---:|
| 1 MP · 1024² | 29.92 s | 28.08 s | inconclusive | 3/3 |
| 2 MP · 1440² | 64.60 s | 57.30 s | 11.3% | 3/3 |
| 4 MP · 2048² | 152.57 s | 128.58 s | 15.7% | 3/3 |

20스텝, 참조 이미지를 바꿔 가며 예열 후 3회씩 측정한 중앙값입니다. 9쌍 모두 latent와 디코딩 이미지의 차이가 0바이트였습니다. 1 MP는 VRAM 할당 재시도로 속도 판정을 보류했습니다.

Medians of three timed runs after warm-up, changing references at 20 steps. Both latent and decoded image bytes matched the upstream implementation for the tested full-precision adapter. The 1 MP run encountered VRAM allocation retries. These results do not establish parity across precisions or other configurations.

## RS Model Boost · Blackwell MXFP8 (experimental, lossy)

`MOSS Image Base BF16 → RS Model Boost → KSampler`

**손실 가속은 생성 결과가 달라집니다.** 기존 결과를 유지하려면 기본값 `off`를 쓰세요. `blackwell_lossy`에서 FFN만 변환하거나 Full로 어텐션의 QKV와 출력 투영까지 변환할 수 있습니다. SnapRef의 FP8 어댑터 선택과 별개입니다.

| blackwell_lossy | Converted projections | 1024² · 20 steps | Speed vs off |
|---|---|---:|---:|
| off (default) | Standard Boost | 49.46 s | 1× |
| MXFP8 FFN | FFN up/gate and down | 30.82 s | 1.60× |
| MXFP8 Full | FFN, QKV and attention output | 28.93 s | 1.71× |

One RTX 5060 Ti run per mode, same prompt and noise, Euler/simple, CFG 4. Sampling times include weight preparation and exclude text encoding and decoding. Both MXFP8 modes change the image. The table above measures standalone Model Boost without SnapRef. It does not establish combined performance or parity.

Requires SM120, PyTorch with scaled_mm and E8M0, Triton with dot_scaled, and compatible stock fused-QKV MOSS BF16 blocks. Tested on ComfyUI a75193d3 with dynamic VRAM disabled. Unsupported configurations can raise an error. Select off for standard Boost. Packed weights are temporary and can increase peak VRAM.
