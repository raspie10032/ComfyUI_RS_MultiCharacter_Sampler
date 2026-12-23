# SnapRef MOSS v4

[이미지와 설정표 / Illustrated setup](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.5.0/docs/snapref-mix.md) · [Weights](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4)

**RS SnapRef Mix**에서 `moss_v4` 또는 `moss_v4_fp8`을 선택하세요. Mix 모드에서 A를 `char`, B를 `style`로 설정하면 A의 인물과 B의 화풍을 조합합니다. 기존 `moss` 워크플로는 PRE1을 유지합니다.

- Use MOSS-Image Base with Flux2 VAE. Choose Character, Style, Character & Style, Mix or Auto (Style).
- Connect up to eight images including batches. Enable `multi_character` for two to four distinct people. Use the same adapter precision across slots.
- RS reuses reference encoding and branch queries. The FP8 option loads separate adapter weights. Model Boost is unchanged.

## Character & Style · RTX 4070 Ti SUPER

| Output | Upstream v4 | RS | Time saved | Byte-identical pairs |
|---|---:|---:|---:|---:|
| 1 MP · 1024² | 29.92 s | 28.08 s | inconclusive | 3/3 |
| 2 MP · 1440² | 64.60 s | 57.30 s | 11.3% | 3/3 |
| 4 MP · 2048² | 152.57 s | 128.58 s | 15.7% | 3/3 |

20스텝, 참조 이미지를 바꿔 가며 예열 후 3회씩 측정한 중앙값입니다. 9쌍 모두 latent와 디코딩 이미지의 차이가 0바이트였습니다. 1 MP는 VRAM 할당 재시도로 속도 판정을 보류했습니다.

Medians of three timed runs after warm-up, changing references at 20 steps. Both latent and decoded image bytes matched the upstream implementation for the tested full-precision adapter. The 1 MP run encountered VRAM allocation retries. These results do not establish parity across precisions or other configurations.
