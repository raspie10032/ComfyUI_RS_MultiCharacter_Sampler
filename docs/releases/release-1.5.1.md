# SnapRef MOSS v4 + Blackwell MXFP8 fix

In 1.5.0, SnapRef bypassed the selected MXFP8 mode during generation. Both modes now run in the SnapRef draw path, including regional routing. Reference encoding stays in BF16. Sampling preparation reserves VRAM for reference keys and values before model loading.

**사용법** — MOSS Base BF16 로더와 샘플러 사이에 RS Model Boost를 연결하고 `blackwell_lossy`에서 Full 또는 FFN을 선택하세요. 두 모드 모두 결과가 달라집니다. 기본값은 `off`입니다.

[Illustrated setup / 이미지 가이드](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.5.1/docs/snapref-mix.md)

### RTX 5060 Ti 16 GB · MOSS Base BF16 · SnapRef v4 · 1024 × 1024 · 20 steps

| blackwell_lossy | Seconds | MXFP8 calls | Mean absolute pixel error vs first OFF |
|---|---:|---:|---:|
| off (default) | 116.96 | 0 | — |
| MXFP8 Full | 90.66 | 5,040 | 0.05595 |
| MXFP8 FFN | 103.71 | 1,680 | 0.04668 |
| off again | 107.76 | 0 | 0 |

Single run per row with default VRAM settings. Both lossy modes change the output. Switching back to off reproduced the first latent and decoded image byte for byte. No OOM occurred in this run. ComfyUI logged a ModelPatcher cleanup exception at interpreter shutdown after measurement.
