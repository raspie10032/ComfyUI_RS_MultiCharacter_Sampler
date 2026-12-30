# SnapRef 1.4.1 · Anima and MOSS

[그림으로 보는 연결 방법 / Illustrated setup](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.4.1/docs/snapref-mix.md)

기존 Mix 연결을 그대로 쓰면 됩니다. 전체 화면을 한 캐릭터가 쓰는 경우 Anima의 연산 순서를 원본과 맞추고, 같은 값이 반복되는 마스크의 메모리 사용량을 줄였습니다. 아래 12회에서 latent와 디코딩한 이미지 모두 원본과 바이트 단위로 일치했습니다. 4K는 판정에서 제외했습니다.

| Model | Output | Upstream SnapRef | RS 1.4.1 | Time saved | Exact pairs |
|---|---:|---:|---:|---:|---:|
| Anima v3 | 1024² | 12.03 s | 10.59 s | 11.9% | 3/3 |
| Anima v3 | 2048² | 57.90 s | 52.95 s | 8.5% | 3/3 |
| MOSS PRE1 | 1024² | 21.54 s | 21.15 s | 1.8% | 3/3 |
| MOSS PRE1 | 2048² | 123.21 s | 101.24 s | 17.8% | 3/3 |

Both paths used the same RS sampler with either [upstream SnapRef](https://github.com/ArcAnima/SnapRef/tree/17f91ee) or integrated Mix. Times cover reference processing through GPU VAE decode and output transfer. Each row reports medians after warm-up on an RTX 4070 Ti SUPER, with three seeds (123–125), alternating order and rotated 1024² reference pairs. The RS VAE cache was cleared before each run. Equality compares raw latent and decoded image tensor bytes before quantization.

| Setting | Anima | MOSS |
|---|---|---|
| One full-frame character, Euler, 20 steps, CFG 4 | sgm_uniform | simple |
| Reference weights | 1 / 0.5 | 1 / 0.45 |
| Fidelity | 0.4 | 0.75 |
| Background | Default | Remove with masks |
| Reserved VRAM | Default | 4 GiB |

MOSS at 1K showed a small difference across three trials. Other hardware, regional layouts, guidance combinations and 4K are outside this comparison. Existing workflows need no new switch.
