# RS MultiCharacter Sampler 1.2.3 Hangeul

## Faster Anima Turbo on NVIDIA Ada GPUs

With **RS Universal Model Boost** enabled, four sampling steps on a 1024 × 1024 coloring job took **1.343 s** on an RTX 4070 Ti SUPER, down from **1.413 s** in v1.2.2. Anima Turbo throughput increased by 5.2% at CFG 1 with a short prompt.

Update the nodes and restart ComfyUI. Keep your existing workflow and settings. For a new coloring workflow, connect **RS Anima Cosmos Reference → RS Universal Model Boost → KSampler**. [Setup guide](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.3/docs/anima-cosmos.md)

- On Ada (SM89), compatible BF16 feed-forward layers can use the LoRA weights ComfyUI prepares for each call under dynamic VRAM. The first kernel speeds up the expansion and GELU. The second combines the output projection, gate and residual addition.
- For a single short prompt, Boost can skip repeated work on zero padding while keeping its contribution to softmax. It checks both K and V after the first 32 rows and can run without a text cache.
- Boost checks the new kernels against native output on first use for each supported configuration. A mismatch disables that path for the configuration. Other GPU architectures keep their existing kernels.

## Four-step sampling times

RTX 4070 Ti SUPER 16 GB, Anima Turbo v1.2 BF16, Cosmos Reference, colorMangaAnima LoRA at 1.0, batch 1, CFG 1, `er_sde`, `simple`. ComfyUI 0.46.0 with dynamic VRAM, the default UNET loader and PyTorch 2.14.0 attention.

| Page | Prompt | Boost off | v1.2.2 Boost | v1.2.3 Boost | Throughput vs v1.2.2 |
| --- | --- | ---: | ---: | ---: | ---: |
| 768 × 1024 | Empty | 1.017 s | 0.981 s | 0.930 s | +5.52% |
| 768 × 1024 | Short | 1.028 s | 0.994 s | 0.943 s | +5.42% |
| 1024 × 1024 | Short | 1.493 s | 1.413 s | 1.343 s | +5.17% |
| 1024 × 1536 | Short | 2.533 s | 2.413 s | 2.312 s | +4.37% |
| 1024 × 1024 | Long | 1.497 s | 1.414 s | 1.363 s | +3.75% |

Each time is the median for all four sampling steps after warm-up. We rotated the run order and matched seeds across the three settings. Each row covers six seeds except the long prompt, which covers three. Loading, first-use checks, encoding, decoding and saving are excluded. Gains use unrounded times. These measurements cover one desktop GPU. Laptop performance remains untested.

Across the wider test set, final latent hashes matched in 102 comparisons. In 21 of those comparisons we also checked all 88 steps, decoded tensors and RGB pixels. All recorded hashes matched on the same GPU.

## 한국어

Ada 계열 GPU에서 동적 VRAM과 채색 LoRA를 함께 쓸 때도 지원되는 BF16 레이어에 가속을 적용합니다. 짧은 프롬프트는 패딩을 확인해 중복 연산을 줄입니다. 업데이트 후 ComfyUI를 재시작하고 기존 **RS Universal Model Boost** 노드를 그대로 사용하세요.

RTX 4070 Ti SUPER에서 Anima Turbo v1.2와 Cosmos 참조로 만화를 채색했습니다. 빈 프롬프트와 짧은 프롬프트에서 v1.2.2 대비 처리 속도가 **4.37~5.52%** 올랐습니다. 표는 CFG 1에서 한 장의 4스텝 전체 샘플링 시간을 나타냅니다. 노트북 GPU에서는 측정하지 않았습니다.
