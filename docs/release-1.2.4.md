# RS MultiCharacter Sampler 1.2.4 Hangeul

## Faster Anima Cosmos coloring with matching CFG inputs

With both prompts empty, a 1278 × 1600 page took **18.80 seconds** to sample with Anima Base, down from **33.82 seconds** in v1.2.3. This saved **44.4%** of sampling time on an RTX 4070 Ti SUPER with dynamic VRAM, a coloring LoRA and a simulated 8 GiB memory budget.

Update the nodes and restart ComfyUI. Existing workflows need no new settings. For a new workflow, apply the LoRA and connect **RS Anima Cosmos Reference → RS Universal Model Boost → KSampler**. [Coloring guide](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.4/docs/anima-cosmos.md) · [Example workflow](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.4/examples/universal-boost-ksampler-anima-cosmos.json)

Boost can share the calculation when ComfyUI batches the positive and negative inputs together and their values match bit for bit. Both the page and the reference stay in the attention sequence. **Different conditioning, separate batches, regional prompts and Turbo at CFG 1 do not get this speedup.**

## What changed

- For a single page with a Cosmos reference, Boost can check for duplicate CFG work even when there is too little free memory to cache text keys and values. The check requires more than 1.15 times the estimated batch memory plus 256 MiB. The text cache keeps its 1.50 multiplier and 256 MiB reserve.
- With dynamic VRAM, Boost now recognizes standard ComfyUI LoRA patches on supported BF16 linear layers. It checks the resident weights and LoRA state before and after shared computation. If the weights change during a call, Boost discards the shared result and runs the original block.
- The first eligible call still returns the original two-row output. Boost checks each block against that output before sharing later calls. If the extra check runs out of GPU memory, Boost keeps the completed output and skips further checks for that block and layout during the sample.

## Twenty-step sampling times

| Free memory reported to Boost | Boost off | v1.2.3 | v1.2.4 | Time saved vs v1.2.3 |
| --- | ---: | ---: | ---: | ---: |
| Capped at 3,127 MiB | 35.945 s | 33.817 s | 18.801 s | 44.40% |
| As reported by dynamic VRAM | 35.931 s | 33.866 s | 18.820 s | 44.43% |

Both rows used the same desktop RTX 4070 Ti SUPER 16 GB with an 8 GiB allocation and reported capacity limit, plus extra headroom for the dynamic memory manager. The first row also capped the free memory visible to Boost. Performance on an RTX 4060 Laptop remains untested for this release.

ComfyUI 0.46.0, PyTorch 2.14.0 with PyTorch attention, Anima Base v1.0 BF16, default UNET loader, colorMangaAnima at 1.0, Cosmos Reference, batch 1, CFG 4, `er_sde` and `simple`. Each cell is one timed run after warm-up. Each row used the same seed across versions, in the order shown. Times exclude model loading and VAE processing. A separate seed per row recorded the outputs at every step.

## Validation and limits

- In both 20-step checks, all 28 blocks passed on the first step and shared work on the next 19 steps, for 532 shared calls. With the 3,127 MiB cap, Boost reserved no text cache. Peak PyTorch allocation rose by 122 MiB on the first step and fell by 628 MiB over the remaining steps compared with v1.2.3. These figures exclude some memory managed by dynamic VRAM.
- After a forced 2 GiB weight eviction, all 28 blocks detected a change and stopped sharing. In this four-step test, sampling took 2.790 s with Boost and 2.708 s with Boost off. Frequent weight transfers can outweigh the savings.
- Against Boost off on the same GPU, final latent hashes matched in all 12 comparisons. In 10 of those comparisons, hashes also matched for all 67 recorded steps, decoded tensors and RGB pixels.

## 한국어

동적 VRAM과 채색 LoRA를 함께 써도 **긍정·부정 조건이 비트 단위로 같고 ComfyUI가 두 입력을 한 배치로 처리하면** Anima Cosmos에서 중복 계산을 줄일 수 있습니다. 텍스트 K/V 캐시를 저장할 여유가 없어도 공유 여부를 검사합니다. 가중치가 바뀌면 해당 블록은 원래 계산으로 돌아갑니다.

RTX 4070 Ti SUPER에서 8 GiB 환경을 모사하고 양쪽 프롬프트를 비운 채 Anima Base로 1278 × 1600 원고를 채색했습니다. Boost에 보이는 여유 메모리를 3,127 MiB로 제한했을 때 CFG 4, 20스텝 샘플링 시간이 v1.2.3의 **33.82초에서 18.80초**로 줄었습니다. 조건별로 워밍업 후 한 번씩 측정했습니다. 실제 RTX 4060 Laptop에서는 아직 측정하지 않았습니다.

업데이트 후 ComfyUI를 재시작하면 기존 설정으로 사용할 수 있습니다. 두 조건이 다르거나 배치가 나뉘는 경우, 영역별 프롬프트를 쓰는 경우, Turbo의 CFG 1에서는 이번 공유 기능으로 인한 가속이 없습니다.
