# RS MultiCharacter Sampler 1.2.6 Hangeul

## Anima Cosmos with Comfy Kitchen INT8 attention

**You can keep Kitchen enabled.** Update the nodes, restart ComfyUI and run your usual workflow. In [issue #5](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/issues/5#issuecomment-7797414597), the console showed `batch=paired` and `unsupported default attention`. In v1.2.5, Boost skipped the CFG sharing check when ComfyUI used its built-in Kitchen INT8 attention. Thanks to @kayokin99 for the workflow, timings and log that helped reproduce this.

Boost now checks whether the positive and negative inputs match while keeping the same attention backend. ComfyUI must process the two inputs together. Each eligible block first compares a single-row calculation with the original two-row result bit for bit. A failed check, a change in tracked LoRA weights or insufficient memory leaves that block on the original path. Different conditioning, split batches and per-model attention overrides skip sharing. **Turbo at CFG 1 already computes one branch.**

## INT8 model settings

- Kitchen INT8 attention works with BF16 weights as well. In the summary, `BF16` describes the activations. The new `int8_native_layers` and `int8_fast_layers` fields count recognized INT8 projections in the blocks.
- The CFG check supports standard LoRAs on compatible INT8 ConvRot layers, including models with a mix of INT8 and BF16 layers. With [ComfyUI-INT8-Fast](https://github.com/BobJohnson24/ComfyUI-INT8-Fast/tree/48a88b2fde88e986c6444fa1f51589b6089d04f3), we tested ConvRot enabled, LoRA mode `None` and a standard LoRA loader. The coloring LoRA still applies. Dynamic and Stochastic LoRA patches skip sharing.
- Boost also recognizes INT8 Fast's unmodified LayerNorm subclass for AdaLN acceleration. You can keep your current loader. Changing loaders changed the output even with the same file and seed in our tests.

A [console summary](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.6/docs/anima-cosmos.md#reading-the-console) from the default loader with an INT8 Base model follows.

```text
[RS Anima Boost] SM89 BF16 | default_attn=comfy_kitchen_int8 | int8_native_layers=254 | CFG 532/560 shared, 28 verified | batch=paired | AdaLN=1680 FFN(up/down)=0/0 KV=0 hits (113.0 MiB reserved)
```

## Sampling time per page

| GPU | Anima model | Loader | v1.2.5 | v1.2.6 | Runs per version |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 4070 Ti SUPER | Base BF16 | Default | 28.228 s | 15.694 s | 3 |
| RTX 4070 Ti SUPER | Base INT8 | Default | 24.102 s | 13.619 s | 2 |
| RTX 4070 Ti SUPER | Base INT8 | INT8 Fast | 36.065 s | 19.261 s | 2 |
| RTX 5060 Ti | Base INT8 | Default | 49.517 s | 28.190 s | 2 |
| RTX 4070 Ti SUPER | Turbo INT8 | Default | 2.472 s | 2.479 s | 3 |
| RTX 4070 Ti SUPER | Turbo INT8 | INT8 Fast | 3.668 s | 3.500 s | 3 |

**Base v1.0, CFG 4, 20 steps.** All four cases went from 0/560 shared in v1.2.5 to 28 initial checks and 532/560 shared in v1.2.6. Median sampling time fell by 43–47% in these tests.

**Turbo v1.2b, CFG 1, 4 steps.** INT8 Fast went from 0 to 336 AdaLN calls. The default loader showed no measurable benefit. Three runs per version are too few to predict small timing differences on other systems.

We used Linux, ComfyUI 0.49.0, comfy-kitchen 0.2.44, dynamic VRAM and an **8 GiB budget simulated on 16 GiB GPUs**. We have no measurements from the RTX 4060 Laptop GPU. The test used a 1278 × 1600 page (1272 × 1600 after VAE alignment), Cosmos Reference, a coloring LoRA, two separately encoded empty prompts and `er_sde` / `simple`. The table reports median sampling time after warm-up, excluding model loading, VAE decoding and separate output checks.

## Output checks

For each comparison we kept the GPU, loader, model and seed fixed. With INT8 weights, the recorded outputs matched Boost off for 36 final latents, 137 traced steps (both x0 and x), and 24 VAE decodes including RGB pixels across ComfyUI 0.49.0 and 0.46.0. For BF16, outputs matched v1.2.5 for 5 final latents, 40 traced steps and 2 decodes. These results cover the tested configurations and seeds.

## 한국어

ComfyUI의 기본 어텐션으로 **Comfy Kitchen INT8을 계속 사용해도 됩니다.** 노드를 업데이트하고 ComfyUI를 재시작하세요. Anima Cosmos에서 긍정·부정 입력이 완전히 같고 ComfyUI가 두 입력을 함께 처리하면, 각 블록이 첫 계산 결과를 비트 단위로 대조한 뒤 중복 연산을 줄입니다. 검증에 실패하거나 추적 중인 LoRA 가중치가 바뀌면 원래 계산을 사용합니다.

BF16과 지원 대상 INT8 ConvRot 모델에서 확인했습니다. INT8 Fast는 ConvRot을 켜고 LoRA 모드를 `None`으로 둔 뒤 일반 LoRA 로더로 채색 LoRA를 적용했습니다. Dynamic 또는 Stochastic 방식으로 LoRA를 적용하면 공유를 건너뜁니다. 로더를 바꾸면 같은 시드에서도 결과가 달라질 수 있습니다.

양쪽 프롬프트를 비운 Base 채색 테스트에서 CFG 4, 20스텝 기준으로 28개 블록을 검증하고 이후 532회 계산을 공유했습니다. 위 네 조건에서 샘플링 시간 중앙값이 v1.2.5보다 43~47% 줄었습니다. 16 GiB GPU에서 8 GiB 환경을 모사한 결과이며 RTX 4060 Laptop 실측은 아직 없습니다. Turbo는 CFG 1에서 이미 한쪽만 계산합니다. INT8 Fast에서는 별도로 AdaLN 가속이 적용됩니다.
