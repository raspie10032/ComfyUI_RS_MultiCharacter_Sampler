# RS MultiCharacter Sampler 1.2.7 Hangeul

## Anima Cosmos can keep Boost when CFG sharing fails

**Update the nodes and restart ComfyUI.** You can keep your existing workflow, attention backend and loader. Thanks to [kayokin99 for the Base log](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/issues/5#issuecomment-7800481544) and [the Turbo loader comparison](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/issues/5#issuecomment-7800903408).

In v1.2.6, a block that failed the single-row CFG check also lost its other Boost optimizations. With the bundled kernels, Boost now tests that block again with both rows. If this result matches the original bit for bit, subsequent calls can use Boost while still computing both conditions. The first call always returns the original result. If both checks fail or a probe runs out of memory, the block keeps the original calculation.

## Text K/V reuse with LoRAs

Boost can now reuse text keys and values across steps with supported low-VRAM LoRA patches. It checks that the text, LoRA settings and resident weights are unchanged. The cache lasts for one sampler call. For padded prompts, Boost checks that it can reconstruct the projections exactly before reusing the compact copy.

INT8 Fast with LoRA mode `Stochastic` can reuse eligible projections while the weights stay resident. CFG sharing remains disabled for that mode. `Dynamic` LoRA patches skip both optimizations. Turbo at CFG 1 already computes a single condition.

### Reading the [console summary](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.7/docs/anima-cosmos.md#reading-the-console)

- `verification failed=22` counts blocks that failed the single-row check. It can appear alongside `two-row Boost=418 calls, 22 verified` when all 22 pass the separate check and run with both rows for the next 19 steps.
- `LoRA_KV` counts hits on LoRA-patched projections included in the total `KV` hits. `LoRA cache bypassed` indicates that Boost skipped reuse for a LoRA projection and recorded no LoRA hits.
- With empty Turbo prompts the reported cache budget fell from 113.0 to 1.4 MiB. Peak PyTorch allocations in the matching output checks rose by about 0.44 MiB. The budget alone does not measure actual VRAM usage.

## Local measurements

| Model and loader | Steps | v1.2.6 | v1.2.7 | KV hits before → after | Runs per version |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turbo INT8, default | 4 | 2.401 s | 2.400 s | 0 → 168 | 3 |
| Turbo INT8, INT8 Fast Stochastic | 4 | 3.582 s | 3.587 s | 0 → 168 | 4 |
| Base BF16, 22 simulated failures | 20 | 28.442 s | 27.957 s | 0 → 1,108 | 3 |
| Base INT8, default, all blocks passed | 8 | 3.712 s | 3.734 s | 0 → 392 | 4 |

**Turbo sampling time was essentially unchanged.** The two loaders each recorded 168 hits with weights ready and 112 when starting from a cold load. These small samples do not establish a general speedup.

**The 22 failures were simulated.** We flipped one bit in the discarded single-row test results of 22 blocks in both versions. This reproduced the reported 114/560 sharing count. All 22 passed the separate two-row check in v1.2.7. We still do not know why the original checks failed on the RTX 4060 Laptop or how fast this version runs there.

The first three rows used an RTX 4070 Ti SUPER with a 1278 × 1600 input. The last used an RTX 5060 Ti at 768 × 1024. Both GPUs have 16 GiB and ran with a simulated 8 GiB budget. We used ComfyUI 0.49.0, dynamic VRAM, Kitchen INT8 attention, Cosmos Reference, a coloring LoRA, empty prompts, `er_sde` / `simple`, CFG 1 for Turbo and CFG 4 for Base. Times are medians for sampling after warm-up, excluding model loading, decoding and output checks.

Across 39 comparisons the final latents matched the corresponding reference (Boost off, v1.2.6 or both). In 25 traced runs against Boost off, all 120 pairs of step outputs (x0 and x), VAE decodes and RGB pixels matched bit for bit. These checks cover the tested configurations and seeds.

## 한국어

노드를 업데이트하고 ComfyUI를 재시작하면 기존 워크플로우에서 바로 사용할 수 있습니다. Anima Cosmos에서 CFG 공유 검증에 실패한 블록도 두 조건을 모두 계산한 Boost 결과가 원본과 비트 단위로 일치하면 다음 호출부터 가속을 유지합니다. 콘솔의 `two-row Boost`에서 적용 횟수를 확인할 수 있습니다.

지원하는 저메모리 LoRA의 텍스트와 가중치 상태가 유지되면 텍스트 K/V를 재사용합니다. `LoRA_KV`는 전체 KV 적중 중 LoRA가 적용된 투영의 적중 횟수입니다. INT8 Fast의 Stochastic 모드에서도 지원하며, 이 모드의 CFG 공유는 계속 꺼져 있습니다.

Turbo에서는 캐시 적중이 늘어도 샘플링 시간은 거의 같았습니다. Base 20스텝은 22개 블록에서 검증 실패를 의도적으로 만든 실험입니다. 실제 RTX 4060 Laptop에서 검증이 실패한 원인과 업데이트 후 속도는 아직 확인하지 못했습니다.
