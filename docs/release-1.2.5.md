# RS MultiCharacter Sampler 1.2.5 Hangeul

## See what Anima Boost did during sampling

Update the nodes, restart ComfyUI and use your existing workflow. After each completed sampler call through Anima Boost, look for **`[RS Anima Boost]`** in the ComfyUI console at the default INFO level. This release adds diagnostics and keeps the acceleration and memory checks from v1.2.4.

Here is one line from Anima Base with a Cosmos reference, a coloring LoRA, two empty prompts, CFG 4 and 20 steps at 1278 × 1600.

```text
[RS Anima Boost] SM89 BF16 | default_attn=pytorch | CFG 532/560 shared, 28 verified | batch=paired | AdaLN=1680 FFN(up/down)=560/0 short-text=559 (+1 check) KV=0 hits (0.0 MiB reserved)
```

Boost verified 28 blocks on the first step and shared the calculation between the positive and negative inputs on the next 19 steps. That accounts for 532 of the 560 block calls. Text KV caching is independent, so zero cache hits can appear alongside successful CFG sharing.

| If you see | What it means |
| --- | --- |
| `batch=split` | ComfyUI processed the two conditions in separate model calls. |
| `conditioning differs` | The actual conditioning tensors differed. |
| `low VRAM` | The line gives the available memory and the threshold for checking whether work can be shared. |
| `attention override` | A model-specific setting was active, even if the default backend reads `pytorch`. |
| `CFG n/a (one condition only)` | Only one condition ran. This is expected for Turbo at CFG 1. |

**Reporting a problem?** Paste just the summary line. It contains no prompts, file paths or images. If you see no summary, check for `skipped at setup`, the log level and the sampler’s MODEL connection. [More about the counters](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.5/docs/anima-cosmos.md#reading-the-console)

## Validation

On an RTX 4070 Ti SUPER with an 8 GiB memory budget, final latent hashes matched v1.2.4 in all 15 comparisons. The recorded outputs also matched for all 55 traced steps and all 12 decoded images, including RGB pixels. The summary counts agreed with separate counters in 12 instrumented runs. These tests checked diagnostics and output consistency. They did not measure a speedup or cover the RTX 4060 Laptop GPU.

## 한국어

업데이트 후 ComfyUI를 재시작하고 기존 워크플로우를 실행하세요. Anima Boost를 거친 샘플링이 끝나면 기본 INFO 수준에서 **`[RS Anima Boost]`**로 시작하는 요약이 한 줄 표시됩니다. 이번 버전은 v1.2.4의 가속 조건과 메모리 검사를 유지합니다.

위 예시에서 첫 스텝의 28개 블록은 결과를 검증했고, 이후 19스텝에서 532회 계산을 공유했습니다. `KV=0 hits`여도 CFG 공유는 가능합니다. Turbo의 CFG 1처럼 한쪽 조건만 실행하면 `CFG n/a`가 정상입니다.

문제가 있다면 요약 한 줄만 공유해 주세요. 프롬프트, 파일 경로, 이미지는 포함되지 않습니다. [콘솔에서 가속 여부 확인하기](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.5/docs/anima-cosmos.md#콘솔에서-가속-여부-확인하기)
