# Anima Cosmos Reference

For a black-and-white page and a coloring LoRA, start with the
[KSampler workflow](../examples/boost/universal-boost-ksampler-anima-cosmos.json)
([API](../examples/boost/universal-boost-ksampler-anima-cosmos-api.json)).
For separate color prompts on the left and right, use the
[RS regional workflow](../examples/cosmos/anima-cosmos-regional.json)
([API](../examples/cosmos/anima-cosmos-regional-api.json)).
Both use ComfyUI core and RS nodes. Select your Anima model, matching text
encoder and VAE, a page in place of `page.png`, and your installed
[coloring LoRA](https://civitai.red/models/2685547/manga-doujinshi-colorizer-anima-edit-lora).
The workflows contain no weights or source pages. They preview the result.
Connect Save Image or enable RS autosave to keep each output.

## Wiring

| Destination | Connect VAE Encode to | Starting latent |
| --- | --- | --- |
| KSampler | **RS Anima Cosmos Reference** and KSampler's `latent_image` | The latent supplied to KSampler |
| RS Sampler or Progressive Sampler | The sampler's optional `cosmos_reference` input | The same page |
| RS Sampler with a Cosmos node on MODEL | The Cosmos node only | The sampler's usual empty latent |

1. Apply the LoRA to the model. For KSampler, connect the patched model to
   **RS Anima Cosmos Reference → RS Universal Model Boost → KSampler**.
   Keep both text inputs empty for the supplied coloring example. It uses
   20 steps, CFG 5, `dpmpp_2m_sde_gpu`, `simple` and denoise 1.
2. For regional edits, connect the LoRA model directly to the RS sampler
   and turn on **Model Boost**. Edit the two color prompts to match your
   page. The example splits the page left/right. Insert **RS Character Position**
   or a mask node before Finalize for other layouts. Set both the resize
   node and the sampler to the same dimensions, in multiples of 16.
   The example stretches to 1024 × 1536, so change both sizes for other
   aspect ratios.
3. Use only one Cosmos connection. An existing
   [Mirumo0u0 Cosmos Reference](https://github.com/Mirumo0u0/ComfyUI-Cosmos-Reference)
   MODEL connection can stay at full resolution with one matching page.
   Use the built-in RS input or RS node for progressive size changes.

The model sees the noisy target followed by a clean page at the same timestep.
Both frames attend to one another. The RS sampler sends regional positive
prompts only to the target and the common caption to the reference.
Only the target prediction returns to the sampler. The reference can affect
composition and lettering. Exact preservation of lines and text is unverified.

## Anima Turbo on NVIDIA Ada

For Anima Turbo v1.2 BF16, select the Turbo model in the KSampler example and
try 4 steps, CFG 1, `er_sde` and `simple`. Leave Model Boost after the Cosmos
node. At CFG 1, compatible Ada GPUs can accelerate feed-forward layers and
short prompts even with one conditioning input. See the
[RTX 4070 Ti SUPER measurements](releases/release-1.2.3.md).

## When Boost can share CFG work

Boost can check for duplicate rows when ComfyUI uses PyTorch or its built-in
Comfy Kitchen INT8 attention by default. With Kitchen enabled, look for
`default_attn=comfy_kitchen_int8` in the summary. Both the original calculation
and the trial use the same backend. A per-model attention override skips the check.

The example's two empty prompts often produce identical BF16 conditioning.
For an eligible two-row CFG batch, RS compares
both frames, the text, the timestep embedding and the AdaLN offset byte for
byte. The first call checks each block against the original two-row result.
If the single-row check fails, Boost can test its bundled kernels with both
rows. A bitwise match lets that block keep Boost on later calls while still
computing both conditions. If both checks fail, it keeps the original path.
If the optional first check runs out of GPU memory, RS keeps the original
result and skips further checks for that block and layout during the sample.
Both frames always remain in the attention sequence. Different conditioning,
CFG 1, split batches and the RS regional workflow do not get this saving.
The size of the speedup depends on how often the two rows match.

The CFG check has a separate memory allowance, so it can run even when
there is no room for a persistent text K/V cache. With dynamic VRAM, RS
checks standard LoRAs on BF16 projections and compatible INT8 ConvRot
projections, including models that mix both. For ComfyUI-INT8-Fast, use
the default LoRA mode `None` with the standard LoRA loader. The loader
still applies the LoRA. The CFG check skips unsupported dynamic patches
such as INT8 Fast's stochastic and dynamic LoRA modes. A block
uses the original calculation if its weight signature is unavailable or
changes after verification. Custom weight callbacks disable sharing.

The same check runs on NVIDIA CUDA with `RS_BOOST_TORCH_ONLY=1` when the
Cosmos node is connected before Boost. This option disables bundled RS kernels.
To compare results, use the same GPU and attention backend for both runs.

With supported low-VRAM LoRAs, Boost can reuse text K/V across steps
while the text, LoRA settings and resident weights stay the same. INT8 Fast
Stochastic allows this reuse even though CFG sharing stays off. Dynamic
LoRA patches skip both. See the [measurements](releases/release-1.2.7.md).

## Reading the console

Look for `[RS Anima Boost]` in the ComfyUI console at INFO level. Each
completed sampler call that runs through Anima Boost prints one summary.
An example from a 20-step Base run with 28 blocks follows.

```text
[RS Anima Boost] SM89 BF16 | default_attn=pytorch | CFG 532/560 shared, 28 verified | batch=paired | AdaLN=1680 FFN(up/down)=560/0 short-text=559 (+1 check) KV=0 hits (0.0 MiB reserved)
```

The first 28 block calls verified the result. The next 532 shared work.
The denominator counts all calls to wrapped blocks, including fallbacks.
Kernel counts include verification work. KV hits count reuse of text
projections. Zero hits can coexist with successful CFG sharing.

| Message | Meaning |
| --- | --- |
| `verification failed` | The single-row CFG check failed for this many blocks. They can still pass the separate two-row check. |
| `two-row Boost` | Calls that kept both conditions after verification, followed by the number of successful two-row checks. |
| `LoRA_KV` | Hits on LoRA-patched text projections, included in total KV hits. The reserved amount is the cache budget. |
| `LoRA cache bypassed` | Reuse was skipped for a LoRA projection and no LoRA hits were recorded. |
| `int8_native_layers` / `int8_fast_layers` | Number of recognized INT8 projections inside the blocks for ComfyUI or INT8 Fast. BF16 describes the activations. Kitchen INT8 attention also works with BF16 weights. |
| `batch=paired` / `batch=split` | The two conditions ran together / in separate model calls. |
| `conditioning differs` | The conditioning tensors differed, even if the prompt strings looked identical. |
| `low VRAM` | Free memory did not exceed the displayed threshold for the sharing check. |
| `unsupported default attention` | Boost could not identify the Cosmos default as PyTorch or the registered Comfy Kitchen INT8 backend. |
| `attention override` | A per-model override was present. The default can still read `pytorch`. |
| `LoRA changed` | A weight or residency check invalidated sharing after verification. |
| `CFG n/a` | No recognized Cosmos reference or only one condition, as with Turbo at CFG 1. |

If the summary is missing, check the console log level, any
`skipped at setup` message and the MODEL connection to the sampler.
The summary excludes prompts, file paths and image data.

## Limits

- RS samples one page at a time. Queue one job per page. KSampler accepts a
  shared reference or one reference per item in the same order. Encode at the
  target size. Progressive sampling resizes from the original latent each stage.
- Disconnect other reference methods, including SnapRef and Role K/V, and
  single-frame Anima LLLite patches. For 3D pose, use `masks_only`.
  Reconnect the original page when restoring settings from an image.
- The second frame doubles the image token count. Eligible BF16 blocks can
  use AdaLN and projection kernels. RS checks the masked self-attention kernel
  against PyTorch on first use and falls back if the results differ.
  Token LoRA projection fusion stays off. Check `routing_audit.anima_boost`
  in `generation_info` for actual kernel use. Speed depends on the workflow.

## 만화 채색 연결법

일반 KSampler에서는 채색 LoRA를 적용한 모델을 **RS Anima Cosmos Reference →
RS Universal Model Boost → KSampler** 순서로 연결합니다. 원고를 VAE Encode로
한 번 인코딩하고 같은 출력을 Cosmos 참조와 KSampler의 `latent_image`에 연결하세요.

캐릭터마다 색을 지정하려면 RS 샘플러의 `cosmos_reference`에 VAE Encode 출력을
직접 연결하고 **모델 부스트**를 켜세요. 초기 잠재 이미지와 참조에 같은 원고를
사용합니다. MODEL 경로에 Cosmos 노드를 연결하면 초기 잠재 이미지는 비어 있습니다.
두 방식은 하나만 선택하세요. 원고 크기와 샘플러 해상도를 맞추고 한 번에 한 장씩
처리합니다. 점진 해상도에서는 RS 내장 방식을 사용하세요.

ComfyUI의 기본 어텐션이 PyTorch 또는 내장 Comfy Kitchen INT8일 때 CFG 공유를
검사합니다. Kitchen을 쓰면 요약에 `default_attn=comfy_kitchen_int8`이 표시되고,
원래 계산과 검증 모두 Kitchen을 사용합니다. 모델에 별도 어텐션을 지정하면 검사를 건너뜁니다.

채색 예제처럼 두 프롬프트가 비어 있으면 KSampler가 긍정·부정 조건을 한 배치로
처리할 때 계산을 공유할 수 있습니다. 두 행의 입력이 비트 단위로 같고 각 블록이
첫 검증을 통과한 경우에만 적용합니다. 프롬프트가 다르거나 CFG가 1인 경우,
영역별 채색을 쓰는 경우에는 이 부분의 가속을 기대하기 어렵습니다.

텍스트 K/V 캐시를 저장할 여유가 없어도 CFG 공유 검사는 따로 실행할 수 있습니다.
동적 VRAM에서는 BF16 레이어와 지원 대상 INT8 ConvRot 레이어에 적용한 표준 LoRA도
검사합니다. 두 형식을 섞은 모델도 가능합니다. ComfyUI-INT8-Fast에서는 기본
LoRA 모드 `None`을 쓰고 일반 LoRA 로더를 연결하세요. 이 설정에서도 LoRA가
적용됩니다. Stochastic이나 Dynamic 방식의 가중치 패치가 있으면 공유를 건너뜁니다.
가중치 상태를 확인할 수 없거나 검증 후 상태가 바뀌면 해당 블록은 원래 계산을
사용합니다. 사용자 지정 가중치 함수가 있으면 공유하지 않습니다.

CFG 공유가 검증에 실패한 블록은 두 조건을 모두 계산한 Boost 결과를 원본과 다시
대조합니다. 비트 단위로 일치하면 다음 호출부터 두 조건을 계산하면서 가속을 유지합니다.
지원하는 저메모리 LoRA의 텍스트와 가중치 상태가 유지되면 텍스트 K/V를 재사용합니다.
INT8 Fast의 Stochastic 모드에서도 재사용할 수 있습니다. Dynamic 모드에서는
두 기능을 모두 건너뜁니다. [측정 결과](releases/release-1.2.7.md)를 참고하세요.

## 콘솔에서 가속 여부 확인하기

Anima Boost를 거친 샘플링이 끝나면 ComfyUI 콘솔에 `[RS Anima Boost]`로
시작하는 요약이 INFO 수준으로 한 줄씩 표시됩니다. 위 예시의
`CFG 532/560 shared, 28 verified`는 블록 호출 560회 중 28회에서 결과를
검증하고 나머지 532회에서 계산을 공유했다는 뜻입니다. 커널 호출 수에는
검증도 포함됩니다. 텍스트 KV 캐시 적중이 0회여도 CFG 공유는 가능합니다.

- `verification failed`는 한 행으로 계산하는 검증에 실패한 블록 수입니다.
  `two-row Boost`는 두 조건을 모두 계산하면서 가속한 횟수와 해당 검증을 통과한 수입니다.
- `LoRA_KV`는 전체 KV 적중 중 LoRA가 적용된 텍스트 투영의 적중 횟수입니다.
  재사용을 건너뛰고 LoRA 적중이 없으면 `LoRA cache bypassed`가 표시됩니다.
  `reserved`는 캐시 예산입니다.
- `BF16`은 연산에 쓰는 활성값의 형식입니다. `int8_native_layers`와
  `int8_fast_layers`는 각각 ComfyUI 기본 로더와 INT8 Fast로 읽은 블록 안에서
  확인한 INT8 레이어 수입니다. BF16 가중치로도 Kitchen INT8 어텐션을 쓸 수 있습니다.
- `batch=paired`는 긍정·부정 조건을 함께 처리했고, `batch=split`은 두 조건을
  따로 처리했다는 뜻입니다. `conditioning differs`는 입력 텐서가 다른 경우입니다.
- `low VRAM` 뒤에는 공유 검사 시점의 가용 메모리와 기준값이 나옵니다.
- `default_attn`은 기본 어텐션입니다. `attention override`가 보이면
  모델에 별도 설정이 적용됐습니다. 로그만으로 해당 노드를 특정할 수는 없습니다.
- `LoRA changed`는 검증 후 가중치 상태가 바뀐 경우입니다. Cosmos를 쓰지
  않거나 Turbo CFG 1처럼 한쪽 조건만 처리하면 `CFG n/a`가 표시됩니다.

요약이 없다면 콘솔 로그 수준, `skipped at setup` 메시지, 샘플러의 MODEL
연결을 확인하세요. 요약에는 프롬프트, 파일 경로, 이미지가 들어가지 않습니다.
