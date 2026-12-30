# Per-character LoRA — Digeut

Choose the application mode on **RS Character LoRA** or in **RS Workspace**.
The choice travels through the character pipe and is saved in PNG/WebP metadata.

| Mode | Denoising |
| --- | --- |
| **Precision** (`precision`, default) | Evaluates each distinct model LoRA setting independently, then blends the predictions with the regional masks. |
| **Normal** (`normal`) | Shares model layers for supported Anima and SDXL linear LoRAs, using fixed regional weights. See [the shared LoRA comparison](validation/shared-lora-experiment.md). |
| **Token** (`token`) | Shares model layers and weights adapter deltas with RS region masks and attention to character captions. |

The Detailer continues to apply the matched character's adapter separately for each crop.

### Token application

Thanks to **Larve_X**, creator of the Krea 2 node **Krea2 Separated Character Lora - Dalcefo**, for sharing the attention-based character LoRA routing method. RS integrates the idea with numbered character regions and extends it to compatible layers across model families. The benchmarks below measure the RS integration. [Original post and node download](https://arca.live/b/aiart/190906450) · [Third-party notice](../THIRD_PARTY_NOTICES.md#character-lora-token-routing)

Token uses the existing RS regional layout. On image projections, the computed mask
sets the maximum influence of each slot. The sampler estimates relative caption
affinity on up to four attention heads before regional key restriction, then scales
the masked adapter delta. Early projections can use the fixed mask until scores
are available. Text projections receive the adapter for their caption. The
unconditional CFG branch uses the incoming model without character model adapters.
These changes can affect character detail and composition.

Token supports matching additive linear LoRA and linear LoKr on Krea 2, Anima,
MOSS-Image and SDXL, with compatible projection routes for FLUX.1 and FLUX.2.
An adapter that targets a convolution, timestep modulation or another unsupported
layer uses Precision when the selected reference method permits it. Generation
info reports the effective mode and reason. Anima Role K/V requires Normal for
character LoRAs. Anima SnapRef requires Normal or Token, and SnapRef Moss requires
Token for character model LoRAs. RS Workspace selects regional layout on MOSS
when Token is selected with an active character model LoRA. A Precision fallback
still uses the selected layout.
When wiring nodes manually, select regional layout to combine numbered SnapRef
Moss references with character adapters.

### Denoising time across 100 matched prompts and seeds

These are per-mode median times for the 768×512 benchmark below, measured
after the first step. All modes used the same sampling settings within each model.

| Model | Steps | Precision | Normal | Token |
| --- | ---: | ---: | ---: | ---: |
| Krea 2 Turbo FP8 | 8 | 5.36 s | Uses Precision | 2.87 s |
| Anima Base 1.0 | 16 | 13.30 s | 8.15 s | 7.18 s |
| MOSS-Image Base INT8 | 12 | 6.51 s | Uses Precision | 3.32 s |
| SDXL / Illustrious XL | 16 | 5.82 s | 3.58 s | 3.78 s |
| FLUX.1 | 8 | 7.90 s | Uses Precision | 5.19 s |
| FLUX.2 Klein 9B | 4 | 2.31 s | Uses Precision | 1.15 s |

These timings apply to the listed checkpoints and adapter combinations.

### Accuracy across 100 matched prompts and seeds

Each model used the same 100 prompt and seed pairs across modes, varying the scene,
subject spacing, lighting, props and slot assignment. The counts are confirmed
passes from visual review with mode labels hidden. Indeterminate cases stay in
the denominator. The character or style name was included in half the prompts.

| Model | Criterion | Precision | Normal | Token |
| --- | --- | ---: | ---: | ---: |
| Krea 2 | Two subjects | 96/100 | Uses Precision | 97/100 |
| Krea 2 | Lara likeness, name included / omitted | 49/50 · 0/50 | Uses Precision | 49/50 · 0/50 |
| Anima | Two subjects | 99/100 | 99/100 | 100/100 |
| Anima | Both characters' visible features match | 30/100 | 33/100 | 28/100 |
| MOSS | Two subjects | 98/100 | Uses Precision | 99/100 |
| MOSS | Props match their assigned sides | 62/100 | Uses Precision | 81/100 |
| SDXL | Two subjects | 27/100 | 23/100 | 14/100 |
| SDXL | Both characters' visible features match | 0/100 | 0/100 | 0/100 |
| FLUX.1 | Two subjects | 95/100 | Uses Precision | 99/100 |
| FLUX.2 Klein 9B | Two subjects | 89/100 | Uses Precision | 89/100 |
| FLUX.2 Klein 9B | Stronger Elsa likeness in the higher-strength slot, name omitted | 38/50 | Uses Precision | 11/50 |

The MOSS test used style and camera adapters. FLUX.1 used two style adapters
restricted to compatible linear layers. FLUX.2 used one character adapter at
1.0 and 0.45 in separate slots. Anima's appearance check was indeterminate
in 67 Precision, 66 Normal and 69 Token images. These results apply to the
tested configurations. Token is a selectable mode and Precision is the default.

Use **0.1.7 Zeta Fix or later** for Anima with dynamic VRAM. Version 0.1.6 could
save the correct LoRA selections while applying them to an unused model instance.
The fix resolves the actual inference layers for each call and retains the shared
small-factor backend. [Controlled comparisons and scope](releases/release-0.1.7.md).

In **RS Character LoRA** (or the legacy combined prompt node), each active character has `characterN_lora`,
`characterN_lora_strength` (model), and `characterN_lora_clip_strength` (text encoder).
Choose an installed file from `models/loras`; subfolders are supported. `None` disables
that slot's LoRA. Strength controls appear after selecting a file. Text slots hide
these controls and never receive a character LoRA. Maximum region count remains 10.

Continue using the existing character pipe; no extra per-character loader nodes are
needed. A global style or acceleration LoRA can remain on the incoming MODEL/CLIP.
Slot LoRAs are added on top of that input. Use matching files for the model family.
MOSS 8-step and similar acceleration LoRAs belong on the global model loader.

The base model, checkpoint and global LoRA connections are still explicit workflow
inputs. Slot filenames and both strengths are saved with the character metadata in
PNG/WebP. Load Image restores them into the pipe, and the next sampler/detailer uses
matching local files. This works independently of `use_image_settings`, which controls
generation settings. Missing or incompatible LoRAs report an error rather than being
silently skipped. Old images/workflows without this extension use `None`.

## Precision execution

The sampler keeps its existing character attention routing in each model evaluation.
Native ComfyUI conditioning hooks evaluate each distinct model-LoRA combination; spatial
masks combine the resulting positive **and negative** predictions before CFG. The
coordinate/box masks use the existing feather and overlap policy. An uncovered box
background or text box uses the incoming model, without additional character LoRAs.
Identical model-LoRA combinations share a hook group. Model weights are restored by
ComfyUI after the sampling call, including error/interruption cleanup. Supported
Anima/SDXL linear LoRAs instead use the factor-only path below without patching base weights.

CLIP LoRA applies to the character's positive prompt. If any slot has a negative
caption, the sampler also uses each character's CLIP to encode the common negative
plus that slot's exclusions for its mask. Background and text regions use the
incoming CLIP. With all slot negatives empty, the sampler encodes the common
negative once with the incoming CLIP.

The detailer uses the LoRA of the character selected by its normal matching step.
It samples one crop at a time using that character's selected LoRA backend and CLIP; it retains
the existing ownership mask and ambiguous-match skip behavior.

There is no extra full checkpoint per slot, but there are extra forward passes and
weight changes. In the initial Anima 1024×768/30-step test, a baseline/global-LoRA
generation took about 30 seconds and two distinct regional LoRAs took about 147
seconds. A subsequent paired test measured 150–156 seconds with weight hooks versus
about 66 seconds with the Anima factor-only path below. These are measurements from
one local setup, not general performance ratios.
The fallback uses ComfyUI's low-memory hook mode, avoiding cached full patched
weights per combination. File tensors and CLIP patches still consume memory.

### Factor-only execution

Ordinary Anima and SDXL Linear LoRAs automatically use ComfyUI's native **Bypass LoRA**
implementation: `W(x) + strength * up(down(x))`. Small factor tensors are shared
between slots using the same file, including different strengths. It avoids storing
merged full-size weights and repeatedly synthesizing them when switching regions.
Distinct LoRA combinations still need separate model predictions; this does not
combine multiple characters into one model evaluation.

All model patches in a file must qualify. Plain linear Q/K/V slice adapters also
qualify on supported MOSS INT8/FP8 checkpoints. Complex adapters use an
execution-scoped weight-delta path: DoRA, LoHa/DoHa, LoKr/DoKr, GLoRA, OFT, BOFT,
LoCon/convolutional LoRA (including Tucker forms), IA3, and native diff/set patches.
The installed core supplies the weight algebra except for the additional LyCORIS
IA3 loader. Only the current layer is expanded in FP32; the original quantized
forward is retained, and its output receives the requested weight correction.
This can cost substantially more time and temporary memory than factor-only LoRA.
Normal mode falls back to Precision for these complex adapters. CLIP still uses
the existing native patch path. Older cores without bypass, unsupported model
families and multi-GPU clones retain native hooks when possible; unsupported
packed layers report the target key, adapter class and slice information.

See [adapter formats and validation boundaries](adapter-formats.md). This does not
promise every algorithm or every third-party tensor layout: timestep-dependent
T-LoRA is explicitly rejected, and GLoKr/custom loaders, GGUF/custom quantization,
and shape-changing adapters remain outside this implementation.

Factor device copies are released after sampling, including errors or cancellation.
Each prediction restores temporary forward dispatch, also on partial setup failure.
The ordinary model, original file tensors and temporary activations still use memory.
Changed floating-point operation order can change pixels even at the same seed;
old metadata records the same LoRA settings, not a bit-identical legacy backend.
The two rank-32 test LoRAs retain about 175 MiB of factor data instead of a potential
6.56 GiB full merged-weight cache. That cache was already disabled in the old
low-memory path; this is not a measured 6.56 GiB reduction in the current runtime.
See [measured scope and limitations](validation/regional-lora-bypass-validation.md).

## Limits

- Regional LoRA is a spatial influence, not an isolated paint layer. Attention,
  diffusion and VAE decoding can carry changes across boundaries; exact containment
  or identity fidelity is not guaranteed. Feathered boundaries also blend influences.
- A single model hook is constant over the diffusion run. Existing step schedules
  continue controlling prompt routing; they do not change the slot LoRA strength.
- Choose one LoRA per character in this version. Compose a global stack upstream if
  needed. No automatic downloading or model-family conversion is performed.
- A LoRA that changes Anima's precomputed `llm_adapter` is rejected for slots; connect
  it globally. It cannot be correctly separated through denoising hooks alone.
- MOSS native layout uses one literal prompt encoding. Per-character CLIP LoRA
  requires `regional`, or CLIP strengths of zero in native mode.
- Node-level ComfyUI caching follows input filenames. If replacing a LoRA's contents
  under the same name, invalidate the graph/cache or restart ComfyUI before comparison.

## 한국어

**RS Character LoRA**에서 **캐릭터 N LoRA**를 고르고 **모델 강도 / CLIP 강도**를
설정합니다. 파일을 선택하면 강도 입력이 나타납니다. `None`은 미사용이며 글자
영역에는 적용되지 않습니다. 기존 캐릭터 파이프만 연결하면 샘플러와 디테일러가
함께 사용합니다. 전체 스타일·가속 LoRA는 기존 전체 로더에 연결하세요.

PNG/WebP 메타데이터에 파일명과 두 강도가 저장됩니다. 이미지 로더로 복원하면
실행 시 같은 로컬 파일을 사용하므로, 다른 PC에서는 그 파일을 `models/loras`에
준비해야 합니다. 없는 파일·다른 모델 계열·지원하지 않는 텍스트 어댑터는 오류로
알려줍니다. 이전 이미지·워크플로는 미사용 상태로 열립니다.

서로 다른 LoRA가 늘면 계산도 늘어납니다. 상자로 완벽하게 잘라 붙이는 기능이
아니므로 영역 밖의 구도·색·배경에도 변화가 생길 수 있습니다. 정확한 캐릭터 재현과
분리 품질은 모델·LoRA·프롬프트마다 확인해야 합니다.

0.2.3의 **일반 적용**은 지원되는 Anima·SDXL 선형 LoRA의 레이어 계산을 공유합니다.
**정밀 적용**은 LoRA 설정별 예측을 분리하고, 지원되는 선형 LoRA는 작은 행렬을 직접
계산해 반복 가중치 합성 비용을 줄입니다. 기본값과 모드가 없는 기존 이미지는 정밀입니다.
일반에서 미지원 구성은 이유를 표시하고 정밀로 처리하며, 디테일러는 항상 정밀을 씁니다.
**토큰 적용**은 RS 영역 안에서 캐릭터 문장에 대한 어텐션을 사용해
이미지 토큰별 LoRA 강도를 조정합니다. 위의 프롬프트·시드 100쌍 비교에서
Krea 2·Anima·MOSS·FLUX는 토큰 적용이 가장 빨랐고, SDXL은 일반 적용이
가장 빨랐습니다. SDXL의 두 인물 유지 성공은 정밀 27장, 일반 23장,
토큰 14장이었습니다.
기본 모델 계산을 공유하면 얼굴·의상·구도와 특징 섞임 정도가 달라질 수 있습니다.
일부 FLUX 선형·양자화 어댑터는 기존 전용 Bypass 경로를 사용하고, 확장 형식과
그 밖의 구성은 호환되는 기존 경로로 처리합니다. [모드별 시험과 한계](validation/shared-lora-experiment.md).

## 日本語

**RS Character LoRA** で **キャラクター N LoRA** を選び、モデル強度と CLIP 強度を
設定します。`None` は無効です。文字領域には適用しません。既存の専用パイプで
Sampler と Detailer に渡します。全体の画風・高速化 LoRA は通常のローダーへ
接続してください。

PNG/WebP にファイル名と強度を保存し、画像ローダーから復元できます。同名の
ローカルファイルが必要です。不足・モデル不一致・未対応のテキストアダプターは
エラーを表示します。旧画像・旧ワークフローでは無効のまま動作します。
LoRA の組合せが増えるほど計算量も増えます。領域外への影響や境界の混ざりは
完全には防げません。

0.2.3の**通常適用**は、対応するAnima・SDXL線形LoRAのレイヤー計算を共有します。
**精密適用**は設定ごとの予測を分離し、対応する線形LoRAを小行列で計算して重みの
再合成を減らします。初期値と旧画像は精密です。通常の非対応構成は理由を記録して
精密に切り替え、ディテイラーは常に精密を使用します。共有方式では顔・服・構図や
特徴の混ざり方が変わる場合があります。一部のFLUX線形・量子化アダプターは既存の
専用Bypass経路を使用し、拡張形式などは対応する従来経路を使います。
[モード別の試験と制限](validation/shared-lora-experiment.md)。

## Example and validation

[Two-character Anima workflow](../examples/zeta/two-character-loras-anima.json)
uses the same prompts, seed and LoRA strengths as the AB comparison. Select matching
local model and LoRA filenames before running; the model files are not included.
[Validation scope, measurements and limitations](validation/regional-lora-validation.md).
