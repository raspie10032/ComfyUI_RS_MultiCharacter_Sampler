# Experimental character image reference / 실험적 이미지 참조 / 実験的画像参照

[SnapRef Mix · 이미지 비교와 연결 순서 / Illustrated guide](snapref-mix.md)

**Supported, NOT RECOMMENDED · 지원하지만 권장하지 않음 · 対応していますが非推奨**

This optional feature transfers broad visual cues. Exact face identity, small
accessories and separation in overlapping regions are not guaranteed. Prefer a
character LoRA when available. Reference processing adds model weights, memory
and generation time.

## Connect

`Character Prompt → Image Reference → Position / LoRA → Finalize → Sampler`

Building-node order is free. One Reference node binds one image to the same
character number used by Prompt, LoRA and Position. Use ordinary Load Image
outputs. Finalize discards disabled/out-of-range characters. Text regions cannot
have references. Existing point, box and silhouette masks select the target region.
No external IP-Adapter/model-patch node is needed for this input.

- **Resolution:** 64–16384 in 16px steps, default 384. Resize the longest edge while
  retaining aspect ratio. Native VAE backends align to model grids; SD encoders
  use their fixed internal grid. Anima reference-frame encoding also follows the
  target canvas grid, so this control is not a universal token/memory budget.
- **Strength:** 0–2, default 0.6. Start low; stronger references can copy poses,
  distort colors or compete with character LoRAs. The updated native paths have
  different strength semantics from Redux/IP-Adapter: old values are retained,
  but they do not reproduce old pixels.
- **OFF / strength 0:** loads/downloads no reference weights for that character.
- **Sampler only:** the detailer retains its prompt/LoRA behavior and ignores
  references. Basic generation requires no optional reference dependencies.
- **Metadata:** saves reference number, fingerprint, resolution and strength,
  not image pixels. Reconnect source images after loading generation metadata.

For **whole-page coloring** with an Anima edit LoRA, see
[Anima Cosmos Reference](anima-cosmos.md). It uses a VAE latent for the whole
canvas. The numbered slots below are for individual characters.

## Anima Reference methods

Choose the method on each enabled **Image Reference** node. The first use
verifies or downloads its dedicated adapter. Set the same backend for all
active reference slots. SnapRef modes can differ by slot.

| Method | Model and use |
|---|---|
| `reference_frame` | Default pilot frame for 2B / 2.9B. |
| `reference_frame_v2` | Asymmetric rank-64 Ref Adapter for 2B / 2.9B with sample-scoped K/V caching. Supports LLLite on 2B. [Guide](anima-reference-v2.md) |
| `snapref` / `snapref_char` | Character + style or character only for 2B / 2.9B. The sampler selects [v2a](https://huggingface.co/0ppxnhximxr/snapref-v2a), v2s PRE1 or [v3](#snapref-v3). Supports LLLite 3D pose on 2B and compatible character LoRAs in Normal or Token mode. |
| `role_kv_v2` / `role_kv_v3` | Role Ref KV BF16 weights for 2B / 2.9B. V3 accepts a separate pose image on the node. [Guide](anima-role-kv.md) |
| `role_kv` | Legacy v1 for 2B and existing workflows. |

The new reference adapters use the original 28 blocks on Anima 2.9B. Reference
quality on 2.9B depends on how well the 2B-trained weights transfer. Use the
numbered image input for each character to keep the adapter's K/V bank assigned
to that slot.

### Model Boost

Enable **Model Boost** on the RS sampler. Reference data is scoped to one
sampling run. A verified CPU copy of one SnapRef adapter can survive between
runs. It contains weights and metadata only. A scaled FP8 adapter can reuse
its restored BF16 matrices within the same 768 MiB limit. MOSS v4 FP8
can use up to 1.5 GiB when at least 12 GiB of RAM is available. The v4
FP32 file stays memory-mapped.

- SnapRef and Reference Frame can share a mask row across queries in one
  region. The first call for each layout compares the output bytes with
  dense PyTorch attention. A mismatch keeps the dense path for that layout.
- Role Ref KV keeps its own normalization. It can reuse text projections,
  spatial masks and the original FP32 rotary arithmetic with fewer copies.
- SnapRef Moss PRE1 can reuse per-reference strengths and region overlap
  counts. Native edit workflows can reuse the token indices and attention
  weights for the current branch.

For a kernel-free comparison, start ComfyUI with
`RS_BOOST_TORCH_ONLY=1` and leave **Model Boost** enabled. This disables
bundled RS kernels while retaining eligible PyTorch optimizations. Compare
with Boost off on the same GPU, seed, sampler and attention backend.

### SnapRef Mix and Guidance

In the ComfyUI graph, insert **RS SnapRef Mix** before the character pipe
is finalized. Chain one node per character ID. A new group replaces the
previous group for that ID. Zero weights skip encoding. With batch enabled
every picture in a batch counts toward the limit and shares its input weight.

- **anima** accepts eight pictures per node. Assign each picture a role.
  Use `char` for identity, `cs` for identity and style, and `style` for
  shared style. To replace only the shared group select **style**.
  Each picture contributes `strength × weight × exp(anima_log_strength)`.
  Stitch joins pictures of one role at the first picture's height and resets
  individual weights to one. For v3 Two characters use separate groups,
  one character picture per ID.
- **moss** accepts four pictures on inputs 1–4. Weights balance pictures
  within the character's attention. Strength scales the combined result.
  Auto uses a supplied mask, alpha or optional CPU onnxruntime with
  [isnetis.onnx](https://huggingface.co/skytnt/anime-seg/blob/493cb60893f47441b26ec4fb9a306bce9e342982/isnetis.onnx)
  (about 170 MB). Set `SNAPREF_MOSS_NO_DOWNLOAD=1` to disable automatic download.
  Before creating the CPU session, RS checks the size and SHA-256 of the
  selected file, including local copies and `SNAPREF_MOSS_ISNETIS` overrides.
  If verification fails, Auto logs a warning and keeps the background.
  Remove requires a supplied foreground or working segmentation. Keep skips
  segmentation. An empty foreground reads all tokens.

Connect **RS SnapRef Guidance** to `snapref_guidance` on either RS sampler
for Anima. Caption describes the references. Negative attention receives
1 − fidelity unless ref_in_uncond or ref_guidance_on enables full attention.
With guidance enabled, ref_end stops the extra reference-free prediction.
APG or Rescale continues. A guidance value of one skips the extra prediction.
Keep the graph to reproduce these controls and reconnect the original images.

**한국어** 캐릭터 파이프를 완성하기 전에 **RS SnapRef 믹스**를 번호별로 연결합니다.
Anima와 MOSS v4는 노드당 8장, MOSS PRE1은 4장까지 받습니다. Anima 그림체는 화면 전체에, MOSS v4 화풍은 해당 슬롯에 적용됩니다.
**RS SnapRef 가이던스**는 일반 또는 Progressive 샘플러의 `snapref_guidance`에 연결합니다.
`ref_end` 이후에도 기본 참조와 보정은 유지됩니다.

### SnapRef v3

Keep your numbered **RS Image Reference** nodes and optional **RS SnapRef Style
Reference**. Choose `snapref_adapter` on **RS MultiCharacter Sampler**.
In RS Workspace, open **Characters → SnapRef**.

| Adapter | With `snapref_two_characters` off (default) | With it on |
|---|---|---|
| `auto` (default) | v2a for numbered references, v2s PRE1 for shared Style or Mix | v3 BF16 |
| `v3` | v3 BF16 | v3 BF16 |
| `v3_fp8` | v3 FP8 | v3 FP8 |

For a two-person scene, turn on `snapref_two_characters`. The branch was
trained for two people. Give each character a solo picture, or give one a
picture and describe the other in the prompt. Keep a people-count tag such as
`2girls` in the scene prompt. You need one or two active numbered SnapRef
references. Extra prompt slots for props and an optional shared style picture
do not count toward this limit. For style alone, leave the switch off.

The switch adds v3's trained two-character branch to RS regional guidance.
`snapref` uses `duo` for character and style. `snapref_char` uses `char_duo`
for character only. Both use the branch during reference encoding and target
attention. The upstream author tested Character and Mix with this branch but
trained it in Character & Style mode. Use RS positions to guide placement.
Picture order cannot guarantee left and right, and outfits can still mix.

To reuse saved settings, reconnect your reference images and enable
`use_image_settings`. RS restores the adapter for active SnapRef inputs and
the two-character switch when one or two numbered references are active.
The saved metadata contains no reference pixels.

RS verifies the selected file on first use and downloads it if missing.
`snapref_v3.safetensors` is 728 MiB. `snapref_v3_fp8.safetensors` is 374 MiB
and stores scaled FP8 weights that are restored to BF16 for use. Results can
differ between the two files and from v2 at the same seed.
[Upstream guide](https://huggingface.co/0ppxnhximxr/snapref-v3) · [Release post](https://arca.live/b/aiart/191999971) · [CircleStone Labs Non-Commercial License and notice](../THIRD_PARTY_NOTICES.md#snapref-v3)

### SnapRef v2s PRE1 Style and Mix

Thanks to the SnapRef author for sharing Mix. RS extends it to give each
numbered character its own reference while one style image guides the entire
canvas. [Original post](https://arca.live/b/aiart/190994608) · [Upstream Mix guide](https://github.com/ArcAnima/SnapRef/blob/50403066f6f157a65457a4a9d872d6491cc3d276/README.md#mix-a-character-picture-and-a-style-picture)

1. Set each numbered **RS Image Reference** to `snapref_char` to transfer the
   character's appearance. Choose `snapref` to also bring in that image's style.
2. Connect **RS SnapRef Style Reference (Anima)** anywhere on the building pipe
   before **Finalize**. Give it one style image and set its own **Strength**.
   In RS Workspace, use **Characters → SnapRef → Use shared style reference**.
3. Queue **RS MultiCharacter Sampler** or **RS Progressive Resolution Sampler**.
   Style alone can also be used with characters described by prompts. With
   default sampler settings, setting style strength to 0 or turning style off
   returns remaining SnapRef character references to v2a.

Mix reads numbered references in their own regions and reads the shared style
across the full canvas, including the background. Both use positive CFG.
Mixed style attention starts at zero-based block 10 on Anima 2B and block 14
on 2.9B. Style alone is read from the first block. Use compatible character
LoRAs in Normal or Token mode. If the style image contains a person, details
from that person can carry over. Mix is experimental.
The [v2s PRE1 weights](https://huggingface.co/0ppxnhximxr/snapref-v2s) load on
first use and carry the CircleStone Labs non-commercial license.

## Model-specific paths

Install `requirements-reference.txt` using ComfyUI's Python and restart. Weight
downloads happen only when sampling with active references, with node progress.
Model licenses are separate. Sources and revisions are in `reference_assets.json`.

| Family | Reference processing | Requirements and limits |
|---|---|---|
| **Anima** | ElectronGirl clean reference frames with optimized RS regional attention, Anima 2B / 2.9B | Automatically loads the matching pinned 28-block / 40-block reference adapter. User selects the checkpoint. The common Image Reference node works; no extra MODEL adapter is required. Reference text K/V cache defaults OFF. Progressive resolution is supported. |
| **Krea 2** | Identity Edit **v2 r64**, image-grounded per-character text and clean VAE source tokens | Preserves source aspect ratio and uses the upstream `[text, references, target]` order. References sit beside the target in position space. Models without the matching vision text encoder are unsupported. |
| **FLUX.1** | Native Kontext reference latents with per-character routing | **Select a Kontext checkpoint** with its matching CLIP/T5 and VAE. Ordinary Dev/Schnell are not trained as Kontext; this node does not switch checkpoints automatically. Redux is no longer used for this input. |
| **FLUX.2 / FLUX 3** | Native reference latents with per-character routing | Keep source aspect ratio, align to VAE grid and share repeated attention-prior rows. Variant-specific encoders and VAE remain required. |
| **SD1.5** | Existing IP-Adapter Plus | Unchanged backend; fixed 224px CLIP-Vision grid. Quality is experimental. |
| **SDXL / Illustrious** | Existing SDXL IP-Adapter Plus | Unchanged backend; fixed encoder grid. Clothing and colors can drift. |
| **MOSS v4** | `snapref_moss_v4` or `snapref_moss_v4_fp8` | Use [SnapRef Mix](snapref-mix.md) for multiple views, style or group references. |
| **MOSS PRE1 / native** | `native_edit` or `snapref_moss` | Choose `snapref_moss` on all active numbered references to use [SnapRef Moss PRE1](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1) with MOSS-Image Base and the Flux2 VAE. The verified PRE1 BF16 adapter is downloaded on first use. |

Thanks to **Thomas_Shelby** for releasing SnapRef Moss PRE1. RS integrates the upstream adapter with numbered regional references, character LoRAs in Token mode and MOSS color/depth pose guidance. [Original release post](https://arca.live/b/aiart/190909611) · [Upstream SnapRef project](https://github.com/ArcAnima/SnapRef) · [Third-party notice](../THIRD_PARTY_NOTICES.md#snapref-moss-pre1)

SnapRef Moss requires a ComfyUI core with the MOSS edit/reference APIs. The
integration was tested on ComfyUI 0.46.0.

SnapRef Moss accepts `regional` and `moss_native` layouts. The native layout
takes box or mask regions. It can also use the MOSS color/depth 3D pose adapter.
The MOSS `native_edit` method uses `regional`.

Set `moss_fidelity` to 1 to apply the reference only in the positive CFG branch.
Lower fidelity adds part of the reference to the negative branch, giving the
prompt more influence over details such as clothing. Connect the `Load Image`
MASK to `reference_mask` for transparent PNGs. White in the mask excludes
pixels. With no mask, an RGB image uses the full reference. RS Workspace connects
the image loader's mask automatically when selecting SnapRef Moss.

Use a single reference backend per sampler. Per-character precision LoRAs and
the standalone SnapRef Moss MODEL node cannot be combined with numbered SnapRef
Moss references.

A target region reads its own reference directly; overlaps can read both. Later
self-attention and the shared scene can still transfer features between people.
This is regional guidance, not a guarantee of isolated character identities.

The advanced **Anima Reference Frame** and **Anima Character Reference** nodes are
also available for explicit adapter/guidance controls. Use either the automatic
numbered input or an explicit global reference image; do not mix a global image
with numbered references. See [Anima adapter controls](anima-reference-frame.md).

## 한국어

기존 이미지 참조 노드의 연결은 유지됩니다. **Anima는 최적화한 참조 프레임,
Krea 2는 Identity Edit v2, FLUX는 네이티브 참조**를 사용합니다. Anima는 별도
모델 어댑터 노드를 연결하지 않아도 전용 가중치를 자동으로 준비합니다.
**FLUX.1은 Kontext 체크포인트를 직접 선택**하세요. 일반 Dev/Schnell이 자동으로
Kontext가 되는 것은 아닙니다.

**Anima에서 SnapRef v3 사용하기.** 기존 번호별 **이미지 참조**와 **RS SnapRef
그림체 참조** 연결을 유지하고 샘플러의 `snapref_adapter`에서 `v3`(BF16) 또는
`v3_fp8`을 선택합니다. 기본값 `auto`는 번호별 참조만 있으면 v2a, 공통 그림체가
있으면 v2s PRE1을 사용합니다. `snapref_two_characters`를 켜면 `auto`는 v3 BF16을
선택합니다. FP8은 저장 용량을 줄인 파일이며 실행할 때 BF16으로 복원합니다.
같은 시드에서도 BF16 파일과 결과가 달라질 수 있습니다.

이미지 설정을 재사용하려면 참조 이미지를 다시 연결하고 `use_image_settings`를
켜세요. 활성 SnapRef 입력이 있으면 어댑터를 복원합니다. 번호별 참조가 한두 장이면
2인 모드 설정도 복원합니다. 참조 이미지의 픽셀은 메타데이터에 저장하지 않습니다.

두 사람을 그릴 때는 `snapref_two_characters`를 켭니다. Workspace에서는
**캐릭터 → SnapRef**에서 **2인 모드 (v3)** 옵션을 켭니다.
각 캐릭터가 혼자 나온 이미지를 한 장씩 연결하거나
한 명만 이미지로 참조하고 다른 한 명은 프롬프트로 설명하세요. 장면 프롬프트에는
`2girls`처럼 인원수를 적습니다. 번호별 참조는 한두 장이 필요합니다. 소품을 적은
프롬프트 슬롯과 공통 그림체 한 장은 이 제한에 포함되지 않습니다.
그림체만 참조할 때는 이 옵션을 끕니다.
기존 RS 영역 지정에 v3의 2인용 학습 분기가 추가됩니다. `snapref`는 `duo`,
`snapref_char`는 `char_duo`를 사용합니다. 이미지 순서만으로 좌우 위치가
보장되지는 않으며 의상이 섞일 수 있습니다.
[공개 원문](https://arca.live/b/aiart/191999971) · [가중치 및 비상업용 라이선스](../THIRD_PARTY_NOTICES.md#snapref-v3)

**Anima의 SnapRef v2s Mix.** Mix를 공개해 주신 원작자에게 감사드립니다.
원글의 기능을 RS에서 번호별 캐릭터와 공통 그림체를 따로 참조하도록 확장했습니다.
번호별 **이미지 참조**를 `snapref_char`로 두고, **RS SnapRef 그림체 참조**에
그림체 이미지 한 장을 연결한 뒤 **파이프 완성**으로 이어 주세요.
Workspace에서는 **캐릭터 → SnapRef → 공통 그림체 참조 사용**을 켭니다.
그림체 강도는 캐릭터 강도와 독립적으로 조절할 수 있습니다. [공개 원문](https://arca.live/b/aiart/190994608)

**MOSS-Image Base에서 SnapRef Moss PRE1 사용하기.** 번호별 이미지 참조 노드의
`moss_method`를 모두 `snapref_moss`로 맞춥니다. MOSS 편집·참조 API가 있는
ComfyUI 코어(0.46.0에서 검증)와 Flux2 VAE가 필요하며, 첫 실행에
PRE1 BF16 가중치를 확인하고 필요하면 내려받습니다. `moss_fidelity` 기본값은 1입니다.
낮추면 옷 같은 세부 특징에 프롬프트가 더 영향을 줄 수 있습니다. 투명 PNG는
Load Image의 MASK를 `reference_mask`에 연결하면 흰 부분이 참조에서 빠집니다.
RS Workspace는 이 마스크를 자동으로 연결합니다. MOSS 색상·깊이 3D 포즈와
함께 쓰거나, `regional`로 번호별 참조를 적용할 수 있습니다.

SnapRef Moss PRE1을 공개해 주신 **Thomas_Shelby**님께 감사드립니다. [공개 원문](https://arca.live/b/aiart/190909611) · [공식 SnapRef 프로젝트](https://github.com/ArcAnima/SnapRef)

참조 번호는 프롬프트·위치·마스크·LoRA와 같게 맞추세요. 참조끼리 겹치면 특징이
섞일 수 있습니다. 해상도는 긴 변 기준 64px 단위이며 모델에 따라 실제 내부 토큰
수가 달라집니다. 참조 원본은 메타데이터에 저장하지 않으며 디테일러에는 적용하지
않습니다. 처리 시간이 늘고 기존 버전과 결과가 달라질 수 있습니다.

## 日本語

既存の画像参照ノードの接続を維持し、Animaは参照フレーム、Krea 2はIdentity
Edit v2、FLUXはネイティブ参照へ切り替えます。FLUX.1はKontextモデルを選択して
ください。MOSS-Image Base では `moss_method=snapref_moss` で SnapRef Moss PRE1 を選べます。番号をPrompt・Positionと
合わせてください。重なりでは特徴が混ざる場合があります。画像はメタデータに
含まれず、Detailerには適用しません。

**Anima の SnapRef v3** は既存の番号付き画像参照と共通画風の接続を使い、
サンプラーの `snapref_adapter` で `v3`（BF16）または `v3_fp8` を選びます。
既定の `auto` は番号付き参照のみなら v2a、共通画風を使うと v2s PRE1、
`snapref_two_characters` を有効にすると v3 BF16 を選びます。2人用の設定では
各人物が単独で写った画像を1枚ずつ、または1人分だけ用意し、もう1人をプロンプトで指定します。
人物の参照画像は1〜2枚です。小物用のプロンプト枠や共通画風の画像は別に追加できます。
画風だけの場合は2人用の設定をオフにします。画像の順序で左右の配置は保証されません。

## References

- [Anima Ref Adapter](https://github.com/ElectronGirl/ComfyUI-Anima-Ref-Adapter),
  Apache-2.0; adapted source license in `ANIMA-REF-ADAPTER-LICENSE`.
- [Krea 2 Edit](https://github.com/lbouaraba/comfyui-krea2edit), Apache-2.0;
  adapted source license in `KREA2EDIT-LICENSE`.
- [Krea 2 Identity Edit weights](https://huggingface.co/conradlocke/krea2-identity-edit).
- FLUX native image-reference processing is provided by the installed ComfyUI;
  use the matching model's license and intended reference recipe.

Full experiment reports and images remain external release assets; they are not
bundled into git installations. Integration evidence is summarized in
[the replacement validation report](validation/reference-replacement-validation.md).
