# SnapRef Mix · 두 장으로 한 캐릭터 만들기

[1.4.1 · 1K·2K 측정 결과 / Benchmarks](releases/release-1.4.1.md)

[English instructions](#english) · [어댑터 설치와 모델별 호환성](image-reference.md)

**한 캐릭터에 두 장을 섞으려면** Mix 하나에 두 이미지를 연결합니다. 두 명을 따로 그릴 때는 Mix 두 개를 직렬로 연결하고 각각 다른 `character_id`를 지정합니다.

| 참조 A · 안경과 노란 우비 | 참조 B · 땋은 머리와 베레모 |
|:---:|:---:|
| ![청록 단발과 안경](images/snapref/a.webp) | ![빨간 머리와 베레모](images/snapref/b.webp) |

| 참조 없음 · Off | A만 · 1 / 0 | **A+B · 1 / 1** | B만 · 0 / 1 |
|:---:|:---:|:---:|:---:|
| ![참조 없음](images/snapref/off.webp) | ![A only](images/snapref/only-a.webp) | ![A and B](images/snapref/mix.webp) | ![B only](images/snapref/only-b.webp) |

혼합 결과에는 A의 안경과 노란 우비, B의 붉은 머리와 베레모가 보입니다. 같은 가중치라도 두 이미지의 특징이 절반씩 나뉘지는 않습니다. A만 쓴 결과에서는 눈 색도 원본과 다릅니다.

## MOSS-Image · SnapRef Moss v4
[독립 강도 설정과 이전 워크플로 변환 / Strength settings and migration](releases/release-1.5.3.md)

MOSS-Image Base와 Flux2 VAE를 연결합니다. **RS SnapRef Mix**에서 `target=moss_v4`(FP32) 또는 `moss_v4_fp8`을 선택합니다. 기존 `moss`는 PRE1입니다. 처음 사용하면 선택한 [가중치](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4)를 받아 SHA-256을 검사합니다. 직접 설치할 때는 원본 파일명으로 `models/snapref_moss/`에 넣으세요.

Blackwell SM120에서 MOSS Base BF16을 쓸 때는 모델 로더와 샘플러 사이에 **RS Model Boost**를 연결합니다. 참조 이미지는 두 손실 모드에서도 BF16으로 인코딩합니다. 손실 모드는 같은 시드에서도 결과가 달라지며, 모델을 CPU로 자주 옮기는 환경에서는 더 느려질 수 있습니다.

| `blackwell_lossy` | SnapRef 생성 단계에서 MXFP8을 쓰는 부분 |
|---|---|
| `off` (기본) | 없음 |
| `MXFP8 FFN` | FFN의 입력·출력 투영 |
| `MXFP8 Full` | FFN과 어텐션의 Q·K·V 및 출력 투영 |


| 원하는 결과 | moss_mode | 입력과 설정 |
|---|---|---|
| 같은 인물의 얼굴과 전신 참고 | Character | 두 그림을 연결하고 `multi_character=false` |
| 화풍만 참고 | Style 또는 Auto | 화풍 예시를 연결합니다. 배경 분리는 생략합니다. |
| 한 그림에서 인물과 화풍 모두 참고 | Character & Style | `character_strength=1`, `style_strength=1`에서 시작합니다. 각각 0~2로 조절하고 0이면 해당 역할을 끕니다. |
| A의 인물에 B의 화풍 적용 | Mix | `image_1=A`, `role_1=char`, `image_2=B`, `role_2=style`. 한 그림을 양쪽에 쓰려면 `cs`를 고릅니다. |
| 서로 다른 인물 2~4명을 한 그룹에 배치 | Character 또는 Mix | 인물마다 한 장씩 연결하고 `multi_character=true`. 프롬프트에 인물별 위치와 의상을 적습니다. |

한 그룹에 배치를 포함해 최대 8장을 연결합니다. `weight_i=0`이면 해당 입력을 건너뜁니다. 인물과 화풍의 각 그룹에서 가장 큰 가중치가 그 그룹의 전체 강도에도 곱해집니다. 인물별 영역을 직접 지정하려면 Mix를 직렬로 연결하고 `character_id`를 다르게 설정합니다. 화풍도 해당 슬롯 영역을 따릅니다. 모든 슬롯에 같은 버전과 정밀도를 선택하세요. 단일 인물은 Reference 노드에서 `moss_method=snapref_moss_v4` 또는 `snapref_moss_v4_fp8`로도 연결할 수 있습니다. 원본 SnapRef 노드를 MODEL 경로에 중복 연결하지 마세요.

[v1.5.3 강도 설정표와 이전 워크플로 변환 안내](releases/release-1.5.3.md) · 기존 비율 0.35를 유지하려면 인물 0.65, 화풍 0.35를 사용하세요. 두 역할을 모두 쓰는 경우에 해당합니다.

## 연결 순서

```mermaid
flowchart LR
  A[Load Image A] -->|image_1| M[RS SnapRef Mix]
  B[Load Image B] -->|image_2| M
  P[RS Character Prompt] -->|building_pipe| M
  M -->|building_pipe| F[RS Finalize Character Pipe]
  F -->|character_pipe| S[RS MultiCharacter Sampler]
  G[RS SnapRef Guidance] -.->|snapref_guidance · Anima only| S
```

1. ComfyUI를 재시작하고 브라우저를 새로고침합니다. 기존 그래프의 **RS Character Prompt**와 **RS Finalize Character Pipe** 사이에 **RS SnapRef Mix**를 넣습니다.
2. 위의 A와 B를 저장해 **Load Image** 두 개로 불러옵니다. 각 IMAGE 출력을 Mix의 `image_1`, `image_2`에 연결합니다.
3. 아래 설정으로 생성한 뒤 시드를 고정하고 `weight_2`만 0 → 0.5 → 1로 올려 비교하세요. 가이드 이미지는 WebP로 저장했으므로 다시 불러오면 입력 픽셀이 조금 달라집니다.

| 예제 설정 | 값 |
|---|---|
| Mix | `target=anima`, `character_id=1`, 두 역할 모두 `char`, `multi_layout=separate` |
| 참조 강도 | `strength=1`, `anima_log_strength=0`, `ref_megapixels=1` |
| 샘플러 | Anima · `snapref_adapter=v3` · 640×640 · seed 123 · Euler · SGM Uniform · 16 steps · CFG 4 |
| 캐릭터 1 | upper body, smiling, looking at viewer, seaside, blue sky, clouds, sailboats |
| 공통 프롬프트 | solo, adult woman, anime illustration, detailed eyes, vibrant colors, upper body, smiling, looking at viewer, seaside, blue sky, clouds, sailboats |
| 네거티브 | low quality, blurry, watermark, text |

## 원하는 결과에 맞춰 조절하기

| 목적 | 설정 | 주의점 |
|---|---|---|
| 한 인물의 여러 각도 | 같은 ID의 Mix 하나에 사진을 모으고 `char` 선택 | 같은 ID에 Mix를 다시 연결하면 이전 그룹을 교체합니다. |
| 인물과 화풍을 함께 적용 | `role_1=cs` | 화풍만 전체에 공유하려면 `style`을 사용합니다. |
| 두 인물 따로 배치 | Prompt에서 두 명 활성화 → Mix ID 1 → Mix ID 2 → Position → Finalize | v3 Two characters 모드는 인물당 한 장씩 사용합니다. |
| 여러 장을 한 장으로 합치기 | Anima에서 같은 역할로 `stitch` | 첫 이미지 높이에 맞추며 활성 이미지의 개별 가중치는 사라집니다. |
| 배치 입력 | `use_batch=true` | 배치 안의 장수도 합산합니다. Anima와 MOSS v4 최대 8장, MOSS PRE1 최대 4장입니다. |
| 배경 영향 줄이기 | `target=moss`, 입력 1~4, 대응하는 MASK 연결 | `auto`는 마스크·알파를 우선합니다. 자동 분리 실패 시 배경을 유지합니다. `remove`는 실패 시 중단하고 `keep`은 분리를 생략합니다. |

MOSS 자동 분리는 선택 패키지 `onnxruntime`이 필요하고 처음에 모델 약 170 MB를 받을 수 있습니다. 다운로드를 막으려면 `SNAPREF_MOSS_NO_DOWNLOAD=1`을 설정합니다. 로컬 파일과 `SNAPREF_MOSS_ISNETIS`로 지정한 파일도 [지정 버전](https://huggingface.co/skytnt/anime-seg/blob/493cb60893f47441b26ec4fb9a306bce9e342982/isnetis.onnx)의 크기와 SHA-256이 일치해야 사용합니다.

### Anima 전용 Guidance

기본 예제는 Guidance를 연결하지 않아도 됩니다. 조정할 때는 두 RS 샘플러 중 사용하는 쪽의 `snapref_guidance`에 연결하세요.

| 옵션 | 효과 |
|---|---|
| `fidelity` | 1이면 네거티브에서 참조를 제외합니다. 낮출수록 네거티브도 참조를 더 읽습니다. MOSS에서는 Mix의 `moss_fidelity`를 씁니다. |
| `ref_caption` | 참조 사진의 내용을 적습니다. 예를 들어 `portrait, round glasses, yellow raincoat`를 입력합니다. |
| `ref_in_uncond` 또는 `ref_guidance_on` | 켜면 네거티브가 참조를 전부 읽어 fidelity 설정을 덮어씁니다. |
| `ref_guidance` / `ref_end` | 독립 가이던스를 켜면 강도 기본값은 4.5입니다. 1일 때 추가 추론을 생략합니다. 종료 지점을 앞당겨도 일반 참조는 계속됩니다. |
| `correction` | 독립 가이던스에서 기본값은 APG입니다. 표준편차 보정은 rescale, 보정을 끄려면 none을 선택합니다. |

## English

Insert **RS SnapRef Mix** between **RS Character Prompt** and **RS Finalize Character Pipe**. Connect the two portraits above to `image_1` and `image_2`. Use one Mix per character ID. For two people, chain two Mix nodes with different IDs before Finalize and assign their regions with Position.

| Goal | Settings |
|---|---|
| Recreate the comparison | Anima v3, both roles `char`, separate layout, seed 123, 640×640, Euler, SGM Uniform, 16 steps, CFG 4. Use the prompts above. |
| Adjust the blend | Keep A at 1 and sweep B from 0 to 1. The mix here keeps A’s glasses and coat and B’s braid and beret. Equal weights do not guarantee equal visual influence. |
| Share style | Use `cs` for character and style or `style` for canvas-wide style. Stitch joins same-role images and discards individual weights. |
| MOSS v4 | Select `moss_v4` or `moss_v4_fp8` for up to eight images. Select Mix and set roles to char, style or cs (both). Use character_strength and style_strength independently (0–2), multi_character for separate people in one group. Match adapter precision across slots. |
| MOSS PRE1 | Select `moss`, use inputs 1–4 and optionally connect masks. Choose `keep` to skip segmentation. Auto may download a model and falls back to keeping the background. |
| Tune Anima | Connect **RS SnapRef Guidance** to either sampler. Independent guidance overrides fidelity and can add a model pass. Lower `ref_end` to stop that pass earlier. |

[Advanced controls and model requirements](image-reference.md#snapref-mix-and-guidance)
