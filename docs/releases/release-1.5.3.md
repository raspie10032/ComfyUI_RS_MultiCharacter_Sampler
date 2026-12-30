# 1.5.3 · SnapRef MOSS 4.1 controls

In **RS SnapRef Mix**, select `moss_v4` or `moss_v4_fp8` and choose **Character & Style** for shared references or **Mix** for per-image roles. The two sliders follow [SnapRef Moss 4.1.0](https://github.com/ArcAnima/SnapRef/commit/9a4dbf2). Keep the master `strength` at 1 to start.

**RS SnapRef Mix**에서 인물과 화풍 강도를 각각 0~2로 설정합니다. 0으로 내리면 해당 분기 계산을 건너뜁니다. 두 값을 모두 0으로 두면 입력 파이프를 그대로 전달합니다.

| 목적 / Goal | character_strength | style_strength |
| --- | ---: | ---: |
| 둘 다 기본 강도 / Full strength for both | 1 | 1 |
| 화풍만 약하게 / Lighter style | 1 | 0.35 |
| 기존 비율 0.35 유지 / Match old share 0.35 with both roles | 0.65 | 0.35 |
| 인물만 / Character only | 1 | 0 |

Each active branch uses the master strength × its slider × its highest picture weight. In Mix, assign `char`, `style` or `cs` (both). Character, Style and Auto ignore the two sliders.

기존 워크플로의 고정 비율은 불러올 때 두 강도로 변환됩니다. Mix에서 한 역할만 연결했다면 해당 역할의 강도는 1입니다. 외부 연결로 비율이나 역할이 결정되면 기존 계산을 유지합니다.

API prompts with `style_share` in [0, 1] retain legacy balancing. Omit it and pass the new strengths, or set it to -1 to enable independent control. Omitting all three retains the old 50/50 split for dual-role API prompts.

[Illustrated guide / 이미지 가이드](../snapref-mix.md)

Compatibility check on RTX 5060 Ti with MOSS 5B, MXFP8 Full, two masked references, 1024×1024, Euler 4 steps, seed 123, Character & Style. v1.5.2 with share 0.35 and v1.5.3 with strengths 0.65 / 0.35 produced byte-identical latent and decoded image tensors. This checks one migration case. New 1 / 1 settings intentionally change the result.
