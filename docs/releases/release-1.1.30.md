# RS MultiCharacter Sampler 1.1.30 Hangeul · SnapRef v2s Style and Mix

Anima 2B·2.9B에 **SnapRef v2s PRE1**을 추가했습니다. **RS SnapRef 그림체 참조**를 파이프 완성 앞에 연결하면 그림체 이미지를 화면 전체에 적용합니다. 번호별 이미지 참조를 `snapref_char` 또는 `snapref`로 연결하면 캐릭터별 외형과 공통 그림체를 각각 조절할 수 있습니다. RS Workspace에서는 **캐릭터 → SnapRef v2s PRE1 → 공통 그림체 참조 사용**을 켜세요. [참조 설정과 조합](../image-reference.md#snapref-v2s-pre1-style-and-mix)

SnapRef Moss에서 마스크가 참조 영역을 전부 지우면 오류를 표시합니다. Anima Role Ref KV는 BF16·FP32 연산을 요구합니다.

## English

SnapRef v2s PRE1 adds a shared style reference to Anima 2B and 2.9B. Use the style image on its own or mix it with numbered character references in the sampler, Progressive Resolution Sampler, or RS Workspace. The style adapter downloads on first use under the upstream non-commercial weight license. [Setup and supported combinations](../image-reference.md#snapref-v2s-pre1-style-and-mix)

SnapRef Moss reports an error if a mask removes every visible reference token. Anima Role Ref KV checks for BF16 or FP32 inference.

## Validation

On ComfyUI 0.46.0 with an RTX 4070 Ti SUPER, Style and Mix completed on Anima 2B, and Mix completed on 2.9B. The 2B checks also covered LLLite pose, Token character LoRA, and progressive resolution. At the same seed, style strength zero reproduced the original v2a output pixel for pixel. In one two-character 2B test, the style changed the background, but one character was missing. Character count and likeness can vary with the reference images and seed.
