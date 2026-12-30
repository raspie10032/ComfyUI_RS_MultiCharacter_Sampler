# 1.1.21 Hangeul

- **Token mode for character LoRAs.** Select **Token** in **RS Character LoRA** or **RS Workspace**. Token shares model evaluations and routes compatible adapter deltas through numbered regions and character-caption attention. Workspace remembers the mode per model. **Precision** is the default. [Supported adapters and six-model comparison](../regional-lora.md#token-application)
- **SnapRef Moss PRE1.** Select `snapref_moss` on each active numbered image reference for MOSS-Image Base with the Flux2 VAE. Use a ComfyUI core with the MOSS edit/reference APIs, tested on 0.46.0. The first use downloads and verifies the BF16 adapter. SnapRef Moss supports MOSS color/depth pose guidance. To combine it with character model LoRAs, use **Token** and regional layout. [Setup and limits](../image-reference.md#model-specific-paths)

Across 100 matched prompt/seed pairs per model, switching from Precision to Token reduced median post-first-step denoising time from **5.36 to 2.87 s** on Krea 2 Turbo FP8 and **6.51 to 3.32 s** on MOSS-Image Base INT8. Two-subject counts on SDXL were **27/100** with Precision, **23/100** with Normal and **14/100** with Token. [Timing and visual scores](../regional-lora.md#denoising-time-across-100-matched-prompts-and-seeds)

Thanks to **Larve_X** for sharing the attention-based routing method in **Krea2 Separated Character Lora - Dalcefo**, and to **Thomas_Shelby** for releasing **SnapRef Moss PRE1**. [Larve_X's original post](https://arca.live/b/aiart/190906450) · [Thomas_Shelby's original post](https://arca.live/b/aiart/190909611) · [Upstream SnapRef project](https://github.com/ArcAnima/SnapRef) · [Third-party notices](../../THIRD_PARTY_NOTICES.md#character-lora-token-routing)

Update to **1.1.21**, restart ComfyUI and refresh the browser.

## 한국어

- **캐릭터 LoRA 토큰 적용.** **RS 캐릭터 LoRA** 또는 **RS Workspace**에서 **토큰 적용**을 선택할 수 있습니다. 번호별 영역과 캐릭터 프롬프트에 대한 어텐션으로 호환 LoRA의 적용 위치를 정합니다. Workspace는 모델별로 선택을 저장하며, 기본값은 **정밀 적용**입니다. [지원 범위와 6개 모델 비교](../regional-lora.md#token-application)
- **SnapRef Moss PRE1.** MOSS 편집·참조 API가 있는 ComfyUI 코어(0.46.0에서 검증)에서 MOSS-Image Base와 Flux2 VAE를 사용하고, 활성화한 번호별 이미지 참조에서 `snapref_moss`를 선택하세요. 첫 실행에 BF16 어댑터를 내려받고 검증합니다. MOSS 색상·깊이 포즈 가이드를 함께 쓸 수 있습니다. 캐릭터 모델 LoRA를 함께 쓰려면 **토큰 적용**과 지역 배치를 선택하세요. [설정과 제한](../image-reference.md#model-specific-paths)

모델별로 같은 프롬프트·시드 100쌍을 비교했습니다. 정밀에서 토큰으로 바꾸면 첫 스텝을 제외한 디노이징 시간 중앙값이 Krea 2 Turbo FP8에서 **5.36초 → 2.87초**, MOSS-Image Base INT8에서 **6.51초 → 3.32초**였습니다. SDXL의 두 인물 유지 수는 정밀 **27/100**, 일반 **23/100**, 토큰 **14/100**이었습니다. [시간·정확도 표](../regional-lora.md#denoising-time-across-100-matched-prompts-and-seeds)

**Krea2 Separated Character Lora - Dalcefo**에서 어텐션 기반 토큰 라우팅을 공개한 **Larve_X님**, **SnapRef Moss PRE1**을 공개한 **Thomas_Shelby님**께 감사드립니다. [Larve_X님 원문](https://arca.live/b/aiart/190906450) · [Thomas_Shelby님 원문](https://arca.live/b/aiart/190909611) · [SnapRef 프로젝트](https://github.com/ArcAnima/SnapRef) · [서드파티 고지](../../THIRD_PARTY_NOTICES.md#character-lora-token-routing)

**1.1.21**로 업데이트한 뒤 ComfyUI를 재시작하고 브라우저를 새로고침하세요.
