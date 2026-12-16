# RS MultiCharacter Sampler 1.2.2 Hangeul

## Anima Cosmos Reference and faster image references

For page coloring, encode the page once and connect the latent to **RS Anima Cosmos Reference** and KSampler. Connect **RS Universal Model Boost** after the reference node. For regional colors, connect the latent directly to `cosmos_reference` on either RS sampler. The RS input uses that page as the starting latent and the clean reference. Both examples work without a separate Cosmos extension.

[Setup and limits](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.2/docs/anima-cosmos.md) · [KSampler workflow](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.2/examples/universal-boost-ksampler-anima-cosmos.json) · [Regional workflow](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.2/examples/anima-cosmos-regional.json)

- Existing single-page Cosmos Reference MODEL connections can stay at full resolution. Use the built-in reference for progressive resizing. Use one reference method at a time.
- With PyTorch attention, Boost checks both frames and conditioning for identical CFG inputs. Each eligible block must match its original two-row output bit for bit on first use. If the check fails or the optional trial runs out of memory, that block keeps the original path for that layout.
- SnapRef can reuse restored FP8 matrices in a verified CPU cache. Role K/V and Reference Frame reuse projections or mask data. MOSS SnapRef, FLUX and Krea 2 also reuse eligible reference calculations.

## Measured sampling times

Anima Base v1.0 BF16, coloring LoRA, 1024 × 1536, 20 steps, CFG 5, DPM++ 2M SDE GPU, simple. Each cell shows **Boost off → on** in seconds, one timed run per setting after warm-up. Loading, VAE decoding and saving are excluded.

| Workflow | RTX 4070 Ti SUPER | RTX 5060 Ti |
| --- | ---: | ---: |
| KSampler, both prompts empty | 24.87 → 13.01 (1.91×) | 77.01 → 39.90 (1.93×) |
| KSampler, different prompts | 24.33 → 22.96 (1.06×) | 77.74 → 74.42 (1.04×) |
| RS, two regions | 30.36 → 23.94 (1.27×) | 96.88 → 81.41 (1.19×) |

Only the first row benefited from duplicate CFG work sharing. Timings vary by hardware and workflow. For other Anima references, sampling time fell by 7.5% for SnapRef v3 FP8, 7.1% for Role K/V v3 and 13–15% for Reference Frame v1/v2 versus the previous development build with Boost enabled. These are medians of three runs per setting on the 4070 Ti SUPER at 768 × 1024 and 10 steps.

Across 78 same-GPU comparisons during development, SHA-256 hashes matched for every recorded step's x0 and x, the final latent, the decoded tensor and RGB8 pixels. These checks cover the tested configurations. They do not establish cross-GPU equivalence or measure coloring quality.

## 한국어

**만화 채색**은 원고를 한 번 VAE 인코딩한 뒤 같은 출력을 **RS Anima Cosmos Reference**와 KSampler에 연결하세요. 모델 부스트는 Cosmos 노드 다음에 연결합니다. 캐릭터별 색상을 지정하려면 RS 기본·점진 해상도 샘플러의 `cosmos_reference`에 직접 연결하세요. 원고 한 장을 초기 잠재 이미지와 참조로 함께 사용합니다.

위 표의 1.91~1.93배는 두 프롬프트가 비어 있고 CFG 입력이 일치한 예제에서 나온 수치입니다. 조건이 다르거나 영역별 색상을 지정하면 중복 계산을 공유하지 않습니다. 동일 GPU에서 비교한 78개 조합은 각 스텝과 최종 출력의 해시가 모두 일치했습니다. 화질은 평가하지 않았습니다.

업데이트 후 ComfyUI를 재시작하고 브라우저에서 강력 새로고침하세요. [만화 채색 연결법](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.2.2/docs/anima-cosmos.md#만화-채색-연결법)
