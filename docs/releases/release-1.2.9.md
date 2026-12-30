# 1.2.9 Hangeul · MOSS Image on Blackwell

This release includes the Anima multi-slot, joint attention and SnapRef compatibility improvements from 1.2.8. It adds MOSS Image BF16 acceleration for supported NVIDIA SM120 devices with Triton.

Update the package, restart ComfyUI and refresh the browser. Enable **Model Boost** in the sampler or use **RS Model Boost** before KSampler. Existing nodes and saved workflows keep their settings.

- The new kernels combine the feed-forward projection with SiTU and the output projections with gated residuals. Regional routing keeps control of spatial attention. Dynamic LoRA weights stay inside ComfyUI's weight casting context.
- The sampler reports actual uses as `BF16 FFN + SiTU` and `BF16 projection + residual`. Eligible native blocks use BF16, batch size 1 or 2 and sequence lengths 2600–6499, subject to the existing regional limits.
- A first-use check compares the projection result with the original operation for that layout. Unsupported configurations, missing Triton or a failed check keep the previous calculation for that operation. No new dependency is required for existing workflows.

## Validation on RTX 5060 Ti

Median sampling time with MOSS Image Base BF16, dynamic VRAM and Model Boost enabled in both versions. The comparison excludes model loading, text encoding and VAE decoding.

| Setup | Paired runs | 1.2.8 | 1.2.9 | Time saved |
| --- | ---: | ---: | ---: | ---: |
| 1024×1024, 3 steps, CFG 2 | 2 | 7.700 s | 7.257 s | 5.8% |
| 832×1216, 4 steps, CFG 1, LoRA and two regions | 3 | 5.991 s | 5.258 s | 12.2% |

For two seeds per setup, every step's `x0` and `x` and the final latent matched bit for bit across Boost off, 1.2.8 and 1.2.9 on this GPU. The small sample describes these runs only.

## 한국어 안내

1.2.8의 Anima 다중 슬롯 최적화와 SnapRef 호환성 수정을 포함합니다. NVIDIA SM120과 Triton을 사용하는 환경에서는 MOSS Image BF16의 일반 생성과 영역별 생성도 가속합니다. 업데이트 후 ComfyUI를 재시작하고 브라우저를 새로고침하세요. 기존 워크플로우에서 모델 부스트를 켜면 됩니다. 지원하지 않는 연산이나 처음 검증할 때 결과가 다른 연산은 기존 방식으로 계산합니다.
