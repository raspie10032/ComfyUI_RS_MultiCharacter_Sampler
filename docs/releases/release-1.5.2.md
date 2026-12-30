# MOSS Image · Faster Blackwell MXFP8 Full

**사용법** — MOSS Base BF16 로더와 샘플러 사이에 `RS Model Boost` 또는 `RS Universal Model Boost`를 연결하고 `blackwell_lossy`에서 **MXFP8 Full**을 선택하세요. 이미 Full을 쓰고 있다면 업데이트 후 ComfyUI를 재시작하면 됩니다. 기본값은 `off`입니다.

**Setup** — Connect either boost node between the MOSS Base BF16 loader and the sampler. Select **MXFP8 Full** under `blackwell_lossy`. Existing Full workflows pick up the change automatically after updating and restarting ComfyUI.

A single Triton kernel applies the FP32 per-channel gain and writes BF16 output, avoiding an intermediate FP32 tensor. The default path is unchanged.

### RTX 5060 Ti 16 GB · MXFP8 Full

| Resolution | v1.5.1 | v1.5.2 | Sampling time saved |
| --- | ---: | ---: | ---: |
| 1024 × 1024 | 29.52 s | 26.04 s | 11.8% |
| 1024 × 1024, reverse order | 28.39 s | 26.11 s | 8.0% |
| 1536 × 1344 | 71.43 s | 67.64 s | 5.3% |
| 2048 × 2048 | 205.59 s | 193.07 s | 6.1% |

MOSS Base BF16, Euler/simple, 20 steps, CFG 4, seed 123, without SnapRef. Each row is one paired run with the previous and fused projection paths. Timings exclude text encoding and VAE decode. Peak allocated GPU memory fell by about 289 MiB at 2048 × 2048. The FFN-only mode showed a 0.7% change in one 1024 × 1024 pair, too small to claim a speedup.

**검증 범위** — 위 비교에서 기존 MXFP8 Full과 새 버전의 latent 및 VAE 디코딩 결과는 모두 0바이트 차이였습니다. MXFP8 자체는 손실 가속이므로 BF16 원본과 결과가 달라질 수 있습니다.

Latents and decoded image tensors matched byte for byte against the previous MXFP8 Full path in all listed runs. MXFP8 remains lossy relative to BF16.
