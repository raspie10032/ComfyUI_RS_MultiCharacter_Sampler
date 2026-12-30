# RS MultiCharacter Sampler 1.2.0 Hangeul

[Workflows · 예제 다운로드](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.2.0/RS-Compression-Workflows-v1.2.0.zip) · [Measurements and hashes · 실측값과 해시](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.2.0/RS-Compression-Results-v1.2.0.json)

## RS Universal Compression Streaming

Use the new nodes in **RS → MultiCharacter → Compression Streaming** when a diffusion model competes with activations for memory. Select an existing precision, pack a copy once, then connect the RS loader to a sampler. The original files stay in place. Speed and memory savings depend on the model and available resources.

[Setup and compatibility](../compression.md) · [한국어 사용법](../compression.ko.md) · [Example workflows](../../examples/compression/)

- New copies use `.comp.safetensors`. A normal safetensors reader can inspect the container. Use the matching RS loader to recover the weights. Existing supported `.rs-packed.safetensors` and `.rsdelta1` files remain readable.
- CPU packing supports selected Anima, Krea 2, MOSS Image and integer MiniMax H3 Image layouts. Streaming CPU-packed models on NVIDIA requires Triton.
- CUDA delta packs supported native integer diffusion weights, single text encoders and VAEs. It requires SM80 or newer and a driver that accepts the bundled CUDA 13 PTX. The diffusion loader lets ComfyUI move compressed matrices between RAM and VRAM. The text encoder and VAE are restored at load time.
- Two additional integer loaders work directly with compatible uncompressed safetensors. A deferred VAE loader can wait for sampling to finish.
- Diffusion streaming is inference-only. Apply any required weight merges before packing. GGUF, FITQ and arbitrary checkpoint bundles are unsupported. There is no automatic conversion to INT8.

## Krea 2 Turbo INT8 verification

| Component | Original bytes | Complete .comp.safetensors bytes |
| --- | ---: | ---: |
| Krea 2 Turbo INT8 | 14,128,290,792 | 7,552,823,576 |
| Qwen3-VL 4B FP8 scaled | 5,242,467,968 | 4,080,890,445 |
| Qwen Image VAE | 253,806,246 | 178,540,791 |
| **Total** | **19,624,565,006** | **11,812,254,812** |

The three files took 39.81% less disk space including headers and indexes. The restored bytes matched each original file's SHA-256. A MOSS Image INT8 ConvRot checkpoint also passed file restoration and model load, partial offload and unload checks. Its size fell from 5,413,698,958 to 4,706,553,372 bytes. Full MOSS image parity was outside this run.

Linux, ComfyUI 0.46.0, PyTorch 2.14.0+cu130, RTX 4070 Ti SUPER 16 GB, 2048 × 2048, batch 1, Euler/simple, 8 steps, CFG 1, tiled BF16 VAE, PyTorch attention, static memory management, Model Boost off. The comparison uses an existing uncompressed INT8 reference for each seed.

| Run | Seed | Queue start through PNG and completion | Step hashes and RGB |
| ---: | ---: | ---: | --- |
| 1 | 734029 | 70.76 s | Matched |
| 2 | 734030 | 41.43 s | Matched |
| 3 | 734031 | 41.43 s | Matched |

All 24 pairs of intermediate `x` and `x0` hashes and all three decoded RGB hashes matched. Run 1 included loading. ComfyUI released the text encoder from VRAM before loading the diffusion model. Runs 2 and 3 reused the cached model and conditioning nodes and executed sampling, tiled decode and image save. These times describe one setup. There was no paired speed comparison or forced joint residency in this run. Losslessness refers to the supplied INT8 checkpoint. BF16-to-INT8 quantization is a separate operation.

## Anima Turbo 1.2 verification

The CPU pack workflow produced a 3,203,562,192-byte diffusion file from 4,182,230,656 bytes (23.40% smaller). At 1024 × 1024, seed 734029, all eight pairs of step hashes and the final RGB hash matched the standard UNETLoader. This test used an ordinary text encoder and VAE with a single streaming slot and all cache budgets at zero. It checked output parity for one seed.

## 한국어

기존 샘플러 패키지 안에 **RS 범용 압축 스트리밍**을 추가했습니다. 본체·텍스트 인코더·VAE를 각각 압축하고 전용 로더로 불러옵니다. 지원하는 파일 구조와 GPU 조건은 [한국어 안내](../compression.ko.md)에 정리했습니다.

Krea 2 Turbo INT8 구성의 세 파일은 합계 19.625 GB에서 11.812 GB로 줄었습니다. 세 시드 모두 8스텝의 중간값과 최종 픽셀이 기존 무압축 INT8 기록과 일치했습니다. 첫 실행에서 ComfyUI가 텍스트 인코더를 GPU에서 내렸고, 이후 두 번은 모델과 텍스트 인코딩 결과를 재사용했습니다. 이번 기록으로 속도 향상률이나 세 모델의 상시 동시 상주를 판단할 수는 없습니다.


Anima Turbo 1.2의 본체는 CPU 압축으로 4.182 GB에서 3.204 GB로 줄었습니다. 1024×1024, 시드 734029에서 기본 로더와 8스텝의 중간값 및 최종 픽셀이 일치했습니다. MOSS Image INT8 ConvRot은 압축·복원, 모델 적재, 일부 연산과 메모리 해제까지 확인했습니다. MOSS의 전체 이미지 생성은 검증하지 않았습니다.

스트리밍 본체에 LoRA를 직접 적용할 수 없습니다. 기존에 캐릭터별로 가중치를 바꾸는 워크플로는 원래 로더를 사용하세요. GGUF Q4_0·Q4_K_M, FITQ I32, 일반 통합 체크포인트는 지원 대상에서 제외됩니다.
