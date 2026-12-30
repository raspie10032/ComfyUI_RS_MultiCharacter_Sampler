# 1.5.5 · Regional LoRA, FLUX.3 references and CUDA reliability

Update the custom node and restart ComfyUI. Existing workflows keep their connections and settings. **The same seed can produce a different image** when a regional LoRA previously lost strength or a FLUX.3 reference used the wrong adapter state.

커스텀 노드를 업데이트하고 ComfyUI를 다시 시작하세요. 기존 워크플로의 연결과 설정은 그대로 유지됩니다. 지역 LoRA의 효과가 사라지거나 FLUX.3에서 이전 LoRA의 참조 상태를 재사용하던 경우에는 **같은 시드에서도 결과가 달라질 수 있습니다.**

## Sampling fixes

- **GGUF and FP8.** Normal mode now casts shared regional LoRA factors from the original weights to the input tensor's device and precision. Packed integer storage could previously erase the update. Bias-only patches preserve the output dtype under autocast.
- **FLUX.3.** Regional reference images work when ComfyUI supplies preprocessed common text. Precision passes with regional LoRAs recompute reference states for each adapter. Unchanged conditioning still benefits from caching when eligible.
- **Anima.** The four unweighted cross-attention modes compute schedule progress. Boundary hold uses the available steps if a scheduler shortens the sequence. A fully covered point no longer raises a missing-key error during LoRA setup. If the attention grid has no tokens for a character, adjust the layout as prompted.

## Stability and compatibility

- MOSS MXFP8 waits for activation tables across streams, restores temporary hooks under the patch lock and checks padded index bounds. MXFP8 remains opt-in and lossy.
- Bundled CUDA kernels track input lifetimes on the launch stream. Module caches use the CUDA context ID where available and the current handle on older drivers. Transient memory pressure no longer marks affected kernels as incompatible. A job can still run out of memory.
- RS Workspace recognizes Windows subfolders for text encoders and VAEs. Preview and wildcard requests enforce byte limits while reading. Pose loading checks that ComfyUI selects the verified adapter. Headless execution and Korean embedding error cleanup are more robust.
- **Detector compatibility.** The standard RS Detection Loader checks `.pt` and `.pth`. It passes `.onnx` through to the installed provider without a PT scan and rejects other extensions. Use trusted files. A static scan cannot guarantee safety. Standard Impact can reopen and deserialize the model. The optional RS PT Safe provider keeps its separate verified-export path.

GGUF·FP8 모델에서 Normal 모드의 지역 LoRA가 입력 텐서에 맞는 정밀도로 계산됩니다. FLUX.3은 공통 텍스트가 캐시돼 있어도 참조 이미지를 처리하고, Precision 모드에서 지역 LoRA가 달라지면 참조 상태를 다시 계산합니다. Anima의 비가중 모드와 경계 유지 설정, MOSS의 스트림 동기화, Windows 하위 폴더 인식도 수정했습니다.

일반 RS 감지 로더는 `.pt`와 `.pth`를 정적 검사하고 `.onnx`는 검사 없이 제공자에게 전달합니다. 그 밖의 확장자는 거부합니다. 일반 Impact는 검사 후 파일을 다시 열어 역직렬화할 수 있으니 신뢰할 수 있는 모델만 사용하세요.

## Validation scope

Regression tests compare a ComfyUI-GGUF Q4_0 layer with a floating-point LoRA calculation and exercise reference conditioning on a small native ComfyUI FLUX.3 model. Targeted NVIDIA tests cover BF16 kernels and cross-stream table reads on an RTX 5060 Ti. Full-size image quality and simultaneous multi-GPU inference were not evaluated.
