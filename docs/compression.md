# RS Universal Compression Streaming

[한국어](compression.ko.md) · [1.2.0 measurements](releases/release-1.2.0.md)

Use these nodes to reduce storage and weight transfers when a diffusion model competes with other work for GPU memory. Compression preserves the input weight bits, including those of an already quantized model. Decoding costs GPU time. Models that already fit may run slower. ComfyUI can still offload weights, text encoders and VAEs.

## First workflow

Use the nodes under **RS → MultiCharacter → Compression Streaming**. Install this sampler just once. Disable a standalone experimental copy of RS Compression Streaming if present, since it registers some of the same node IDs. Start with a single NVIDIA GPU and a recent ComfyUI that already supports your model. The reference setup uses ComfyUI 0.46.0 on Linux and `--disable-dynamic-vram`.

1. Open an example from the Pack column. Select your own original files, then run once. Each converter is an output node. Remove any converters for components that you already packed. Keep enough free disk space for a second copy. The destination volume must support hard links.
2. Refresh the model list or restart ComfyUI. Open the Generate example. Use the file pickers to select the new copies. Names in the examples are placeholders for local files. The package includes no model weights.
3. Connect **RS Universal Compression Streaming** to the sampler's MODEL input. An ordinary text encoder and VAE also work. To load compressed copies, use the two component loaders below. Choose the same encoder type you use in ComfyUI, e.g. `krea2`.
4. Queue a sample. For a new seed change the KSampler seed. Leave converters out of repeated generation. An existing output is never overwritten. Two sources in different subdirectories with the same basename share the same output name.

| Path | Pack once | Generate |
| --- | --- | --- |
| Krea 2 Turbo INT8, CUDA delta | [Three converters](../examples/compression/krea2-int8-pack.json) | [2048², tiled VAE](../examples/compression/krea2-int8-2048.json) |
| Anima Turbo, CPU packing | [Diffusion only](../examples/compression/anima-pack.json) | [1024², ordinary TE and VAE](../examples/compression/anima-stream.json) |

Each example has a separate `-api.json` for the ComfyUI API. Drag the other JSON into the editor.

| Pack node | Input under models/ | Destination under models/ | Load node |
| --- | --- | --- | --- |
| RS Pack Diffusion Model | diffusion_models | rs_packed | RS Universal Compression Streaming |
| RS Pack Text Encoder | text_encoders | rs_packed_clip | RS Load Packed Text Encoder |
| RS Pack VAE | vae | rs_packed_vae | RS Load Packed VAE |

A source named `example.safetensors` produces `example.comp.safetensors`. The outer file is safetensors. Its RS tensors and metadata need the corresponding RS loader. Renaming a checkpoint does not convert it. Keep these files in the dedicated folders, away from standard loader lists. You can configure the three destination keys in `extra_model_paths.yaml`. The first registered path for each key receives new files. Use trusted checkpoints and verify any external download against an independent digest. Built-in checks detect corruption, but do not authenticate a publisher.

## Select a method

**CPU** is the default converter for supported diffusion models. It checks decoded groups against the source and retains other tensors. Inference uses NVIDIA CUDA, PyTorch and Triton in the ComfyUI Python environment. If Triton is missing, install a build compatible with that environment before using this path. The loader also reads existing compatible `.rs-packed.safetensors` files.

**CUDA delta** uses bundled PTX on a single NVIDIA SM80 or newer with a CUDA 13 PTX capable driver. It supports selected native integer diffusion models, with one packet per I8 matrix up to 256 MiB. Every integer matrix must belong to the supported groups. This path verifies the reconstructed source file hash at load. The loader keeps integer matrices compressed until their Linear operation and uses ComfyUI memory management. Manual cache controls on the diffusion loader only affect CPU-packed files. Text encoder and VAE converters always use CUDA delta. Their loaders restore the full component once and hand it to ComfyUI, so plan for its ordinary runtime memory. Compatible legacy `.rsdelta1` files are readable. Krea 2 scalar INT8 uses a BF16 Linear path with FP32 scaling, matching the reference experiment. Other supported layouts use native ComfyUI operators. See [tested scope](releases/release-1.2.0.md).

| Diffusion family | Layout checks |
| --- | --- |
| Anima, Krea 2, MOSS Image | CPU packing looks for supported aligned Linear groups in BF16, FP16, compatible scaled FP8 E4M3 or native I8. |
| MiniMax H3 Image | Native integer image model only. Audio streams are excluded. |

The native integer reader checks I8 weights, per-layer `.comfy_quant` tags and matching scales. Supported tag families include `int8_tensorwise`, `asym_w4a8_int8`, `w6a8_int8` and `convrot_w4a4`. Tag recognition alone does not guarantee a supported model. ComfyUI must recognize the architecture, precision and operator. GGUF Q4_0/Q4_K_M, FITQ I32 and general all-in-one checkpoints are outside these loaders. Text encoder loading is for a single supported encoder file. Use the ordinary loader for multi-encoder recipes.

## Memory controls and alternatives

- For CPU-packed streaming, begin with the cache budgets at zero. `slots` sets the number of staging buffers. Use one and turn off `pipeline` for lower memory. With two slots and `pipeline` on, the loader can prefetch the next group when the remaining groups fit the pinned cache. A single slot with pipeline enabled is for integer weights only.
- `host_cache_mb` reserves up to the requested MiB of pinned RAM for off-GPU groups. `resident_mb` budgets decoded GPU weights first, then `packed_gpu_mb` budgets compressed GPU weights. Leave space for non-streamed tensors, activations, staging and decoder scratch. If sampling runs out of memory, reduce GPU budgets, resolution or batch size. Use tiled VAE decode.
- **RS Stream Native Integer Model** reads compatible source safetensors directly. **RS Stream Integer Model (Auto Cache)** can compress off-GPU groups in memory when the pinned budget would otherwise be too small. Zero disables auto compression. Neither writes an archive.
- Optional `after_positive` and `after_negative` inputs can delay model loading until text encoding finishes. **RS Load VAE After Sampling** accepts the sampled LATENT and loads a conventional VAE. Cached graphs can retain earlier models.
- Streamed diffusion weights are for inference. Direct weight patches, LoRAs, merge and normal model export are blocked. Merge compatible changes before packing. When a workflow needs per-character weight changes, keep its usual model loader. No option changes global attention or forces joint GPU residency.
