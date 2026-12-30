# Python source map

[Architecture and metadata](../docs/architecture.md) · [Workflows](../examples/) · [Build and benchmark tools](../tools/) · [Tests](../tests/)

Start in [the ComfyUI entry point](../__init__.py) to look up a node by its saved class ID. Follow its import to the matching file below.

| Area | Entry points |
| --- | --- |
| [Core](core/) | [Sampler nodes](core/nodes.py), [character builder](core/character_builder.py), [metadata](core/metadata.py), shared masks and prompts |
| [Sampling](sampling/) | [Engine](sampling/engine.py), [progressive resolution](sampling/progressive.py), regional routing and model families |
| [LoRA](lora/) | [Regional adapters](lora/regional_lora.py), shared adapters, token routing and GGUF compatibility |
| [References](reference/) | [Image reference nodes](reference/image_reference.py), [SnapRef controls](reference/snapref_controls.py), [adapter catalog](reference/reference_assets.json) |
| [Detailer](detailer/) | [Detailing](detailer/detailer.py), [detector loader](detailer/detector_bundle.py), [catalog](detailer/detection_model_catalog.json), [PT checks](detailer/detector_pt.py) and taggers |
| [Pose](pose/) | [3D masks](pose/pose3d_node.py), [OpenPose](pose/pose_nodes.py), [pose library](pose/pose_library.py) |
| [Camera](camera/) | [Camera controls](camera/camera_control.py), view captions and region projection |
| [Boost](boost/) | [Universal Boost](boost/universal_boost.py), model optimizations and CUDA bundles |
| [Workspace](workspace/) | Model inventory and wildcards for [the web UI](../web/) |

## Imports and updates

These folders share one Python package. The entry point adds the listed folders to its own search path through [`_layout.py`](../_layout.py). Keep imports such as `from .characters import CharacterPipe` and external imports such as `from ComfyUI_RS_MultiCharacter_Sampler.nodes import RSMultiCharacterSampler`. Importing a second copy through `src.core` can create duplicate class identities or caches. Use a unique module filename across all folders.

[Compression](../compression/) and [MOSS MXFP8](../moss_mxfp8/) retain their package boundaries. Web assets, translations, 3D presets and optional requirements stay at the extension root.

Update the entire extension together. When carrying a local patch forward, apply it to the file under `src/`. A leftover file in the old root location does not override the new implementation.
