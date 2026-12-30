# v1.4.0 · SnapRef Mix & Guidance

[Illustrated guide · 이미지로 보는 사용법](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.4.0/docs/snapref-mix.md)

| A only | A + B | B only |
|:---:|:---:|:---:|
| ![A](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/v1.4.0/docs/images/snapref/only-a.webp) | ![Mix](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/v1.4.0/docs/images/snapref/mix.webp) | ![B](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/v1.4.0/docs/images/snapref/only-b.webp) |

Insert **RS SnapRef Mix** before **RS Finalize Character Pipe**. Connect two portraits, fix the seed and vary the second weight from 0 to 1. Restart ComfyUI and refresh the browser after updating.

- Anima supports up to eight weighted pictures per group, shared style, batch and stitch. Optional **RS SnapRef Guidance** adds captions, fidelity, independent guidance, APG and rescale.
- MOSS accepts up to four references, masks and optional automatic background removal. Choose keep to skip segmentation. Auto may download a segmentation model when onnxruntime is installed.
- Reuse reference encodings and attention data. Recognize the current ComfyUI FLUX in-place SiLU gate.

## Validation

Local regression tests passed with 26 skips. In component checks against [SnapRef 17f91ee](https://github.com/ArcAnima/SnapRef/tree/17f91ee), the largest absolute difference across 12 Anima attention cases was 3.58 × 10⁻⁷. Guidance corrections and tested MOSS image preparation and token masks matched exactly. End-to-end pixel identity with upstream is unverified.
