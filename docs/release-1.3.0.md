# 1.3.0 · Variation seed

[Issue #6](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/issues/6)

In **Multi Character Sampler** or **Progressive Sampler**, keep the main seed fixed,
choose a different `variation_seed`, and try `variation_strength` of 0.10.
Fix both seeds when comparing strengths. Changing strength can also change composition.

- `variation_strength` ranges from 0 to 1. Zero (default) and equal seeds skip the second draw.
- `variation_method` defaults to `slerp`, which interpolates directions per sample.
  Near parallel or opposite vectors and zero vectors use linear interpolation.
  Choose `linear` for a weighted average. Its variance drops near the midpoint for independent seeds.
- At 1 the initial noise comes entirely from the second seed. Later stochastic steps
  and Progressive expansion still use the main seed, so the final image can differ
  from a run with the second seed alone.
- Progressive mixes at the starting resolution. Existing API requests can omit all three fields.
  **Use image settings** restores the saved values from sampler PNG/WebP metadata.
  Images from earlier versions default to strength zero.
