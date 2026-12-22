# SPDX-License-Identifier: GPL-3.0-only
"""Initial noise variation. Later sampler and expansion seeds stay unchanged."""

import torch
import torch.nn.functional as F


DEFAULTS = dict(variation_seed=0, variation_strength=0., variation_method="slerp")


def validate_variation(settings):
    seed = settings.get("variation_seed", 0)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Variation seed must be an unsigned 64-bit integer.")
    strength = settings.get("variation_strength", 0.)
    if type(strength) not in (int, float) or not 0 <= strength <= 1:
        raise ValueError("Variation strength must be between 0 and 1.")
    if settings.get("variation_method", "slerp") not in ("slerp", "linear"):
        raise ValueError("Choose slerp or linear for variation method.")


def interpolate(a, b, strength, method):
    if method == "linear":
        return torch.lerp(a, b, strength)
    # One angle per sample, including all frames of a video latent.
    x, y = a.flatten(1).float(), b.flatten(1).float()
    cosine = F.cosine_similarity(x, y, dim=1, eps=1e-8)
    fallback = (cosine.abs() > .9995) | (x.norm(dim=1) == 0) | (y.norm(dim=1) == 0)
    angle = cosine.masked_fill(fallback, 0.).acos()
    left = ((1 - strength) * angle).sin() / angle.sin()
    right = (strength * angle).sin() / angle.sin()
    left.masked_fill_(fallback, 1 - strength)
    right.masked_fill_(fallback, strength)
    return (left[:, None] * x + right[:, None] * y).reshape_as(a).to(a.dtype)


def initial_noise(latent, settings):
    import comfy.sample
    seed = settings["seed"]
    noise = comfy.sample.prepare_noise(latent, seed)
    strength = settings.get("variation_strength", 0.)
    other = settings.get("variation_seed", 0)
    if not strength or seed == other:
        return noise
    # Match ComfyUI's unindexed CPU draw without reseeding the global generators.
    generator = torch.Generator(device="cpu").manual_seed(other)
    second = torch.randn(noise.shape, generator=generator, device="cpu",
                         layout=noise.layout, dtype=torch.float32).to(noise.dtype)
    if strength == 1:
        return second
    return interpolate(noise, second, strength, settings.get("variation_method", "slerp"))
