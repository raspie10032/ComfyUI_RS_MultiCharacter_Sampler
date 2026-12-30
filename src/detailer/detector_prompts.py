# SPDX-License-Identifier: GPL-3.0-only
"""Optional prompt suffixes for the region that the detailer actually detected."""
import json
import re


PRESETS = {
    "face": ("clean lineart, clearly defined eyes, natural eyelids, fine eyelashes",
             "malformed eyes, duplicate eyelid, stacked eyelid folds, duplicate pupils, extra eyes, smeared lineart"),
    "eyes": ("natural eyelids, fine eyelashes, clearly defined iris, clean lineart",
             "duplicate eyelid, stacked eyelid folds, duplicate pupils, extra eyes, smeared lineart"),
    "hands": ("natural hand anatomy, clearly defined fingers, clean lineart",
              "malformed hands, fused fingers, extra fingers, missing fingers"),
    "hair": ("defined hair strands, clean lineart", "matted hair, smeared lineart"),
    "clothing": ("defined seams, natural fabric folds, clean lineart", "smeared lineart"),
    "skin": ("smooth shading, clean lineart", "blotchy shading, smeared lineart"),
    "person": ("coherent anatomy, clean lineart", "bad anatomy, extra limbs, duplicate person"),
}

TARGET_WORDS = {
    "face": {"face", "faces", "facial"},
    "eyes": {"eye", "eyes", "eyelid", "eyelids"},
    "hands": {"hand", "hands", "finger", "fingers"},
    "hair": {"hair", "headhair"},
    "clothing": {"clothing", "clothes", "garment", "deepfashion2", "shirt", "dress",
                 "vest", "top", "shorts", "trousers", "skirt", "outwear", "outwears"},
    "skin": {"skin"},
    "person": {"person", "people", "human", "body"},
}


def _target(value):
    words = set(re.findall(r"[a-z]+[0-9]*", (value or "").casefold()))
    # A broad class name such as "person face" should use the specific target.
    return next((name for name, aliases in TARGET_WORDS.items() if words & aliases), None)


def parse_detector_prompt_overrides(value):
    message = ("Detector prompt overrides must be a JSON object with detector names or targets as keys "
               'and "positive"/"negative" prompt strings as values.')
    if not isinstance(value, str):
        raise ValueError(message)
    if not value.strip():
        return {}
    try:
        overrides = json.loads(value)
    except ValueError as error:
        raise ValueError(message) from error
    if not isinstance(overrides, dict):
        raise ValueError(message)
    for key, prompts in overrides.items():
        if (not key or not isinstance(prompts, dict) or not prompts
                or set(prompts) - {"positive", "negative"}
                or any(not isinstance(prompt, str) for prompt in prompts.values())):
            raise ValueError(message)
    return overrides


def detector_prompt(model_name, label, overrides):
    """Prefer the region label, and allow explicit per-model prompt overrides."""
    label = label if isinstance(label, str) else None
    filename = model_name.replace("\\", "/").rsplit("/", 1)[-1] if model_name else None
    target = _target(label) or _target(filename)
    preset = PRESETS.get(target, ("", ""))
    override_key = next((key for key in (model_name, target) if key in overrides), None)
    if override_key is not None:
        rule = overrides[override_key]
        preset = rule.get("positive", preset[0]), rule.get("negative", preset[1])
    return preset, {"model": model_name, "label": label, "target": target, "override": override_key}


def append_prompt(prompt, suffix):
    return ", ".join(part for part in (prompt, suffix.strip()) if part)
