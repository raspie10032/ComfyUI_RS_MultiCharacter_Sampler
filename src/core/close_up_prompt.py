# SPDX-License-Identifier: GPL-3.0-only
"""Keep positive conditioning relevant to the visible part of a face crop."""
import re

from .camera_prompt import _normalize, _PROTECTED_QUOTE, _QUOTED
from .camera_visibility import (
    _BODY_FRAMING, _FRAMING_PHRASE, _HEAD_FRAMING, _SPECIAL_CROP, _WIDE_FRAMING,
)
from .prompt_syntax import filter_prompt_tags


_FRAMING = (_HEAD_FRAMING | _BODY_FRAMING | _WIDE_FRAMING | _SPECIAL_CROP) - {
    "head and shoulders", "shoulder up", "eye focus", "eyes focus", "eyes only", "mouth focus",
    "body out of frame",
} | {
    "full length", "full length portrait", "head to toe", "establishing shot",
    "scenery", "landscape", "panorama", "expansive view",
    "group photo", "group portrait", "multiple girls", "multiple boys", "two people", "crowd",
}
_OFF_FACE_FOCUS = re.compile(
    r"(?:(?:the|her|his|their) )?(?:hands?|feet|legs?|knees?|torso|back|whole body|full body)"
)
_GROUP_COUNT = re.compile(r"(?:[2-9]|[1-9]\d+) ?(?:girls|boys|others|people|characters)")
_NECKLINE = {
    "bare neck", "cleavage", "collarbone", "collarbones", "covered neck", "open collar",
    "turtleneck", "low neckline", "high neckline",
}
_SHOULDERS = {
    "bare shoulders", "off shoulder", "off shoulders", "shoulder cutout", "head and shoulders", "shoulder up",
    "upper back", "back visible", "visible back", "near shoulder visible", "backs of shoulders",
    "back of shoulders", "backs of the shoulders", "tops of shoulders", "tops of the shoulders",
    "top of near shoulder", "shoulders from above", "front of torso", "front of the torso",
    "side of torso", "side of the torso", "back of torso", "back of the torso",
}
_TORSO = {
    "bare back", "bust", "flat chest", "large breasts", "medium breasts", "small breasts",
    "sideboob", "underboob", "unverboob", "midriff", "bare midriff", "navel", "open clothes",
    "arms crossed", "crossed arms", "arms at sides", "arms behind back", "hands on hips",
    "hand on hip", "t pose", "a pose", "foreshortened body outline",
}
_LOWER_BODY = {
    "bent knees", "crossed legs", "spread legs", "legs apart", "thigh gap", "bare legs",
    "squatting", "kneeling", "standing", "sitting", "walking", "running", "jumping",
    "standing on one leg", "leaning forward", "leaning back",
}
_FEET = {"bare feet", "tiptoes", "standing on tiptoes", "toes", "soles"}
_SCENERY = {
    "outdoors", "indoors", "inside", "outside", "sky", "clouds", "cloudy sky", "night sky",
    "blue sky", "ocean", "sea", "water", "waves", "beach", "forest", "trees", "mountains",
    "bedroom", "classroom", "living room", "garden", "cafe", "cityscape", "buildings", "street", "horizon",
    "harbor", "lighthouse", "distant lighthouse", "lighthouse distant", "lush greenery",
    "on bed", "on ground", "on the ground", "field of flowers",
}
_BACKDROP = {
    "simple background", "plain background", "blurry background", "blurred background",
    "out of focus background", "white background", "black background", "solid background",
    "transparent background", "gradient background", "colored background",
}
_NECKWEAR = re.compile(r"(?:[\w'-]+ )*(?:choker|necklace|pendant|scarf|neckerchief|necktie|bowtie|bow tie|neckline|collar)")
_TOPS = re.compile(r"(?:[\w'-]+ )*(?:shirt|t shirt|blouse|tank top|lace top|crop top|sweater|vest|hoodie|jacket|coat|dress|sleeves)")
_LEGWEAR = re.compile(r"(?:[\w'-]+ )*(?:pants|trousers|jeans|shorts|skirt|leggings|pantyhose|stockings|thighs|knees)")
_FOOTWEAR = re.compile(r"(?:[\w'-]+ )*(?:socks|shoes|boots|sneakers|sandals|heels|feet)")


def refine_close_up_prompt(prompt, bbox, crop):
    """Filter using the source pixels in the crop, excluding any sampling padding."""
    left, top, right, bottom = bbox
    x0, y0, x1, y1 = crop
    face_width, face_height = right - left, bottom - top
    if face_width <= 0 or face_height <= 0:
        return prompt

    # y clearance separates the neckline, shoulder line and lower body. The
    # horizontal and top margins estimate how much of the setting can be seen.
    below = (y1 - bottom) / face_height
    surroundings = max((left - x0) / face_width, (x1 - right) / face_width, (top - y0) / face_height)

    def outside_crop(tag):
        tag = _normalize(tag)
        tag = re.sub(r"^(?:a|an|the) ", "", tag).removesuffix(" is in view")
        if tag in _FRAMING or _GROUP_COUNT.fullmatch(tag):
            return True
        focus = _FRAMING_PHRASE.fullmatch(tag)
        if focus and _OFF_FACE_FOCUS.fullmatch(focus[1]):
            return True
        if below < .30 and (tag in _NECKLINE or _NECKWEAR.fullmatch(tag)):
            return True
        if below < .65 and (tag in _SHOULDERS or _TOPS.fullmatch(tag)):
            return True
        if below < 1.50 and tag in _TORSO:
            return True
        if below < 2.75 and (tag in _LOWER_BODY or _LEGWEAR.fullmatch(tag)):
            return True
        if below < 5.50 and (tag in _FEET or _FOOTWEAR.fullmatch(tag)):
            return True
        return surroundings < .55 and (
            tag in _SCENERY or (tag.endswith(" background") and tag not in _BACKDROP)
        )

    # A comma-delimited caption can also contain quoted or printed text.
    quotes = []

    def protect_quote(match):
        quotes.append(match[0])
        return f"\x00{len(quotes) - 1}\x00"

    cleaned = filter_prompt_tags(_QUOTED.sub(protect_quote, prompt), "ComfyUI", outside_crop)
    return _PROTECTED_QUOTE.sub(lambda match: quotes[int(match[1])], cleaned) if quotes else cleaned
