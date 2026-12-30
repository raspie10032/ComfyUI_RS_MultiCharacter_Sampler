# SPDX-License-Identifier: GPL-3.0-only
"""Keep node widgets and replayed settings consistent with ComfyUI."""
MAX_SIDE = 16384
MAX_STEPS = 10000
MAX_CFG = 100.


def validate_dimensions(width, height, alignment=8):
    if any(type(v) is not int or not 64 <= v <= MAX_SIDE or v % alignment
           for v in (width, height)):
        raise ValueError(f"Use dimensions divisible by {alignment}, from 64 to {MAX_SIDE}.")


def validate_steps(steps):
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"Use 1–{MAX_STEPS} sampling steps.")
