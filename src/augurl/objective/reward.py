"""Reward is the change since the previous scored state, on one fixed scale."""

import math

DEFAULT_SCORING = "every_step"
"""Score every action unless an environment explicitly requests end-only scoring."""

DEFAULT_REWARD_SCALE = "static"
"""Normalize rewards by the problem's fixed static scale by default."""


def reward(now: float, previous: float, scale: float) -> float:
    """Return (now - previous) / scale, without updating either reference.

    With zero creditable habitat S is exactly zero. A zero objective change
    then earns zero; a nonzero change has no defined normalisation and raises.
    """
    if not all(math.isfinite(value) for value in (now, previous, scale)) or scale < 0:
        raise ValueError("reward inputs must be finite and scale nonnegative")
    difference = now - previous
    if scale == 0:
        if difference == 0:
            return 0.0
        raise ValueError("nonzero objective change cannot use a zero reward scale")
    result = difference / scale
    if not math.isfinite(result):
        raise ValueError("reward must be finite")
    return result
