"""Reward is the change since the previous scored state, on one fixed scale."""

import math

DEFAULT_SCORING = "every_step"
"""Score every action unless an environment explicitly requests end-only scoring."""

DEFAULT_REWARD_SCALE = "static"
"""Normalize rewards by the problem's fixed static scale by default."""


def reward(now: float, previous: float, scale: float) -> float:
    """Divide the change in objective value by the fixed reward scale.

    Parameters
    ----------
    now : float
        Finite objective value of the current plan.
    previous : float
        Finite objective value at the previous score, in the same units.
    scale : float
        Finite, nonnegative reward scale for the problem.

    Returns
    -------
    float
        Current value minus the previous value, divided by the scale.
        When the scale and the change are both zero, the reward is zero.

    Raises
    ------
    ValueError
        An input or the resulting reward is nonfinite, the scale is negative,
        or the scale is zero for a nonzero change.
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
