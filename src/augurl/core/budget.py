"""Named count and monetary account limits."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from types import MappingProxyType


def amount(value, description: str) -> int | float:
    """Validate an account amount and preserve integer count arithmetic."""
    try:
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{description} must be finite and nonnegative")
    except OverflowError:
        raise ValueError(f"{description} must be finite and nonnegative") from None
    return int(value) if isinstance(value, Integral) else float(value)


@dataclass(frozen=True)
class Budget:
    """The amount available in each account before any choices are made.

    Parameters
    ----------
    limits : Mapping[str, int | float]
        Finite, nonnegative limit per account, in the same units as its
        charges. The `selections` account takes an integer. For money, use
        one currency unit throughout, such as cents. Charges are compared
        with limits using the decimal spelling of the supplied numbers.
    """

    limits: Mapping[str, int | float]

    def __post_init__(self):
        limits = dict(self.limits)
        for name, value in limits.items():
            if not isinstance(name, str) or not name:
                raise ValueError("account names must be nonempty strings")
            if name == "selections" and not isinstance(value, Integral):
                raise ValueError("account 'selections' needs a nonnegative integer limit")
            limits[name] = amount(value, f"account {name!r} limit")
        object.__setattr__(self, "limits", MappingProxyType(limits))
