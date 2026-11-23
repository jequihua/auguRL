"""Named count and monetary account limits."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from types import MappingProxyType


def amount(value, description: str) -> int | float:
    """Validate an account amount and preserve integer count arithmetic."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{description} must be finite and nonnegative")
    return int(value) if isinstance(value, Integral) else float(value)


@dataclass(frozen=True)
class Budget:
    """``selections`` retains its integer count limit; other accounts allow money.

    Accounting uses the decimal spelling of supplied numbers without further
    rounding. Callers can use integer minor currency units for fixed precision.
    Public balances are numbers, while feasibility uses exact account arithmetic.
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
