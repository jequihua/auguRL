"""The designation objective: negative normalised weighted target shortfall."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from augurl.evaluate.base import Indicators

from .habitat import habitat_indicator_name


@dataclass(frozen=True)
class ShortfallObjective:
    """Targets and weights use feature labels; amounts use habitat indicators."""

    targets: Mapping[str, float]
    weights: Mapping[str, float]
    required_accounts = ()
    linear_terms = None

    def __post_init__(self):
        for field in ("targets", "weights"):
            values = dict(getattr(self, field))
            for feature, value in values.items():
                if not isinstance(feature, str) or not feature:
                    raise ValueError("features must have nonempty names")
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{field} must be finite and nonnegative")
            object.__setattr__(self, field, MappingProxyType(values))
        if self.targets.keys() != self.weights.keys():
            raise ValueError("targets and weights must name the same features")
        if any(self.targets.values()) and not any(
            target > 0 and self.weights[feature] > 0 for feature, target in self.targets.items()
        ):
            raise ValueError("positive targets need at least one positive weight")

    @property
    def required_indicators(self) -> tuple[str, ...]:
        return tuple(habitat_indicator_name(feature) for feature in self.targets)

    def evaluate(self, indicators: Indicators, balances: Mapping[str, int | float]) -> float:
        shortfalls = []
        for feature, target in self.targets.items():
            name = habitat_indicator_name(feature)
            if name not in indicators.values:
                raise ValueError(f"missing feature: {feature}")
            amount = indicators.values[name]
            if not math.isfinite(amount) or amount < 0:
                raise ValueError(f"amount for {feature!r} must be finite and nonnegative")
            weight = self.weights[feature]
            if target > 0 and weight > 0:
                # Avoid overflowing h/t for a fulfilled, very small target.
                shortfall = 0.0 if amount >= target else 1.0 - amount / target
                shortfalls.append((weight, shortfall))
        if not shortfalls:
            return 0.0
        # Rescaling all weights preserves L and avoids an overflowing sum.
        largest = max(weight for weight, _ in shortfalls)
        denominator = math.fsum(weight / largest for weight, _ in shortfalls)
        return -math.fsum((weight / largest) * loss for weight, loss in shortfalls) / denominator

    def static_scale(self, references: Mapping[str, float]) -> float:
        return 1.0
