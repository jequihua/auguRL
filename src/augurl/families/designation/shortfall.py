"""The designation objective: negative normalised weighted target shortfall."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from augurl.evaluate.base import Indicators

from .habitat import habitat_indicator_name


@dataclass(frozen=True)
class ShortfallObjective:
    """The negative weighted mean of unmet fractions of habitat targets.

    Attributes
    ----------
    targets : Mapping[str, float]
        Nonnegative finite target amount for each named feature. A zero
        target contributes no shortfall or weight.
    weights : Mapping[str, float]
        Nonnegative finite weight for each target. If there is a positive
        target, at least one positive target must receive a positive weight.
    """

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
        """The habitat signal names needed to compare credited amounts with the targets."""
        return tuple(habitat_indicator_name(feature) for feature in self.targets)

    def evaluate(self, indicators: Indicators, balances: Mapping[str, int | float]) -> float:
        """Calculate the objective from the credited amounts of habitat.

        Parameters
        ----------
        indicators : Indicators
            Finite nonnegative amounts under the `habitat:<feature>` names,
            in the same units as the targets.
        balances : Mapping[str, int | float]
            Account balances supplied with the score. This objective uses only
            the habitat signals.

        Returns
        -------
        float
            Negative weighted mean of the fractions still missing for positive
            targets with positive weights. A met target has zero shortfall.
            If all targets are zero, the objective is zero.
        """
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
        """Return the static reward scale for this dimensionless objective.

        Parameters
        ----------
        references : Mapping[str, float]
            Signal reference values supplied by the problem. Shortfall already
            has a fixed scale independent of those values.

        Returns
        -------
        float
            One. The scale is the same even when all targets are zero.
        """
        return 1.0
