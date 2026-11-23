"""Checks shared by every producer of connectivity indicators."""

import math

from augurl.evaluate.base import Indicators, register_signal_family

CONNECTIVITY_SIGNALS = ("PC", "EC", "N")


def _check_value(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"indicator {name!r} must be finite and nonnegative")


def _validate_connectivity(result: Indicators) -> None:
    pc, ec, numerator = (result.values[name] for name in CONNECTIVITY_SIGNALS)
    expected_pc = numerator / result.domain_area / result.domain_area
    if not math.isclose(pc, expected_pc, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError("connectivity identity PC = N / A^2 does not hold")
    if not math.isclose(ec * ec, numerator, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError("connectivity identity EC^2 = N does not hold")


def _check_cutoff_bounds(result: Indicators) -> None:
    recipe = getattr(result, "recipe", None)
    if (
        recipe is not None
        and recipe.get("min_probability", 0) > 0
        and not set(CONNECTIVITY_SIGNALS).issubset(getattr(result, "error_bounds", {}))
    ):
        raise ValueError("missing cutoff error bounds for PC, EC or N")


def _references(problem):
    """Perfect connection of the union of existing and restorable habitat."""
    landscape = problem.landscape
    if "habitat" not in landscape.layers:
        return {}
    creditable = landscape.layers["habitat"].copy()
    for effect in problem.interventions.values():
        restored_cells = getattr(effect, "restored_cells", None)
        if restored_cells is not None:
            for unit_id in effect.eligible:
                creditable.flat[restored_cells(problem.units, unit_id)] = True
    area = int(creditable.sum()) * landscape.cell_area
    return {"PC": (area / landscape.domain_area) ** 2, "EC": area}


register_signal_family(
    CONNECTIVITY_SIGNALS,
    _validate_connectivity,
    require_all=True,
    check_value=_check_value,
    check_bounds=_check_cutoff_bounds,
    references=_references,
)
