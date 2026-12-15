"""Checks shared by Python measurements and case tables."""

import math
import re
from numbers import Real

import numpy as np

from augurl.core.units import as_id

_RESERVED = {"unit_id", "id", "candidate_", "action_mask", "unit_valid_mask"}


def check_names(names, reserved=()):
    used = _RESERVED.union(name.casefold() for name in reserved)
    for name in names:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError(
                "column names must start with an ASCII letter and use ASCII letters, digits or underscores"
            )
        if name.casefold() in used:
            raise ValueError(f"duplicate or reserved column name: {name}")
        used.add(name.casefold())


def check_definition(definition):
    if not isinstance(definition, str) or not definition or definition != definition.strip():
        raise ValueError("supply a nonblank definition without leading or trailing whitespace")


def finite_value(value) -> float:
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, Real):
        raise ValueError("a measurement must be a finite real number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("a measurement must fit in a finite float") from error
    if not math.isfinite(number):
        raise ValueError("a measurement must be finite")
    return number


def checked_id(value) -> int:
    # NumPy durations can pass an integral type check.
    if isinstance(value, np.timedelta64):
        raise ValueError("a duration cannot be a unit ID")
    return as_id(value)


def in_unit_order(ids, pairs):
    """Join one value or row per real unit, including unavailable units."""
    values = {}
    for unit_id, value in pairs:
        key = checked_id(unit_id)
        if key in values:
            raise ValueError(f"duplicate unit ID: {key}")
        values[key] = value
    if values.keys() != set(ids):
        raise ValueError("measurements must cover exactly the problem's unit IDs")
    return [values[key] for key in ids]


def step_column(ids, result) -> np.ndarray:
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise ValueError("a per-step function must return the unit IDs and an array")
    order, values = result
    if order is not ids and (not isinstance(order, tuple) or tuple(map(checked_id, order)) != ids):
        raise ValueError("per-step unit IDs must be a tuple in the current unit order")
    if (
        not isinstance(values, np.ndarray)
        or values.shape != (len(ids),)
        or values.dtype.kind not in "iuf"
        or np.ma.is_masked(values)
    ):
        raise ValueError("a per-step column needs a one-dimensional numeric array without masked values")
    # Take a snapshot before another callback can reuse the same storage.
    with np.errstate(over="ignore"):
        column = np.array(values, dtype=np.float64, copy=True)
    if not np.isfinite(column).all():
        raise ValueError("per-step values must be finite")
    return column
