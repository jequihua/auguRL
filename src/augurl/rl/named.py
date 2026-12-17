"""Named columns for the restoration and designation presets."""

from dataclasses import dataclass

import numpy as np

from augurl.core import Protect
from augurl.families.connectivity.features import RestorationFeatures, _Preparations
from augurl.families.connectivity.recipe import ConnectivityRecipe
from augurl.families.designation.features import _designation_features, designation_features, designation_plan_features
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.families.designation.shortfall import ShortfallObjective
from augurl.problem import Problem, Score

from .unit_columns import check_definition, check_names, finite_value, in_unit_order, step_column


@dataclass(frozen=True)
class Columns:
    """The ordered names and definition of an observation before padding.

    Attributes
    ----------
    units : tuple[str, ...]
        Column names in each unit row.
    globals : tuple[str, ...]
        Names in the whole-plan vector.
    recipe : tuple
        Preset version, intervention names, preset settings, number of
        static additions and the user's definition. Save this description
        with the function source and inputs when you train a policy.
    """

    units: tuple[str, ...]
    globals: tuple[str, ...]
    recipe: tuple


@dataclass(frozen=True)
class PlanView:
    """The current choices and balances available to observation functions.

    Attributes
    ----------
    ids : tuple[int, ...]
        Real unit IDs in row order, including unavailable units.
    selected : numpy.ndarray
        Read-only Boolean flags for selected units, including initial reserves.
    available : numpy.ndarray
        Read-only Boolean flags for units you can choose next.
    balances : tuple
        Pairs of account name and unscaled balance, sorted by name.
    """

    ids: tuple[int, ...]
    selected: np.ndarray
    available: np.ndarray
    balances: tuple[tuple[str, int | float], ...]


def _restoration_columns(problem, base):
    base._validated_restore(problem, problem.budget.limits)
    if base.groups & {"surroundings", "plan_surroundings"}:
        recipe = getattr(problem.evaluator, "recipe", None)
        if not isinstance(recipe, ConnectivityRecipe) or recipe.movement_neighbourhood != 8:
            raise ValueError("surroundings need a connectivity recipe with eight-neighbor movement")
    layout = base._layout(problem)
    prepared = base._cache().lookup(problem)
    if prepared is not None and getattr(prepared, "layout", None) != layout:
        raise ValueError("prepared restoration layout is unknown or differs from the requested columns")
    groups, attributes, metric, kernel = layout
    names = ["selected", "available"]
    if "geometry" in groups:
        names.extend(("restorable_cells", "starting_fraction", "mean_resistance"))
    for group in ("surroundings", "plan_surroundings"):
        if group in groups:
            names.extend(f"{group}_{radius}" for radius in ("quarter", "half", "full"))
    if "first_gain" in groups:
        names.append("first_gain")
    if "attributes" in groups:
        names.extend(f"attribute:{name}" for name in attributes)
    if "money" in problem.budget.limits:
        names.append("relative_cost")
    plan = tuple(f"remaining:{account}" for account in sorted(problem.budget.limits))
    return "restoration-v1", tuple(names), (*plan, "selected_fraction"), (metric, kernel)


def _designation_columns(problem, base):
    evaluator, objective = problem.evaluator, problem.objective
    if (
        not isinstance(evaluator, HabitatEvaluator)
        or not isinstance(objective, ShortfallObjective)
        or len(problem.interventions) != 1
        or not isinstance(next(iter(problem.interventions.values())), Protect)
    ):
        raise ValueError("designation features require a designation problem")
    if base is designation_plan_features:
        if type(evaluator) is not HabitatEvaluator or type(objective) is not ShortfallObjective:
            raise ValueError("designation_plan_features requires the standard evaluator and objective")
        version = "designation-plan-v1"
    else:
        version = "designation-indicators-v1"
    targets = evaluator.features
    names = ("selected", "available", "relative_cost", "gain", "efficiency")
    amounts = tuple(f"amount:{name}" for name in targets)
    contributions = tuple(f"contribution:{name}" for name in targets)
    plan = tuple(f"shortfall:{name}" for name in targets)
    return version, names + amounts + contributions, (*plan, "remaining:money", "selected_fraction"), ()


def _additions(items):
    if not isinstance(items, (tuple, list)):
        raise ValueError("supply a list or tuple of (name, function) pairs")
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not callable(item[1]):
            raise ValueError("each addition must be a (name, function) pair")
    return tuple((name, function) for name, function in items)


def _feature_values(features, problem, score, available):
    """Only a checked built-in step can supply its choices here."""
    if available is None:
        return features(problem, score)
    if features is designation_features or features is designation_plan_features:
        return _designation_features(problem, score, current=features is designation_plan_features, available=available)
    return features._with_choices(problem, score, available)


class UnitFeatures:
    """Extend a preset with measurements while keeping its columns in order.

    Inspect `columns` before building the environment. This lists the names
    without preparing a graph, scoring single choices or calling your
    functions. The first observation prepares the preset and joins static
    measurements by unit ID. Each worker builds its own static columns.

    Parameters
    ----------
    reference : Problem
        Problem that fixes the column order and recipe. Other problems
        can have different IDs, amounts and target values.
    base : callable
        A standard `RestorationFeatures` instance, `designation_features`
        or `designation_plan_features`.
    static : list or tuple, optional
        Ordered pairs of name and function. Each function takes a problem
        and returns pairs of unit ID and finite number in any order, once
        per real unit, including unavailable units.
    per_step : list or tuple, optional
        Pairs of name and function. Each function takes a `PlanView` and
        returns its ID tuple and a one-dimensional numeric NumPy array
        with one finite value per ID. You must align the values with the IDs.
    global_values : list or tuple, optional
        Pairs of name and function. Each function takes the same view and
        returns one finite real number for the whole plan.
    definition : str, optional
        Required with additions. Use a version label for their meaning,
        units and transformations. The label cannot verify your functions
        or recover their definitions from a saved policy.

    Attributes
    ----------
    columns : Columns
        Unit and whole-plan names and the recipe checked at each call.
        Calling the builder with a problem and score returns unpadded
        float64 rows and a vector. Static columns precede per-step columns
        after the preset. Whole-plan additions follow the preset vector.
    """

    def __init__(self, reference, base, *, static=(), per_step=(), global_values=(), definition=""):
        if (
            type(base) is not RestorationFeatures
            and base is not designation_features
            and base is not designation_plan_features
        ):
            raise ValueError("use a standard restoration or designation preset")
        self._base = base
        self._static = _additions(static)
        self._steps = _additions(per_step)
        self._globals = _additions(global_values)
        if self._static or self._steps or self._globals or definition != "":
            check_definition(definition)
        self._definition = definition
        self._fixed = _Preparations()
        self.columns = self._describe(reference)

    def _describe(self, problem):
        if type(self._base) is RestorationFeatures:
            version, units, plan, settings = _restoration_columns(problem, self._base)
        else:
            version, units, plan, settings = _designation_columns(problem, self._base)
        unit_names = tuple(name for name, _ in self._static + self._steps)
        global_names = tuple(name for name, _ in self._globals)
        check_names(unit_names, units)
        check_names(global_names, (*plan, *unit_names))
        recipe = (version, tuple(problem.interventions), settings, len(self._static), self._definition)
        return Columns(units + unit_names, plan + global_names, recipe)

    def __getstate__(self):
        return vars(self) | {"_fixed": _Preparations()}

    def _static_rows(self, problem, ids):
        fixed = self._fixed.lookup(problem)
        if fixed is None:
            columns = []
            for _, function in self._static:
                values = ((key, finite_value(value)) for key, value in function(problem))
                columns.append(in_unit_order(ids, values))
            fixed = np.column_stack(columns)
            self._fixed.add(problem, fixed)
        return fixed

    def __call__(self, problem: Problem, score: Score) -> tuple[np.ndarray, np.ndarray]:
        return self._with_choices(problem, score, None)

    def _with_choices(self, problem, score, available):
        if self._describe(problem) != self.columns:
            raise ValueError("observation columns or recipe differ from the reference problem")
        rows, glob = _feature_values(self._base, problem, score, available)
        ids = problem.units.ids
        assert ids is not None
        parts = [rows]
        if self._static:
            parts.append(self._static_rows(problem, ids))
        if self._steps or self._globals:
            flags = np.frombuffer(rows[:, :2].astype(bool).tobytes(), dtype=bool).reshape(len(ids), 2)
            selected, available = flags.T
            view = PlanView(ids, selected, available, tuple(sorted(score.state.balances.items())))
            parts.extend(step_column(ids, function(view)) for _, function in self._steps)
            glob = np.concatenate((glob, [finite_value(function(view)) for _, function in self._globals]))
        rows = np.column_stack(parts)
        if rows.shape != (len(ids), len(self.columns.units)) or glob.shape != (len(self.columns.globals),):
            raise ValueError("observation shapes differ from the named columns")
        return rows, glob
