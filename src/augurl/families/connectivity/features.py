"""Per-unit and whole-problem observations for restoration."""

from copy import deepcopy
from dataclasses import dataclass
from typing import NamedTuple
from weakref import ref

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from augurl.problem import Problem, Score

from .landscape import Restore
from .recipe import ConnectivityRecipe
from .reference import Kernel, grid_graph


@dataclass
class _PreparedRestoration:
    rows: np.ndarray
    neighborhoods: tuple
    plan_columns: slice
    distances: tuple[float, ...]
    evaluations: int
    layout: tuple


class _Preparations:
    """Keep live problems by identity without extending their lifetime."""

    def __init__(self, pairs=(), started=False):
        self.entries = [(ref(problem), prepared) for problem, prepared in pairs]
        self.started = started or bool(self.entries)

    def lookup(self, problem):
        self.entries = [(key, value) for key, value in self.entries if key() is not None]
        return next((value for key, value in self.entries if key() is problem), None)

    def add(self, problem, prepared):
        self.entries.append((ref(problem), prepared))
        self.started = True

    def __reduce__(self):
        # A factory in the same pickle can own one of these problems on the worker.
        live = [(problem, value) for key, value in self.entries if (problem := key()) is not None]
        return _Preparations, (live, self.started)

    def __deepcopy__(self, memo):
        # A local configuration copy uses the same problems as the original.
        result = _Preparations(started=self.started)
        result.entries = [(key, deepcopy(value, memo)) for key, value in self.entries if key() is not None]
        return result


class _FirstGains(NamedTuple):
    problem: Problem
    values: np.ndarray

    def __deepcopy__(self, memo):
        return _FirstGains(self.problem, self.values.copy())


class RestorationFeatures:
    """A callable that produces per-unit and whole-problem restoration observations.

    Call it with the problem and the score of the current plan. It returns
    one row per unit and a global vector. Each row starts with whether the
    unit is selected and whether it is available. The global vector holds
    the fraction left of each budget account, in name order, and the
    fraction of units selected. With money in the budget, each row ends
    with the unit's charge in money divided by the money limit.
    A zero denominator gives a zero fraction.

    Parameters
    ----------
    groups : Sequence[str], optional
        Groups to include after the two plan columns. Their column order is
        `geometry`, `surroundings`, `plan_surroundings`, `first_gain` and
        `attributes`. All five are enabled by default. Geometry gives the
        count of newly restorable cells, the fraction of footprint cells
        with starting habitat and the mean finite starting resistance of
        newly restorable cells (zero if none are finite). Surroundings
        counts starting habitat outside the footprint at three radii. Plan
        surroundings counts newly restored cells in the same neighbourhoods.
        First gain is the singleton objective change divided by the nonzero
        starting objective.
    attributes : Sequence[str], optional
        Numeric unit columns to include in their supplied order, without
        rescaling, when the attributes group is enabled.
    neighborhood_metric : str, optional
        `starting_cost` measures distances on the starting resistance grid,
        in cost units. `grid` uses unit resistance for each traversable cell.
        Both preserve barriers and allow diagonal movement. The three radii
        are one quarter, one half and all of the smaller of the kernel
        distance and cutoff reach, using these numbers in the chosen metric.
    """

    GROUPS = ("geometry", "surroundings", "plan_surroundings", "first_gain", "attributes")

    def __init__(self, *, groups=GROUPS, attributes=(), neighborhood_metric="starting_cost"):
        if isinstance(groups, str) or not set(groups) <= set(self.GROUPS) | {"plan"}:
            raise ValueError("unknown restoration feature group; supply a sequence of group names")
        if isinstance(attributes, str) or any(not isinstance(name, str) for name in attributes):
            raise ValueError("attributes must be a sequence of column names")
        if neighborhood_metric not in ("starting_cost", "grid"):
            raise ValueError("neighborhood_metric must be 'starting_cost' or 'grid'")
        self.groups = frozenset(groups)
        self.attributes = tuple(attributes)
        self.neighborhood_metric = neighborhood_metric
        self._prepared = _Preparations()
        self._first_gains: tuple[Problem, np.ndarray] | None = None

    def _cache(self):
        if isinstance(self._prepared, list):  # Earlier builders stored strong pairs.
            self._prepared = _Preparations(self._prepared)
        if self._first_gains is not None and not isinstance(self._first_gains, _FirstGains):
            self._first_gains = _FirstGains(*self._first_gains)
        return self._prepared

    def supply_first_gains(self, problem: Problem, values):
        """Supply the first-gain column before preparing its problem.

        Parameters
        ----------
        problem : Problem
            Problem to which the gains belong. The binding uses object identity.
        values : array_like
            One finite relative singleton gain per unit in unit order, with zero
            for unavailable units. When the group is enabled, these values
            replace the singleton measurements.
        """
        if self._cache().started or self._first_gains is not None:
            raise ValueError("first gains must be supplied once before preparation")
        gains = np.asarray(values, dtype=float)
        assert problem.units.ids is not None
        if gains.shape != (len(problem.units.ids),) or not np.isfinite(gains).all():
            raise ValueError("first gains must have one finite value per unit")
        self._first_gains = _FirstGains(problem, gains.copy())

    def prepare(self, problem: Problem) -> _PreparedRestoration:
        """Prepare and cache the static parts of the observation for one problem.

        Parameters
        ----------
        problem : Problem
            Problem with one restoration intervention that charges each budget
            account, one selection per choice, money, or both.
            The surroundings groups require a connectivity recipe
            with eight-neighbour movement. The first-gain group requires a
            nonzero starting objective. Each charge in money divided by
            the budget in money must be a finite number.

        Returns
        -------
        _PreparedRestoration
            Cached rows and neighbourhoods for this problem. `distances` holds
            the three radii when neighbourhoods are used. `evaluations` counts
            singleton scores requested during preparation, excluding the empty
            plan. Supplying first gains avoids those requests.
        """
        if self._first_gains is not None and self._first_gains[0] is not problem:
            raise ValueError("first gains belong to another problem")
        cache = self._cache()
        if (prepared := cache.lookup(problem)) is not None:
            return prepared
        limits = problem.budget.limits
        restore = self._validated_restore(problem, limits)
        landscape, units = problem.landscape, problem.units
        money = self._money_column(restore, units, limits["money"]) if "money" in limits else None
        habitat = landscape.layers["habitat"].ravel()
        resistance = landscape.layers["resistance"].ravel()
        assert units.ids is not None
        count = len(units.ids)
        columns = [np.zeros((count, 2))]
        if "geometry" in self.groups:
            columns.append(self._geometry(restore, units, habitat, resistance))
        distances, neighborhoods = self._neighborhoods(problem, resistance, habitat.size)
        if "surroundings" in self.groups:
            columns.append(np.column_stack([near @ habitat for near in neighborhoods]))
        width = sum(column.shape[1] for column in columns)
        plan_columns = slice(width, width)
        if "plan_surroundings" in self.groups:
            plan_columns = slice(width, width + 3)
            columns.append(np.zeros((count, 3)))
        evaluations = 0
        if "first_gain" in self.groups:
            gain, evaluations = self._first_gain_column(problem, count)
            columns.append(gain)
        if "attributes" in self.groups:
            columns.extend(np.asarray(units.attributes[name], dtype=float)[:, None] for name in self.attributes)
        if money is not None:
            columns.append(money)
        prepared = _PreparedRestoration(
            np.column_stack(columns), neighborhoods, plan_columns, distances, evaluations, self._layout(problem)
        )
        cache.add(problem, prepared)
        return prepared

    def _layout(self, problem):
        kernel = ()
        if self.groups & {"surroundings", "plan_surroundings"}:
            recipe = problem.evaluator.recipe
            kernel = (
                recipe.kernel_distance,
                recipe.kernel_probability,
                recipe.min_probability,
                recipe.movement_neighbourhood,
            )
        return frozenset(self.groups), tuple(self.attributes), self.neighborhood_metric, kernel

    def _validated_restore(self, problem, limits):
        if (
            len(problem.interventions) != 1
            or not isinstance(restore := next(iter(problem.interventions.values())), Restore)
            or limits.keys() not in ({"selections"}, {"money"}, {"selections", "money"})
            or restore.costs.keys() != limits.keys()
            or restore.costs.get("selections", 1) != 1
        ):
            raise ValueError(
                "restoration features need one restore that charges the budget's accounts: "
                "one selection a choice, money, or both"
            )
        missing = set(self.attributes) - set(problem.units.attributes)
        if "attributes" in self.groups and missing:
            raise ValueError(f"unknown unit attributes: {sorted(missing)}")
        if "first_gain" in self.groups and problem.initial_score.objective == 0:
            raise ValueError("first_gain requires a nonzero starting objective")
        return restore

    @staticmethod
    def _money_column(restore, units, limit):
        money = np.array([restore.charges(units, unit_id)["money"] / limit if limit else 0 for unit_id in units.ids])
        ids = [unit_id for unit_id, share in zip(units.ids, money, strict=True) if not np.isfinite(share)]
        if ids:
            raise ValueError(
                f"budget in money {limit!r} is too small: the cost of IDs {ids} divided by it is not a finite number"
            )
        return money

    @staticmethod
    def _geometry(restore, units, habitat, resistance):
        geometry = np.zeros((len(units.ids), 3))
        for row, unit_id in enumerate(units.ids):
            cells, _ = units.footprint(unit_id)
            changed = restore.restored_cells(units, unit_id)
            changed = changed[~habitat[changed]]
            finite = resistance[changed][np.isfinite(resistance[changed])]
            geometry[row] = (len(changed), habitat[cells].mean(), finite.mean() if finite.size else 0)
        return geometry

    def _neighborhoods(self, problem, resistance, cell_count):
        if not self.groups & {"surroundings", "plan_surroundings"}:
            return (), ()
        units = problem.units
        recipe = getattr(problem.evaluator, "recipe", None)
        if not isinstance(recipe, ConnectivityRecipe) or recipe.movement_neighbourhood != 8:
            raise ValueError("surroundings need a connectivity recipe with eight-neighbor movement")
        reach = Kernel(recipe.kernel_distance, recipe.kernel_probability).reach(recipe.min_probability)
        maximum = min(recipe.kernel_distance, reach)
        distances = tuple(maximum * fraction for fraction in (0.25, 0.5, 1.0))
        distance_resistance = problem.landscape.layers["resistance"]
        if self.neighborhood_metric == "grid":
            distance_resistance = np.where(np.isfinite(distance_resistance), 1.0, np.nan)
        graph = grid_graph(distance_resistance)
        index_dtype = np.int32 if cell_count <= np.iinfo(np.int32).max else np.int64
        chunks = [[] for _ in distances]
        starts = [[0] for _ in distances]
        for unit_id in units.ids:
            cells, _ = units.footprint(unit_id)
            seeds = cells[np.isfinite(resistance[cells])]
            distance = (
                dijkstra(graph, directed=False, indices=seeds, limit=maximum, min_only=True)
                if seeds.size
                else np.full(cell_count, np.inf)
            )
            distance[cells] = np.inf  # Around the footprint, excluding itself.
            for radius, parts, pointers in zip(distances, chunks, starts, strict=True):
                near = np.flatnonzero(distance <= radius)
                if near.size:
                    parts.append(near.astype(index_dtype, copy=False))
                pointers.append(pointers[-1] + near.size)
        neighborhoods = []
        shape = (len(units.ids), cell_count)
        for parts, pointers in zip(chunks, starts, strict=True):
            indices = np.concatenate(parts) if parts else np.empty(0, dtype=index_dtype)
            neighborhoods.append(csr_matrix((np.ones(indices.size), indices, pointers), shape=shape))
        return distances, tuple(neighborhoods)

    def _first_gain_column(self, problem, count):
        evaluations = 0
        initial = problem.initial_score
        gain = np.zeros((count, 1))
        if self._first_gains is not None:
            gain[:, 0] = self._first_gains[1]
        else:
            for action in problem.available_actions(initial.plan):
                singleton = problem.score(initial.plan.add(action), previous=initial)
                evaluations += 1
                gain[problem.units.index(action[1]), 0] = (singleton.objective - initial.objective) / initial.objective
        return gain, evaluations

    def __call__(self, problem: Problem, score: Score) -> tuple[np.ndarray, np.ndarray]:
        return self._with_choices(problem, score, None)

    def _with_choices(self, problem, score, available):
        prepared = self.prepare(problem)
        rows = prepared.rows.copy()
        ids = problem.units.ids
        assert ids is not None
        name = next(iter(problem.interventions))
        if available is None:
            available = set(problem.available_actions(score.plan))
        rows[:, 0] = [(name, unit_id) in score.plan.choices for unit_id in ids]
        rows[:, 1] = [(name, unit_id) in available for unit_id in ids]
        if "plan_surroundings" in self.groups:
            restored = (score.state.layers["habitat"] & ~problem.landscape.layers["habitat"]).ravel()
            rows[:, prepared.plan_columns] = np.column_stack([near @ restored for near in prepared.neighborhoods])
        remaining = [
            score.state.balances[name] / limit if limit else 0 for name, limit in sorted(problem.budget.limits.items())
        ]
        return rows, np.asarray([*remaining, rows[:, 0].mean() if ids else 0])
