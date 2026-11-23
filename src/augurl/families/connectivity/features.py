"""Per-unit and whole-problem observations for restoration."""

from dataclasses import dataclass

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


class RestorationFeatures:
    """Cached restoration observations, callable as ``features(problem, score)``.

    ``groups`` selects any of geometry, surroundings, plan_surroundings,
    first_gain and attributes, in that fixed column order. Plan is always on:
    selected and currently available are the first two columns. The global
    vector is remaining selections / budget, then selected units / all units.
    Zero budget and zero units give zero shares. Availability is the core's.

    Geometry is static: number of initially non-habitat cells with at least
    half coverage, fraction of all footprint cells initially habitat, and mean
    finite starting resistance of the cells newly made habitat (zero if none).
    Surroundings counts initial habitat cells outside the unit's footprint.
    Plan surroundings counts distinct cells newly made habitat by the current
    plan in those same neighborhoods, so overlapping restored cells count once.

    Neighborhoods use least-cost distance from any traversable footprint cell,
    on the starting resistance grid, with the reference evaluator's eight
    neighbors and diagonal factor. The three inclusive radii, in cost units,
    are 1/4, 1/2 and 1 times min(kernel distance, cutoff reach): 25/50/100 for
    the small squirrel recipe and 20/40/80 for compact Zurich (cutoff 0.001).
    The largest never exceeds recipe reach. No map-distance conversion occurs.

    ``neighborhood_metric="grid"`` is an explicit alternative for these feature
    neighborhoods only. It uses unit resistance on every initially finite cell,
    preserving barriers, eight neighbors and the diagonal factor. The same
    numeric radii then mean raster steps, not connectivity cost units. The
    default ``"starting_cost"`` retains the original neighborhood definition;
    neither option changes the landscape or either evaluator's recipe.

    First gain is (singleton objective - initial objective) / initial objective.
    This group requires a nonzero initial objective; initially unavailable
    units have zero gain. Each available singleton is scored once, through Problem,
    with its initial score as predecessor. ``prepare(problem).evaluations``
    exposes this count separately from the problem's existing initial score;
    ``prepare(problem).distances`` exposes the radii. Preparation is cached by
    problem identity, including when problem and callable are sent together
    through Ray's cloudpickle. A new problem is prepared once in its runner.

    Attributes are the caller's named numeric columns, in the supplied order,
    unscaled, with none by default. All other counts and resistances are also
    unscaled. No current indicators or objective enter an observation, so both
    environment scoring schedules produce the same features for the same plan.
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
        self._prepared = []
        self._first_gains = None

    def supply_first_gains(self, problem: Problem, values):
        """Bind caller-computed relative gains, in unit order, to this problem.

        The caller owns their numerical provenance. This callable refuses a
        different problem (even with the same number of units); supplied gains
        replace singleton scoring, never supplement it.
        """
        if self._prepared or self._first_gains is not None:
            raise ValueError("first gains must be supplied once before preparation")
        gains = np.asarray(values, dtype=float)
        assert problem.units.ids is not None
        if gains.shape != (len(problem.units.ids),) or not np.isfinite(gains).all():
            raise ValueError("first gains must have one finite value per unit")
        self._first_gains = (problem, gains.copy())

    def prepare(self, problem: Problem) -> _PreparedRestoration:
        """Retain static work once per problem; return its data and evaluation count."""
        if self._first_gains is not None and self._first_gains[0] is not problem:
            raise ValueError("first gains belong to another problem")
        for known, prepared in self._prepared:
            if known is problem:
                return prepared
        if (
            len(problem.interventions) != 1
            or not isinstance(restore := next(iter(problem.interventions.values())), Restore)
            or set(problem.budget.limits) != {"selections"}
            or restore.costs != {"selections": 1}
        ):
            raise ValueError("restoration features need one restore and a budget in selections")
        missing = set(self.attributes) - set(problem.units.attributes)
        if "attributes" in self.groups and missing:
            raise ValueError(f"unknown unit attributes: {sorted(missing)}")
        if "first_gain" in self.groups and problem.initial_score.objective == 0:
            raise ValueError("first_gain requires a nonzero starting objective")
        landscape, units = problem.landscape, problem.units
        habitat = landscape.layers["habitat"].ravel()
        resistance = landscape.layers["resistance"].ravel()
        assert units.ids is not None
        count = len(units.ids)
        columns = [np.zeros((count, 2))]
        if "geometry" in self.groups:
            geometry = np.zeros((count, 3))
            for row, unit_id in enumerate(units.ids):
                cells, _ = units.footprint(unit_id)
                changed = restore.restored_cells(units, unit_id)
                changed = changed[~habitat[changed]]
                finite = resistance[changed][np.isfinite(resistance[changed])]
                geometry[row] = (len(changed), habitat[cells].mean(), finite.mean() if finite.size else 0)
            columns.append(geometry)
        distances, neighborhoods = (), ()
        if self.groups & {"surroundings", "plan_surroundings"}:
            recipe = getattr(problem.evaluator, "recipe", None)
            if not isinstance(recipe, ConnectivityRecipe) or recipe.movement_neighbourhood != 8:
                raise ValueError("surroundings need a connectivity recipe with eight-neighbor movement")
            reach = Kernel(recipe.kernel_distance, recipe.kernel_probability).reach(recipe.min_probability)
            maximum = min(recipe.kernel_distance, reach)
            distances = tuple(maximum * fraction for fraction in (0.25, 0.5, 1.0))
            distance_resistance = landscape.layers["resistance"]
            if self.neighborhood_metric == "grid":
                distance_resistance = np.where(np.isfinite(distance_resistance), 1.0, np.nan)
            graph = grid_graph(distance_resistance)
            indices, starts = [[], [], []], [[0], [0], [0]]
            for unit_id in units.ids:
                cells, _ = units.footprint(unit_id)
                seeds = cells[np.isfinite(resistance[cells])]
                distance = (
                    dijkstra(graph, directed=False, indices=seeds, limit=maximum, min_only=True)
                    if seeds.size
                    else np.full(habitat.size, np.inf)
                )
                distance[cells] = np.inf  # Around the footprint, excluding itself.
                for index, radius in enumerate(distances):
                    near = np.flatnonzero(distance <= radius)
                    indices[index].extend(near)
                    starts[index].append(len(indices[index]))
            neighborhoods = tuple(
                csr_matrix((np.ones(len(index)), index, start), shape=(count, habitat.size))
                for index, start in zip(indices, starts, strict=True)
            )
        if "surroundings" in self.groups:
            columns.append(np.column_stack([near @ habitat for near in neighborhoods]))
        width = sum(column.shape[1] for column in columns)
        plan_columns = slice(width, width)
        if "plan_surroundings" in self.groups:
            plan_columns = slice(width, width + 3)
            columns.append(np.zeros((count, 3)))
        evaluations = 0
        if "first_gain" in self.groups:
            initial = problem.initial_score
            gain = np.zeros((count, 1))
            if self._first_gains is not None:
                gain[:, 0] = self._first_gains[1]
            else:
                for action in problem.available_actions(initial.plan):
                    singleton = problem.score(initial.plan.add(action), previous=initial)
                    evaluations += 1
                    gain[units.index(action[1]), 0] = (singleton.objective - initial.objective) / initial.objective
            columns.append(gain)
        if "attributes" in self.groups:
            columns.extend(np.asarray(units.attributes[name], dtype=float)[:, None] for name in self.attributes)
        prepared = _PreparedRestoration(np.column_stack(columns), neighborhoods, plan_columns, distances, evaluations)
        self._prepared.append((problem, prepared))
        return prepared

    def __call__(self, problem: Problem, score: Score) -> tuple[np.ndarray, np.ndarray]:
        prepared = self.prepare(problem)
        rows = prepared.rows.copy()
        ids = problem.units.ids
        assert ids is not None
        name = next(iter(problem.interventions))
        available = set(problem.available_actions(score.plan))
        rows[:, 0] = [(name, unit_id) in score.plan.choices for unit_id in ids]
        rows[:, 1] = [(name, unit_id) in available for unit_id in ids]
        if "plan_surroundings" in self.groups:
            restored = (score.state.layers["habitat"] & ~problem.landscape.layers["habitat"]).ravel()
            rows[:, prepared.plan_columns] = np.column_stack([near @ restored for near in prepared.neighborhoods])
        budget = problem.budget.limits["selections"]
        glob = np.asarray(
            [score.state.balances["selections"] / budget if budget else 0, rows[:, 0].mean() if ids else 0]
        )
        return rows, glob
