"""The common evaluator interface around the unchanged Python calculation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from scipy.sparse.csgraph import dijkstra

from augurl.core.interventions import Protect
from augurl.evaluate.base import Indicators, validate_indicators

from .landscape import CONNECTIVITY_LAYERS, Restore, cell_capacity
from .recipe import ConnectivityRecipe, RecipeSettings, training_recipe
from .reference import (
    Kernel,
    change_window,
    check_capacity_resistance,
    connectivity,
    connectivity_change_in_window,
    grid_graph,
    reach_in_cells,
)
from .signals import CONNECTIVITY_SIGNALS

if TYPE_CHECKING:
    from augurl.core.render import RenderedState


def check_python_recipe(recipe: ConnectivityRecipe | None, route: str) -> None:
    """Both Python routes use the same pixel distances and support the same recipes."""
    if not isinstance(recipe, ConnectivityRecipe):
        raise ValueError("recipe must be a ConnectivityRecipe")
    for name, expected in (
        ("patches", "pixel"),
        ("minarea", None),
        ("movement_neighbourhood", 8),
        ("link_set", "complete"),
        ("max_cost", None),
        ("graph_threshold", None),
    ):
        if getattr(recipe, name) != expected:
            raise ValueError(f"{route} evaluator cannot honour {name}={getattr(recipe, name)!r}")


def cutoff_error_bounds(capacity, numerator, domain_area, min_probability):
    """Convert the omitted-pair bound on N into bounds in each indicator's units."""
    bound = min_probability * float(capacity.sum(dtype=np.float64)) ** 2
    # Rationalize sqrt(N + bound) - sqrt(N) to retain small nonzero bounds.
    ec_bound = bound / (math.sqrt(numerator + bound) + math.sqrt(numerator)) if bound else 0.0
    return {"N": bound, "PC": bound / domain_area**2, "EC": ec_bound}


@dataclass(frozen=True, init=False)
class ReferenceEvaluator:
    """Pixel scoring from a recipe, also accepting the original kernel constructor.

    Saving paths and internal travel do not change single-cell patch scores,
    and either patch neighbourhood leaves them unchanged. The nodata code is a
    file encoding; array barriers already arrive as NaN resistance.
    """

    recipe: ConnectivityRecipe
    name = "reference"
    provides = CONNECTIVITY_SIGNALS
    required_layers: ClassVar[tuple[str, ...]] = CONNECTIVITY_LAYERS

    def __init__(
        self,
        recipe: ConnectivityRecipe | Kernel | None = None,
        min_probability: float | None = None,
        *,
        kernel: Kernel | None = None,
    ):
        # Keep the existing corridor callers usable outside this slice's boundary.
        if kernel is not None:
            if recipe is not None:
                raise ValueError("recipe and kernel cannot both be supplied")
            recipe = kernel
        if isinstance(recipe, Kernel):
            recipe = training_recipe(
                recipe.d, recipe.p, min_probability=0.0 if min_probability is None else min_probability
            )
        elif min_probability is not None:
            raise ValueError("min_probability must be set in the recipe")
        check_python_recipe(recipe, self.name)
        object.__setattr__(self, "recipe", recipe)

    @property
    def kernel(self) -> Kernel:
        return Kernel(self.recipe.kernel_distance, self.recipe.kernel_probability)

    @property
    def min_probability(self) -> float:
        return self.recipe.min_probability

    def prepare(self, problem) -> None:
        """No tool or precomputation is needed for this in-process evaluator."""

    @property
    def settings(self) -> RecipeSettings:
        return self.recipe.to_mapping()

    def evaluate(self, state: RenderedState) -> Indicators:
        capacity = cell_capacity(state)
        measured = connectivity(
            capacity, state.layers["resistance"], state.cell_size, self.kernel, min_probability=self.min_probability
        )
        return self._indicators(
            capacity,
            {"PC": measured.pc, "EC": measured.ec, "N": measured.numerator},
            measured.domain_area,
            measured.seconds,
            self.name,
        )

    def evaluate_addition(self, before: RenderedState, previous: Indicators, after: RenderedState) -> Indicators:
        """Choose a local delta or full score before either connectivity sum.

        Local work searches once per affected source in each landscape. When
        that source count reaches the full new landscape's count, prefer one
        full evaluation. A reach spanning the grid also takes the full route.
        """
        started = perf_counter()
        validate_indicators(previous, self.provides)
        if previous.recipe != self.recipe.to_mapping():
            raise ValueError("previous result must use the same recipe")
        if (
            before.shape != after.shape
            or before.cell_size != after.cell_size
            or not math.isclose(previous.domain_area, before.domain_area, rel_tol=1e-12, abs_tol=0.0)
        ):
            raise ValueError("previous result and states must share one grid and domain area")
        cap_b, res_b = check_capacity_resistance(cell_capacity(before), before.layers["resistance"])
        cap_a, res_a = check_capacity_resistance(cell_capacity(after), after.layers["resistance"])
        if not (cap_a > 0).any():
            return self.evaluate(after)
        reach = self.kernel.reach(self.min_probability)
        cells = reach_in_cells(reach, res_b, res_a)
        if cells >= max(cap_a.shape):
            return self.evaluate(after)
        changed = (cap_b != cap_a) | ~((res_b == res_a) | (np.isnan(res_b) & np.isnan(res_a)))
        change = 0.0
        if changed.any():
            window = change_window(changed, res_b, res_a, reach, cells)
            win, near = window
            local_sources = np.count_nonzero(near & (cap_b[win] > 0)) + np.count_nonzero(near & (cap_a[win] > 0))
            if local_sources >= np.count_nonzero(cap_a):
                return self.evaluate(after)
            change = connectivity_change_in_window(
                cap_b, res_b, cap_a, res_a, self.kernel, min_probability=self.min_probability, window=window
            )
        numerator = previous.values["N"] + change
        return self._indicators(
            cap_a,
            {"PC": numerator / after.domain_area**2, "EC": math.sqrt(numerator), "N": numerator},
            after.domain_area,
            perf_counter() - started,
            "reference-local",
        )

    def affected_actions(self, problem, chosen, remaining):
        """Conservatively locate gains that a choice can change, within twice reach.

        A changed cutoff pair has an endpoint within reach of changed cells.
        Two choices can interact only if these neighbourhoods overlap, so their
        changed cells must be within twice reach. Distances use the cellwise
        minimum of original and every eligible restoration resistance, including
        opened barriers: every edge is no more costly than in any feasible plan.
        This remains conservative when stepping stones shorten paths, or when
        restoring an originally cheaper cell raises its resistance. Without a
        cutoff, or for nonlinear objectives such as EC, every gain is refreshed.
        Float rounding of account balances, or cancellation between objective
        terms, can change distant computed gains; account or multi-term objectives
        therefore refresh every gain to preserve greedy's comparisons.
        The objective supplies the terms of its exact weighted sum, if any.
        """
        terms = problem.objective.linear_terms
        if (
            not self.min_probability
            or not terms
            or len(terms) != 1
            or terms[0].source != "indicator"
            or terms[0].name not in ("PC", "N")
            or any(type(effect) not in (Restore, Protect) for effect in problem.interventions.values())
        ):
            return tuple(remaining)
        restore = problem.interventions.get("restore")
        if chosen[0] != "restore" or restore is None:
            return ()
        seeds = restore.restored_cells(problem.units, chosen[1])
        if not len(seeds):
            return ()
        lower = problem.landscape.layers["resistance"].copy()
        for unit_id in restore.eligible:
            cells = restore.restored_cells(problem.units, unit_id)
            lower.flat[cells] = np.fmin(lower.flat[cells], restore.habitat_resistance)
        limit = 2 * self.kernel.reach(self.min_probability)
        radius = reach_in_cells(limit, lower)
        height, width = lower.shape
        rows, cols = np.divmod(seeds, width)
        r0, r1 = max(0, int(rows.min()) - radius), min(height, int(rows.max()) + radius + 1)
        c0, c1 = max(0, int(cols.min()) - radius), min(width, int(cols.max()) + radius + 1)
        window = lower[r0:r1, c0:c1]
        local_seeds = (rows - r0) * (c1 - c0) + cols - c0
        distances = dijkstra(
            grid_graph(window), directed=False, indices=local_seeds, limit=np.nextafter(limit, math.inf), min_only=True
        )
        affected = []
        for action in remaining:
            if action[0] != "restore":
                continue
            cells = restore.restored_cells(problem.units, action[1])
            rows, cols = np.divmod(cells, width)
            inside = (rows >= r0) & (rows < r1) & (cols >= c0) & (cols < c1)
            local = (rows[inside] - r0) * (c1 - c0) + cols[inside] - c0
            if np.isfinite(distances[local]).any():
                affected.append(action)
        return tuple(affected)

    def _indicators(self, capacity, values, domain_area, seconds, route):
        return Indicators(
            values=values,
            units={"PC": "1", "EC": "cell_size_unit^2", "N": "cell_size_unit^4"},
            domain_area=domain_area,
            route=route,
            seconds=seconds,
            settings={
                "kernel_distance": self.kernel.d,
                "kernel_probability": self.kernel.p,
                "min_probability": self.min_probability,
            },
            recipe=self.recipe.to_mapping(),
            error_bounds=cutoff_error_bounds(capacity, values["N"], domain_area, self.min_probability),
        )

    def close(self) -> None:
        """No resources are retained between evaluations."""
