"""Store pixel path probabilities once, then score changing habitat capacities."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import dijkstra

from augurl.core.interventions import Protect
from augurl.core.landscape import Landscape
from augurl.evaluate.base import Indicators

from .adapter import check_python_recipe, cutoff_error_bounds
from .landscape import CONNECTIVITY_LAYERS, patch_capacity
from .recipe import ConnectivityRecipe, RecipeSettings
from .reference import DISTANCE_BLOCK_SIZE, Kernel, check_capacity_resistance, grid_graph
from .signals import CONNECTIVITY_SIGNALS


class FixedGraph:
    """Path probabilities between a fixed set of cells, kept so that many capacity vectors can be scored.

    Use it when the landscape does not change between plans (protection changes capacities only).
    Memory is nodes squared times 8 bytes, so this is for graphs of up to a few thousand nodes.
    """

    def __init__(self, nodes, resistance, kernel: Kernel, *, min_probability: float = 0.0):
        nodes = np.asarray(nodes, bool)
        _, res = check_capacity_resistance(nodes.astype(float), resistance)
        self.nodes = nodes
        index = np.flatnonzero(nodes.ravel())
        graph, limit = grid_graph(res), kernel.reach(min_probability)
        self.probability = np.empty((len(index), len(index)))
        step = max(1, DISTANCE_BLOCK_SIZE // max(1, res.size))
        for k in range(0, len(index), step):
            d = dijkstra(graph, directed=False, indices=index[k : k + step], limit=limit)[:, index]
            self.probability[k : k + step] = np.exp(-kernel.alpha * d)

    def _vector(self, capacity):
        c = np.asarray(capacity, float)
        return c[self.nodes] if c.shape == self.nodes.shape else c

    def numerator(self, capacity) -> float:
        """N for one capacity raster (same shape as `nodes`) or one vector in node order."""
        c = self._vector(capacity)
        return float(c @ self.probability @ c)

    def between(self, capacity_a, capacity_b) -> float:
        """Sum over pairs with one end weighted by each vector, e.g. protected against unprotected."""
        return float(self._vector(capacity_a) @ self.probability @ self._vector(capacity_b))


@dataclass(frozen=True, eq=False)
class FixedGraphEvaluator:
    """Connectivity on a prepared landscape with all or protected habitat area.

    Only the built-in Protect intervention is accepted: other effects cannot
    guarantee unchanged habitat and resistance. Protected capacity uses the
    rendered cell-credit mask, not raw designation fractions. Preparing again
    for the same landscape reuses the matrix; close before changing landscapes.
    """

    recipe: ConnectivityRecipe
    capacity_mode: str = "all_habitat"
    _graph: FixedGraph | None = field(default=None, init=False, repr=False)
    _landscape: Landscape | None = field(default=None, init=False, repr=False)
    name = "fixed_graph"
    provides = CONNECTIVITY_SIGNALS
    required_layers = CONNECTIVITY_LAYERS

    def __post_init__(self):
        check_python_recipe(self.recipe, self.name)
        if self.capacity_mode not in ("all_habitat", "protected_habitat"):
            raise ValueError("capacity_mode must be 'all_habitat' or 'protected_habitat'")

    @property
    def settings(self) -> RecipeSettings:
        return {**self.recipe.to_mapping(), "capacity_mode": self.capacity_mode}

    def prepare(self, problem) -> None:
        for name, intervention in problem.interventions.items():
            if type(intervention) is not Protect:
                raise ValueError(
                    f"fixed_graph cannot accept intervention {name!r}: "
                    "unchanged habitat and resistance require the built-in Protect"
                )
        if self._landscape is not None:
            if self._landscape is not problem.landscape:
                raise ValueError("close the fixed_graph evaluator before preparing another landscape")
            return
        landscape = problem.landscape
        graph = FixedGraph(
            landscape.layers["habitat"],
            landscape.layers["resistance"],
            Kernel(self.recipe.kernel_distance, self.recipe.kernel_probability),
            min_probability=self.recipe.min_probability,
        )
        object.__setattr__(self, "_landscape", landscape)
        object.__setattr__(self, "_graph", graph)

    def evaluate(self, state) -> Indicators:
        started = perf_counter()
        landscape = self._landscape
        if self._graph is None:
            raise RuntimeError("prepare the fixed_graph evaluator before evaluation")
        assert landscape is not None
        if (
            state.cell_size != landscape.cell_size
            or not np.array_equal(state.layers["habitat"], landscape.layers["habitat"])
            or not np.array_equal(state.layers["resistance"], landscape.layers["resistance"], equal_nan=True)
        ):
            raise ValueError("fixed_graph requires unchanged habitat, resistance and cell_size")
        capacity = patch_capacity(state)
        if self.capacity_mode == "protected_habitat":
            capacity = capacity * state.protected_cells
        numerator = self._graph.numerator(capacity)
        return Indicators(
            values={"PC": numerator / state.domain_area**2, "EC": math.sqrt(numerator), "N": numerator},
            units={"PC": "1", "EC": "cell_size_unit^2", "N": "cell_size_unit^4"},
            domain_area=state.domain_area,
            route=self.name,
            seconds=perf_counter() - started,
            settings=self.settings,
            recipe=self.recipe.to_mapping(),
            error_bounds=cutoff_error_bounds(capacity, numerator, state.domain_area, self.recipe.min_probability),
        )

    def close(self) -> None:
        object.__setattr__(self, "_graph", None)
        object.__setattr__(self, "_landscape", None)
