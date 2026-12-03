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
    """A reusable matrix of path probabilities between a fixed set of cells.

    The dense matrix uses eight bytes per ordered pair of nodes. Rebuild it
    when the nodes, resistance, kernel or cutoff change.

    Parameters
    ----------
    nodes : array_like
        Boolean raster marking cells whose capacities will be scored.
    resistance : array_like
        Positive movement resistance on that grid. A `NaN` marks a barrier
        and cannot be a node.
    kernel : Kernel
        Probability of dispersal as a function of least-cost distance.
    min_probability : float, optional
        Minimum probability retained between nodes. Zero retains all pairs.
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
        """Calculate the connectivity numerator for one set of capacities.

        Parameters
        ----------
        capacity : array_like
            Capacity raster on the original grid, or a vector of capacities
            at nodes in row-major order.

        Returns
        -------
        float
            Sum over ordered node pairs of the product of their capacities and
            path probability, in squared capacity units.
        """
        c = self._vector(capacity)
        return float(c @ self.probability @ c)

    def between(self, capacity_a, capacity_b) -> float:
        """Calculate connectivity between two sets of capacities.

        Parameters
        ----------
        capacity_a : array_like
            Source capacities as a raster or a vector in row-major node order.
        capacity_b : array_like
            Destination capacities as a raster or a vector in the same order.

        Returns
        -------
        float
            Sum over ordered pairs weighted by source capacity, path probability
            and destination capacity.
        """
        return float(self._vector(capacity_a) @ self.probability @ self._vector(capacity_b))


@dataclass(frozen=True, eq=False)
class FixedGraphEvaluator:
    """A pixel-patch scorer for protection on fixed habitat and resistance layers.

    Attributes
    ----------
    recipe : ConnectivityRecipe
        Pixel-patch recipe with eight-neighbour movement and complete links,
        without a minimum patch area, link cost limit or graph threshold.
    capacity_mode : str
        `all_habitat` scores all cell capacities. `protected_habitat` counts
        capacities only in cells that meet the problem's protection threshold.
    _graph : FixedGraph or None
        Internal matrix of path probabilities, held between preparation and closing.
    _landscape : Landscape or None
        Internal reference to the landscape for which the matrix was prepared.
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
        """The recipe settings and capacity mode used to identify reusable scores."""
        return {**self.recipe.to_mapping(), "capacity_mode": self.capacity_mode}

    def prepare(self, problem) -> None:
        """Prepare the path-probability matrix for the problem's landscape.

        Parameters
        ----------
        problem : Problem
            Planning problem using only built-in `Protect` interventions. Calls
            for the same landscape reuse the matrix. Close the scorer before
            preparing a different landscape.
        """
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
        """Score cell capacities with the prepared probability matrix.

        Parameters
        ----------
        state : RenderedState
            State with the prepared habitat, resistance and cell size. An optional
            capacity layer supplies finite nonnegative amounts confined to habitat.
            Otherwise each habitat cell contributes its area before any protection mask.

        Returns
        -------
        Indicators
            PC, EC and the numerator N, with the recipe and cutoff error bounds.
        """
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
        """Release the matrix and its landscape so the scorer can prepare another."""
        object.__setattr__(self, "_graph", None)
        object.__setattr__(self, "_landscape", None)
