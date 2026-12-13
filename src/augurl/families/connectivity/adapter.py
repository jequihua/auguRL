"""The common evaluator interface around the Python connectivity calculation."""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field, replace
from functools import partial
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
    block_inputs,
    block_patches,
    block_terms,
    check_capacity_resistance,
    connectivity,
    grid_graph,
    influence_limit,
    pixel_terms,
    reach_in_cells,
    updated_block_terms,
    updated_pixel_terms,
)
from .signals import CONNECTIVITY_SIGNALS

if TYPE_CHECKING:
    from augurl.core.render import RenderedState


def check_python_recipe(recipe: ConnectivityRecipe | None, route: str, *, allow_blocks: bool = False) -> None:
    """Require settings the selected Python calculation can honour."""
    if not isinstance(recipe, ConnectivityRecipe):
        raise ValueError("recipe must be a ConnectivityRecipe")
    patch_settings = (
        (("patch_neighbourhood", 8), ("save_paths", False), ("within_patch_travel", False))
        if recipe.patches == "block" and allow_blocks
        else (("patches", "pixel"), ("minarea", None))
    )
    for name, expected in (
        *patch_settings,
        ("movement_neighbourhood", 8),
        ("link_set", "complete"),
        ("max_cost", None),
        ("graph_threshold", None),
    ):
        if getattr(recipe, name) != expected:
            raise ValueError(f"{route} evaluator cannot honour {name}={getattr(recipe, name)!r}")


def cutoff_error_bounds(capacity, numerator, domain_area, min_probability):
    """Convert the omitted-pair bound on N into bounds in each indicator's units."""
    bound = min_probability * float(capacity.sum(dtype=np.float64)) ** 2 if min_probability else 0.0
    # Rationalize sqrt(N + bound) - sqrt(N) to retain small nonzero bounds.
    ec_bound = bound / (math.sqrt(numerator + bound) + math.sqrt(numerator)) if bound else 0.0
    return {"N": bound, "PC": bound / domain_area**2, "EC": ec_bound}


def _values_from_numerator(numerator, domain_area):
    return {"PC": numerator / domain_area**2, "EC": math.sqrt(numerator), "N": numerator}


def _inputs_digest(state):
    """Identify what a score reads from a state: its cell size, capacity, resistance and habitat."""
    digest = hashlib.sha256(repr(float(state.cell_size)).encode())
    for layer in (cell_capacity(state), state.layers["resistance"], state.layers["habitat"]):
        array = np.ascontiguousarray(layer)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


_READING_FIELDS = ("values", "units", "domain_area", "route", "settings", "recipe", "error_bounds")


def _warn_recompute(reason):
    logging.getLogger(__name__).warning("Recomputing the empty-plan score (%s).", reason)


@dataclass(frozen=True)
class _BlockIndicators(Indicators):
    """Native cutoff reading with immutable row contributions in positive-capacity cell order."""

    _source_terms: bytes = field(kw_only=True, repr=False, compare=False)


@dataclass(frozen=True, init=False)
class ReferenceEvaluator:
    """An in-process connectivity scorer for pixel and block patches.

    Parameters
    ----------
    recipe : ConnectivityRecipe or Kernel, optional
        Recipe with complete links, eight-neighbour movement and no link cost
        limit or graph threshold. A kernel alone selects pixel patches. Supply
        this argument or `kernel`.
    min_probability : float, optional
        Probability cutoff when supplying a kernel. It defaults to zero.
        When supplying a recipe, set the cutoff in the recipe itself.
    kernel : Kernel, optional
        Alternative keyword for supplying the kernel in place of `recipe`.

    Attributes
    ----------
    recipe : ConnectivityRecipe
        Validated scoring recipe, including the cutoff. Block patches use
        eight-neighbour adjacency with no saved paths or internal path costs.
    """

    recipe: ConnectivityRecipe
    _known: ClassVar[tuple[str, Indicators, bool] | None] = None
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
        # Keep the keyword `kernel` working for existing callers.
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
        check_python_recipe(recipe, self.name, allow_blocks=True)
        object.__setattr__(self, "recipe", recipe)

    @property
    def kernel(self) -> Kernel:
        """The exponential dispersal kernel derived from the recipe."""
        return Kernel(self.recipe.kernel_distance, self.recipe.kernel_probability)

    @property
    def min_probability(self) -> float:
        """The smallest dispersal probability retained in the score."""
        return self.recipe.min_probability

    def prepare(self, problem) -> None:
        """Accept the problem without allocating any scoring resources.

        Parameters
        ----------
        problem : Problem
            Problem that will supply the rendered states for scoring.
        """

    @property
    def settings(self) -> RecipeSettings:
        """The recipe as a mapping of settings for identifying reusable scores."""
        return self.recipe.to_mapping()

    def evaluate(self, state: RenderedState) -> Indicators:
        """Measure connectivity on one rendered landscape.

        Parameters
        ----------
        state : RenderedState
            Landscape supplying habitat, resistance and cell size. A capacity
            layer supplies amounts per cell when present. Otherwise each habitat
            cell contributes its area.

        Returns
        -------
        Indicators
            PC, EC and the numerator N, with the recipe and cutoff error bounds.
        """
        if self._known is not None:
            started = perf_counter()
            reading = self._saved_reading(state)
            if reading is not None:
                return replace(reading, seconds=perf_counter() - started)
        capacity = cell_capacity(state)
        if self.recipe.block_size is not None and self.min_probability:
            started = perf_counter()
            cap, res = check_capacity_resistance(capacity, state.layers["resistance"])
            cap, patches = block_inputs(
                cap, res, state.layers["habitat"], self.recipe.block_size, state.cell_size, self.recipe.minarea
            )
            terms = block_terms(cap, res, patches, self.kernel, self.kernel.reach(self.min_probability))
            area = cap.size * state.cell_size**2
            return self._indicators(
                cap,
                _values_from_numerator(float(terms.sum()), area),
                area,
                perf_counter() - started,
                self.name,
                terms,
            )
        if self.recipe.block_size is None and self.min_probability:
            started = perf_counter()
            cap, res = check_capacity_resistance(capacity, state.layers["resistance"])
            terms = pixel_terms(cap, res, self.kernel.alpha, self.kernel.reach(self.min_probability))
            area = state.domain_area
            return self._indicators(
                cap,
                _values_from_numerator(math.fsum(terms), area),
                area,
                perf_counter() - started,
                self.name,
                terms,
            )
        measured = connectivity(
            capacity,
            state.layers["resistance"],
            state.cell_size,
            self.kernel,
            min_probability=self.min_probability,
            block_size=self.recipe.block_size,
            minarea=self.recipe.minarea,
            habitat=state.layers["habitat"] if self.recipe.block_size is not None else None,
        )
        return self._indicators(
            capacity,
            {"PC": measured.pc, "EC": measured.ec, "N": measured.numerator},
            measured.domain_area,
            measured.seconds,
            self.name,
        )

    def evaluate_addition(self, before: RenderedState, previous: Indicators, after: RenderedState) -> Indicators:
        """Score an updated state using its predecessor's reading when possible.

        Parameters
        ----------
        before : RenderedState
            State measured to obtain `previous`.
        previous : Indicators
            Reading for `before` under this scorer's recipe. With a cutoff, a reading without
            the stored per-source contributions requires a full score.
        after : RenderedState
            Updated state on the same grid with the same cell size.

        Returns
        -------
        Indicators
            Connectivity signals for `after`, from either a full calculation
            or a local update under the same recipe.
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
        block_size = self.recipe.block_size
        cap_b, res_b = check_capacity_resistance(cell_capacity(before), before.layers["resistance"])
        cap_a, res_a = check_capacity_resistance(cell_capacity(after), after.layers["resistance"])
        reach = self.kernel.reach(self.min_probability)
        terms = None
        if block_size is not None:
            if not isinstance(previous, _BlockIndicators):
                return self.evaluate(after)
            cap_b, patches_b = block_inputs(
                cap_b, res_b, before.layers["habitat"], block_size, before.cell_size, self.recipe.minarea
            )
            cap_a, patches_a = block_inputs(
                cap_a, res_a, after.layers["habitat"], block_size, after.cell_size, self.recipe.minarea
            )
            terms = updated_block_terms(
                cap_b,
                res_b,
                patches_b,
                cap_a,
                res_a,
                patches_a,
                self.kernel,
                reach,
                previous._source_terms,
            )
            if terms is None:
                return self.evaluate(after)
            numerator = float(terms.sum())
            # Match the order of operations in a full block score, including its rounding.
            area = cap_a.size * after.cell_size**2
        elif isinstance(previous, _BlockIndicators) and self.min_probability:
            terms = updated_pixel_terms(cap_b, res_b, cap_a, res_a, self.kernel.alpha, reach, previous._source_terms)
            numerator = math.fsum(terms)
            area = after.domain_area
        else:
            return self.evaluate(after)
        return self._indicators(
            cap_a,
            _values_from_numerator(numerator, area),
            area,
            perf_counter() - started,
            "reference-local",
            terms,
        )

    def affected_actions(self, problem, chosen, remaining):
        """Identify choices whose marginal gain may change after one selection.

        Parameters
        ----------
        problem : Problem
            Problem whose objective, interventions and landscape determine which
            gains can be reused. A local search requires a positive cutoff, one
            linear term in PC or N, no minimum patch area and built-in effects.
        chosen : tuple[str, int]
            Intervention name and unit ID of the choice just made.
        remaining : Iterable[tuple[str, int]]
            Choices whose gains the caller may need to measure again.

        Returns
        -------
        tuple
            Choices to remeasure in their input order. Under the local rule,
            restoring a cell can affect restoration gains within twice the
            cutoff reach on a grid of least possible resistances. Restorable
            habitat is included when calculating free travel within block
            patches. Outside the local rule, every remaining choice is returned.
        """
        terms = problem.objective.linear_terms
        if (
            not self.min_probability
            or self.recipe.minarea is not None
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
        block_size = self.recipe.block_size
        habitat = problem.landscape.layers["habitat"].copy() if block_size is not None else None
        for unit_id in restore.eligible:
            cells = restore.restored_cells(problem.units, unit_id)
            lower.flat[cells] = np.fmin(lower.flat[cells], restore.habitat_resistance)
            if habitat is not None:
                habitat.flat[cells] = True
        limit = 2 * self.kernel.reach(self.min_probability)
        patches = block_patches(habitat, block_size) if block_size is not None else None
        radius = reach_in_cells(limit, lower) if patches is None else max(lower.shape)
        height, width = lower.shape
        rows, cols = np.divmod(seeds, width)
        r0, r1 = max(0, int(rows.min()) - radius), min(height, int(rows.max()) + radius + 1)
        c0, c1 = max(0, int(cols.min()) - radius), min(width, int(cols.max()) + radius + 1)
        win = (slice(r0, r1), slice(c0, c1))
        local_seeds = (rows - r0) * (c1 - c0) + cols - c0
        distances = dijkstra(
            grid_graph(lower[win], None if patches is None else patches[win]),
            directed=False,
            indices=local_seeds,
            limit=influence_limit(limit, lower.size),
            min_only=True,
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

    def _reading_record(self, state, reading):
        """A plain record of `reading` of `state`, and its row terms or None, for `_remember` elsewhere."""
        record = {name: getattr(reading, name) for name in _READING_FIELDS}
        record = {name: dict(value) if hasattr(value, "keys") else value for name, value in record.items()}
        record.update(scorer=dict(self.settings), digest=_inputs_digest(state))
        terms = getattr(reading, "_source_terms", None)
        return record, None if terms is None else np.frombuffer(terms, dtype=np.float64)

    def _remember(self, record, terms):
        """Answer `evaluate` from `record`, made by `_reading_record`, for a state with the record's digest."""
        fields = {name: record[name] for name in _READING_FIELDS}
        if terms is None:
            reading = Indicators(**fields, seconds=0.0)
        else:
            source_terms = np.ascontiguousarray(terms, dtype=np.float64).tobytes()
            reading = _BlockIndicators(**fields, seconds=0.0, _source_terms=source_terms)
        validate_indicators(reading, self.provides)
        object.__setattr__(self, "_known", (record["digest"], reading, False))

    def _saved_reading(self, state):
        """Check the empty plan once. Later calls may be evaluating a different plan."""
        assert self._known is not None
        digest, reading, checked = self._known
        matches = digest == _inputs_digest(state)
        if checked:
            return reading if matches else None
        if not matches:
            reason = "landscape digest changed"
        elif isinstance(reading, _BlockIndicators) and not self._terms_match(state, reading):
            reason = "missing or invalid terms"
        else:
            object.__setattr__(self, "_known", (digest, reading, True))
            return reading
        object.__setattr__(self, "_known", None)
        _warn_recompute(reason)
        return None

    def _terms_match(self, state, reading):
        """A local update expects one term per retained source and the full score's numerator."""
        capacity = cell_capacity(state)
        if self.recipe.minarea is not None:
            capacity, _ = block_inputs(
                capacity,
                state.layers["resistance"],
                state.layers["habitat"],
                self.recipe.block_size,
                state.cell_size,
                self.recipe.minarea,
            )
        terms = np.frombuffer(reading._source_terms, dtype=np.float64)
        if terms.size != np.count_nonzero(capacity):
            return False
        try:
            with np.errstate(over="raise"):
                total = math.fsum(terms) if self.recipe.block_size is None else float(terms.sum())
        except (OverflowError, FloatingPointError):
            return False
        return total == reading.values["N"]

    def _indicators(self, capacity, values, domain_area, seconds, route, terms=None):
        reading = Indicators if terms is None else partial(_BlockIndicators, _source_terms=terms.tobytes())
        return reading(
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
        """Finish using the scorer, which holds no external resources."""
