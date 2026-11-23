"""Habitat connectivity (PC and EC) with one graph node per habitat cell, in plain numpy and scipy.

What it computes
    N  = sum over all ordered pairs of cells (i, j), i == j included, of
         capacity[i] * capacity[j] * exp(-alpha * d(i, j))
    PC = N / A**2      A = area of the full raster rectangle
    EC = sqrt(N)

    d(i, j) is the least-cost distance on the raster. A step to one of the 8 neighbours costs
    (1 or 1.4142136 for a diagonal) times the mean resistance of the two cells. A cell whose
    resistance is NaN cannot be entered. These are the rules of Graphab 2.8.8 for single-cell
    patches with a complete link set; the tests compare the results with stored Graphab output.

Two entry points
    connectivity(...)         score one landscape
    connectivity_change(...)  change in N between two landscapes, searching only around what changed

FixedGraph, for many capacity vectors on one landscape, lives in fixed_graph.py.

Cutoff
    With min_probability > 0, pairs whose probability exp(-alpha * d) is below it count as zero.
    N is then too low by at most min_probability * (total capacity)**2, and large rasters become
    affordable because every search stays local. With min_probability = 0 the result is exact.

Inputs are plain arrays of one shape: capacity (>= 0, e.g. habitat area per cell in m2, 0 where there
is no habitat) and resistance (> 0, NaN for barriers). Nothing here knows about files, plans or learning.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .recipe import RecipeSettings, training_recipe

DIAGONAL = 1.4142136  # Graphab's diagonal step factor (not the exact square root of 2)
DISTANCE_BLOCK_SIZE = 20_000_000
"""Maximum distances held per search block (sources x cells), about 160 MB."""


@dataclass(frozen=True)
class Kernel:
    """Dispersal kernel: probability p at cost distance d, exponential in between (Graphab's `d=` and `p=`)."""

    d: float
    p: float

    def __post_init__(self):
        if not (self.d > 0 and 0 < self.p < 1):
            raise ValueError("kernel needs d > 0 and 0 < p < 1")

    @property
    def alpha(self) -> float:
        return -math.log(self.p) / self.d

    def reach(self, min_probability: float) -> float:
        """Cost distance beyond which the probability falls below min_probability (infinite if 0)."""
        if not 0 <= min_probability < 1:
            raise ValueError("min_probability must be in [0, 1)")
        return math.inf if min_probability == 0 else -math.log(min_probability) / self.alpha


@dataclass(frozen=True)
class Connectivity:
    numerator: float  # N
    domain_area: float  # A, in the square of the cell-size unit
    nodes: int  # cells with capacity > 0
    max_underestimate: float  # bound on what the cutoff removed from N; 0 when exact
    seconds: float
    recipe: RecipeSettings

    @property
    def pc(self) -> float:
        return self.numerator / self.domain_area**2

    @property
    def ec(self) -> float:
        return math.sqrt(self.numerator)


# --------------------------------------------------------------------------------------- public
def connectivity(
    capacity, resistance, cell_size: float, kernel: Kernel, *, min_probability: float = 0.0, tile: int = 32
) -> Connectivity:
    """PC and EC of one landscape. `tile` only affects speed (size of the blocks searched together)."""
    t0 = time.perf_counter()
    recipe = training_recipe(kernel.d, kernel.p, min_probability=min_probability)
    cap, res = check_capacity_resistance(capacity, resistance)
    n = _numerator(cap, res, kernel, min_probability, tile)
    total = float(cap.sum())
    return Connectivity(
        numerator=n,
        domain_area=cap.size * cell_size**2,
        nodes=int((cap > 0).sum()),
        max_underestimate=min_probability * total**2,
        seconds=time.perf_counter() - t0,
        recipe=recipe.to_mapping(),
    )


def connectivity_change(
    capacity_before,
    resistance_before,
    capacity_after,
    resistance_after,
    kernel: Kernel,
    *,
    min_probability: float = 0.0,
    tile: int = 32,
) -> float:
    """N(after) - N(before).

    With a cutoff, only cells within reach of a changed cell are searched, in both landscapes, so the
    cost depends on the size of the change and the reach of the kernel, not on the size of the raster.
    The value equals the difference of two full evaluations under the same cutoff.
    """
    cap_b, res_b = check_capacity_resistance(capacity_before, resistance_before)
    cap_a, res_a = check_capacity_resistance(capacity_after, resistance_after)
    if cap_b.shape != cap_a.shape:
        raise ValueError("before and after must have the same shape")
    changed = (cap_b != cap_a) | ~((res_b == res_a) | (np.isnan(res_b) & np.isnan(res_a)))
    if not changed.any():
        return 0.0
    reach = kernel.reach(min_probability)
    cells = reach_in_cells(reach, res_b, res_a)
    h, w = cap_b.shape
    if cells >= max(h, w):  # nothing local about it: two full evaluations
        return _numerator(cap_a, res_a, kernel, min_probability, tile) - _numerator(
            cap_b, res_b, kernel, min_probability, tile
        )
    window = change_window(changed, res_b, res_a, reach, cells)
    return connectivity_change_in_window(
        cap_b, res_b, cap_a, res_a, kernel, min_probability=min_probability, window=window
    )


def connectivity_change_in_window(
    cap_b, res_b, cap_a, res_a, kernel: Kernel, *, min_probability: float, window
) -> float:
    """N(after) - N(before) using an already checked pair and affected window.

    Callers must validate both capacity/resistance pairs with
    ``check_capacity_resistance``, require the same shape, validate the cutoff
    with ``kernel.reach``, and supply the ``change_window`` result for these
    arrays and the same kernel cutoff.
    This numerical step neither repeats input checks nor searches the window.
    """
    win, near = window
    reach = math.inf if min_probability == 0 else -math.log(min_probability) / kernel.alpha
    after = np.where(near, cap_a[win], 0.0)
    before = np.where(near, cap_b[win], 0.0)
    return _pair_sum(res_a[win], after, after, kernel.alpha, reach) - _pair_sum(
        res_b[win], before, before, kernel.alpha, reach
    )


def change_window(changed, res_b, res_a, reach, cells):
    """Locate affected sources without performing either connectivity sum."""
    h, w = changed.shape
    rows, cols = np.nonzero(changed)
    # A pair can only change if both cells are within reach of a changed cell, and a path that short
    # stays within reach of its ends: a window of twice the reach around the change holds everything.
    win = (
        slice(max(0, rows.min() - 2 * cells), min(h, rows.max() + 2 * cells + 1)),
        slice(max(0, cols.min() - 2 * cells), min(w, cols.max() + 2 * cells + 1)),
    )
    seeds = np.flatnonzero(changed[win].ravel())
    near = np.zeros(changed[win].size, bool)
    for res in (res_b[win], res_a[win]):
        near |= np.isfinite(dijkstra(grid_graph(res), directed=False, indices=seeds, limit=reach, min_only=True))
    return win, near.reshape(changed[win].shape)


# --------------------------------------------------------------------------------------- internals
def check_capacity_resistance(capacity, resistance):
    """Validate one capacity/resistance pair and return two float arrays."""
    cap, res = np.asarray(capacity, float), np.asarray(resistance, float)
    if cap.ndim != 2 or cap.shape != res.shape:
        raise ValueError("capacity and resistance must be two-dimensional arrays of one shape")
    if not np.isfinite(cap).all() or (cap < 0).any():
        raise ValueError("capacity must be finite and not negative")
    if (res[np.isfinite(res)] <= 0).any() or np.isinf(res).any():
        raise ValueError("resistance must be positive; use NaN for cells that cannot be entered")
    if np.isnan(res[cap > 0]).any():
        raise ValueError("a cell with capacity lies on a barrier (NaN resistance)")
    return cap, res


def grid_graph(res):
    """8-neighbour grid as a sparse matrix; each undirected edge is stored once."""
    h, w = res.shape
    index = np.arange(h * w).reshape(h, w)
    rows, cols, costs = [], [], []
    for a, b, factor in (
        ((slice(None), slice(0, w - 1)), (slice(None), slice(1, w)), 1.0),  # east
        ((slice(0, h - 1), slice(None)), (slice(1, h), slice(None)), 1.0),  # south
        ((slice(0, h - 1), slice(0, w - 1)), (slice(1, h), slice(1, w)), DIAGONAL),  # south-east
        ((slice(0, h - 1), slice(1, w)), (slice(1, h), slice(0, w - 1)), DIAGONAL),
    ):  # south-west
        ok = np.isfinite(res[a]) & np.isfinite(res[b])
        rows.append(index[a][ok])
        cols.append(index[b][ok])
        costs.append(factor * 0.5 * (res[a][ok] + res[b][ok]))
    return coo_matrix(
        (np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w, h * w)
    ).tocsr()


def _pair_sum(res, cap_sources, cap_targets, alpha, limit):
    """sum_i cap_sources[i] * sum_j cap_targets[j] * exp(-alpha * d(i, j)) within one window."""
    sources = np.flatnonzero(cap_sources.ravel() > 0)
    targets = np.flatnonzero(cap_targets.ravel() > 0)
    if not len(sources) or not len(targets):
        return 0.0
    a_s, a_t = cap_sources.ravel()[sources], cap_targets.ravel()[targets]
    graph = grid_graph(res)
    step = max(1, DISTANCE_BLOCK_SIZE // res.size)
    total = 0.0
    for k in range(0, len(sources), step):
        d = dijkstra(graph, directed=False, indices=sources[k : k + step], limit=limit)[:, targets]
        total += float(a_s[k : k + step] @ (np.exp(-alpha * d) @ a_t))  # unreachable: exp(-inf) = 0
    return total


def reach_in_cells(reach, *resistances):
    """No path of cost <= reach gets further than this many cells: every step costs at least the lowest resistance."""
    if not math.isfinite(reach):
        return 10**12
    return int(math.ceil(reach / min(float(np.nanmin(r)) for r in resistances)))


def _numerator(cap, res, kernel, min_probability, tile):
    reach = kernel.reach(min_probability)
    h, w = cap.shape
    if not (cap > 0).any():
        return 0.0
    cells = reach_in_cells(reach, res)
    if cells >= max(h, w):  # one window: the whole raster
        return _pair_sum(res, cap, cap, kernel.alpha, reach)
    total = 0.0
    for r0 in range(0, h, tile):  # sources tile by tile, each in its own window
        for c0 in range(0, w, tile):
            block = cap[r0 : r0 + tile, c0 : c0 + tile]
            if not (block > 0).any():
                continue
            win = (
                slice(max(0, r0 - cells), min(h, r0 + tile + cells)),
                slice(max(0, c0 - cells), min(w, c0 + tile + cells)),
            )
            sources = np.zeros(cap[win].shape)
            sources[
                r0 - win[0].start : r0 - win[0].start + block.shape[0],
                c0 - win[1].start : c0 - win[1].start + block.shape[1],
            ] = block
            total += _pair_sum(res[win], sources, cap[win], kernel.alpha, reach)
    return total
