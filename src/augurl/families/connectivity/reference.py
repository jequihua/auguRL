"""Habitat connectivity (PC and EC) with pixel or block patches, in numpy and scipy.

What it computes
    N  = sum over all ordered pairs of cells (i, j), i == j included, of
         capacity[i] * capacity[j] * exp(-alpha * d(i, j))
    PC = N / A**2      A = area of the full raster rectangle
    EC = sqrt(N)

    d(i, j) is the least-cost distance on the raster. A step to one of the 8 neighbours costs
    (1 or 1.4142136 for a diagonal) times the mean resistance of the two cells. A cell whose
    resistance is NaN cannot be entered. These are the rules of Graphab 2.8.8 for single-cell
    patches with a complete link set; the tests compare the results with stored Graphab output.

    With block patches, the cell in row r and column c belongs to block (r // block_size,
    c // block_size), counted from the first row and column of the raster. Habitat cells
    touching by 8 neighbours within one block form a patch. A patch never crosses a block.
    Its capacity is the sum of its cells' capacities. The same ordered-pair sum over habitat
    cells applies, with a step between two cells of the same patch costing zero. A block
    size of one gives the pixel score when no minimum patch area is set. A patch
    below the minimum contributes no capacity and its steps cost ordinary resistance.

Two entry points
    connectivity(...)         score one landscape
    connectivity_change(...)  change in N between two landscapes, searching only around what changed

FixedGraph, for many capacity vectors on one landscape, lives in fixed_graph.py.

Cutoff
    With min_probability > 0, pairs whose probability exp(-alpha * d) is below it count as zero.
    N is then too low by at most min_probability * (total capacity)**2. Full pixel scores can crop
    the search by the lowest resistance, which free travel inside a patch rules out for block scores.
    On a graph above CROP_MIN_CELLS cells, each square of sources is searched among the cells within
    the cutoff's cost of it. A block update finds the affected sources by cost on both patch graphs.
    For pixel patches the scorer keeps one term per habitat cell, that cell's own sum over its targets
    (pixel_terms). After a change it searches again only the cells within the cutoff's cost of a changed
    cell and keeps the other terms (updated_pixel_terms), so an update equals a full score.
    With min_probability = 0 the result is exact.

Inputs are plain arrays of one shape: capacity (>= 0, e.g. habitat area per cell in m2, 0 where there
is no habitat) and resistance (> 0, NaN for barriers). Nothing here knows about files, plans or learning.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .recipe import ConnectivityRecipe, RecipeSettings

DIAGONAL = 1.4142136  # Graphab's diagonal step factor (not the exact square root of 2)
DISTANCE_BLOCK_SIZE = 20_000_000
"""Maximum distances held per search block (sources x cells), about 160 MB."""


@dataclass(frozen=True)
class Kernel:
    """The exponential relationship between a cost distance and a dispersal probability.

    Attributes
    ----------
    d : float
        Positive distance in cost units at which the probability equals `p`.
    p : float
        Probability at distance `d`, strictly between zero and one.
    """

    d: float
    p: float

    def __post_init__(self):
        if not (self.d > 0 and 0 < self.p < 1):
            raise ValueError("kernel needs d > 0 and 0 < p < 1")

    @property
    def alpha(self) -> float:
        """The exponential decay rate per cost unit, equal to `-log(p) / d`."""
        return -math.log(self.p) / self.d

    def reach(self, min_probability: float) -> float:
        """Find the greatest cost distance retained by a probability cutoff.

        Parameters
        ----------
        min_probability : float
            Minimum probability to retain, at least zero and below one.

        Returns
        -------
        float
            Distance in cost units at the cutoff, or infinity for a zero cutoff.
        """
        if not 0 <= min_probability < 1:
            raise ValueError("min_probability must be in [0, 1)")
        return math.inf if min_probability == 0 else -math.log(min_probability) / self.alpha


@dataclass(frozen=True)
class Connectivity:
    """A connectivity measurement for one raster under a specified recipe.

    Attributes
    ----------
    numerator : float
        Sum of capacity products weighted by dispersal probability over ordered
        pairs, including each patch paired with itself. The units are capacity squared.
    domain_area : float
        Area of the whole raster rectangle in squared cell-size units.
    nodes : int
        Number of cells with positive capacity after any minimum-area filter.
    max_underestimate : float
        Upper bound on the contribution omitted from the numerator by the cutoff.
    seconds : float
        Elapsed time in seconds for the measurement.
    recipe : dict
        Patch, kernel and other settings used for the measurement.
    """

    numerator: float  # N
    domain_area: float  # A, in the square of the cell-size unit
    nodes: int  # cells with capacity > 0
    max_underestimate: float  # bound on what the cutoff removed from N; 0 when exact
    seconds: float
    recipe: RecipeSettings

    @property
    def pc(self) -> float:
        """The probability of connectivity, the numerator divided by squared domain area."""
        return self.numerator / self.domain_area**2

    @property
    def ec(self) -> float:
        """The equivalent connectivity, the square root of the numerator in capacity units."""
        return math.sqrt(self.numerator)


# --------------------------------------------------------------------------------------- public
def block_codes(shape, block_size):
    """Four land codes distinguish every block from all eight of its neighbours."""
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    size = min(int(block_size), max(shape))
    rows, cols = np.ogrid[: shape[0], : shape[1]]
    return 1 + 2 * ((rows // size) % 2) + ((cols // size) % 2)


def block_patches(habitat, block_size, neighbourhood=8, *, cell_size=1.0, minarea=None):
    """Label retained patches from one, with zero for matrix and patches below the minimum in hectares."""
    habitat = np.asarray(habitat, dtype=bool)
    if neighbourhood not in (4, 8):
        raise ValueError("patch neighbourhood must be 4 or 8")
    codes = block_codes(habitat.shape, block_size)
    structure = np.ones((3, 3), bool) if neighbourhood == 8 else None
    patches = np.zeros(habitat.shape, dtype=np.intp)
    offset = 0
    for code in range(1, 5):
        mask = habitat & (codes == code)
        labels, count = ndimage.label(mask, structure)  # pyright: ignore[reportGeneralTypeIssues]  # No output array.
        patches[mask] = labels[mask] + offset
        offset += count
    if minarea is not None:
        cell_area = float(cell_size) * float(cell_size)
        keep = np.bincount(patches.ravel(), minlength=1) * cell_area / 10_000.0 >= minarea
        keep[0] = False
        return (np.cumsum(keep) * keep)[patches]
    return patches


def connectivity(
    capacity,
    resistance,
    cell_size: float,
    kernel: Kernel,
    *,
    min_probability: float = 0.0,
    tile: int = 32,
    habitat=None,
    block_size: int | None = None,
    minarea: float | None = None,
) -> Connectivity:
    """Calculate the connectivity of pixel or block patches on one raster.

    Parameters
    ----------
    capacity : array_like
        Two-dimensional array of finite, nonnegative capacities, usually habitat
        area per cell. A barrier must have zero capacity.
    resistance : array_like
        Positive movement resistance on the same grid. Use `NaN` for barriers.
    cell_size : float
        Side length of a square cell, used to calculate the domain area. Use
        metres when applying a minimum patch area in hectares.
    kernel : Kernel
        Exponential probability of dispersal with least-cost distance.
    min_probability : float, optional
        Minimum probability retained in the sum. Zero retains all pairs.
    tile : int, optional
        Side length in cells of a source tile for windowed pixel searches.
        Use a positive integer.
    habitat : array_like, optional
        Habitat mask for block patches. It must include every cell with
        positive capacity and exclude barriers. Supply it with `block_size`.
    block_size : int, optional
        Width and height of each block in cells. Touching habitat cells
        within a block form a patch under eight-neighbour adjacency.
    minarea : float, optional
        Positive minimum area of a block patch in hectares. Smaller patches
        lose their capacity and free internal travel.

    Returns
    -------
    Connectivity
        The numerator, domain area, cell count, cutoff bound, elapsed time and
        recipe, with properties for PC and EC.

    Raises
    ------
    ValueError
        The recipe or grid is invalid, only one block input is supplied, or
        a minimum patch area is given for pixel patches.
    """
    t0 = time.perf_counter()
    recipe = ConnectivityRecipe(
        kernel.d,
        kernel.p,
        patches="block" if block_size is not None else "pixel",
        block_size=block_size,
        minarea=minarea,
        min_probability=min_probability,
    )
    cap, res = check_capacity_resistance(capacity, resistance)
    if (habitat is None) != (block_size is None):
        raise ValueError("habitat and block_size must be supplied together")
    if block_size is None:
        if minarea is not None:
            raise ValueError("minarea requires block patches")
        n = _numerator(cap, res, kernel, min_probability, tile)
    else:
        # Free travel within patches invalidates the pixel radius used to crop search windows.
        cap, patches = block_inputs(cap, res, habitat, block_size, cell_size, minarea)
        n = _pair_sum(res, cap, cap, kernel.alpha, kernel.reach(min_probability), patches)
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
    """Calculate the change in the pixel-patch connectivity numerator.

    Parameters
    ----------
    capacity_before : array_like
        Finite, nonnegative capacity per cell on the starting grid.
    resistance_before : array_like
        Starting movement resistance on that grid. Use positive values for
        traversable cells and `NaN` for barriers with zero capacity.
    capacity_after : array_like
        Updated capacities on the same grid, in the same units.
    resistance_after : array_like
        Updated resistance on the same grid, using the same barrier convention.
    kernel : Kernel
        Dispersal probability as a function of distance in cost units.
    min_probability : float, optional
        Minimum probability retained in both sums. Zero retains all pairs.
    tile : int, optional
        Positive source-tile side length in cells for a full pixel calculation.

    Returns
    -------
    float
        Numerator after the changes minus numerator before them, in squared
        capacity units under the same cutoff.

    Raises
    ------
    ValueError
        The before and after grids differ in shape, or either capacity and
        resistance pair is invalid.
    """
    cap_b, res_b = check_capacity_resistance(capacity_before, resistance_before)
    cap_a, res_a = check_capacity_resistance(capacity_after, resistance_after)
    if cap_b.shape != cap_a.shape:
        raise ValueError("before and after must have the same shape")
    changed = changed_cells(cap_b, res_b, cap_a, res_a)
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
    if cells >= max(h, w):
        return _window_by_cost(changed, res_b, res_a, reach)
    rows, cols = np.nonzero(changed)
    # A pair can only change if both cells are within reach of a changed cell, and a path that short
    # stays within reach of its ends: a window of twice the reach around the change holds everything.
    win = (
        slice(max(0, rows.min() - 2 * cells), min(h, rows.max() + 2 * cells + 1)),
        slice(max(0, cols.min() - 2 * cells), min(w, cols.max() + 2 * cells + 1)),
    )
    seeds = np.flatnonzero(changed[win].ravel())
    near = np.zeros(changed[win].size, bool)
    # A cell whose own search reaches a change at the exact reach can lie one rounding beyond it from the change.
    limit = influence_limit(reach, near.size)
    for res in (res_b[win], res_a[win]):
        near |= np.isfinite(dijkstra(grid_graph(res), directed=False, indices=seeds, limit=limit, min_only=True))
    return win, near.reshape(changed[win].shape)


def _window_by_cost(changed, res_b, res_a, reach):
    """Crop to the cells reachable from a change on either resistance grid."""
    seeds = np.flatnonzero(changed)
    limit = influence_limit(reach, changed.size)
    near = np.zeros(changed.shape, bool)
    for res in (res_b, res_a):
        distances = dijkstra(grid_graph(res), directed=False, indices=seeds, limit=limit, min_only=True)
        near |= np.isfinite(distances).reshape(changed.shape)
    rows, cols = np.nonzero(near)
    win = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    return win, near[win]


def changed_cells(cap_b, res_b, cap_a, res_a):
    """Changes of weight or cost, treating two barriers as equal."""
    return (cap_b != cap_a) | ~((res_b == res_a) | (np.isnan(res_b) & np.isnan(res_a)))


def influence_limit(reach, cell_count):
    """Allow for floating-point path sums computed in different orders, only when locating sources.

    A simple path has fewer than cell_count edges. While a partial sum stays below twice reach,
    a rounding error is at most one ulp of reach. Budget for the sums in both directions and
    for joining two paths in the greedy bound. Every sum and the count of the block-patch route keep
    the exact cutoff.
    """
    allowance = 4 * cell_count * math.ulp(reach)
    return math.inf if allowance >= reach else math.nextafter(reach + allowance, math.inf)


def block_inputs(cap, res, habitat, block_size, cell_size, minarea):
    """Preserve raw input validation, then exclude the capacities and free edges of dropped patches."""
    patches = block_patches(_habitat_mask(habitat, cap, res), block_size, cell_size=cell_size, minarea=minarea)
    if minarea is not None:
        cap = np.where(patches > 0, cap, 0.0)
    return cap, patches


def block_terms(cap, res, patches, kernel, reach):
    """Full ordered-pair contributions for a validated capacity/resistance grid and its retained patches."""
    return _source_terms(grid_graph(res, patches), cap, np.flatnonzero(cap), kernel.alpha, reach)


def updated_block_terms(cap_b, res_b, patches_b, cap_a, res_a, patches_a, kernel, reach, previous_terms):
    """Replace only affected source contributions, or return None when a full score costs less."""
    habitat_b = patches_b > 0
    habitat_a = patches_a > 0
    full_count = np.count_nonzero(habitat_a)
    if not full_count:
        return None
    seeds = np.flatnonzero(changed_cells(cap_b, res_b, cap_a, res_a) | (habitat_b != habitat_a))
    old_terms = np.frombuffer(previous_terms, dtype=np.float64)
    if not len(seeds):
        return old_terms
    near = np.zeros(cap_a.shape, bool)
    local_count = 0
    limit = influence_limit(reach, cap_a.size)
    graph_a = grid_graph(res_a, patches_a)
    for graph, habitat in ((graph_a, habitat_a), (grid_graph(res_b, patches_b), habitat_b)):
        distances = dijkstra(graph, directed=False, indices=seeds, limit=limit, min_only=True).reshape(cap_a.shape)
        finite = np.isfinite(distances)
        local_count += np.count_nonzero(finite & (distances <= reach) & habitat)
        if local_count >= full_count:
            return None
        near |= finite

    # Outside the union, capacities and entire source rows are unchanged. Sum nonnegative
    # rows afresh so removing a dominant contribution cannot erase smaller, distant ones.
    sources = np.flatnonzero(cap_a)
    affected = near.flat[sources]
    terms = np.empty(len(sources))
    terms[~affected] = old_terms[~near.flat[np.flatnonzero(cap_b)]]
    terms[affected] = _source_terms(graph_a, cap_a, sources[affected], kernel.alpha, reach)
    return terms


# --------------------------------------------------------------------------------------- internals
def _habitat_mask(habitat, cap, res):
    mask = np.asarray(habitat, bool)
    if mask.shape != cap.shape or (cap[~mask] != 0).any() or np.isnan(res[mask]).any():
        raise ValueError("habitat must share the grid, contain every cell with capacity and exclude barriers")
    return mask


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


def grid_graph(res, patches=None):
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
        cost = factor * 0.5 * (res[a][ok] + res[b][ok])
        if patches is not None:
            source, target = patches[a][ok], patches[b][ok]
            cost[(source != 0) & (source == target)] = 0
        costs.append(cost)
    return coo_matrix(
        (np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w, h * w)
    ).tocsr()


SOURCE_TILE = 32
"""Side in cells of the square of sources whose searches share one cropped graph."""
CROP_MIN_CELLS = 16_384
"""Up to this many cells, searching the whole graph costs less than cropping it for each tile."""


def _row_sums(distances, weights, alpha):
    """For each row, sum weights * exp(-alpha * d) over its finite entries only, in column order.

    A source reaches the same targets at the same distances in any subgraph that holds its reach, so the
    values of its row, and therefore its sum, are the same on every route.
    """
    reached = np.isfinite(distances)
    counts = reached.sum(axis=1)
    values = np.exp(-alpha * distances[reached]) * np.broadcast_to(weights, distances.shape)[reached]
    sums = np.zeros(len(distances))
    filled = counts > 0
    if filled.any():
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        sums[filled] = np.add.reduceat(values, starts[filled])
    return sums


def _target_sums(graph, sources, target_weights, alpha, limit, shape, cells=None):
    """Yield (positions, sums): for each source, sum_j target_weights[j] * exp(-alpha * d(source, j)).

    Sources are grouped by tiles of the grid. One search from all sources of a tile, with the
    locating limit, finds every cell within `limit` of one of them; a path of cost <= limit from
    any of them runs only through such cells. The sources of the tile are then searched in the
    subgraph of those cells alone, so a search no longer pays for the whole grid.
    `positions` index into `sources`. Sources and target weights use flat indices of the grid; with
    `cells` (sorted flat indices), `graph` is the subgraph of those cells, which must hold every
    path of cost <= limit from each source.
    """
    if not len(sources):
        return
    h, w = shape
    locate = influence_limit(limit, h * w)
    rows, cols = np.divmod(sources, w)
    tile_of = (rows // SOURCE_TILE) * ((w + SOURCE_TILE - 1) // SOURCE_TILE) + cols // SOURCE_TILE
    order = np.argsort(tile_of, kind="stable")
    bounds = np.flatnonzero(np.diff(tile_of[order])) + 1
    whole = graph.shape[0] <= CROP_MIN_CELLS
    for positions in [np.arange(len(sources))] if whole else np.split(order, bounds):
        tile_sources = sources[positions] if cells is None else np.searchsorted(cells, sources[positions])
        if whole:
            tile_cells, sub = np.arange(graph.shape[0]), graph
        else:
            near = np.isfinite(dijkstra(graph, directed=False, indices=tile_sources, limit=locate, min_only=True))
            tile_cells = np.flatnonzero(near)
            sub = graph[tile_cells][:, tile_cells]
        local_sources = np.searchsorted(tile_cells, tile_sources)
        weights = target_weights[tile_cells if cells is None else cells[tile_cells]]
        local_targets = np.flatnonzero(weights > 0)
        weights = weights[local_targets]
        step = max(1, DISTANCE_BLOCK_SIZE // len(tile_cells))
        for start in range(0, len(positions), step):
            batch = slice(start, start + step)
            distances = dijkstra(sub, directed=False, indices=local_sources[batch], limit=limit)[:, local_targets]
            yield positions[batch], _row_sums(distances, weights, alpha)


def _source_terms(graph, cap, sources, alpha, limit):
    """Each requested source's contribution to N, in source order."""
    terms = np.empty(len(sources))
    weights = cap.ravel()
    for positions, sums in _target_sums(graph, np.asarray(sources), weights, alpha, limit, cap.shape):
        terms[positions] = cap.flat[sources[positions]] * sums
    return terms


def _pair_sum(res, cap_sources, cap_targets, alpha, limit, patches=None):
    """sum_i cap_sources[i] * sum_j cap_targets[j] * exp(-alpha * d(i, j)) within one window."""
    sources = np.flatnonzero(cap_sources.ravel() > 0)
    if not len(sources) or not (cap_targets > 0).any():
        return 0.0
    graph = grid_graph(res, patches)
    a_s = cap_sources.ravel()
    terms = np.empty(len(sources))
    for positions, sums in _target_sums(graph, sources, cap_targets.ravel(), alpha, limit, res.shape):
        terms[positions] = a_s[sources[positions]] * sums
    return math.fsum(terms)


def pixel_terms(cap, res, alpha, limit):
    """Each positive-capacity cell's contribution to N on pixel patches, in flat order."""
    return _source_terms(grid_graph(res), cap, np.flatnonzero(cap), alpha, limit)


def updated_pixel_terms(cap_b, res_b, cap_a, res_a, alpha, reach, previous_terms):
    """Terms of `after`: rows of sources out of reach of every change are kept, the others searched once.

    A source's contribution changes only through a pair within reach whose capacity or path changed,
    which puts the source within reach of a changed cell on the grid before or after.
    """
    seeds = np.flatnonzero(changed_cells(cap_b, res_b, cap_a, res_a))
    old_terms = np.frombuffer(previous_terms, dtype=np.float64)
    if not len(seeds):
        return old_terms
    limit = influence_limit(reach, cap_a.size)
    graph_a = grid_graph(res_a)
    raised = (cap_a < cap_b) | (res_a > res_b) | (np.isnan(res_a) & ~np.isnan(res_b))
    if raised.any():
        near = np.zeros(cap_a.size, bool)
        for graph in (grid_graph(res_b), graph_a):
            near |= np.isfinite(dijkstra(graph, directed=False, indices=seeds, limit=limit, min_only=True))
        region = None
    else:
        # Nothing got farther or lighter, so no distance grew: what was within reach of a change before is
        # within reach after. One search with twice the reach finds the affected sources and every cell
        # within reach of them.
        found = dijkstra(
            graph_a, directed=False, indices=seeds, limit=influence_limit(2 * reach, cap_a.size), min_only=True
        )
        near = np.isfinite(found) & (found <= limit)
        region = np.flatnonzero(np.isfinite(found))
    sources = np.flatnonzero(cap_a)
    affected = near[sources]
    terms = np.empty(len(sources))
    # Outside `near` a cell's capacity is unchanged, so it is a source before exactly when after.
    terms[~affected] = old_terms[~near[np.flatnonzero(cap_b)]]
    chosen = sources[affected]
    if len(chosen):
        # Search only the region within reach of the affected sources, not the whole grid, tile by tile.
        if region is None:
            region = np.flatnonzero(
                np.isfinite(dijkstra(graph_a, directed=False, indices=chosen, limit=limit, min_only=True))
            )
        found = np.empty(len(chosen))
        subgraph = graph_a[region][:, region]
        for positions, sums in _target_sums(subgraph, chosen, cap_a.ravel(), alpha, reach, cap_a.shape, region):
            found[positions] = cap_a.flat[chosen[positions]] * sums
        terms[affected] = found
    return terms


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
