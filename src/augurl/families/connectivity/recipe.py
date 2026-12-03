"""The complete, comparable settings of a connectivity evaluation, in cost units.

The study recipe uses Graphab's planar links, link limit and graph threshold.
The training recipe keeps its pixel patches and kernel but uses all pairs, with
an optional probability cutoff, because that is what the Python evaluator computes.
"""

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from numbers import Integral, Real

RecipeSettings = dict[str, str | int | float | None]


@dataclass(frozen=True)
class ConnectivityRecipe:
    """The patch, path and kernel settings that define a connectivity score.

    Attributes
    ----------
    kernel_distance : float
        Positive dispersal distance in cost units.
    kernel_probability : float
        Dispersal probability at that distance, strictly between zero and one.
    patches : str
        Patch rule. Use `pixel` for individual cells, `block` for connected
        habitat within fixed blocks, `merged` for connected habitat or
        `maxsize` for Graphab's size-limited patches.
    patch_neighbourhood : int
        Number of neighbours used to join habitat cells into patches, 4 or 8.
    maxsize : float or None
        Positive patch size limit in map units, required only for `maxsize`.
    minarea : float or None
        Minimum patch area in hectares. `None` applies no minimum.
    movement_neighbourhood : int
        Number of neighbours for cell-to-cell movement, 4 or 8. Each scorer
        checks which settings it supports.
    metric : str
        Requested connectivity metric, `PC` or `EC`.
    link_set : str
        Links between patches, either `complete` or `planar`.
    max_cost : float or None
        Maximum cost of a link in cost units, or `None` for no limit.
    graph_threshold : float or None
        Cost threshold for retaining links in the graph, in cost units.
        `None` applies no threshold.
    save_paths : bool
        Whether Graphab saves the paths of its links.
    within_patch_travel : bool
        Whether Graphab accounts for travel between path endpoints inside
        a patch. Enabling this requires saved paths in Graphab.
    min_probability : float
        Probability cutoff for the Python scorer, at least zero and below one.
        Zero retains all pairs.
    nodata_value : int
        Signed 16-bit raster code for missing land data, distinct from codes 0 to 4.
    block_size : int or None
        Positive side length in cells, required only for `block` patches.
    """

    kernel_distance: float
    kernel_probability: float
    patches: str = "pixel"
    patch_neighbourhood: int = 8
    maxsize: float | None = None
    minarea: float | None = None
    movement_neighbourhood: int = 8
    metric: str = "PC"
    link_set: str = "complete"
    max_cost: float | None = None
    graph_threshold: float | None = None
    save_paths: bool = False
    within_patch_travel: bool = False
    min_probability: float = 0.0
    nodata_value: int = -32768
    block_size: int | None = None

    def __post_init__(self):
        for name, allowed in (
            ("patches", ("pixel", "merged", "maxsize", "block")),
            ("metric", ("PC", "EC")),
            ("link_set", ("complete", "planar")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")
        for name in ("patch_neighbourhood", "movement_neighbourhood"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value not in (4, 8):
                raise ValueError(f"{name} must be 4 or 8")
            object.__setattr__(self, name, int(value))
        for name in ("save_paths", "within_patch_travel"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        for name in (
            "kernel_distance",
            "kernel_probability",
            "maxsize",
            "minarea",
            "max_cost",
            "graph_threshold",
            "min_probability",
        ):
            value = getattr(self, name)
            if value is None and name in ("maxsize", "minarea", "max_cost", "graph_threshold"):
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if value < 0 or (value == 0 and name not in ("minarea", "min_probability", "graph_threshold")):
                raise ValueError(f"{name} is outside its allowed range")
            if name in ("kernel_probability", "min_probability") and (
                value >= 1  # pyright: ignore[reportOperatorIssue]  # Real's stubs omit this reflected comparison.
            ):
                raise ValueError(f"{name} must be below 1")
            object.__setattr__(self, name, float(value))
        if (self.patches == "maxsize") != (self.maxsize is not None):
            raise ValueError("maxsize is required only with patches='maxsize'")
        if self.patches == "block":
            if self.minarea == 0:
                raise ValueError("minarea must be positive with patches='block'")
            if isinstance(self.block_size, bool) or not isinstance(self.block_size, Integral) or self.block_size < 1:
                raise ValueError("block_size must be a positive integer with patches='block'")
            object.__setattr__(self, "block_size", int(self.block_size))
        elif self.block_size is not None:
            raise ValueError("block_size requires patches='block'")
        if (
            isinstance(self.nodata_value, bool)
            or not isinstance(self.nodata_value, Integral)
            or not -32768 <= self.nodata_value <= 32767
            or self.nodata_value in (0, 1, 2, 3, 4)
        ):
            raise ValueError("nodata_value must be an int16 value distinct from land codes 0 to 4")
        object.__setattr__(self, "nodata_value", int(self.nodata_value))

    def to_mapping(self) -> RecipeSettings:
        """Return the recipe as an independent mapping of plain values.

        Returns
        -------
        dict
            Named settings suitable for JSON. Only block recipes include `block_size`.
        """
        settings = asdict(self)
        if self.patches != "block":
            del settings["block_size"]
        return settings

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "ConnectivityRecipe":
        """Construct a recipe from named settings.

        Parameters
        ----------
        values : Mapping[str, object]
            Constructor arguments by field name. Missing optional fields take
            their constructor defaults.

        Returns
        -------
        ConnectivityRecipe
            Recipe with its fields checked and numeric settings normalised.
        """
        return cls(**values)  # pyright: ignore[reportArgumentType]  # Construction validates the untyped mapping.


def agreement_recipe(d: float, p: float, *, metric: str = "PC") -> ConnectivityRecipe:
    """Create a pixel-patch recipe for comparing the Python scorer and Graphab.

    Parameters
    ----------
    d : float
        Positive dispersal distance in cost units.
    p : float
        Probability of dispersal at `d`, strictly between zero and one.
    metric : str, optional
        Connectivity metric, `PC` or `EC`.

    Returns
    -------
    ConnectivityRecipe
        Complete links, no link or graph cost limit and no probability cutoff.
    """
    return ConnectivityRecipe(d, p, metric=metric)


def study_recipe(d: float = 130.0, p: float = 0.01, *, metric: str = "PC") -> ConnectivityRecipe:
    """Create a pixel-patch recipe with planar links for Graphab.

    Parameters
    ----------
    d : float, optional
        Positive distance in cost units for both the kernel and graph threshold.
    p : float, optional
        Probability of dispersal at `d`, strictly between zero and one.
    metric : str, optional
        Connectivity metric, `PC` or `EC`.

    Returns
    -------
    ConnectivityRecipe
        Planar links with a maximum cost of 300 cost units and a graph
        threshold of `d`.
    """
    return ConnectivityRecipe(d, p, metric=metric, link_set="planar", max_cost=300.0, graph_threshold=d)


def training_recipe(
    d: float = 130.0, p: float = 0.01, *, min_probability: float = 0.0, metric: str = "PC"
) -> ConnectivityRecipe:
    """Create a pixel-patch recipe for training with the Python scorer.

    Parameters
    ----------
    d : float, optional
        Positive dispersal distance in cost units.
    p : float, optional
        Probability of dispersal at `d`, strictly between zero and one.
    min_probability : float, optional
        Minimum probability retained, at least zero and below one.
    metric : str, optional
        Connectivity metric, `PC` or `EC`.

    Returns
    -------
    ConnectivityRecipe
        Complete links and the specified probability cutoff.
    """
    return ConnectivityRecipe(d, p, metric=metric, min_probability=min_probability)
