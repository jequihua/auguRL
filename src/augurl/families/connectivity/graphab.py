"""A small binding to Graphab 2.8.8: write two rasters, run the JAR once, read the score.

    with Graphab(jar="graphab-2.8.8.jar", java="java") as g:
        result = g.score(habitat, resistance, cell_size=10.0)
        result.value                      # PC under the default settings

Defaults are those of ghabx (and of the earlier habconn runner): 8 neighbours, planar link set with
maximum link cost 300, paths not saved, graph threshold 130, metric distance 130, probability 0.01,
4 GB heap, 10 minute time limit. Two things differ on purpose:

  - Patches. ghabx passed `maxsize=10`, which does not give one patch per cell (see
    docs/notes/MAXSIZE_PATCH_ISSUE_2026-11-11.md). Here the default is "pixel": every habitat
    cell gets one of four codes by row and column parity and Graphab is told `nomerge`, so every
    habitat cell is its own patch. "block" applies the four codes to a fixed grid of square blocks.
    "merged" (ordinary connected patches) and "maxsize" (the old behaviour) can be chosen by name.
  - Distances are never converted. ghabx wrote the threshold and the metric distance in braces, which
    makes Graphab convert them from metres to cost by a regression over the links of the landscape
    being scored. The converted value changes whenever the landscape changes; on a Zurich crop it fell
    from 173 to about 130 after restoring ten polygons, and PC went down in 12 of 12 plans
    (evidence/case_study_selection_2026-11-11/). Distances here are always in cost units, as written.
    This binding cannot produce braces.

Also inherited, and harmless with one-cell patches: `nopathsaved` switches within-patch travel off.

Inputs are arrays: `habitat` (True where habitat) and `resistance` (> 0; NaN = cannot be entered).
Needs rasterio to write the GeoTIFFs. Nothing here knows about plans or learning.
"""

from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from augurl.evaluate.base import Indicators

from .landscape import CONNECTIVITY_LAYERS, patch_capacity
from .recipe import ConnectivityRecipe, RecipeSettings, study_recipe
from .reference import block_codes, block_patches
from .signals import CONNECTIVITY_SIGNALS

NON_HABITAT = 0
LINKSET, GRAPH, PROJECT = "linkset_main", "graph_main", "p"  # names as in ghabx


class GraphabError(RuntimeError):
    """An error starting Graphab, running a command or obtaining a usable result."""


@dataclass(frozen=True)
class GraphabSettings:
    """Everything that changes the score. Defaults: ghabx, except `patches`."""

    patches: str = "pixel"  # "pixel" | "block" | "merged" | "maxsize"
    maxsize: float | None = None  # map units; only with patches="maxsize"
    con8: bool = True
    minarea: float | None = None  # hectares
    complete: bool = False  # False = planar link set
    max_cost: float | None = 300.0  # links more expensive than this are not created
    save_paths: bool = False  # False passes `nopathsaved`
    graph_threshold: float | None = 130.0  # cost units; never converted
    nointra: bool = False
    metric: str = "PC"  # "PC" | "EC"
    d: float = 130.0  # cost units; never converted
    p: float = 0.01
    nodata_value: int = -32768
    block_size: int | None = None  # cells on each side, only with patches="block"

    def __post_init__(self):
        for name in ("con8", "complete", "save_paths", "nointra"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        self.to_recipe()

    def to_recipe(self) -> ConnectivityRecipe:
        """Normalize the original binding API, including effective intra-patch travel."""
        return ConnectivityRecipe(
            self.d,
            self.p,
            patches=self.patches,
            block_size=self.block_size,
            maxsize=self.maxsize,
            minarea=self.minarea,
            patch_neighbourhood=8 if self.con8 else 4,
            metric=self.metric,
            link_set="complete" if self.complete else "planar",
            max_cost=self.max_cost,
            graph_threshold=self.graph_threshold,
            save_paths=self.save_paths,
            within_patch_travel=self.save_paths and not self.nointra,
            nodata_value=self.nodata_value,
        )

    def habitat_codes(self) -> tuple[int, ...]:
        return (1, 2, 3, 4) if self.patches in ("pixel", "block") else (1,)

    def graphab_arguments(self, capacity_file: str | None = None) -> list[str]:
        """The Graphab part of the command line, for rasters `land.tif` and `cost.tif` in the run folder."""
        codes = self.habitat_codes()
        create = [
            "--create",
            PROJECT,
            "land.tif",
            "habitat=" + ",".join(map(str, codes)),
            *(["nomerge"] if len(codes) > 1 else []),
            f"nodata={self.nodata_value}",
            *([f"minarea={self.minarea}"] if self.minarea is not None else []),
            *([f"maxsize={self.maxsize}"] if self.maxsize is not None else []),
            *(["con8"] if self.con8 else []),
            "dir=.",
        ]
        score = [
            *(["--capa", f"file={capacity_file}", "id=Id", "capa=Capa"] if capacity_file else []),
            "--linkset",
            "distance=cost",
            f"name={LINKSET}",
            *(["complete"] if self.complete else []),
            *([f"maxcost={float(self.max_cost)}"] if self.max_cost is not None else []),
            *([] if self.save_paths else ["nopathsaved"]),
            "extcost=cost.tif",
            "--graph",
            f"name={GRAPH}",
            *(["nointra"] if self.nointra else []),
            *([f"threshold={float(self.graph_threshold)}"] if self.graph_threshold is not None else []),
            "--gmetric",
            self.metric,
            "resfile=result.txt",
            f"d={float(self.d)}",
            f"p={self.p}",
        ]
        return create + score if capacity_file is None else score


def graphab_settings(recipe: ConnectivityRecipe) -> GraphabSettings:
    """Translate a supported recipe without approximating or converting distances."""
    if not isinstance(recipe, ConnectivityRecipe):
        raise ValueError("recipe must be a ConnectivityRecipe")
    for name, expected in (("movement_neighbourhood", 8), ("min_probability", 0.0)):
        if getattr(recipe, name) != expected:
            raise ValueError(f"Graphab cannot honour {name}={getattr(recipe, name)!r}")
    if recipe.within_patch_travel and not recipe.save_paths:
        raise ValueError("Graphab cannot honour within_patch_travel without save_paths")
    return GraphabSettings(
        patches=recipe.patches,
        block_size=recipe.block_size,
        maxsize=recipe.maxsize,
        con8=recipe.patch_neighbourhood == 8,
        minarea=recipe.minarea,
        complete=recipe.link_set == "complete",
        max_cost=recipe.max_cost,
        save_paths=recipe.save_paths,
        graph_threshold=recipe.graph_threshold,
        nointra=recipe.save_paths and not recipe.within_patch_travel,
        metric=recipe.metric,
        d=recipe.kernel_distance,
        p=recipe.kernel_probability,
        nodata_value=recipe.nodata_value,
    )


@dataclass(frozen=True)
class GraphabResult:
    metric: str
    value: float
    route: str  # "graphab", or "formula" when there were fewer than two patches
    patches: int | None
    seconds: float
    commands: tuple  # the command lines that were run
    settings: GraphabSettings
    d_in_cost_units: float | None = None  # the distance Graphab reports having used; must equal settings.d
    recipe: dict[str, object] = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "recipe", self.settings.to_recipe().to_mapping())


def _java_command(java):
    # A configured executable can be relative to the caller's working folder.
    # Graphab starts Java in a different folder.
    return str(Path(java).resolve()) if Path(java).is_file() else str(java)


class Graphab:
    def __init__(
        self,
        jar,
        java: str = "java",
        *,
        recipe: ConnectivityRecipe | None = None,
        settings: GraphabSettings | None = None,
        heap: str | None = "4G",
        threads: int | None = None,
        timeout: float = 600.0,
        work_dir=None,
        keep_runs: bool = False,
        java_options: tuple = (),
    ):
        if recipe is not None and settings is not None:
            raise ValueError("recipe and settings cannot both be supplied")
        self.recipe = recipe if recipe is not None else (settings.to_recipe() if settings else study_recipe())
        translated = graphab_settings(self.recipe)
        settings = translated if settings is None else settings
        self.jar = Path(jar).resolve()
        if not self.jar.is_file():
            raise FileNotFoundError(f"Graphab JAR not found: {self.jar}")
        java = _java_command(java)
        self.java, self.settings, self.timeout, self.keep_runs = java, settings, timeout, keep_runs
        self.root = Path(tempfile.mkdtemp(prefix="augurl_graphab_", dir=work_dir))
        (self.root / "javatmp").mkdir()  # GeoTools unpacks its projection database once, here
        self._java = [
            self.java,
            *([f"-Xmx{heap}"] if heap else []),
            "-Djava.awt.headless=true",
            f"-Djava.io.tmpdir={self.root / 'javatmp'}",
            "-Duser.language=en",
            "-Duser.country=US",
            *java_options,
            "-jar",
            str(self.jar),
            *(["-proc", str(threads)] if threads else []),
            "-nosave",
        ]
        self._runs = 0

    @property
    def java_command(self) -> list[str]:
        """The Java command prefix used for each Graphab invocation."""
        return self._java

    @property
    def run_count(self) -> int:
        """Number of project runs started, excluding formula-only scores."""
        return self._runs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if not self.keep_runs:
            shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------------------------------ scoring
    def score(
        self,
        habitat,
        resistance,
        *,
        cell_size: float = 10.0,
        transform=None,
        crs="EPSG:3035",
        outside=None,
        capacity=None,
    ) -> GraphabResult:
        """Score one landscape.

        outside   optional mask of cells outside the study area: written as nodata, which Graphab does not cross.
        capacity  optional array of capacity per cell (e.g. protected habitat area). Without it Graphab
                  uses patch area. With it the capacities are summed per patch and passed with `--capa`.
        """
        t0 = time.perf_counter()
        s = self.settings
        habitat = np.asarray(habitat, bool)
        resistance = np.asarray(resistance, float)
        outside = np.zeros(habitat.shape, bool) if outside is None else np.asarray(outside, bool)
        _check(habitat, resistance, outside)
        if transform is not None:
            cell_size = float(transform.a)
        cell_area = cell_size**2
        has_habitat = habitat.any()
        if has_habitat and s.patches == "pixel" and s.minarea is not None and s.minarea * 10000 > cell_area:
            raise ValueError("minarea is larger than one cell: no single-cell patch would survive")

        count, retained = _retained_patches(habitat, s, cell_size) if has_habitat else (0, habitat)
        if count is not None and count < 2:  # Graphab cannot create such a project
            a = (
                float(np.asarray(capacity, float)[retained].sum())
                if capacity is not None
                else retained.sum() * cell_area
            )
            numerator = a * a
            value = numerator / (habitat.size * cell_area) ** 2 if s.metric == "PC" else math.sqrt(numerator)
            return GraphabResult(s.metric, value, "formula", count, time.perf_counter() - t0, (), s)

        self._runs += 1
        run = self.root / f"run_{self._runs:06d}"
        run.mkdir()
        try:
            self._write(run, habitat, resistance, outside, cell_size, transform, crs)
            if capacity is None:
                commands = [self._java + s.graphab_arguments()]
            else:
                commands = [self._java + s.graphab_arguments()[: s.graphab_arguments().index("--linkset")]]
            self._call(commands[0], run)
            if capacity is not None:
                count = self._write_capacities(run, np.asarray(capacity, float))
                commands.append(
                    self._java + ["--project", f"{PROJECT}/{PROJECT}.xml"] + s.graphab_arguments("capa.csv")
                )
                self._call(commands[1], run)
            value, d_used = _read_result(run, s.metric)
            if not (math.isfinite(value) and value >= 0):
                raise GraphabError(f"Graphab returned an unusable {s.metric}: {value}")
            return GraphabResult(
                s.metric,
                value,
                "graphab",
                count,
                time.perf_counter() - t0,
                tuple(tuple(c) for c in commands),
                s,
                d_used,
            )
        finally:
            if not self.keep_runs:
                shutil.rmtree(run, ignore_errors=True)

    # ------------------------------------------------------------------------------------ internals
    def _write(self, run, habitat, resistance, outside, cell_size, transform, crs):
        import rasterio
        from rasterio.transform import from_origin

        h, w = habitat.shape
        if transform is None:
            transform = from_origin(0.0, h * cell_size, cell_size, cell_size)
        codes = 1
        if len(self.settings.habitat_codes()) > 1:
            codes = block_codes(habitat.shape, self.settings.block_size or 1)
        land = np.where(habitat, codes, NON_HABITAT)
        land = np.where(outside, self.settings.nodata_value, land).astype(np.int16)
        common = dict(driver="GTiff", height=h, width=w, count=1, crs=crs, transform=transform)
        with rasterio.open(
            run / "land.tif",
            "w",
            dtype="int16",
            nodata=self.settings.nodata_value,
            **common,  # pyright: ignore[reportArgumentType]  # Only transform receives the affine, never sharing.
        ) as f:
            f.write(land, 1)
        with rasterio.open(
            run / "cost.tif",
            "w",
            dtype="float32",
            **common,  # pyright: ignore[reportArgumentType]  # Only transform receives the affine, never sharing.
        ) as f:
            f.write(resistance.astype(np.float32), 1)

    def _write_capacities(self, run, capacity):
        import rasterio

        with rasterio.open(run / PROJECT / "patches.tif") as f:
            ids = f.read(1)[1:-1, 1:-1]  # Graphab adds a one-cell border
        patch_ids = np.unique(ids[ids > 0])
        sums = np.bincount(ids[ids > 0], weights=capacity[ids > 0], minlength=int(patch_ids.max()) + 1)
        with open(run / "capa.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Id", "Capa"])
            writer.writerows((int(i), repr(float(sums[i]))) for i in patch_ids)
        return int(len(patch_ids))

    def _call(self, command, run):
        try:
            with open(run / "stderr.txt", "ab") as err:
                done = subprocess.run(
                    command,
                    cwd=run,
                    stdout=subprocess.DEVNULL,
                    stderr=err,
                    stdin=subprocess.DEVNULL,
                    timeout=self.timeout,
                )
        except subprocess.TimeoutExpired:
            raise GraphabError(f"Graphab did not finish within {self.timeout} s\n{' '.join(command)}") from None
        except OSError as e:
            raise GraphabError(f"Java could not be started ({self.java}): {e}") from None
        if done.returncode != 0:
            tail = (run / "stderr.txt").read_text(errors="replace").strip().splitlines()[-12:]
            diagnostic = "\n".join(tail)
            raise GraphabError(f"Graphab failed (exit {done.returncode})\n{' '.join(command)}\n{diagnostic}")


def graphab_paths(jar=None, java=None):
    """Return the configured JAR path and Java command, each optional."""
    jar = jar or os.environ.get("AUGURL_GRAPHAB_JAR")
    java = java or os.environ.get("AUGURL_JAVA") or shutil.which("java")
    return Path(jar) if jar else None, _java_command(java) if java else None


@dataclass(frozen=True, eq=False)
class GraphabEvaluator:
    """A connectivity scorer that runs Graphab on the rendered landscape.

    Attributes
    ----------
    recipe : ConnectivityRecipe
        Recipe with eight-neighbour movement and zero probability cutoff.
        Within-patch path travel in Graphab requires saved paths.
    jar : str or Path or None
        Graphab JAR. If omitted, the scorer reads `AUGURL_GRAPHAB_JAR`.
    java : str or Path or None
        Java executable. If omitted, the scorer tries `AUGURL_JAVA`, then
        searches for `java` on the executable path.
    threads : int or None
        Number of processors to request from Graphab, or `None` to use its default.
    timeout : float
        Time limit in seconds for each Java command.
    work_dir : str or Path or None
        Parent folder for the scorer's temporary folder. `None` uses the
        system temporary folder.
    _binding : Graphab or None
        Internal runtime that owns the working folders for prepared evaluations.
    """

    recipe: ConnectivityRecipe
    jar: str | Path | None = None
    java: str | Path | None = None
    threads: int | None = None
    timeout: float = 600.0
    work_dir: str | Path | None = None
    _binding: Graphab | None = field(default=None, init=False, repr=False)
    name = "graphab"
    provides = CONNECTIVITY_SIGNALS
    required_layers = CONNECTIVITY_LAYERS

    def __post_init__(self):
        graphab_settings(self.recipe)  # Refuse unsupported recipes before opening resources.

    @property
    def settings(self) -> RecipeSettings:
        """The recipe settings used to identify reusable measurements."""
        return self.recipe.to_mapping()

    @property
    def binding(self) -> Graphab | None:
        """The prepared Graphab runtime, or `None` before preparation and after closing.

        Its `jar`, `java` and `java_command` identify the configured tools.
        Its `root` contains the working folders. Change `keep_runs` to retain
        them, or `timeout` to change the per-command limit in seconds.
        """
        return self._binding

    def prepare(self, problem) -> None:
        """Locate the JAR and Java and open the working folder for scoring.

        Parameters
        ----------
        problem : Problem
            Planning problem using this scorer. Preparation opens one runtime,
            which subsequent calls reuse until `close`.
        """
        if self._binding is not None:
            return
        jar, java = graphab_paths(self.jar, self.java)
        if jar is None:
            raise FileNotFoundError("Graphab JAR missing. Pass jar= or set AUGURL_GRAPHAB_JAR.")
        if not java:
            raise FileNotFoundError("Java not found; set AUGURL_JAVA or pass java=")
        binding = Graphab(
            jar, java, recipe=self.recipe, threads=self.threads, timeout=self.timeout, work_dir=self.work_dir
        )
        object.__setattr__(self, "_binding", binding)

    def evaluate(self, state) -> Indicators:
        """Score the state with the prepared Graphab runtime.

        Parameters
        ----------
        state : RenderedState
            State supplying habitat, resistance and cell size. By default each
            patch contributes its area. A capacity layer supplies finite,
            nonnegative amounts per cell, zero outside habitat.

        Returns
        -------
        Indicators
            PC, EC and N from the requested metric. The recorded route identifies
            a Graphab run or the formula for fewer than two retained patches.
        """
        if self._binding is None:
            raise RuntimeError("prepare the Graphab evaluator before evaluation")
        habitat = state.layers["habitat"]
        cell_area = state.cell_size * state.cell_size
        capacity = patch_capacity(state)
        supplied = None if np.array_equal(capacity, habitat * cell_area) else capacity
        result = self._binding.score(habitat, state.layers["resistance"], cell_size=state.cell_size, capacity=supplied)
        area = state.domain_area
        if result.metric == "PC":
            pc = result.value
            numerator = pc * area * area
            ec = math.sqrt(numerator)
        else:
            ec = result.value
            numerator = ec * ec
            pc = numerator / area / area
        return Indicators(
            values={"PC": pc, "EC": ec, "N": numerator},
            units={"PC": "1", "EC": "cell_size_unit^2", "N": "cell_size_unit^4"},
            domain_area=area,
            route=result.route,
            seconds=result.seconds,
            recipe=result.recipe,
        )

    def close(self) -> None:
        """Close the prepared runtime and release its working folder unless retained."""
        if self._binding is not None:
            self._binding.close()
            object.__setattr__(self, "_binding", None)


def _check(habitat, resistance, outside):
    if habitat.ndim != 2 or habitat.shape != resistance.shape or habitat.shape != outside.shape:
        raise ValueError("habitat, resistance and outside must be two-dimensional arrays of one shape")
    if (resistance[np.isfinite(resistance)] <= 0).any() or np.isinf(resistance).any():
        raise ValueError("resistance must be positive; use NaN for cells that cannot be entered")
    if np.isnan(resistance[habitat]).any() or (habitat & outside).any():
        raise ValueError("a habitat cell lies on a barrier or outside the study area")


def _retained_patches(habitat, settings, cell_size):
    """Count patches and identify cells supplying capacity to the single-patch formula."""
    if settings.patches == "pixel":
        return int(habitat.sum()), habitat
    if settings.patches == "block":
        labels = block_patches(
            habitat, settings.block_size, 8 if settings.con8 else 4, cell_size=cell_size, minarea=settings.minarea
        )
        return int(labels.max()), labels != 0
    if settings.minarea is not None:
        raise ValueError(
            f"{settings.patches} patches with minarea are unsupported for nonempty habitat: "
            "the retained patch count cannot be guaranteed before Graphab is called"
        )
    from scipy import ndimage

    structure = np.ones((3, 3)) if settings.con8 else None
    count = int(
        ndimage.label(habitat, structure=structure)[1]  # pyright: ignore[reportIndexIssue]  # Omitted output gives a pair.
    )
    if settings.patches == "merged":
        return count, habitat
    # maxsize cuts within each connected clump; it never joins separate clumps.
    # Without minarea, two clumps therefore guarantee at least two patches.
    if count < 2:
        raise ValueError(
            "legacy maxsize is unsupported for a single connected habitat clump: "
            "at least two patches cannot be guaranteed before Graphab is called"
        )
    return None, habitat


def _read_result(run, metric):
    """One header line and one record, tab separated. With `-nosave` the file is in the run folder."""
    for path in (run / "result.txt", run / PROJECT / "result.txt"):
        if path.is_file():
            rows = [line.split("\t") for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if len(rows) != 2:
                raise GraphabError(f"expected one result record in {path.name}, found {len(rows) - 1}")
            names = [n.strip().lower() for n in rows[0]]
            column = names.index(metric.lower()) if metric.lower() in names else -1
            d_used = float(rows[1][names.index("d")]) if "d" in names else None
            return float(rows[1][column]), d_used
    raise GraphabError("Graphab finished without writing a result file")
