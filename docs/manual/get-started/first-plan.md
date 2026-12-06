# A First Plan

Choose two sites to restore and measure how much your [plan](../reference/glossary.md#plan)
improves habitat connectivity.

In this small restoration problem, a habitat raster marks the cells that are
habitat and a resistance raster gives the cost of crossing each cell. Restoring
a candidate site turns its cells into habitat. [Connectivity](../concepts/connectivity.md)
measures how likely an animal is to move between habitat cells.

From the package folder, run the example in the
environment you activated during [installation](install.md).

```bash
python examples/first_plan.py
```

This command runs the whole example, which the following sections explain part by part.

## Create the Case

```python
--8<-- "examples/first_plan.py:case"
```

The temporary [case folder](../reference/glossary.md#case-folder) holds a habitat
raster, a resistance raster, a cost raster and four
[candidate](../reference/glossary.md#candidate) polygons. The seed gives you
the same sites each time you run the example.

<figure markdown="span">
  ![Map of the made-up case: a grid of twelve by twelve cells shaded by resistance, two habitat cells far apart, and four numbered candidate polygons of one cell each.](../figures/case-map.svg){ width="720" }
  <figcaption>The made-up case of this lesson: resistance, habitat and the four candidates.</figcaption>
</figure>

The example removes its temporary folder when it finishes. To inspect the files,
use the command from [A First Training](first-training.md) in an empty working
folder. It creates the same case in `my_case` with three rasters
(`my_case_habitat.tif`, `my_case_resistance.tif` and the cost raster
`my_case_cost.tif`, which this lesson does not use) and a candidate shapefile,
`my_case_candidates.shp`, with its companion files `my_case_candidates.shx`,
`my_case_candidates.dbf` and `my_case_candidates.prj`.

```bash
python -c "from augurl.io.synthetic import write_synthetic_case; write_synthetic_case('my_case', size=12, seed=1)"
```

## Load the Problem

```python
--8<-- "examples/first_plan.py:problem"
```

With a [budget](../reference/glossary.md#budget) of two selections, you can restore
two polygons. To measure the probability of connectivity ([`PC`](../reference/glossary.md#pc)),
the scorer uses a dispersal probability of `0.01` at six cost units and leaves
out pairs of patches with a probability below `0.001`.

## Measure Connectivity before Restoration

```python
--8<-- "examples/first_plan.py:empty_plan"
```

The empty plan leaves all four sites untouched. Its [score](../reference/glossary.md#score)
holds the starting PC in `empty.objective`.

## Choose the Sites

```python
--8<-- "examples/first_plan.py:solver"
```

The [`greedy`][augurl.solve.greedy] solver picks the candidate that raises PC
the most, then compares the remaining candidates with that first site restored.

You can [choose sites without training](../guides/solvers.md) using `greedy`,
local search or a random plan. On a small problem you can also try every plan.
Each of these methods scores plans directly. A policy learns from many scored
plans and then chooses sites without scoring the alternatives at each step.
The lessons start with `greedy` because its choices are the simplest to follow.

<figure markdown="span">
  ![Two bar charts of the gain in connectivity over the empty plan. In step 1 each of four candidates is restored alone, and candidate 3 gives the highest value. In step 2 each remaining candidate is added to it, and candidate 0 gives the highest value.](../figures/greedy-steps.svg){ width="720" }
  <figcaption>The gain of each candidate at the two steps of the greedy solver.</figcaption>
</figure>

## Read the Result

```python
--8<-- "examples/first_plan.py:result"
```

```text
--8<-- "examples/first_plan.out"
```

<figure markdown="span">
  ![Two maps of the made-up case. On the left the empty plan with two habitat cells. On the right the chosen plan, where candidates 0 and 3 are restored. The probability of connectivity under each map shows a gain of about 135 per cent.](../figures/plan-before-after.svg){ width="720" }
  <figcaption>The empty plan and the plan that the greedy solver chose.</figcaption>
</figure>

The [gain](../reference/glossary.md#gain) of `135.1%` means that restoring sites
`0` and `3` more than doubles connectivity compared with the empty plan. The
script closes the problem to release the scorer, then removes the case folder.

## Where Next

- Train a policy to choose sites on the same made-up landscape in [A First Training](first-training.md).
- See how the choices become a score in [What a Problem Is](../concepts/problem.md).
- Compare greedy search with the other solvers in [Solve Without Learning](../guides/solvers.md).
