# Figure: The Made-Up Case

## Where It Stands

`get-started/first-plan.md`, section "Create the Case", after the paragraph on the case folder.

## Purpose

Let the reader see the three inputs of a case before any of them is used.

## The One Message

A case is a grid of travel costs, a few habitat cells, and the candidate sites you may restore.

## What It Shows

The grid of twelve by twelve cells of the lesson's case, drawn once, large. Each cell is shaded by its resistance, light for cheap and dark for costly, with a short scale of shades beside the grid that carries no numbers. The habitat cells are drawn in the habitat colour with a clear outline and are not part of the scale. The four candidate polygons are outlined and carry their numbers 0 to 3 on small badges. North is up, as the rasters have it.

## Data

The case that `write_synthetic_case` makes with `size=12` and `seed=1`, loaded as the example of the lesson loads it.

- `shape`: rows and columns.
- `resistance`: one list of numbers for each row, from the top.
- `habitat`: one list of 0 and 1 for each row, from the top.
- `candidates`: for each polygon its `id` and the cells it covers, each as a row and a column counted from the upper left.

## Labels

- `Habitat`
- `Candidate`
- `Resistance`
- `low`
- `high`

## What a Reviewer Looks For

- The habitat cells and the candidates are found at once against the shading.
- The numbers of the candidates are legible and belong to the right polygons.
- The shading alone is not asked to carry exact values; the scale says low and high.
- The cells are square.

## Caption

The made-up case of this lesson: resistance, habitat and the four candidates.

## Alternative Text

Map of the made-up case: a grid of twelve by twelve cells shaded by resistance, two habitat cells far apart, and four numbered candidate polygons of one cell each.
