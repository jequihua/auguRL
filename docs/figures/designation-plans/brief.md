# Figure: Two Plans for the Made-Up Designation Landscape

## Where It Stands

`guides/designation.md`, section "A Made-Up Landscape", directly after the text that reads the output of the example.

## Purpose

Show the landscape of the example and why the greedy plan leaves more unmet than the exact plan.

## The One Message

With the same budget, the two plans protect different sites, and one leaves a smaller share of the targets unmet.

## What It Shows

Three parts.

Left and middle: the 40 sites as a grid of five rows of eight squares, twice. The place of a site in the grid is only its number, read row by row; the family has no geometry. In each square the cost of the site is written small. In the left grid the sites of the greedy plan are marked as protected, in the middle grid those of the exact plan.

Right: for each plan and each feature a bar of the amount protected against a line at the target, and under the bars the shortfall of the plan.

## Data

From `build_problem()` of the example `designation_landscape.py`, with the plan of `greedy` and the plan of `solve_designation`.

- `features`: the two names.
- `sites`: for each site its `id`, `cost` and the two `amounts`.
- `budget`, `targets`.
- `greedy`, `exact`: each with `sites` (the identifiers protected), `protected` (the amount of each feature) and `shortfall`, rounded to six decimal places as the example prints it.

## Labels

- `Greedy plan`
- `Exact plan`
- `Target`
- `Shortfall`
- `protected`
- `cost`

## What a Reviewer Looks For

- Both grids show the same 40 sites in the same places.
- The cost of the marked sites of each plan does not pass the budget.
- The shortfalls equal those of the example's output, and the greedy one is the larger.

## Caption

The sites that the greedy plan and the exact plan protect, and what each leaves unmet. The grid only arranges the forty sites by number.

## Alternative Text

Two grids of forty sites show which sites the greedy plan and the exact plan protect within the same budget. Bars beside them compare the protected amount of two features with their targets. The greedy plan leaves a larger shortfall than the exact plan.
