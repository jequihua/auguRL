# Figure: What PC Adds Up

## Where It Stands

`concepts/connectivity.md`, section "What N, PC and EC Measure", directly after its first block of the language `text`.

## Purpose

Show that the measure is a sum over pairs of patches, and why a restored site raises it twice: as a patch of its own and through its links.

## The One Message

Each patch counts, and each pair of patches counts by how likely movement between them is.

## What It Shows

Two panels on the made-up case of the lessons, drawn as patches and links, not as a map: circles for patches at their places on the grid, a line between two patches whose width follows their dispersal probability, with the probability written beside it. Pairs below the cutoff have no line.

Left: before, the two habitat cells, with no line between them. Right: after restoring candidate 3, three patches and the link that appears. Under each panel the numerator N.

## Data

From the problem of the lesson, for the empty plan and for the plan that restores candidate 3.

- `cutoff`: the smallest probability that is kept.
- `before`, `after`: each with `patches` (a label and the column and row of its cell), `links` (two labels and the probability, rounded to three decimal places, only where it is at or above the cutoff) and `n` (the numerator, rounded to four decimal places).

The probability of a pair is found by scoring that pair of cells alone, on the resistance of the state of the plan.

## Labels

- `Before`
- `After restoring candidate 3`
- `N`
- `patch`
- `restored patch`

## What a Reviewer Looks For

- Each numerator differs by less than 0.002 from the count of patches plus twice the sum of the link probabilities shown.
- A pair below the cutoff has no line.
- The restored patch is told from the others by more than colour.

## Caption

The patches and links that the numerator adds up on the made-up case of the lessons, before and after one restoration. A pair below the cutoff has no link.

## Alternative Text

Two panels of patches and links. Before, two habitat patches stand far apart with no link, and the numerator N is 2. After restoring candidate 3, a third patch appears with a link to its neighbour, and N rises.
