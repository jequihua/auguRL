# Figure: Before and After the Plan

## Where It Stands

`get-started/first-plan.md`, section "Read the Result", after the output.

## Purpose

Tie the number the script prints to something the reader can see.

## The One Message

Restoring two sites more than doubles the probability of connectivity of this landscape.

## What It Shows

Two small maps of the case side by side, as the map of the case draws it but without the shading of resistance and without the scale. Left: the empty plan, the two habitat cells. Right: the chosen plan, with the two restored candidates drawn as habitat and marked as chosen; the two candidates not chosen stay outlined. Under each map its PC. Between or under the maps the gain in per cent.

## Data

The problem, the empty plan and the plan of `greedy` of the example of the lesson, made with the same parameters as `examples/first_plan.py`.

- `shape`, `habitat`, `candidates` as in the map of the case.
- `chosen`: the identifiers of the restored candidates.
- `pc_empty`, `pc_plan`: rounded to eight decimal places, as the example prints them.
- `gain_percent`: rounded to one decimal place.

## Labels

- `Empty plan`
- `Chosen plan`
- `PC`
- `Gain`
- `restored`

## What a Reviewer Looks For

- The two maps are the same size and the same place of the grid, so that only the plan differs.
- The numbers equal those of the example's output.
- A restored cell is told from an original habitat cell by more than colour.

## Caption

The empty plan and the plan that the greedy solver chose.

## Alternative Text

Two maps of the made-up case. On the left the empty plan with two habitat cells. On the right the chosen plan, where candidates 0 and 3 are restored. The probability of connectivity under each map shows a gain of about 135 per cent.
