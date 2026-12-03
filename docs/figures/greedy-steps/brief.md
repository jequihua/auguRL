# Figure: The Two Steps of the Greedy Solver

## Where It Stands

`get-started/first-plan.md`, section "Choose the Sites", after the paragraph on the solvers.

## Purpose

Show how a greedy solver decides, so that "the largest immediate gain" is a picture.

## The One Message

At each step the solver scores every remaining candidate and takes the best one.

## What It Shows

Two small bar charts side by side on one shared scale of the gain over the empty plan in per cent. Step 1: four bars, one for each candidate restored alone; the best is marked as chosen. Step 2: three bars, one for each remaining candidate added to the first choice; the best is marked. Each bar carries its value above it and the candidate's number beneath it.

## Data

From the problem of the lesson, made with the same parameters as `examples/first_plan.py`.

- `step_1`: for each candidate its `id` and the `gain_percent` of the plan that restores it alone.
- `first`: the identifier chosen at step 1.
- `step_2`: for each remaining candidate its `id` and the `gain_percent` of the plan that restores it with the first.
- `second`: the identifier chosen at step 2.

Each gain is the gain in PC over the empty plan in per cent, rounded to one decimal place.

## Labels

- `Step 1`
- `Step 2`
- `chosen`
- `Gain over the empty plan (%)`
- `Candidate`

## What a Reviewer Looks For

- Both charts share one scale that starts at zero, so that bar heights compare.
- The chosen bar is marked by more than colour.
- The second chart shows three bars, not four.
- Every bar carries its value, so that bars of almost equal height are read by their numbers.
- The value of the chosen bar of step 2 equals the gain that the example prints.

## Caption

The gain of each candidate at the two steps of the greedy solver.

## Alternative Text

Two bar charts of the gain in connectivity over the empty plan. In step 1 each of four candidates is restored alone, and candidate 3 gives the highest value. In step 2 each remaining candidate is added to it, and candidate 0 gives the highest value.
