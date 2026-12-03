# Figure: Reading the Judged Table

## Where It Stands

`get-started/first-training.md`, section "Continue and Judge", after the paragraph on the kinds of rows.

## Purpose

Turn fourteen rows of numbers into the one comparison the reader should make.

## The One Message

Compare where the preferred plan lands with where the random plans land; the draws show how sure the policy is.

## What It Shows

One horizontal axis of gain in per cent. Three rows above it, one for each kind of plan: the preferred plan as one large mark, the ten draws as ten small marks, the three random plans as three marks of another shape. Marks at the same value are stacked, not hidden. A short note under the axis, the last label of the list, says that this is one short training.

## Data

Recorded once from the lesson's own commands after the second iteration, with the settings of the lesson; kept and not made again by the tests, because a trained policy can differ between machines.

- `rows`: for each plan of `results.json` its `kind` (`preferred` for the method `preferred_policy`, `draw` for `sampled_policy`, `random` for `random`), its `seed` (none for the preferred plan) and its `gain_percent` under the scores of `python_training`, rounded to one decimal place.
- `source`: `recorded`.

## Labels

- `Preferred plan`
- `Ten draws from the policy`
- `Three random plans`
- `Gain over the empty plan (%)`
- `one short training; yours will differ`

## What a Reviewer Looks For

- Fourteen marks: one, ten and three.
- The three kinds differ in shape, not only in colour.
- Stacked marks can be counted.
- The note is present, so that nobody takes the picture for a result.

## Caption

The fourteen judged plans of one short training, by their gain.

## Alternative Text

Dot chart of the gain of fourteen judged plans on one axis: the preferred plan of the policy, ten plans drawn from the policy and three random plans. It comes from one short training and is an example of how to read the table.
