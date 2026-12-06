# Restore within a Money Budget

When restoration costs vary from cell to cell, put them in a cost raster
in your case folder and set a money budget to limit what a plan can spend.
The loader, [`load_problem`][augurl.io.load_problem], prices each candidate
before you run a solver or train a policy.

## Prepare the Cost Raster

In the `my_case` folder, save `my_case_cost.tif` as a single-band raster on
the same grid and in the same coordinate system as the habitat raster.
Give each cell its restoration cost, using the same currency unit throughout.

A candidate's cost is the sum of the costs of the
[cells it turns into habitat](case-folder.md#check-the-candidates).
The loader counts and checks only cells that start outside habitat and have
at least half their area inside the candidate polygon. If any of these costs
is missing, negative or non-finite, the loader refuses the case and names
the affected candidates. It stores each candidate's total as the attribute
`restoration_cost`.

## Compare Plans within the Budget

Run `python examples/money_budget.py` from the package folder to compare
the solvers on the same case with the same money budget.

```python
--8<-- "examples/money_budget.py"
```

```text
--8<-- "examples/money_budget.out"
```

The [greedy search by gain](solvers.md) spends 1,150 on two candidates.
After it selects candidate `3`, candidates `0`, `1` and `2` offer the same
gain. The search ranks candidates by gain alone and breaks the tie by
taking the candidate with the lowest identifier, `0`, even though it
costs the most.
Greedy search by gain per cost and enumeration both restore three
candidates for 600 and achieve a higher gain.

## Train with a Money Budget

Use these settings to train a policy on `my_case` with a money budget.

```yaml
--8<-- "examples/settings/money_budget.yaml"
```

Under `budget`, set `money` in the currency of the cost raster. Add
`selections` alongside `money` to limit both spending and the number of
candidates. The [policy](../concepts/training.md) sees the share of the
money budget left and each candidate's cost as a share of the original
money budget. Judging chooses only plans within the budget. Training
refuses to continue a run if its cost raster has changed.

## Where Next

- Look up budget values in [The Case and the Plan](../reference/settings.md#the-case-and-the-plan).
- Start a run or judge a saved policy with [Train, Continue and Judge](train.md).
