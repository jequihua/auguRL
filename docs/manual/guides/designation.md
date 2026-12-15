# Designation: Choose Sites to Protect

You can choose which sites to protect with a fixed budget and measure how
much of each habitat target the plan leaves unmet. Compare a greedy plan
with the designation integer programme to see how much another choice of
sites could improve it.

Conservation planners call the sites planning units. Each has a cost and
an amount of each habitat feature. You set a target for each feature and
a budget for protection. A plan is the set of sites you choose to protect
within that budget. In a minimum-shortfall formulation, the objective is
to minimise the shortfall, the weighted mean of the fractions of the
targets left unmet.

## Set the Targets and Budget

Give [`designation_problem`][augurl.families.designation.problem.designation_problem]
one row of habitat amounts per site and one column per feature, in the order
of the targets. The row number, starting at zero, identifies the site. Each
site costs money to protect. Sites you name in `initially_protected`
already count towards the targets at no charge, and `excluded` rules sites
out for new acquisitions.

Here meadow and marsh each have a target of six units and equal weight.
Site `0` costs the whole budget and supplies four units of each feature.
Sites `1` and `2` each cost half the budget and supply six units of one
feature apiece. Run the example from the package folder.

```bash
python examples/designation.py
```

```python
--8<-- "examples/designation.py"
```

```text
--8<-- "examples/designation.out"
```

The [`greedy`][augurl.solve.greedy] solver chooses site `0` because it
makes the largest immediate gain. Each target is then one third short.
The problem maximises the negative of the weighted mean of the unmet
fractions. Negate `score.objective` to read the plan's shortfall as a
positive number or zero. An excess of meadow cannot make up for missing
marsh.

## Read the Certificate

[`solve_designation`][augurl.families.designation.exact.solve_designation]
minimises the same shortfall. Its `objective` is the solver's shortfall
for a feasible plan, and `bound` is its reported lower bound on the best
possible shortfall. Read `gap` as the raw difference `objective - bound`.
A positive gap gives an upper limit on how much the plan could improve.
The certificate check accepts a bound up to `1e-5` above the objective,
so a small negative gap means the two agree within that tolerance.
The solver works to about one millionth. Its `objective` can differ from
the scored shortfall of its plan by that much, and the plan's shortfall
can exceed the best achievable shortfall by that much. The certificate
checks allow `1e-5` to account for these differences. Here
the value and bound are both zero to the precision shown. Protecting
sites `1` and `2` meets both targets within budget. Several plans
may attain the same minimum.

Pass the greedy shortfall and the integer programme's result to
[`regret_bracket`][augurl.families.designation.exact.regret_bracket].
The endpoints bound the extra shortfall from choosing the greedy plan.
For the lower endpoint, subtract the integer programme's shortfall from
the greedy shortfall and take zero if the difference is negative. For
the upper endpoint, subtract the bound instead. Here both give one third
to the precision shown. Solver tolerances can put the upper endpoint
slightly below the lower one.

Set `time_limit` in seconds or `node_limit` in search nodes to limit the
integer programme. At a limit it can return a feasible plan and a bound
with a gap still open. If it lacks either, it raises
[`CertificateError`][augurl.families.designation.exact.CertificateError].

## A Made-Up Landscape

Each of the 40 sites costs between 1 and 5 to protect. With a budget of
14, aim to protect 61 units of meadow and 59 of marsh. Give the two
targets equal weight.

```bash
python examples/designation_landscape.py
```

```python
--8<-- "examples/designation_landscape.py"
```

```text
--8<-- "examples/designation_landscape.out"
```

The `greedy` solver ranks affordable sites by gain alone. It protects
four sites and leaves a shortfall of about 0.45. Ranking by
gain per unit of money, [`greedy_gain_per_cost`][augurl.solve.greedy_gain_per_cost]
protects nine sites and leaves about 0.07. The integer programme also
protects nine sites and leaves about 0.03. Its lower bound equals that
shortfall to the six decimal places shown. Both ends of the regret
bracket put the extra shortfall of the greedy plan at about 0.42.

<figure markdown="span">
  ![Two grids of forty sites show which sites the greedy plan and the exact plan protect within the same budget. Bars beside them compare the protected amount of two features with their targets. The greedy plan leaves a larger shortfall than the exact plan.](../figures/designation-plans.svg){ width="720" }
  <figcaption>The sites that the greedy plan and the exact plan protect, and what each leaves unmet. The grid only arranges the forty sites by number.</figcaption>
</figure>

## Train a Policy for the Landscape

With the `rl` extra installed, call [`train_run`][augurl.rl.run_training.train_run]
to train on the same landscape and save the policy in a run folder, as
you would for [a problem of your own](own-problem.md#7-train-a-policy-and-continue-the-run).
The function [`designation_features`][augurl.families.designation.features.designation_features]
gives the policy its observations, including which sites it can still
choose, their costs relative to the budget and the unmet fraction of
each target.

```bash
python examples/train_designation.py
```

```python
--8<-- "examples/train_designation.py"
```

```text
--8<-- "examples/train_designation.out"
```

The summary records two iterations in one launch, ending at
`iteration_limit`. This short run shows how to train a policy and gives
no score for its plans. The example removes its temporary run folder
on exit.

Use Python for designation. The training command accepts connectivity
cases only.

### Choose what to observe between scores

With `scoring="end_only"`, `designation_features` uses the last
scored habitat amounts until the plan is complete. It still updates
the selected sites, legal choices and remaining budget after each
choice. Keep this function to replay a policy trained with it.

To see the current shortfall, start a new run. Have `prepare` return
the problem factory and
[`designation_plan_features`][augurl.families.designation.features.designation_plan_features]
as the feature function. It sums the protected amounts at each
observation, counting initial reserves once. Contributions,
gains and gain per cost then reflect the current plan. This takes
extra arithmetic. The policy still earns zero before the final choice
with `end_only`. With `every_step`, both functions use current amounts.

The current-plan calculation requires the standard
[`HabitatEvaluator`][augurl.families.designation.habitat.HabitatEvaluator]
and [`ShortfallObjective`][augurl.families.designation.shortfall.ShortfallObjective].
For subclasses, supply your own complete feature function. You can
[inspect the rows and add columns](own-problem.md#inspect-unit-observations-before-training)
before training.

## Where Next

- [Solve Without Learning](solvers.md) compares the scoring effort and guarantees of the other solvers.
- [Plan for Several Aims](several-aims.md) shows how to compare the habitat features a plan protects.
