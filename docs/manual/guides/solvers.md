# Solve Without Learning

You can choose sites without training a policy. Use a random
plan for a comparison, greedy search to build a plan one choice at a time,
or enumeration to find the best complete plan on a small case.

## Choose a Solver

Give each solver the same problem. It supplies the available choices, the
budget and the objective. The table assumes an unlimited search. The
random solver and local search both use the seed `42` unless you choose another.

| Solver | What else it needs | What it returns | How the effort grows |
| --- | --- | --- | --- |
| [`random_plan`][augurl.solve.random_plan] | A seed to repeat the draws | One complete plan, with a choice drawn uniformly from those available at each step | One draw per choice and one score for the whole plan |
| [`greedy`][augurl.solve.greedy] | No extra input | A complete plan built by taking the largest immediate gain, even if every gain is zero or negative | One score for the empty plan, then one per available choice at each step |
| [`greedy_gain_per_cost`][augurl.solve.greedy_gain_per_cost] | The name of the account to price each choice in | A complete plan built by taking the largest gain per unit charged to that account. A free choice with a positive gain ranks first. | As many score requests per step as greedy |
| [`local_search`][augurl.solve.local_search] | A feasible starting plan and a seed for the order of trials | A plan that no single addition or exchange for an unselected unit improves | Each improvement starts a new round of additions and exchanges |
| [`enumerate_plans`][augurl.solve.enumerate_plans] | A problem whose feasible sets can be built in sorted choice order, as in restoration and designation | A highest-scoring complete plan | One score per complete plan. The number of plans can grow exponentially with the number of units. |
| [`greedy_local`][augurl.solve.greedy_local] | To reuse gains, the objective must declare nonempty `linear_terms` and the scorer must identify affected choices through `affected_actions`. | A greedy plan and the order of its choices | Measures all initial choices when starting from scratch. On later steps it can reuse gains for unaffected choices. If either condition is missing, it remeasures every available choice. |
| [Designation integer programme](designation.md) | Habitat amounts, costs, targets, weights and a money budget | A feasible plan and a bound on the least possible shortfall | Each selectable unit adds a yes-or-no decision. The search may visit exponentially many combinations. |

Set `max_evaluations` to a positive integer to cap ordinary score requests
in any of the first six solvers. Requests count even when the score comes
from the cache. At the limit, greedy can return a partial plan, including
a choice from a step it did not finish comparing. Enumeration returns the
best complete plan it visited. The integer programme has its own limits.

## Compare Restoration Plans

Run the example from the package folder.

```bash
python examples/solvers.py
```

```python
--8<-- "examples/solvers.py"
```

```text
--8<-- "examples/solvers.out"
```

Every candidate costs one selection here, so ranking by gain per selection
gives the same choices as ranking by gain. Local search starts with the
random pair and finishes with sites `0` and `3`. Enumeration confirms
that this pair attains the highest probability of connectivity (PC)
among the complete plans. To compare plans under one
recipe, [`rescore_plans`][augurl.solve.rescore_plans] takes the plan from
each result and requests a fresh score from the common problem.

## Save and Continue a Greedy Search

Only `greedy_local` accepts `on_choice`, `state` and `should_stop`.
Pass a function as `on_choice` to save the state after each new choice.
In this example the first saved file triggers `should_stop`. Pass its
contents as `state` to continue with the next choice.

```bash
python examples/greedy_checkpoint.py
```

```python
--8<-- "examples/greedy_checkpoint.py"
```

```text
--8<-- "examples/greedy_checkpoint.out"
```

To save a state, use a single scorer and a built-in objective, either the
weighted sum or the designation shortfall. On continuation the solver checks the
landscape, units, interventions, budget, objective and scorer settings
against the saved state. You must also restore any private scorer inputs
it cannot check. Replaying the saved choices and checking retained gains
with `check_gains=True` have separate counts from `max_evaluations`.

On the case above, the positive [cutoff](../reference/glossary.md#cutoff)
lets the scorer identify the choices whose gains might have changed. The
solver keeps the other gains and scores close contenders again. With block
patches and a minimum patch area (`minarea`), it scores every available
choice again at each step.

The solver compares 64-bit scores. A retained gain can differ in the last
digit from a fresh one when capacities in a raster span many orders of
magnitude. Case folders do not supply such a range. If you supply
one-choice scores from full evaluations, or another solver has already
filled the problem's score cache, replay can also differ in the last
digits and change a close choice.

## Where Next

- Compare a greedy plan's shortfall with the integer programme's bound in [Designation: Choose Sites to Protect](designation.md).
- Read [What a Problem Is](../concepts/problem.md) for the choices, scores and objective a solver uses.
