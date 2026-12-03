# What a Problem Is

To compare two plans, you need to know what each changes, what it costs
and which result counts as better. A [`Problem`][augurl.problem.Problem]
sets those rules for every plan on the same landscape.

## The Six Parts of a Problem

| Part | In Python | Role |
| --- | --- | --- |
| Landscape | [`Landscape`][augurl.core.Landscape] | The starting grid of square cells holds named layers. Each layer gives one value per cell, such as habitat or resistance. |
| Units | [`Units`][augurl.core.Units] | Each unit is a site you can choose by its identifier. Conservation planners call these sites planning units. A unit can be a single cell or a polygon covering parts of several cells. |
| Interventions | [`Intervention`][augurl.core.interventions.Intervention] | An intervention says where a choice is eligible, what it changes and which accounts it charges. For example, [`SetLayers`][augurl.core.SetLayers] sets named layers to given values. |
| Budget | [`Budget`][augurl.core.Budget] | The budget limits spending in each account. One account can count selections while another tracks money. |
| Scorer | [`Evaluator`][augurl.evaluate.Evaluator] | A [scorer](../guides/scorer.md) measures the state after the choices and returns named signals with units. A problem can have several scorers if their names and signals are distinct. |
| Objective | [`Objective`][augurl.objective.Objective] or a class of your own | The objective combines signals and account balances into one number. A larger value means a better plan. |

## From Choices to a Score

A [`Plan`][augurl.core.Plan] is a set of choices. Each pairs an intervention
name with a unit identifier, so the order in which you picked the sites
does not change the plan. Calling `problem.score(plan)` does three things.

1. **Render.** The problem applies the choices to copies of the original
   layers. The resulting state also records protected units and the
   amount left in each account.
2. **Measure.** The scorer supplies the signals for that state. The
   package checks that each has a finite value and a unit, then applies
   any checks registered for that signal.
3. **Combine.** The objective reads the signals and balances it needs.
   The returned [`Score`][augurl.problem.Score] keeps the plan, state and
   signals alongside the objective value.

<figure markdown="span">
  ![Diagram of a problem. Six parts stand in a row: landscape, units, interventions, budget, scorer and objective. Below, a plan passes through three steps. Render applies it to the landscape and gives a state, measure gives signals, and combine gives the score.](../figures/problem-parts.svg){ width="720" }
  <figcaption>The six parts of a problem and the three steps that turn a plan into a score.</figcaption>
</figure>

A plan records what you do and where you do it. Its score describes the
landscape after you have applied every choice. A plan has no dates or times,
so it cannot represent a landscape that changes between choices or a benefit
that depends on when you choose a site.

In this three-tile problem, each tile contributes its weight with the
sign of its face. From left to right, the faces are +1, -1 and +1, and the
weights are 5, 3 and 2. Clearing a tile removes its contribution and spends one
of the two available selections.

```python
--8<-- "examples/score_a_plan.py"
```

```text
--8<-- "examples/score_a_plan.out"
```

The first tile contributed five points. Clearing it leaves one selection
and two tiles worth minus three and plus two points. Their total is both
the signal measured in points and the value used to compare plans.

## What a Problem Family Supplies

A problem family defines the layers, interventions, scorers and objective
for one kind of planning. It sets checks on its signals and can supply
reference values for them. The connectivity family restores habitat and
by default ranks plans by the [probability of connectivity](connectivity.md).
The designation family protects sites and ranks plans by how far the
protected amounts of habitat fall short of their targets.

Greedy search, local search and enumeration use the problem's available
choices and scores. They can work with either family or with [one you
define in Python](../guides/own-problem.md). The integer programme uses the targets and costs of
the designation family.

Training also needs an observation, the information a policy sees when
choosing a site. The family supplies raster layers for cells or a row
of measurements for each polygon.
When each choice is scored and the scale is positive, its reward is the
change in objective divided by the fixed [reward scale](training.md).
