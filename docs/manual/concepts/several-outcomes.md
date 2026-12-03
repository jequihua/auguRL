# Several Outcomes of One Plan

One plan can protect more of a habitat while leaving less money for other
work. You can keep both outcomes in their own units, see which plans offer
a trade-off and choose among them with a preference.

Planning for several aims at once is called multi-objective optimisation.
On the front, also called the Pareto front, improving one aim means
giving up something on another.

## Criteria and Anchors

A criterion is a named objective for which a higher value is better.
[`Criteria`][augurl.objective.Criteria] evaluates at least two on the same
scored plan. The resulting outcome holds one finite value per criterion,
in the order you gave them.

Anchors put outcomes with different units on a common scale. For criterion
`i`, let `x[i]` be its outcome value, `lo[i]` and `hi[i]` its low and high
anchors, and `gain[i]` its unitless gain. Each high anchor must exceed its
low anchor.

```text
gain[i] = (x[i] - lo[i]) / (hi[i] - lo[i])
```

The low anchor gives zero gain and the high anchor gives one. Gains can
extend beyond either end. [`anchors_for`][augurl.objective.anchors_for]
takes the low values from the empty plan. One source of high values is
[`best_alone`][augurl.objective.best_alone], which runs your solver once
with each criterion as its sole objective.

## Three Ways to Express a Preference

A preference assigns the outcome one value, with larger values preferred.
[`PreferenceObjective`][augurl.objective.PreferenceObjective] makes that
value the objective of a planning problem.

Use [`Weights`][augurl.objective.Weights] when you can say how much gain
on one criterion is worth giving up for gain on another. Give each criterion
a nonnegative weight `w[i]`, with a finite positive sum. Here `share[i]`
is its share of the total weight, `sum` adds terms over the criteria and
`value` is the preference value.

```text
share[i] = w[i] / sum(w)
value = sum(share[i] * gain[i])
```

Use [`Aspirations`][augurl.objective.Aspirations] when you care most about
the aim furthest behind its desired level. For each criterion, `level[i]`
is the desired outcome in its own units, `factor[i]` is a positive weight
(one by default), and `margin[i]` is its weighted distance above or below
that level in anchor ranges. The minimum takes the smallest margin.
The nonnegative setting `rho` (default `0.05`) sets how much the sum of
all margins contributes.

```text
margin[i] = factor[i] * (x[i] - level[i]) / (hi[i] - lo[i])
value = min(margin) + rho * sum(margin)
```

Use [`Floors`][augurl.objective.Floors] when a plan should lose value for
missing a minimum on any specified criterion. Each `floor[i]` is in the
criterion's units. In the sum, skip criteria without a floor. The term
`max` counts only what is missing, `shortfall` adds those deficits in
anchor ranges, `base` is the value of a second preference and `penalty`
is the positive cost of a miss (default `10`).

```text
shortfall = sum(max(0, floor[i] - x[i]) / (hi[i] - lo[i]))
value = base                             if every stated floor is met
value = base - penalty * (1 + shortfall)  otherwise
```

An outcome exactly at a floor meets it. Missing even one floor incurs the
fixed penalty as well as the part that grows with the shortfall.

## The Front and What a Search Reaches

One outcome dominates another when it is at least as good on every criterion
and better on at least one. The front contains the outcomes that no other
outcome in the set dominates. With two criteria, a supported point is one
on the front that a weighted sum can choose, including in a tie. A point
below the line joining two other front points can still offer a trade-off
that matters to you, even though weights cannot select it.

<figure markdown="span">
  ![Scatter chart of every feasible plan of a small problem by two aims. Most points lie below and to the left of a stepped line that joins the plans of the front. Two points of the front are marked as ones that no weights would pick.](../figures/front.svg){ width="720" }
  <figcaption>Every feasible plan of the twelve sites of the guide, and the front.</figcaption>
</figure>

For two or three criteria, [`hypervolume`][augurl.solve.hypervolume]
measures the area or volume covered between outcomes and a common reference
point. Each outcome above the reference in every coordinate contributes a
rectangle or box. Overlap counts once. Use the same reference and units
when comparing sets of plans.

If you know the exact front, [`reached_share`][augurl.solve.reached_share]
gives the fraction of its distinct outcomes that a found outcome matches or
exceeds in every coordinate. The comparison uses the values as given, down
to the last digit. For one preference and set of anchors,
[`regret`][augurl.solve.regret] gives the best exact preference value
minus the best found. A search can have zero regret while missing much of
the front. Both measures need a nonempty exact set. Finding no outcomes
gives zero reached share and infinite regret.

[Plan for Several Aims](../guides/several-aims.md) compares these measures
for three parcels. These tools are available from Python. On small problems,
[`exact_front`][augurl.solve.exact_front] scores every feasible plan by
default, including the empty plan and unfinished plans, and keeps the
outcomes in memory. The package has no search for a front on larger
problems. Training with a preference as the objective has not been tried.
