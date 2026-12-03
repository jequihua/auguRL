# Plan for Several Aims

When your budget covers one of three parcels, you can compare the amounts
of two habitat features each would protect. The parcel with some of each
can win even when neither feature alone would lead you to choose it.
Criteria and preferences are available from Python only. Try multi-objective
planning by comparing the three parcels, where you can count the plans on
one hand. Then [list the front for twelve sites](#a-front-on-twelve-sites).
Run the first example from the package folder.

```bash
python examples/several_aims.py
```

```text
--8<-- "examples/several_aims.out"
```

## Measure Both Features

Give the habitat scorer one row per parcel and a column for each feature,
A and B. Parcel 0 has 10 units of A, parcel 2 has 10 of B, and parcel 1
has 4 of each. Protecting any one parcel uses the whole budget. Name the
criteria in the order you want to read the outcomes, here A followed by B.

```python
--8<-- "examples/several_aims.py:parcels"
```

Use [`best_alone`][augurl.objective.best_alone] to find the high anchor
for each feature. Maximising A alone gives 10 on parcel 0, and maximising
B alone gives 10 on parcel 2. The empty plan supplies the low anchors,
both zero. Pass the high values to
[`anchors_for`][augurl.objective.anchors_for], then collect the outcomes
of the three complete plans in parcel order.

```python
--8<-- "examples/several_aims.py:anchors"
```

## Choose a Parcel by Preference

Give each preference the same outcomes and anchors. Read across each row
of the output for the highest value. With weights of 0.45 for A and 0.55
for B, parcel 2 wins. Giving A three times the weight of B selects parcel
0. No weights select parcel 1 because its value stays at 0.4 and at least
one of the ends scores 0.5 or more.

If you want 10 of each feature, either end parcel falls short by 10 on
one feature. Parcel 1 falls short by only 6 on each. To choose with this
aspiration, pass it to
[`PreferenceObjective`][augurl.objective.PreferenceObjective] and solve
the problem with that objective. If you need a minimum amount of A before
you compare B, set a floor on A. At 4.2 only parcel 0 qualifies. At 4,
parcel 1 qualifies too and protects more B.

```python
--8<-- "examples/several_aims.py:preferences"
```

## Check Which Plans a Search Missed

Use [`exact_front`][augurl.solve.exact_front] on this small problem. It
checks all four feasible plans, including the empty plan. All three
parcels appear on the front. Suppose your search found only the two ends.
It reached two thirds of the exact front. Under `Aspirations((10, 10))`
either end scores −1.05, while parcel 1 scores −0.66. Missing parcel 1
costs 0.39 in preference value.

```python
--8<-- "examples/several_aims.py:front"
```

## A Front on Twelve Sites

The twelve sites have different costs and amounts of habitat features A
and B. To find which trade-offs you can afford on a budget of 12, run the
second example.

```bash
python examples/two_aims.py
```

```python
--8<-- "examples/two_aims.py"
```

```text
--8<-- "examples/two_aims.out"
```

The 480 feasible plans give six outcomes on the front. Read each pair as
`(A, B)`. Weights of 2 on A and 1 on B pick `(22, 17)`. An aspiration of
20 on each feature picks `(18, 19)`, one of the two outcomes no weights
can pick. The other is `(23, 10)`. With a floor of 20 on B, only
`(14, 24)` qualifies on the front.

<figure markdown="span">
  ![The front of the small problem with three marked plans: the one a pair of weights picks, the one nearest to a wished-for level of both aims, and the one picked once a floor on one aim rules out part of the front.](../figures/preferences-on-front.svg){ width="720" }
  <figcaption>The plans that weights, an aspiration and a floor pick on the front of the twelve sites.</figcaption>
</figure>

## Save the Measured Plans

Return to the three parcels and create an [`Archive`][augurl.solve.Archive]
with the criterion names in outcome order.
Add each score and, if you want to remember how you found
the plan, a note such as `source="enumeration"`. The first line of
`plans.jsonl` holds the names. Each following line holds the choices,
outcome and note for one measurement. Read the archive back to recover
all four records or ask for its front to get the three parcel records.

```python
--8<-- "examples/several_aims.py:archive"
```

The example uses a temporary folder. To keep the archive, save it in an
existing folder of your own.

## What the Package Does Not Do

To list the exact front, the package must score every feasible plan.
The package has no search for a front on a larger problem. The package
authors have not trained a policy with a preference as its objective.

## Where Next

- Read [Several Outcomes of One Plan](../concepts/several-outcomes.md) for the definitions of anchors, preferences and the front.
- Learn how to minimise shortfall against habitat targets in [Designation: Choose Sites to Protect](designation.md).
