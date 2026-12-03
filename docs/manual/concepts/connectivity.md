# Connectivity and Its Scorers

You can compare restoration plans by how much habitat they connect. Two patches
with the same area contribute more to connectivity when it costs less to travel
between them.

## Patches and Travel Cost

With pixel patches, each habitat cell is a patch of its own. With [block patches](../guides/block-patches.md),
habitat cells that touch by a side or a corner form one patch inside each
square of a fixed grid. Travel within a block patch costs nothing, so changing
the block size can change the score.

Each cell has a resistance, the cost of moving through it. A step to a cell
across a side costs the mean of the two resistances. A diagonal step costs
about 1.41 times that mean. A path can go around a barrier but cannot enter it.
The cheapest path between two patches gives their distance in cost units. Cell
size in metres enters the area calculation only.

The dispersal distance `D` is the travel cost at which movement has probability
`p`. For patches `i` and `j` with least-cost distance `d(i,j)`, the dispersal
probability `P(i,j)` falls exponentially as the cost grows.

```text
P(i,j) = p ^ (d(i,j) / D)
```

<figure markdown="span">
  ![Two panels. On the left a row of four cells with habitat at both ends and resistances 1, 3, 3 and 1; the path between the ends costs 7. On the right a falling curve of dispersal probability against travel cost, which passes through 0.5 at the dispersal distance 3 and gives about 0.2 at cost 7.](../figures/cost-to-probability.svg){ width="720" }
  <figcaption>The cost of the cheapest path sets the dispersal probability.</figcaption>
</figure>

## What N, PC and EC Measure

The numerator `N` counts every ordered pair of patches, including each patch
paired with itself. Write `c[i]` and `c[j]` for the capacities of the two
patches, usually their habitat areas. Each term weights the product of those
capacities by the pair's dispersal probability `P(i,j)`.

```text
N = sum over i and j of c[i] * c[j] * P(i,j)
```

<figure markdown="span">
  ![Two panels of patches and links. Before, two habitat patches stand far apart with no link, and the numerator N is 2. After restoring candidate 3, a third patch appears with a link to its neighbour, and N rises.](../figures/pairs-add-up.svg){ width="720" }
  <figcaption>The patches and links that the numerator adds up on the made-up case of the lessons, before and after one restoration. A pair below the cutoff has no link.</figcaption>
</figure>

The probability of connectivity `PC` uses the area `A` of the whole raster
rectangle, including land outside the patches. With area as capacity, `PC` is
the probability that two points drawn independently and uniformly from that
rectangle fall in habitat and connect. The square root of `N` gives equivalent
connectivity `EC`, the area of one patch that would give the same numerator.

```text
PC = N / A^2
EC = sqrt(N)
```

In this row of four cells, only the two ends are habitat. Each end contributes
one when paired with itself. The two cross-patch terms use the cost of the
same three steps in opposite directions.

```python
--8<-- "examples/connectivity_by_hand.py"
```

```text
--8<-- "examples/connectivity_by_hand.out"
```

## The Cutoff

The Python scorer can stop a path search once the cost puts dispersal
below the cutoff. Those pairs contribute zero. Shorter searches can save time,
especially when many pairs lie far apart.

The cutoff `q` and the total retained capacity `C` give an upper bound on the
amount omitted from `N`. The function in the example returns this bound as
`max_underestimate`.

```text
max_underestimate = q * C^2
```

A zero cutoff keeps every pair. When scoring a plan, the Python scorer also
reports the bound in the units of each signal.

## Recipes and Scorers

A recipe holds the complete settings for a connectivity score, including the
patches, travel rules, dispersal probability, metric and limits on links.
These three functions build recipes with pixel patches.

| Recipe | When to use it |
| --- | --- |
| [`training_recipe`][augurl.families.connectivity.training_recipe] | Train or search with the Python scorer. It considers all pairs and accepts a probability cutoff. |
| [`study_recipe`][augurl.families.connectivity.study_recipe] | Score in Graphab with planar links between neighbouring patches. Link cost is limited to 300 cost units, and the graph retains links up to the dispersal distance. |
| [`agreement_recipe`][augurl.families.connectivity.agreement_recipe] | Compare the two scorers on all pairs, with neither a cost limit nor a probability cutoff. |

The Python scorer can update a plan's score after one more choice. With pixel
patches and a cutoff above zero, the update searches only the cells within the
cutoff's travel cost of the change, so high resistance around a site keeps the
search small even with a long dispersal distance. It scores the whole raster when those
cells hold about half the raster's habitat or more, or whenever the cutoff
is zero. With pixel patches, it also scores the whole raster after a choice
that lowers the score. Graphab starts a new measurement for each plan
and requires Java. Its scores can be compared with results from studies that
use the same recipe.

For a case with the same patches and dispersal settings, the four settings
below determine whether the two scorers compute the same quantity.

| Case setting | Default | For agreement |
| --- | --- | --- |
| `graphab_link_set` | `planar` | `complete` |
| `graphab_max_cost` | `300` | `none` |
| `graphab_threshold` | `distance` | `none` |
| `cutoff` | `0.001` | `0` |

The defaults can give different scores. [Score with Graphab](../guides/graphab.md)
shows how to compare the scores under one recipe and reports the agreement
on made-up cases.
