# Block patches

24 November 2026. A connectivity score is computed between patches of
habitat. This page says what a patch is in auguRL, what the option
`patches: block` changes, how the score and the reward of a training
follow from it, and what the minimum area does. Its numbers were run on
the day above; the example is also a test of the package
(`tests/unit/test_block_rewards.py`).

## What a patch is

By default every habitat cell is a patch of its own (`patches: pixel`).
That is exact and fast, and it is not how a study with Graphab usually
sees a landscape: there a patch is a piece of habitat, and what moves
inside it moves freely.

With `patches: block` a patch is a piece of habitat inside one square
of a fixed grid:

- A grid of squares, the blocks, is laid over the raster. A block is
  `block_size` cells wide and high. The grid starts at the first row and
  the first column of the raster; the blocks at the far edges are
  smaller when the raster is no multiple of the size.
- Inside one block, habitat cells that touch each other, by a side or by
  a corner, are one patch.
- Habitat that goes on across the border of a block is cut there: the
  two parts are two patches.

So a patch never grows beyond its block. A restoration changes the
patches of the blocks it lies in and no others.

```yaml
patches: block
block_size: 5        # in cells
```

A block of one cell gives the patches of `pixel`. A block as large as
the raster gives one patch for every connected piece of habitat.

## The score

The score is the probability of connectivity, PC, the same as with pixel
patches:

- The capacity of a patch is its area, the number of its cells times the
  area of a cell.
- The cost between two patches is that of the cheapest path over the
  resistance raster. A step from a cell to a neighbour costs the mean of
  the two resistances, times 1.41 for a diagonal step. A step between
  two cells of one patch costs nothing, also when the path only passes
  through that patch on its way.
- The kernel turns a cost into a probability: 1 at cost 0, `probability`
  at the cost `distance`, and the square of that at twice the cost.
- N is the sum, over all ordered pairs of patches and each patch with
  itself, of capacity times capacity times probability. PC is N divided
  by the squared area of the raster.

Costs are in cost units, resistance times cells. The size of a cell in
metres does not enter them; it enters the areas.

### An example by hand

A raster of 3 rows and 5 columns, cells of 10 m. `#` is habitat with
resistance 1, `.` is other land with resistance 29:

```text
# # . # #
# # . # #
. . . . .
```

With `block_size: 5` one block covers everything, and there are two
patches of four cells, 400 m² each. Kernel: `distance: 15`,
`probability: 0.5`, no cutoff.

- From the left patch to the right one, the cheapest path takes two
  steps through the middle column: (1 + 29) / 2 = 15 each, 30 in all.
  The probability at 30 is 0.5 × 0.5 = 0.25.
- N = 400 × 400 (left with itself) + 400 × 400 (right with itself)
  + 2 × 400 × 400 × 0.25 (the two pairs) = 400,000.
- PC = 400,000 / 1,500² = 0.178.

Now restore the cell in the last row, first column. It touches the left
patch, which grows to five cells, 500 m². The path to the right patch
stays at 30.

- N = 500 × 500 + 400 × 400 + 2 × 500 × 400 × 0.25 = 510,000.
- PC = 0.227.

The same raster under smaller blocks, before the restoration:

| `block_size` | Patches | N |
| --- | --- | --- |
| 1 (pixel) | 8 | 383,155 |
| 2 | 3 | 394,581 |
| 5 | 2 | 400,000 |

Larger blocks give larger patches with free travel inside, so the score
rises with the size of the blocks. A score under one block size cannot
be compared with a score under another.

## The reward of a training

The reward of a choice is the gain of the objective by that choice,
divided by a scale. With `reward_scale: initial_objective`, the default
of a case training, the scale is the objective of the empty plan.

In the example the restoration earns (510,000 − 400,000) / 400,000 =
0.275.

Over an episode the rewards add up to the gain of the whole plan over
the empty plan, divided by the scale. That holds for both settings of
`scoring` (with `end_only` the whole reward comes at the last choice)
and for both reward scales; the package tests it on block patches to
nine digits.

What the policy sees of a polygon (`feature_groups`) is the same as with
pixel patches. Nothing in it describes the blocks.

## A minimum area

```yaml
patches: block
block_size: 5
min_patch_area: 0.05     # hectares
```

A patch smaller than the minimum does not count:

- A patch is kept when its number of cells times the area of a cell,
  divided by 10,000, is at least `min_patch_area`. A patch of exactly
  the minimum is kept.
- A patch that is dropped has no capacity, and travel inside it is not
  free. Its cells are crossed at their resistance like any other cell.

This is the rule of Graphab's own minimum area (`minarea`), found by
running Graphab 2.8.8.

Three things follow, and they are consequences of the option, not
faults:

- A large piece of habitat that the grid cuts can leave a small corner
  in a neighbouring block. If the corner is below the minimum it is
  dropped, although the piece as a whole is large.
- A restoration that lifts a patch over the minimum makes the score
  jump by the whole patch. In the example, with a minimum of 0.05
  hectares neither patch counts (each is 0.04) and N is 0; after the
  restoration the left patch has 0.05 hectares, counts, and N is
  250,000.
- A restoration that joins a patch which stays below the minimum adds
  no habitat to the score. It can still earn a little, because the
  restored cells are easier to cross.

`min_patch_area` is refused with `patches: pixel`.

## The same patches in Graphab

When judging finds Graphab, and when Graphab is the scorer of the
training (`producer: graphab`), Graphab gets the same patches. The
package gives each block one of four land codes, so that no block has
the code of a neighbour, and tells Graphab to keep codes apart and to
join cells by sides and corners. The minimum area is passed on as it
is.

How close the two scorers are depends on the other settings:

- With all pairs of patches linked, no limits and no cutoff
  (`graphab_link_set: complete`, `graphab_max_cost: none`,
  `graphab_threshold: none`, `cutoff: 0`), they compute the same thing.
  On made-up rasters of 24 by 30 cells they differ by about 1e-15 of
  the value at most, with and without a minimum area.
- With the defaults (planar links, a maximum cost of 300, the threshold
  at the distance, and the cutoff of 0.001 in the package's scorer)
  they differ. On one made-up case of 30 by 30 cells the difference was
  up to 0.8 per cent, and twelve random plans were ranked alike.

For your own case and settings, `python -m augurl agree` measures this
(README, "Do the two scorers agree on your case").

At a patch whose area differs from the minimum by less than a billionth
of it, the two may decide differently; agreement there was shown only on
the rasters that were tried.

## From Python

A recipe with block patches, for `load_problem` and the solvers:

```python
from dataclasses import replace

from augurl.families.connectivity import training_recipe
from augurl.io.load import load_problem
from augurl.solve import greedy_local

recipe = replace(
    training_recipe(30, 0.01, min_probability=0.001),
    patches="block",
    block_size=3,
    minarea=0.02,          # hectares; leave out for no minimum
)
problem = load_problem("my_case", 3, recipe)
try:
    result = greedy_local(problem)
    print(result.selection_order, result.score.objective)
finally:
    problem.close()
```

## What it costs, and the limits

- **A score from the plan before.** With a cutoff above 0 the package's
  scorer rescans only what a choice can reach, as with pixel patches. On
  one real case with 2,600 habitat cells a full score took 0.13 seconds
  and a score from the plan before 0.014, at block sizes 1, 5 and 20
  (measured once, on Windows). Without a cutoff every score is a full
  one.
- **Memory.** With blocks and a cutoff a score keeps one number for
  every habitat cell. On a very large raster, a search that keeps many
  scores keeps many such lists. This was not measured on a large case.
- **The greedy search keeps gains.** After a choice, `greedy_local`
  measures again only the candidates that the choice can have changed,
  and keeps the gain of the others. A gain is the difference of two
  scores, each rounded to its last digit, so a kept gain can differ from
  one measured again by the last digit of the score, 2e-16 of it. It
  shows only where capacities inside one raster differ by many orders
  of magnitude, which a case folder never gives. It holds for pixel
  patches too.
- **With a minimum area the greedy search keeps no gain.** Every
  candidate is measured again after every choice, because lifting a
  patch over the minimum changes every cell of that patch. The search
  is correct and slower.
- **The grid is fixed to the raster.** A raster cut one cell further
  north has another grid, other patches and another score.
- **No training on a real case has been run with block patches.** The
  package's tests train two short iterations on a made-up case.
