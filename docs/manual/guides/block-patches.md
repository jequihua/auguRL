# Use Block Patches

Use block patches when travel within a connected piece of habitat should
cost nothing. You choose how far that free travel can extend by setting
the width of the blocks.

## Choose the Block Size

Set `patches: block` and give `block_size` in cells. To use the settings
below for blocks five cells wide, set `case_folder` to your input folder
and `run_folder` to a new or empty folder for the results. The `budget`,
`distance`, `probability` and `cutoff` values come from the small example
below. The `iterations` and `hours` values allow a short trial. Replace
all six values for your own case.

```yaml
--8<-- "examples/settings/block_patches.yaml"
```

The grid starts in the raster's first row and column. Within each square,
habitat cells connected across a side or corner form one patch. A block
boundary splits even continuous habitat into separate patches. Blocks at
the far edges can be narrower or shorter. At a block size of one, each
habitat cell is its own patch. A block that covers the raster keeps each
connected piece of habitat whole.

## Check a Restoration by Hand

Take a raster three rows high and five columns wide. Each cell is 10 m on
a side. The two patches in the first two rows each cover four cells, or
400 m². Habitat has resistance one and the intervening column has
resistance 29. The cheapest crossing takes two steps,
each costing 15. With a dispersal probability of 0.5 at cost 15, crossing
at cost 30 has probability 0.25.

The connectivity numerator `N` includes each patch paired with itself and
both directions across the gap. For the probability of connectivity (PC),
divide by the square of the whole raster area, 1,500 m². Restoring the
bottom left cell expands the left patch to 500 m² and leaves the crossing
unchanged. With the empty plan's objective as the reward scale, the reward
is the gain in PC divided by the initial PC. Both PC values use the same
area, so you can take the relative gain directly from the two numerators.

```text
Before: N = 400 * 400 + 400 * 400 + 2 * 400 * 400 * 0.25 = 400000
After:  N = 500 * 500 + 400 * 400 + 2 * 500 * 400 * 0.25 = 510000
Reward = (510000 - 400000) / 400000 = 0.275
```

In Python, start with [`training_recipe`][augurl.families.connectivity.training_recipe]
and use `dataclasses.replace` to set the patch options. For a case folder,
pass that recipe to [`load_problem`][augurl.io.load_problem]. The example
uses the same recipe on the small raster so you can check the scores
without preparing any files.

```python
--8<-- "examples/block_patches.py"
```

```text
--8<-- "examples/block_patches.out"
```

Changing only the block size from one to five cells raises the initial N
from 383,155 to 400,000 on this raster. The larger blocks let a path cross
more habitat at zero cost. Moving the raster origin by one cell can also
change which patches a boundary splits. Compare plans on the same grid
with the same patch settings.

## Set a Minimum Area

Use `min_patch_area` in hectares to exclude small block patches. In a
Python recipe the field is `minarea`. Omit the minimum to keep every
patch. This option applies only to block patches.

At a minimum of 0.05 hectares, both 0.04-hectare patches in the example
lose their capacity and their free internal travel. The restored patch
reaches exactly 0.05 hectares, so its whole area counts. A small piece
on the other side of a block boundary can still fall below the minimum.
If a restoration leaves a patch below the minimum, it can still help a
path pass through by reducing the resistance.

If the minimum leaves the empty plan with zero PC, training on that case
requires `reward_scale: static` and `feature_groups` without `first_gain`.
Both default settings rely on a positive empty-plan objective.

## Allow for the Cost of Scoring

With a positive cutoff, the Python scorer can update a score using
only the area a choice can affect. With zero cutoff it makes a full
measurement. On one Windows case with 2,600 habitat cells, a full score
took 0.13 seconds and an update took 0.014 seconds at block sizes 1, 5
and 20. These timings come from a single trial. With a cutoff the
scorer stores one number per habitat cell in each score it keeps, with
blocks and with pixel patches.
Memory use on a large case has not been measured.

The solver [`greedy_local`][augurl.solve.greedy_local] can reuse gains
for candidates outside the reach of a change. If cell capacities differ
by many orders of magnitude, a saved gain can differ from a fresh one
by a rounding digit. Case folders give habitat cells equal capacity.
With a minimum area the solver measures every remaining candidate again
after each choice, since a restoration can bring an entire patch over
the threshold.

Block patches change the score that supplies the reward. The features
the policy sees for candidate polygons do not describe the blocks.
Tests have trained two short iterations on a made-up case. Training
with block patches or a minimum area has not been run on a real case.

## Where Next

- Read [Connectivity and Its Scorers](../concepts/connectivity.md) for the definitions of N and PC.
- Use [Score with Graphab](graphab.md) to compare the scorers with your patch settings.
