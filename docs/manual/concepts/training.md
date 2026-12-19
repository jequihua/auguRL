# How a Policy Is Trained

The observation tells you which choices a policy can make. The rewards
tell you how those choices change the value of the plan. A policy assigns
a probability to each available choice. During training it draws choices
with those probabilities and learns from the rewards they earn.

## One Plan per Episode

An **environment** gives the policy an observation, takes its choice and
returns the next observation and a reward. One episode starts with the
empty plan. Each step adds one choice. The **action mask** has a `1` for
each choice the policy can make and a `0` for each choice it cannot.
The episode ends when the mask has no choices left.

<figure markdown="span">
  ![Diagram of one training episode in two steps. At each step the policy receives an observation with a mask of available choices, rates the choices, one choice is taken, and a reward that follows the change in the objective comes back. After two steps the plan is complete and the next episode starts.](../figures/episode.svg){ width="720" }
  <figcaption>One episode with a budget of two choices.</figcaption>
</figure>

On a grid of single-cell units, the policy sees one raster layer for
each layer the family chooses to show, encoded as nonnegative numbers.
One extra layer marks cells with an available choice. The global values
give the remaining account balances, the steps left and the last scored
objective. If you give the environment several fixed problems, it takes the unit
identifiers for its choices from the first problem. A cell with a different
identifier can appear available in a later problem while the mask has no
choice for it.

Training on these layers rates the choice at each position by the cell at
the same position, counted along the rows. Each unit with an available
choice must therefore be the cell at the position of its choice.
`Units(shape)` gives that order where every problem holds the same
identifiers in the same order. The training environment refuses a problem
in which such a unit is another cell.

For candidate polygons in a restoration case, the policy sees a row per
candidate. The `plan` features always show whether each candidate has
been selected and whether it is available. Across the whole case the
policy sees the share left of each account of the budget and the share
of candidates selected. With money in the budget, the preset ends with
the candidate's cost as a share of the money budget. The `unit_valid_mask`
distinguishes real rows from padding.

| Feature group | What the row tells the policy |
| --- | --- |
| `geometry` | The count of cells the candidate could restore, the habitat share of its starting footprint and the mean finite starting resistance of the restorable cells. |
| `surroundings` | Counts of starting habitat cells outside the footprint within three distances. |
| `plan_surroundings` | Counts of cells the plan has restored in those same neighbourhoods. |
| `first_gain` | The gain from choosing this candidate alone, relative to the empty-plan objective. |
| `attributes` | Numeric columns from the candidates file, in their original units. These columns exclude the cost the loader keeps as `restoration_cost`. |

The [training settings](../reference/settings.md#the-training) include the
first four feature groups by default. You can append
[measurements by candidate ID](../guides/train.md#add-a-measurement-from-a-csv-file)
or [compute columns in Python](../guides/own-problem.md#inspect-unit-observations-before-training).
An observation gives the policy information for a choice. For the
same sequence of choices, adding a column leaves scores and rewards
unchanged.

### Distance around a restoration candidate

High starting resistance can put even the next cell beyond all three
radii. To let the policy see nearby habitat and restoration in grid
steps, add this line to the settings of a new restoration run.

```yaml
neighborhood_metric: grid
```

Both settings measure the shortest path around barriers. A step along
a row or column has length one and a diagonal step has length the
square root of two. The default, `starting_cost`, multiplies each
length by the mean starting resistance of the two cells to give the
cost of the step. With `grid`, each traversable cell has unit resistance.
Either surroundings group still needs a
[scorer with an eight-neighbour connectivity recipe](../guides/scorer.md#select-a-scorer-for-case-training).

Take the smaller of the recipe's dispersal distance and the distance
at which the probability reaches the cutoff. With a zero cutoff, use
the dispersal distance. The radii are a quarter, half and all of that
number in the chosen units. A limit of four gives radii of one, two
and four. Measure from the nearest traversable cell of the candidate's
footprint. Include cells exactly at the radius and exclude the whole
footprint.

The neighbourhoods stay fixed throughout the episode. `surroundings`
counts starting habitat in them. `plan_surroundings` counts newly
restored cells as the plan grows. A neighbourhood is empty only when
no cell outside the footprint lies within reach. At reset the restored
count is zero even in a neighbourhood with many cells.

The scorer still uses the rendered plan, including resistance changes
from restoration. A given plan scores the same under either setting.

To compare the choices, start a fresh run for each setting with the
same case, seeds, time allowance, scorer and recipe. Include preparation
and judging when you measure elapsed time. Check memory use too.
A wide radius can cover most of a landscape. Each sampling worker and
judge can hold its own copy of the three sparse matrices that record
which cells lie within each radius.

### When candidates look alike

Compare restoration rows where both `observation["action_mask"]` and
`observation["unit_valid_mask"]` are one. Two candidates can have
identical observation rows even when their gains differ.
The network applies a signed logarithm to each row and whole-plan
value. It takes the natural logarithm of one plus the absolute value
and restores the sign. Distinct inputs can become equal when it
converts the result to the precision of its weights.
Different inputs can still earn the same rating. Counting duplicate
rows cannot tell you whether the highest legal rating is tied or
whether the policy can reach an optimal plan.

### Compare observations

To test a column, train separate policies with and without it. Use
only information available at the time of each choice. Fit any
scaling on training data alone. Match the training landscapes, seeds,
algorithm, settings and sampling work. Record elapsed time including
preparation. An extra column can cost time without improving the plans.

Keep test landscapes untouched until you have fixed the comparison.
On each, score both policies and a simple rule such as choosing the
largest immediate gain. Use the same budget, scorer and recipe for all
three. Compare the spread of scores across seeds and landscapes.
One map cannot establish how well a policy transfers. Results on
made-up problems depend on how you generated them and may change
with real costs or habitat patterns.

## Rewards and Their Scale

Training gives a choice credit for the change it makes to the objective.
The reward scale stays fixed for the episode so that the changes add up.
For a positive scale, `now` and `previous` are the objectives at two
successive scores, and `reward` is the change divided by `scale`.
For an episode scored through its last choice, `reward_sum` is the sum
of its rewards, and `final` and `empty` are the objectives of the final
and empty plans.

```text
reward = (now - previous) / scale
reward_sum = (final - empty) / scale
```

- With `reward_scale: initial_objective`, the scale is the empty-plan
  objective, which must be positive. This is the default for a case.
- With `reward_scale: static`, the objective supplies a scale for the
  problem. A reference value is a fixed comparison value for one signal.
  The objective can use its signals' reference values to set the scale.
  For the probability of connectivity (PC), the reference value
  assumes perfect connection among all existing habitat and all cells the
  interventions declare restorable. It gives the policy a fixed point of
  comparison even when the budget only allows a few choices. The
  environment refuses a static scale if the objective cannot supply one.
  If the scale is zero, an unchanged objective earns zero and a nonzero
  change raises an error.

The learner multiplies a later reward by `gamma` once for each step
between the current choice and that reward. With the default of 1, every
reward counts in full, so the policy learns from the whole change a plan makes.
The returns in the training records always sum the rewards without a discount.

With `scoring: every_step`, the environment requests a score after each
choice. Each step then earns its own reward. With `scoring: end_only`,
intermediate steps earn zero. The environment requests one score for the
complete plan and gives the whole reward at that step. If a fixed problem has
feasible choices outside the mask, the episode can end before the plan is
complete. In that case `end_only` gives no final score.

The environment's [`observation`][augurl.rl.env.AugurlEnv.observation]
method returns what the policy sees for the episode's current score, or
for another score of the same problem that you pass. The environment
requests no score for it.

## Two Choices on Three Tiles

On the three tiles in [What a Problem Is](problem.md), the budget allows
two choices. Here [`AugurlEnv`][augurl.rl.env.AugurlEnv] shows the two
tile layers and the availability layer as a raster one row high and three
cells wide. Clearing the middle tile removes a negative contribution and
makes that choice unavailable. Clearing the right tile costs some of the
gain. The example scores the resulting plan to check the sum of the two
rewards.

```python
--8<-- "examples/environment_step.py"
```

```text
--8<-- "examples/environment_step.out"
```

## From Episodes to a Policy

The package uses proximal policy optimisation (PPO) unless you choose
another algorithm with the `algorithm` setting. In one PPO iteration,
sampling workers play complete episodes with the current policy. The batch size
(`train_batch_size`) is the target number of sampled steps. PPO uses the
batch to adjust the probabilities so that choices with better returns
than expected become more likely. The next iteration samples with the
updated policy. The setting `num_env_runners` counts remote sampling
workers. At zero, the main process plays the episodes itself. If a
sampling worker reports a Python error, training ends with that error.
If the process ends without a report, RLlib may replace the worker.
The trainer cannot recover an error the worker never reported.

Each algorithm has further options, such as the PPO setting for how much
one update should change the probabilities of the choices.
The package uses the defaults from [Ray RLlib](https://docs.ray.io/en/releases-2.60.0/rllib/index.html)
unless you set these options in [`algorithm_options`](../reference/settings.md#the-training).

With `algorithm: impala`, the package trains with IMPALA (importance
weighted actor-learner architecture). Sampling workers play episodes
without waiting for the learner, and the learner corrects for episodes
played with an older policy. Each iteration samples at least
`train_batch_size` steps. With short episodes the learner updates the
policy several times per iteration. With episodes longer than 50 steps,
an iteration can pass without an update, as the
[training settings](../reference/settings.md#the-training) explain.
The [comparison on one small case](../reference/limits.md#platforms-and-training)
used an earlier IMPALA learner without tuning.

The learner divides the sampled steps into smaller groups called
minibatches. Suppose a minibatch ends just after the policy chooses
the third of five polygons. To give that choice credit for later
rewards, IMPALA estimates what the policy can still earn with those
three polygons already in the plan. The earlier learner could use
the plan at the start of the minibatch for that estimate. If the
choice ends the episode, there are no later rewards to estimate.

If a scorer fails during an episode, training drops that whole episode
from the batch. At each iteration the trainer checks what share of the
completed episodes it has dropped. Training stops above
`max_drop_fraction` and can continue at the limit. Five per cent is
the default and the largest value a case settings file allows.

### When a sampling worker stops

If you call [`training_session`][augurl.rl.train.training_session]
directly with remote workers and the standard callback, each worker
sends one extra message at the end of each episode. It waits for the
session to record the completion and any scoring failure. The counts
include episodes from workers that have since stopped, even if the
learner never received the samples. With IMPALA, some samples may
still be on their way. Evaluation workers have separate draws and
their episodes do not enter the training counts.

A replacement worker takes the next scenario draw after the last
completion recorded for that worker, or draw zero if it has none.
An interrupted draw can repeat. The training call fails if it
cannot read the counts or if the iteration lacks a positive, finite
number of sampled steps. IMPALA can still sample without updating the
policy.

### When you continue a run

A continuation restores the counts of completed and dropped episodes
from the last recorded iteration. Episodes from a lost iteration do
not enter the resumed count.

Each run uses one seed. Each launch seeds the sampling workers anew, so
[continuing a run](../guides/train.md#start-or-continue-training) can produce different plans from an uninterrupted
training with the same seed.

If you continue a run begun with the earlier IMPALA learner, you keep
the saved weights. When a minibatch ends partway through a plan,
future updates use the plan after the last choice in that minibatch.
The [iteration records](../reference/run-folder.md#iteration-records)
identify this rule. To compare runs under one rule throughout, start
each run from scratch. You can still judge a policy saved before the
change. A given plan earns the same score.

## Judging a Policy

When you [judge a saved policy](../guides/train.md#judge-a-saved-policy), it
builds its preferred plan by taking the available choice it rates highest
at each step. If several restoration candidates share that rating,
it takes the first legal one in slot order, reading the rows from the top.
For a draw, the same policy picks each choice according to
the probabilities it assigns. A random plan picks from the available choices
without using the policy.

Judging scores the policy's plans alongside the random plans on the same
case. For your own comparison, [run a solver](../guides/solvers.md) on the
same problem. Compare its plan with the preferred plan using the same
measure, scorer and recipe for both. If the solver uses the lesson's Python
training recipe, use the preferred plan's `python_training` row.

The preferred plan's gain alone tells you little about how much a policy
has learned. In the [algorithm trial](../reference/limits.md#platforms-and-training),
each of the six trained policies had a preferred-plan gain of 379 per cent.
In the first sitting, a policy that training left unchanged had the same
gain. The median gain of the sampled plans ranged from 353 to 371 per cent
for the trained policies and was 138 per cent for the unchanged policy,
the same as for random plans. Compare the draws as well as the preferred plan.
