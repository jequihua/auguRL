# Define a Problem of Your Own

You can define your own planning rules in Python, find the best complete
plan for a small problem and train a policy on the same rules. Take three
tiles with weights `5`, `3` and `2`. Each face is positive or negative
until you clear it. Which two tiles should you clear to leave the largest
sum of signed weights?

## 1. Define the Layers and the Intervention

In `examples/tiles.py` the tiles occupy one row of three cells. Give each
cell a `face` and a `weight` in the [`Landscape`][augurl.core.Landscape].
Make each cell a unit and use [`SetLayers`][augurl.core.SetLayers] to set
its face to zero. Clearing a tile spends one unit from the `selections`
account. A cleared tile cannot be chosen again.

```python
--8<-- "examples/tiles.py:layers"
```

For training, use `observation_layers` to specify which layers the policy
sees and how to encode each as nonnegative numbers. The face encoder
keeps negative, cleared and positive tiles distinct. [How a Policy Is
Trained](../concepts/training.md) shows what the environment returns
after clearing one of these tiles.

## 2. Measure the Tile Balance

Multiply each face by its weight and sum across the grid. Return that
signal as `face_weight:balance`, in points. Listing both layers in
`required_layers` lets the problem catch a missing layer before scoring.

```python
--8<-- "examples/tiles.py:scorer"
```

Only one tile changes when you add a choice. The optional
`evaluate_addition` subtracts that tile's old contribution from the last
balance. The empty `settings` mapping records that this scorer has no
adjustable parameters.

## 3. Register the Check and the Reference Value

Register the signal once in the module that defines the family. Reject
a reading unless its unit is `points` and its value is a whole number.
Negative balances are valid. The same check applies if you measure the
balance with another scorer.

```python
--8<-- "examples/tiles.py:signal"
```

The sum of the positive contributions gives an upper bound on the
balance, regardless of how many tiles you can clear. The family
supplies this reference value. The package checks that it is finite
and leaves it to you to establish the bound.

## 4. Set the Objective

Make the balance itself the number the solver maximises. Declare the
signal in `required_indicators` and leave `required_accounts` empty.
`static_scale` uses the balance reference to scale the policy's rewards.

```python
--8<-- "examples/tiles.py:objective"
```

Use `linear_terms` when those terms reproduce the objective exactly.
Return `None` otherwise, so greedy search recomputes gains without that
shortcut. You can also build a weighted sum with
[`Objective`][augurl.objective.Objective]. Its static scale comes from
a connectivity reference. For other signals with a positive empty-plan
objective, you can train with `reward_scale="initial_objective"`.

## 5. Assemble the Problem

Pass the grid, units, interventions, budget, scorer and objective to
[`Problem`][augurl.problem.Problem]. Key the interventions by name and
give the budget two selections. Keep the construction in a function so
training can build a fresh problem.

```python
--8<-- "examples/tiles.py:problem"
```

## 6. Score and Solve the Problem

Score one choice you can check by hand. Then call
[`check_evaluator`][augurl.evaluate.check_evaluator] on the empty plan
and that one-choice plan to test the scorer's repeated readings and its
update. For this small grid, [`enumerate_plans`][augurl.solve.enumerate_plans]
can score every complete plan. Compare its answer with
[`greedy`][augurl.solve.greedy], which adds the best available choice at
each step.

```python
--8<-- "examples/tiles.py:use"
```

Run the example from the package folder.

```bash
python examples/tiles.py
```

```text
--8<-- "examples/tiles.out"
```

The empty plan scores four points. Clearing only the negative tile gives
the reference value of seven. Clearing tile `0` alone removes five points
and leaves minus one. A complete plan must clear two tiles, so the best
one clears the middle and right tiles and keeps the five-point tile.
Enumeration and greedy both reach five.

## 7. Train a Policy and Continue the Run

With the `rl` extra installed, call [`train_run`][augurl.rl.run_training.train_run]
from Python. Start in a new or empty run folder. Set the total iteration
target and time allowed for each launch in [`RunSettings`][augurl.io.RunSettings].
You can subclass it to record settings of your own, which must match
when you continue. For each launch, `prepare` returns a function that
builds the problem and a function for its features, or `None` to use
the raster layers.

```python
--8<-- "examples/train_tiles.py:train"
```

```bash
python examples/train_tiles.py
```

```text
--8<-- "examples/train_tiles.out"
```

Each line gives completed iterations, launches and the reason for
stopping. The main process samples the episodes. At the second launch,
`continue_run=True` restores the state from iteration two. Raising the
target to three adds one iteration. Each launch seeds its sampling anew,
so its scores can differ from an uninterrupted training.

The example removes its temporary run folder on exit. To keep a policy,
use a run folder of your own. In `summary.json`, `checkpoint` names the
last policy's folder relative to the run folder. Load it with RLlib's
`RLModule.from_checkpoint`.

## If a Sampling Worker Stops

For remote workers, put your family and its problem factory in a
module each worker can import. If a worker cannot import it, training
ends with Ray's error naming the module. If scoring fails after a
choice, the trainer drops that episode. If a worker reports another Python error,
training ends with that error and a note gives the worker's traceback.
Check that your own exception classes survive pickling. If the driver
cannot reconstruct an exception, you get a `RuntimeError` with its type
and message. If the process ends without a report, RLlib may replace
it, but you cannot rely on receiving the error.

If you use [`training_session`][augurl.rl.train.training_session] directly
with remote workers, keep the standard callback from
[`build_training_config`][augurl.rl.train.build_training_config] to
count episodes across replacements. Each worker sends one extra
message per completed episode and waits for confirmation. A replacement
starts at draw zero if the session has no record for that worker.
Otherwise it takes the draw after the last recorded episode. An
interrupted draw can repeat, and two draws can pick the same scenario.
These counts belong to the running algorithm. A separate algorithm
built from an RLlib checkpoint reads counts from its own workers,
even on the same Ray node.

Read `scenario_sampling` in the result of `Algorithm.train` for the
counts by worker and scenario. Two drops in 40 recorded completions
meet the default five per cent limit. Five in 80 exceed it and raise
`DroppedEpisodeLimit`. The call also fails if it cannot read the counts
or the iteration has no positive, finite count of sampled steps.
IMPALA can sample without updating the policy in that iteration.

## Limits for a Family of Your Own

- **Training and judging.** The `train` and `judge` commands work with connectivity cases. Train another family from Python. The package has no judging procedure for that family, so load the policy and score its plans in your own code.
- **Sampling workers.** The tests train the tile family with zero sampling workers, with two in one test and with 17 in another.
- **Raster inputs.** The tile grid comes from lists. To read your own layers and candidate polygons from a case folder, use [`load_case`][augurl.io.load_case]. Supply each layer's name and a function to build the landscape from the rasters and cell width. Use one `<case>_<layer>.tif` per layer.
- **Greedy checkpoints.** With the tile objective you can run [`greedy_local`][augurl.solve.greedy_local] in one go. Asking it to save or continue gives `cannot identify this objective for a greedy checkpoint`. It recognises the package's weighted sum and designation shortfall objectives for checkpoints.
- **Other interventions.** If setting layer values cannot express your choice, derive a class from [`Intervention`][augurl.core.interventions.Intervention]. The connectivity family's [`Restore`][augurl.families.connectivity.landscape.Restore] shows how a choice can change habitat and resistance together.

## Where Next

- [What a Problem Is](../concepts/problem.md) follows a choice from its cost to the final score.
- [Write a Scorer](scorer.md) shows how to check another scorer or call a command-line program.
- [The Run Folder](../concepts/run-folder.md) explains which files to keep for a continuation.
