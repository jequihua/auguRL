# Write a Scorer

You can score plans with a Python class or a command-line program. Both
examples use the three tiles from [Define a Problem of Your Own](own-problem.md).
They count cleared tiles, so you can check the result by counting the
zeroes in the `face` layer yourself.

## Choose a Scorer

Look up a built-in scorer's class by its short name in the dictionary
[`EVALUATORS`][augurl.evaluate.EVALUATORS].

| Short name | Class | Signals | When to use it |
| --- | --- | --- | --- |
| `reference` | [`ReferenceEvaluator`][augurl.families.connectivity.adapter.ReferenceEvaluator] | `PC`, `EC`, `N` | Train or search with the Python scorer. |
| `graphab` | [`GraphabEvaluator`][augurl.families.connectivity.graphab.GraphabEvaluator] | `PC`, `EC`, `N` | Score plans under the Graphab recipe of the study you want to compare with. |
| `fixed_graph` | [`FixedGraphEvaluator`][augurl.families.connectivity.FixedGraphEvaluator] | `PC`, `EC`, `N` | Reuse the graph when the only intervention is the built-in [`Protect`][augurl.core.Protect] and habitat and resistance stay fixed. |
| `habitat` | [`HabitatEvaluator`][augurl.families.designation.habitat.HabitatEvaluator] | `habitat:<feature>` | Count the amount of each feature on protected units. |

## Write and Check a Scorer Class

Declare the signals your class returns. If the measurement needs a file
or a table of distances, prepare it once for the problem.

| Member | Needed? | What to supply |
| --- | --- | --- |
| `name` | Yes | A short name to identify the scorer. |
| `provides` | Yes | A tuple of the signal names returned by `evaluate`. |
| `prepare(problem)` | Yes | Set up anything the scorer needs before the first measurement. |
| `evaluate(state)` | Yes | Return [`Indicators`][augurl.evaluate.Indicators] with the signal values, their units, the grid area, how you measured them and the elapsed seconds. |
| `close()` | Yes | Release files or other resources the scorer holds. |
| `required_layers` | Optional | Name the layers the scorer reads so the problem can check them before preparation. |
| `settings` | For cached scores or one-choice updates | Map string keys to hashable values for the settings that affect the measurement. |
| `evaluate_addition(before, previous, after)` | Optional | Update the previous signals after one more choice. Supply `settings` too. |
| `affected_actions(problem, chosen, remaining)` | Optional | Return the remaining choices whose gains might have changed, so a greedy search with a linear objective knows which to measure again. |

Use a signal prefix of your own, such as `tile_count:`. Leave the problem's `cache_size`
at its default of `0` to keep caching off, then run
[`check_evaluator`][augurl.evaluate.check_evaluator]. It measures each plan twice and compares values and
units. For a scorer with a one-choice update, include a nonempty plan.
The check removes each choice in turn, adds it back with the update and
compares the result with the full measurement. The tile count is exact.
For a program whose last digits vary, allow a tolerance for repeated
full measurements.

```python
--8<-- "examples/scorer.py"
```

```text
--8<-- "examples/scorer.out"
```

The two readings are the counts before and after clearing the first tile.
To enforce a rule on your signals, register their names and a check
once in the family's module with
[`register_signal_family`][augurl.evaluate.register_signal_family]. The
check applies to any scorer that returns those signals. To supply reference
values, pass the registration a `references` function that takes the
problem and returns a value per signal by name. For the tile balance,
the weights of the positive-face tiles sum to a ceiling for any plan.

## Call a Command-Line Program

Derive a class from [`ExternalToolEvaluator`][augurl.evaluate.external.tool.ExternalToolEvaluator]
and set `name`, `provides` and `units`. The base class runs each
measurement in a fresh temporary folder and removes it afterwards.
Implement the following methods to exchange files with the program.

1. `write_inputs` writes the state in the format the program expects.
2. `command` returns the executable and its arguments as a list. The example uses `sys.executable`, the Python interpreter running the example, to count zeroes in the input file.
3. `read_outputs` reads the program's result from the folder and returns one value for each declared signal.

```python
--8<-- "examples/external_scorer.py"
```

```text
--8<-- "examples/external_scorer.out"
```

Set `timeout` in seconds to limit the command. If it times out or exits
with an error, the scorer reports the command and up to twelve trailing
lines of its output.

Here `build_problem` passes the balance scorer and the external counter
to [`Problem`][augurl.problem.Problem] as a sequence. Give each scorer a
distinct name and disjoint signal names. Whenever the problem needs a
measurement it asks each scorer for a full reading, even if one supports
one-choice updates.

## Select a Scorer for Case Training

In a connectivity case the `producer` setting accepts `reference`
(the default), `graphab`, or an importable class of your own. For
example, if the module `my_study.metrics` contains a class called
`ConnectivityScorer`, add these lines to the case settings file.

```yaml
producer: my_study.metrics:ConnectivityScorer
producer_options: {}
```

The package calls `ConnectivityScorer(**producer_options)` once when it
checks the settings and again in each process that scores the case.
Use string keys and finite JSON values for the options. Install your
module or put it on `PYTHONPATH` so sampling workers can import it too.

Case training requires `PC` in `provides`. A result carrying `PC` must
also supply `EC` and `N` and pass the connectivity family's checks. The
tile counters above measure a different signal.

If you use `surroundings` or `plan_surroundings` for restoration, give
your scorer a connectivity recipe with eight-neighbour movement.
Even with `neighborhood_metric: grid`, the policy's observation uses
the [three radii](../concepts/training.md#distance-around-a-restoration-candidate)
from that recipe. Score the rendered plan with its updated resistance
values under either distance setting.

If your scorer has no such recipe, omit both groups.
When the empty plan has positive PC, you can use
`feature_groups: [geometry, first_gain]` with the default reward scale.
If the empty plan has zero PC, neither relative first gains nor rewards
scaled by the initial objective are available. Configure the case as follows.

```yaml
feature_groups: [geometry]
reward_scale: static
```

## Where Next

- [Define a Problem of Your Own](own-problem.md) shows how to check the tile balance and use its reference value to scale rewards.
- [What a Problem Is](../concepts/problem.md) shows how a measured signal becomes part of a plan's score.
