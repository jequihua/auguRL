# Choosing a producer

20 November 2026. A producer is the software that measures a landscape
and returns named numbers, the signals. This page says which producers
the package brings, how one is chosen, and what a producer of your own
needs. Read `PROBLEM_SHAPE.md` first.

## The producers of the package

| Short name | Class | Signals | What it is for |
| --- | --- | --- | --- |
| `reference` | `ReferenceEvaluator` in `augurl.families.connectivity.adapter` | PC, EC, N | The package's own connectivity scorer, in Python. The one to train with. |
| `graphab` | `GraphabEvaluator` in `augurl.families.connectivity.graphab` | PC, EC, N | Calls Graphab. The scorer that results are reported under. |
| `fixed_graph` | `FixedGraphEvaluator` in `augurl.families.connectivity.fixed_graph` | PC, EC, N | For problems whose interventions change neither habitat nor resistance, such as protection: the graph is built once. |
| `habitat` | `HabitatEvaluator` in `augurl.families.designation.habitat` | `habitat:<feature>` | The amount of each feature on protected units, for designation. |

The short names are the keys of `augurl.evaluate.EVALUATORS`.

## Reference or Graphab

Both measure the same thing under a recipe: the kernel (a distance and
the probability of dispersal at that distance), what a patch of habitat
is (`BLOCK_PATCHES.md`), how cells move, and what is left out.

- **`reference`** scores a plan with one more choice from the plan
  before, by looking only at the surroundings of what changed. On the
  full Zurich raster that took 0.13 seconds where a full measurement took
  92 (measured once). It can leave out pairs of cells
  below a probability, the cutoff, and then reports how much the value
  can be off.
- **`graphab`** starts Graphab for every measurement and needs Java and
  the Graphab jar. It is the scorer your other Graphab studies are
  comparable with. It is slow and has no cheap update.
- Under the study recipe the two give different numbers and rank plans
  alike on the cases studied so far. So the usual way is: train and
  search with `reference`, then score the plans you report with
  `graphab` too. Judging does this by itself when it finds Graphab, and
  `python -m augurl agree` measures for your case how alike the two
  rank plans (README).

A training with `graphab` as its producer is possible and has not been
run or timed.

## How a producer is chosen

**In the settings of a case training:**

```yaml
producer: reference          # or graphab, or package.module:Name
producer_options: {}         # for a class of your own
```

**In Python,** a problem takes its producer when it is built:

```python
from augurl.families.connectivity import training_recipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.io.load import load_problem

recipe = training_recipe(6, 0.01, min_probability=0.001)
problem = load_problem("my_case", 2, recipe)                                  # reference
problem = load_problem("my_case", 2, producer=ReferenceEvaluator(recipe))     # the same, said out
```

**Several producers** are given to `Problem` as a sequence. Their signals
must not overlap. Every score is then a full measurement by each, with no
cheap update.

## A producer of your own

A producer is any object with:

| Member | Needed | What it is |
| --- | --- | --- |
| `name` | yes | A short name, written into every result. |
| `provides` | yes | The names of the signals it returns. |
| `prepare(problem)` | yes | Called once before the first measurement. |
| `evaluate(state)` | yes | Returns `Indicators` for one state. |
| `close()` | yes | Frees what it holds. |
| `required_layers` | no | The layers it reads; the problem is refused if one is missing. |
| `settings` | no | What changes its scores, so that kept scores are not mixed up. |
| `evaluate_addition(before, previous, after)` | no | The cheap update for one more choice. |
| `affected_actions(problem, chosen, remaining)` | no | Which remaining choices can have changed their gain, for the greedy search. |

`DEFINING_A_PROBLEM.md` shows a complete one.

**A program that is not Python** is wrapped with
`augurl.evaluate.external.tool.ExternalToolEvaluator`: give it `name`,
`provides` and `units`, and write three methods: `write_inputs(state,
folder)`, `command(folder)` and `read_outputs(folder)`. The helper
supplies a fresh folder, a time limit, the last lines of the program's
output when it fails, and the clean-up.

**Check it** before you trust it:

```python
from augurl.core import Plan
from augurl.evaluate import check_evaluator

check_evaluator(problem, (Plan(), Plan({("restore", 1)})),
                full_rel_tol=0, full_abs_tol=0, update_rel_tol=1e-9, update_abs_tol=0)
```

It measures each plan twice and compares the two, and compares each cheap
update with a full measurement. A producer that calls outside software
whose last digits vary, as Graphab's do, needs a tolerance above zero for
the first pair.

**In a case training,** name it `package.module:Name`. It is built as
`Name(**producer_options)` in every process that scores, so it must be
installed or on the `PYTHONPATH`. It must give PC among its signals,
because the case training reports PC.

## The signals have owners

The checks on a signal belong to the family that registered it, not to
the producer. Any producer that returns PC, EC or N is held to the rules
of the connectivity family: all three together, none negative, and PC and
EC consistent with N. A signal of your own gets its rules from
`register_signal_family`; name it with a prefix so that it cannot meet
another family's.
