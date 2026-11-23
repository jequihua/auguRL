# Defining a problem of your own

20 November 2026. A worked example: a kind of problem the package has
never seen, declared in your own code and then scored, solved and trained
on without an edit to the package. Read `PROBLEM_SHAPE.md` first.

The example is the family that the package's own tests use for this,
`tests/tile_balance/`. It is an exercise in arithmetic and models
nothing: three tiles in a row, each with a face (1 or -1) and a weight.
The score is the sum of face times weight. Clearing a tile sets its face
to 0. Two tiles may be cleared.

## 1. The layers and the intervention

```python
import numpy as np

from augurl.core import Budget, Landscape, SetLayers, Units
from augurl.evaluate import Indicators, register_signal_family
from augurl.objective import Term
from augurl.problem import Problem


def encode_face(face):
    """Show negative, cleared and positive faces as 0, 1 and 2."""
    return face + 1


landscape = Landscape((1, 3), 1, {"face": [[1, -1, 1]], "weight": [[5, 3, 2]]},
                      observation_layers={"face": encode_face, "weight": np.abs})
units = Units(landscape.shape)
clear = SetLayers(units.ids, {"face": 0})
```

- A landscape takes its shape, the size of a cell and the layers by name.
  Every layer has the shape of the grid.
- `observation_layers` names the layers a policy sees, in order, each with
  a function that turns it into numbers that are not negative. It is
  needed for training only.
- `Units(shape)` makes every cell a unit.
- `SetLayers` is the one intervention the core offers for layers: it sets
  the named layers to the given values on the cells a unit covers by at
  least half. Its name in a plan is `set_layers`. It is available where it
  would change something, and it costs one of the account `selections`
  unless you give it other costs.

## 2. The producer

A producer measures a state and returns its signals.

```python
SIGNAL = "face_weight:balance"


class TileBalance:
    name = "tile_balance"
    provides = (SIGNAL,)
    required_layers = ("face", "weight")

    @property
    def settings(self):
        return {}

    def prepare(self, problem):
        pass

    def reading(self, state, points):
        return Indicators({SIGNAL: float(points)}, {SIGNAL: "points"},
                          state.domain_area, self.name, 0.0)

    def evaluate(self, state):
        return self.reading(state, (state.layers["face"] * state.layers["weight"]).sum())

    def evaluate_addition(self, before, previous, after):
        cleared = before.layers["face"] != after.layers["face"]
        removed = before.layers["face"][cleared] * before.layers["weight"][cleared]
        return self.reading(after, previous.values[SIGNAL] - removed.sum())

    def close(self):
        pass
```

- **Needed:** `name`, `provides` (the names of its signals), `prepare`,
  `evaluate` and `close`.
- **`required_layers`** names the layers it reads. A problem whose
  landscape lacks one is refused when it is built.
- **`Indicators`** takes the values, the unit of each, the area of the
  grid, a word for how the result was made, and the seconds it took.
- **`settings` and `evaluate_addition`** are optional. With them, the
  package scores a plan with one more choice from the result of the plan
  before, which is the cheap way when a full measurement is slow. Leave
  both out and every score is a full measurement.
- **Name a signal with a prefix** of your own, so that it cannot meet a
  signal of another family.

## 3. The checks and the reference of the signal

```python
def check_balance(result):
    if result.units[SIGNAL] != "points" or not float(result.values[SIGNAL]).is_integer():
        raise ValueError("tile balance must be a whole number of points")


def balance_reference(problem):
    layers = problem.landscape.layers
    return {SIGNAL: float(np.maximum(layers["face"] * layers["weight"], 0).sum())}


register_signal_family((SIGNAL,), check_balance, references=balance_reference)
```

- The check runs on every result that carries the signal, from whichever
  producer. The package itself only asks that a value is finite; this
  signal may be negative.
- The reference is one fixed value per problem that the signal is not
  expected to exceed. Here: every tile that counts against the score
  cleared. It serves as the scale of rewards. It is your statement; the
  package does not check it against what the interventions do.
- Register once, in the module that holds the producer. A signal has one
  owner; a second registration of the same name is refused.

## 4. The objective

```python
class BalanceObjective:
    required_indicators = (SIGNAL,)
    required_accounts = ()
    linear_terms = (Term(SIGNAL),)

    def evaluate(self, indicators, balances):
        return indicators.values[SIGNAL]

    def static_scale(self, references):
        return references[SIGNAL]
```

- `required_indicators` and `required_accounts` say what it reads. A
  problem whose producer or budget lacks one is refused when it is built.
- `evaluate` returns one number; more is better.
- `static_scale` returns the scale of rewards from the references of the
  problem, or `None` when there is none.
- `linear_terms` lists the terms when the value is exactly a weighted
  sum, and is `None` otherwise. When in doubt, say `None`: it only
  switches off a shortcut of the greedy search.

The weighted sum of the package, `augurl.objective.Objective`, can be
used in place of a class of your own, with terms on any signal. Its
static scale is tied to PC or EC, so on other signals train with
`initial_objective`.

## 5. The problem

```python
def build_problem(*other_producers):
    return Problem(landscape, units, {clear.name: clear}, Budget({"selections": 2}),
                   (TileBalance(), *other_producers), BalanceObjective())
```

Several producers are given as a sequence. Their signals must not
overlap, and every score is then a full measurement by each.

## 6. Use it

```python
from augurl.core import Plan
from augurl.evaluate import check_evaluator
from augurl.rl.env import AugurlEnv
from augurl.solve import enumerate_plans, greedy

problem = build_problem()
problem.initial_score.objective                           # 4
problem.signal_references[SIGNAL]                         # 7
problem.score(Plan({("set_layers", 0)})).objective        # -1

check_evaluator(problem, (Plan(), Plan({("set_layers", 0)})),
                full_rel_tol=0, full_abs_tol=0, update_rel_tol=1e-9, update_abs_tol=0)

best = enumerate_plans(problem)                           # every complete plan
best.plan, best.score.objective                           # tiles 1 and 2 cleared, 5
greedy(problem).score.objective                           # 5

with AugurlEnv(problem, reward_scale="static") as env:
    observation, _ = env.reset(seed=42)
    observation, reward, terminated, truncated, _ = env.step(
        env.actions.index(("set_layers", 0)))
```

- **`check_evaluator`** is the first thing to run on a producer of your
  own. It measures each plan twice and compares, and it compares each
  cheap update with a full measurement, within the tolerances you give.
- **Enumeration** scores every complete plan and is for tiny problems.
  **Greedy** adds the best single choice until the budget is spent.
- **The environment** is an ordinary Gymnasium environment. Its rewards
  over an episode sum to the gain of the plan divided by the scale.

## 7. Train a policy

```python
from pathlib import Path

from augurl.rl.train import build_ppo_config, ppo_session

config = build_ppo_config(build_problem, num_env_runners=0, train_batch_size=8,
                          minibatch_size=4, num_epochs=1, hidden=8)
with ppo_session(config, Path("ppo_run")) as algo:
    for iteration in (1, 2):
        result = algo.train()
```

`build_ppo_config` takes a function that builds the problem, because each
sampling worker builds its own. With `num_env_runners=0` the main process
plays the episodes itself.

## What this example does not show

- **Workers.** The tests train this family without sampling workers. A
  worker is a new process, so with workers your family must be installed
  or on the `PYTHONPATH`, and `build_problem` must be importable there.
  This has not been tried for a family outside the package.
- **The command line.** `python -m augurl train` reads a case folder of
  the connectivity family. A family of your own is trained from Python,
  as above. A producer of your own for a connectivity case can be named
  in the settings; see `CHOOSING_A_PRODUCER.md`.
- **Reading rasters.** `augurl.io.load.load_case` reads one raster for
  each layer you name, `<case>_<layer>.tif`, and the candidate polygons of
  a case folder, and hands the rasters to a function of yours that builds
  the landscape. The example builds its landscape from lists.
- **A greedy search that is saved and continued.** `greedy_local` can
  save its state after every choice and go on from it only with the
  objectives of the package, the weighted sum and the shortfall. With an
  objective of your own it refuses to save or to continue, with the
  message "cannot identify this objective for a greedy checkpoint".
  `greedy`, and `greedy_local` when nothing is saved, work on any family.
- **An intervention of your own.** Derive from
  `augurl.core.interventions.Intervention` when `SetLayers` is not enough.
  The connectivity family's `Restore` is an example.
