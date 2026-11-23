# Changes

What changed in each version of auguRL, newest first. The version is the
`version` of `pyproject.toml`. While it begins with 0, anything may change
from one version to the next; this page names what a user has to know.

## 0.1.0

The first public version. It holds:

- Problems of spatial conservation planning: a landscape in layers,
  candidate sites, interventions, accounts with budgets, and an objective
  built from signals. Restoration and designation are the two families the
  package brings; a family of your own needs no change to the package
  (`docs/PROBLEM_SHAPE.md`, `docs/DEFINING_A_PROBLEM.md`).
- Scorers of habitat connectivity (PC, EC and N): the package's own, which
  rescans only the surroundings of a change, and a binding to the program
  Graphab 2.8.8 (`docs/CHOOSING_A_PRODUCER.md`).
- Solvers: enumeration and an integer programme for small problems, greedy
  and local search, and a greedy that saves its state after every choice.
- A policy trained by reinforcement learning, PPO in Ray RLlib 2.60, with a
  command line to train, continue and judge on a case folder, and a
  self-test of the installation: `python -m augurl`.

Known limits are in the README, under "Limits".
