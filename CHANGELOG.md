# Changes

What changed in each version of auguRL, newest first. The version is the
`version` of `pyproject.toml`. While it begins with 0, anything may change
from one version to the next; this page names what a user has to know.

## 0.2.0

24 November 2026. New, all of it off unless you ask for it, except the count
of scores:

- **Block patches.** `patches: block` with a `block_size` makes the habitat
  inside each square of a fixed grid one patch, in the package's scorer and
  in Graphab alike, with a cheap update and a greedy search as for pixel
  patches. `min_patch_area` leaves out patches below an area, by Graphab's
  own rule (`docs/BLOCK_PATCHES.md`).
- **Graphab's links in the settings file:** `graphab_link_set`,
  `graphab_max_cost` and `graphab_threshold`. Their defaults are what 0.1.0
  had fixed.
- **`python -m augurl agree`** scores random plans with the training's
  scorer and with Graphab and reports how alike the two rank them.
- **The best policy on request.** `best_policy_every` scores the policy's own
  plan every so many iterations; `summary.json` names the best iteration and
  `judge --checkpoint best` judges it.
- **A count of scores.** The record of every iteration, `first_gains.json`
  and `summary.json` say how many scores the training asked for;
  `scores_total` of `summary.json` is the number of requests its scorer
  received.
- **A judged plan as a shapefile.** Judging writes `plan-….shp` into the run
  folder and names it in `results.json` under `plan_file`.
  `augurl.io.write_plan` does the same for a plan of your own.

What a user of 0.1.0 has to know:

- A run folder made by 0.1.0 continues and is judged as before. Its later
  records gain `scores` and `scores_empty_plan`, its `summary.json` gains
  the counts from then on, and each judgment adds a plan file.
- A settings file of 0.1.0 means what it meant.
- Corrected: when the table of a candidates file holds a deleted row, which
  some GIS programs leave in the file, 0.1.0 gave the polygons from that row
  on the identifiers of the rows after them. A case without deleted rows is
  not affected.
- The stored cells of the polygons (`footprints/` in a run folder, or the
  `cache_dir` of `load_problem`) are worked out once more at the first use.
- With `best_policy_every` set, the `seconds` of an iteration's record
  include the scoring of the preferred plan.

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
