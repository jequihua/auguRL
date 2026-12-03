# Changes

What changed in each version of auguRL, newest first. The version is the
`version` of `pyproject.toml`. While it begins with 0, anything may change
from one version to the next; this page names what a user has to know.

## After 0.2.0, not yet released

The documentation is now a site. Its pages are in `docs/manual/`: three
lessons to get started, pages that explain the ideas, how-to guides, and
a reference of the command line, the settings file, the files of a run
folder and every public name. The examples its pages show are in
`examples/` and are run by the tests. It takes the place of five pages
that lay directly in `docs/`: `PROBLEM_SHAPE.md`, `DEFINING_A_PROBLEM.md`,
`CHOOSING_A_PRODUCER.md`, `BLOCK_PATCHES.md` and `SEVERAL_OUTCOMES.md`.
Where an entry below names one of them, read the page of the site in the
table:

| Earlier page | Page of the site |
| --- | --- |
| `PROBLEM_SHAPE.md` | Concepts, "What a Problem Is" |
| `DEFINING_A_PROBLEM.md` | How-To Guides, "Define a Problem of Your Own" |
| `CHOOSING_A_PRODUCER.md` | How-To Guides, "Write a Scorer" and "Score with Graphab" |
| `BLOCK_PATCHES.md` | How-To Guides, "Use Block Patches" |
| `SEVERAL_OUTCOMES.md` | Concepts, "Several Outcomes of One Plan", and How-To Guides, "Plan for Several Aims" |

The site begins with what auguRL is: a framework for spatial planning
problems, with a policy trained by deep reinforcement learning at its
centre and solvers to compare it with. A new page, "Kinds of Problems",
sets restoration for connectivity, designation and a problem of your own
side by side and says how each is used today. Fifteen figures show the
case of the first lesson, a plan before and after, what `train` does,
how a path cost becomes a probability, one episode, the run folder, two
plans of a designation, and a front with what each preference picks.
The guide "Choose Sites to Protect" is now "Designation: Choose Sites to
Protect"; it works a landscape of forty sites with two features, three
solvers and a short training. Three examples are new in `examples/`:
`designation_landscape.py`, `train_designation.py` and `two_aims.py`.
The figures of data are drawn by `docs/figures/build.py` with
Matplotlib, a dependency of development only. No command and no name of
the package changed with these pages.

New, from Python only. What 0.2.0 did is unchanged, but for the one case
named at the end:

- **A run folder for a problem of your own.**
  `augurl.rl.run_training.train_run` trains any problem into a run folder
  and continues it, as `train` does for a case. `augurl.io.RunSettings`
  holds its settings and takes fields of your own
  ("Define a Problem of Your Own", step 7).
- **Several outcomes of one plan.** `Criteria` names the aims and reads
  their outcomes from a scored plan; `Anchors` puts them on one scale.
  Three preferences turn an outcome into one number: `Weights`,
  `Aspirations` (levels hoped for) and `Floors` (least amounts).
  `PreferenceObjective` makes one the objective of a problem
  ("Several Outcomes of One Plan").
- **Fronts.** `front`, `dominates`, `supported` and `hypervolume` work on
  lists of outcomes; `reached_share` and `regret` compare what a search
  found with an exact front; `exact_front` scores every plan of a small
  problem, with `iter_all_scores` beside `iter_complete_scores`.
- **An archive of measured plans.** `Archive` keeps every scored plan with
  its outcomes and a note, and saves them as a text file.

Not in it yet: a search for a front on a larger problem, a training with
a preference, judging for a problem of your own, and any setting of the
settings file.

The one change: a continuation compares the settings as they are written
in `settings.json`. A number given as `-0.0` where the first launch had
`0.0`, or the other way round, now counts as changed and is refused.

Repairs. Four of them change what a command does:

- **A first launch that failed can be retried.** When the first launch of
  `train` stops while the case is prepared, the same command with
  `--continue` and the same settings prepares the case again and trains.
  Before, the folder could be neither started again nor continued. A run
  that has finished iterations and has lost its file of first gains is
  refused with `cannot continue: first_gains.json is missing from the run
  folder`.
- **Graphab's tools are found one way.** `--graphab-jar` and `--java` now
  replace the settings `graphab_jar` and `java` in `train`, `judge` and
  `agree`, for the comparison and for a training scorer chosen with
  `producer: graphab` alike; before, they reached only the comparison. A
  continuation may name other tools than the first launch. A Graphab
  training scorer without its tools stops with a message that begins
  `the Graphab training scorer needs its tools:`. With `--require-graphab`
  or `require_graphab: true`, `train` looks for the tools of the
  comparison before it trains and refuses with `Graphab is required:
  supply its JAR and Java executable before training`; before, it trained
  first and failed at the judgment.
- **`agree` refuses `producer: graphab`.** It compared Graphab with itself
  and printed a correlation of 1.
- **A long temporary folder on Windows.** Training stops before Ray starts,
  with a message, when the path of the system's temporary folder is longer
  than 108 characters. Before, Ray failed with a Windows error or the
  interpreter crashed.

Smaller: `load_problem` without a recipe and without a scorer says
`recipe is required unless a producer is supplied`. The help and two
messages of `judge` say "saved" where they said "published": `the run has
no saved policy checkpoint` and `checkpoint differs from the policy saved
for that iteration`. From Python, `judge_case` and `train_case` raise
`ValueError` where a Graphab training scorer raised `FileNotFoundError`
for a missing tool.

Training on larger machines. Some of this changes what worked before;
each entry says where:

- **More than sixteen sampling workers.** `num_env_runners` takes a
  number up to `4096` or the word `auto`, which gives one worker fewer
  than the processors the process may use. A number that leaves no
  processor for the main process is refused before training starts, with
  a message that begins `num_env_runners is`; before, such a number
  trained with more processes than processors. A run folder made from
  now on moves the seed by 4097 for each later launch, where an earlier
  one moves it by 17, so the later launches of a new run have other
  seeds than before. A run folder made before continues with its seeds
  and allows at most sixteen workers a launch. More than sixteen workers
  were tried only in a test with 17, and not for speed.
- **A long dispersal distance no longer sends every step to a full
  score.** With pixel patches and a cutoff above zero, the Python scorer
  updates a score from the cells within the cutoff's travel cost of a
  change; before, it scored the whole raster again whenever that cost,
  walked at the lowest resistance, reached as far as the raster's
  longer side. The scores of such a case, and
  with them its first gains and rewards, can differ in the last digits.
  On every distance, a choice that lowers the score with pixel patches
  is now scored in full: there an update could lose a small rest of the
  score.
- **First gains.** Without `first_gain` among the `feature_groups`, a
  new run no longer scores each candidate on its own, and
  `first_gains.json` holds `"gains": null`. With `first_gain` and two or
  more sampling workers, up to as many further processes share that
  scoring; their gains can differ from those of one process in the last
  digits. `Ctrl+C` during that scoring ends the processes and removes
  their folder `first-gains-work` before the trainer stops.
- **`gamma`.** A new setting: the weight that the learner gives a reward
  one step later. Its default, `1.0`, trains as before. A continuation
  with another value is refused.
- **Records.** Each iteration record gains `scores_by_route` and
  `scoring_seconds`, `first_gains.json` gains `seconds` and `processes`,
  the summary of a new run `launch_seed_spacing`, and each launch record
  `processors`. `settings.json` and the launch records hold the number
  that `auto` gave.
- **Ray's folder on Windows.** A training that ends without error marks
  the folder of Ray's runtime files that Windows does not let it remove,
  and a later training removes it. A folder kept after an error, an
  interrupt or a kill is never removed.

The site says that training runs on Ray RLlib. The guide "Run on a
Cluster Node" reports trainings with version 0.1.0 on a Slurm cluster
and shows how to keep the Python environment on the node's disk. A test
holds every figure to the colours and the type sizes of the style guide.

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

Known limits were in the README of that version, under "Limits". Today's
are in the documentation, under Reference, "Limits and Support".
