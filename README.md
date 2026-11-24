# auguRL

auguRL is a Python package for spatial conservation planning. Given a
landscape, candidate sites and a budget, it chooses the sites to restore or
to protect. It has ordinary solvers (exact for small problems, greedy, local
search) and a policy trained by reinforcement learning (PPO in Ray RLlib).
Plans are scored for habitat connectivity, by the package's own evaluator and,
for comparison, by the program Graphab.

It is research software from a PhD project, under the Apache licence,
version 2.0; "Licence and how to cite" at the end says what that asks of you.
Names and settings may still change; see "Versions and what may change" below.

This page is for someone who wants to install the package and train a policy
on a case of their own. Its commands were run once, in this order, on Ubuntu
under WSL, from a fresh clone, on 19 November 2026. The example for a cluster
was not run, and says so. What version 0.2.0 added (block patches, the
settings for Graphab's links, the best policy, the plan file and the command
`agree`) was run on Windows on 24 November 2026, on a made-up case.

## What you need

- Linux or Windows. Tried on Ubuntu 26.04 and on Windows 11.
- Python 3.11 (3.12 is allowed by the package and was not tried).
- [uv](https://docs.astral.sh/uv/) to install the package.
- Only for the second scorer: Java 17 and the Graphab jar, version 2.8.8.

The first installation downloads Ray and PyTorch. The package computes on the
CPU only. On Linux the lock file names PyTorch's build for the CPU alone, and
the environment takes about 2 GB.

## Install

```bash
git clone https://github.com/jequihua/auguRL.git
cd auguRL
uv sync --frozen --extra rl
source .venv/bin/activate
```

This makes an environment in `.venv` inside the package folder and switches
to it. On Windows the last line is `.venv\Scripts\activate`. `--extra rl`
adds Ray, Gymnasium and PyTorch; without it only the solvers and the
evaluators are installed. With the environment active, the commands below
work from any folder.

**Start a training from the activated environment, not with `uv run`.** Under
`uv run`, Ray used to start its helper processes through `uv` as well; they
did not find the environment and the training waited for ever. The package now
switches that behaviour of Ray off, and a training whose helper processes do
not start ends after five minutes with a message that says so. A start through
`uv run` has not been tried again since, so activate the environment as above,
or call its interpreter by its path (`.venv/bin/python`).

## Check the installation

```bash
python -m augurl check --without-graphab
```

It writes a small made-up case into a temporary folder, trains one short
iteration, continues for a second and judges the result. It prints the
versions of Python and of the libraries and ends with `Self-test passed.`
after about half a minute. Without `--without-graphab` it also scores with Graphab
when it finds it, and says whether it found Java and the jar.

## Graphab, the second scorer

Judging always scores a plan with the scorer the training used. That is the
package's own evaluator, unless the setting `producer` names another (see
"Another scorer for the training" below). When Java and the Graphab jar are
found, it also scores it with Graphab. They are looked for in this order:

1. the options `--graphab-jar` and `--java` of the command line;
2. the settings `graphab_jar` and `java` in the settings file;
3. the variables `AUGURL_GRAPHAB_JAR` and `AUGURL_JAVA`;
4. for Java only, the `PATH`.

Name them in one of these ways; the package looks nowhere else. The setting
`require_graphab: true`, or the
option `--require-graphab`, turns a missing Graphab into an error; without it
the plans are scored by the training's scorer alone and the output says so.

## A case folder

A case is a folder. Its name is the name of the case, and it holds:

| File | What it holds |
| --- | --- |
| `<case>_habitat.tif` | 1 for habitat, 0 for other land. A cell without a value lies outside the study area. |
| `<case>_resistance.tif` | The cost of crossing a cell, a positive number. A cell without a usable value cannot be entered. Habitat cells always count as 1. |
| `<case>_candidates.shp` with `.shx`, `.dbf` and `.prj` | The candidate polygons. Restoring one turns the cells it covers by at least half into habitat. |

The rules:

- Each raster has one band, square cells and no rotation, and both lie on the
  same grid.
- All three files have the same projected coordinate system, in metres.
- The identifier of a polygon is its column `candidate_` or `id`, if there is
  one, and its record number otherwise.
- Numeric columns without gaps become attributes that the policy can see;
  other columns are left out, with a warning that names them.

To see a case that the package accepts, let it write a made-up one:

```bash
python -c "from augurl.io.synthetic import write_synthetic_case; write_synthetic_case('my_case', size=12, seed=1)"
```

## Train

Training is described by one settings file. A small one, for the made-up case
above:

```yaml
case_folder: my_case      # a relative path starts at the folder of this file
run_folder: runs/first    # where the results go; new or empty
budget: 2                 # how many polygons to choose
distance: 6               # the dispersal distance, in cost units
iterations: 2             # how many iterations in all
hours: 0.5                # the time limit of one launch
num_env_runners: 2        # sampling workers; 0 samples in the main process
train_batch_size: 200     # sampled steps in one iteration
minibatch_size: 50
```

```bash
python -m augurl train settings.yaml
```

It trains and then judges the last saved policy. The first six settings have
no default. The others, with their defaults:

| Setting | Default | What it is |
| --- | --- | --- |
| `probability` | 0.01 | The probability of dispersal at the distance. |
| `cutoff` | 0.001 | Pairs of cells below this probability are left out; 0 leaves nothing out and is slow. |
| `patches` | pixel | What a patch of habitat is: every habitat cell (`pixel`), or the habitat inside each square of a grid (`block`). See "Patches" below. |
| `block_size` | none | The width of a square of that grid, in cells. Needed with `patches: block` and refused without it. |
| `min_patch_area` | none | In hectares. A block patch below it does not count. Only with `patches: block`. |
| `seed` | 42 | |
| `num_env_runners` | 0 | Sampling workers, at most 16. Use one fewer than the processors you have. |
| `train_batch_size` | 4000 | Sampled steps in one iteration. |
| `minibatch_size` | 500 | Not larger than `train_batch_size`. |
| `num_epochs` | 6 | |
| `lr` | 0.0005 | The learning rate. |
| `hidden` | 32 | The width of the model. |
| `feature_groups` | geometry, surroundings, plan_surroundings, first_gain | What the policy sees of a polygon. `attributes` adds the numeric columns of the candidates. |
| `scoring` | every_step | `end_only` scores a plan once, when it is complete. |
| `reward_scale` | initial_objective | The reward is divided by the score of the empty plan. |
| `sample_timeout_s` | 1800 | How long a worker may take for its plans, 1 second to 7 days. |
| `max_drop_fraction` | 0.05 | The share of failed episodes above which a training stops. |
| `log_level` | ERROR | The log level of RLlib. |
| `graphab_jar`, `java`, `require_graphab` | none, none, false | See above. |
| `graphab_link_set` | planar | Which patches Graphab links: `planar` or `complete`. See "How Graphab links patches" below. |
| `graphab_max_cost` | 300 | The largest cost of a link in Graphab, or `none`. |
| `graphab_threshold` | distance | The cost above which Graphab leaves a link out of its graph: a number, `distance` for the value of `distance`, or `none`. |
| `best_policy_every` | none | Score the policy's own plan every so many iterations and remember the best. See "The best policy" below. |
| `producer` | reference | What scores a plan during the training. See below. |
| `producer_options` | none | What a scorer of your own is built with. See below. |

A setting that is not in this list is refused.

### Patches

By default every habitat cell is a patch of its own. With

```yaml
patches: block
block_size: 5
```

habitat cells that touch inside one square of a fixed grid are one patch,
and travel inside a patch costs nothing. The training scores with these
patches, and judging gives Graphab the same ones. `min_patch_area` leaves
out the patches below an area.

[docs/BLOCK_PATCHES.md](docs/BLOCK_PATCHES.md) gives the rule, works an
example by hand, shows that the reward of a training is the gain of the
plan, and names the limits. The score changes with the size of the blocks;
compare only numbers made with the same settings.

### How Graphab links patches

Three settings say how Graphab builds its graph, at judging and when Graphab
scores the training. Their defaults are what version 0.1.0 had fixed. They do
not touch the package's own scorer, which links every pair of patches and
leaves out what `cutoff` says.

```yaml
graphab_link_set: complete    # every pair of patches, not only neighbours
graphab_max_cost: none        # no largest cost of a link
graphab_threshold: none       # no link left out of the graph
cutoff: 0                     # and nothing left out by the package's scorer
```

With these four, both scorers compute the same thing; on made-up cases
they agree to fifteen digits. Graphab then links every pair of patches, which
was not timed on a real case and is slow when the patches are many. With the
defaults the two differ somewhat; the command `agree`, below, measures by how
much on your case.

### The best policy

`train` judges the policy of the last iteration. The policy of an earlier
iteration can be the better one. With

```yaml
best_policy_every: 5
```

the training builds, after every fifth iteration, the plan that the policy
prefers (its first choice at every step), scores it once in full and writes
it into the record of that iteration as `preferred_plan`. `summary.json`
names under `best` the iteration whose plan scored highest, the earliest of
them when several are equal, and `judge --checkpoint best` judges it.

It is off unless you set it. The first such scoring of a launch loads the
case once more, which scores the empty plan; the later ones use what it
loaded. Each makes one full score, of the preferred plan, and its time counts
as time of the iteration. The policy of every iteration is kept either way.

### How many scores a training asks for

Every training counts how often it asks its scorer for a score, so that its
effort can be set beside that of a search:

- `scores` in the record of each iteration: one for each choice with
  `scoring: every_step`, one for each episode with `end_only`;
- `scores_empty_plan` in the record of each iteration: loading the case
  scores the empty plan once. It is one for each environment that finished
  its first episode in that iteration, and one more in the iteration where a
  launch first scored a preferred plan;
- `scores` in `first_gains.json`: one for each candidate;
- `scores_first_gains`, `scores_best_policy`, `scores_empty_plan` and
  `scores_total` in `summary.json`. `scores_empty_plan` there is the sum over
  the records plus one for every launch, which loads the case before it
  trains. `scores_total` is the sum of the three and of the `scores` of all
  records.

`scores_total` is then the number of requests the scorer received. This was
checked by a scorer that logs every request, without sampling workers and
with two. A request is not always a full measurement: with a cutoff, the
package's scorer answers most of them from the plan before.

Not counted are the requests of an iteration that was lost, those of a launch
that ended before its first iteration, and those of judging, of `agree` and
of `check`. A run folder made by an earlier version continues; its count
holds the scores of the empty plan only from then on.

### Another scorer for the training

The setting `producer` names what scores a plan during the training, for the
first gains and for the training's side of judging:

- `reference`, the default, is the package's own evaluator. It uses
  `distance`, `probability` and `cutoff`.
- `graphab` is Graphab, under the recipe that judging uses, from `distance`
  and `probability`. It takes the jar and Java from the settings `graphab_jar`
  and `java`, then from the two variables, then Java from the `PATH`; the
  options of the command line are not read for it. Its tests score the empty
  plan of the made-up case. A training with it has not been run or timed.
- `package.module:Name` is a class of your own. It is built as
  `Name(**producer_options)`, where `producer_options` is a mapping of plain
  values: text, finite numbers, true and false, nothing, and lists and
  mappings of these. The class has a `name`, lists the signals it gives in
  `provides`, with `PC` among them, and has the methods `prepare`, `evaluate`
  and `close`. It must be importable in every process, the sampling workers
  included, so install it or put it on the `PYTHONPATH`. Reading the settings
  builds it once, to refuse a mistake before anything is written.

The groups `surroundings` and `plan_surroundings` of `feature_groups` need a
scorer that carries a connectivity recipe. With a scorer of your own that has
none, name the other groups.

`docs/CHOOSING_A_PRODUCER.md` says more about the scorers and about writing
one.

With a scorer other than `reference`, `results.json` names it and holds the
training's scores under `training` in place of `python_training`. A
continuation refuses a change of `producer` or `producer_options`.

The run folder then holds:

| In the run folder | What it is |
| --- | --- |
| `settings.json`, `submitted.yaml`, `versions.json` | The settings as understood and the file as given, both of the first launch, and the versions of Python and the libraries. |
| `submitted-2-….yaml`, … | The settings file as given at each continuation. |
| `first_gains.json` | The gain of every candidate alone; computed once. |
| `iterations/0001.json`, … | One record for each finished iteration, with the scores it asked for and, where the preferred plan was scored, that plan. |
| `checkpoints/iteration_0001`, … | The policy after each iteration. |
| `summary.json` | Where the training stands: the iterations done, the last policy, the best one when `best_policy_every` is set, and the counts of scores. For every launch: the version of auguRL that made it, its iterations, hours, workers, wait and log level, the name of its settings file, why it stopped and, after a failure, the folder with Ray's logs. |
| `results.json` and `results-….txt` | The last judgment and its table. |
| `plan-….shp` with `.shx`, `.dbf` and `.prj` | The plan that the judged policy prefers, as polygons. One for each judgment; `results.json` names the last under `plan_file`. |
| `s/`, `footprints/`, `ray/` | The state for continuing, the cells of each polygon, and Ray's own folder. |

## Continue a training

Raise `iterations` in the settings file and add `--continue`:

```bash
python -m augurl train settings.yaml --continue
```

- `iterations` is the total, not what is added. `hours` counts for each
  launch, and no iteration is started that could not finish inside it.
- The run folder stays the same. `iterations`, `hours`, `num_env_runners`,
  `sample_timeout_s`, `log_level` and `best_policy_every` may change. A
  change of any other setting is refused, with a message that names it.
- A training that was killed loses the iteration it was in and goes on from
  the last finished one.
- A continued training does not give the same numbers as one that was never
  stopped: the workers are seeded anew at each launch.
- Without `--continue`, a run folder that already holds a training is
  refused; with it, a folder that holds none is refused.

## Judge

```bash
python -m augurl judge runs/first
```

It judges the last policy of a run, or the one named with `--checkpoint`:
the path of a policy under `checkpoints/`, or the word `best` when the
training was run with `best_policy_every`. It
builds one plan from the policy's first choice at every step, `--draws` plans
drawn from the policy (10 unless you say otherwise) and `--random-plans`
random plans (3), and prints for each its connectivity (PC) and its gain in
per cent over the empty plan, under both scorers when Graphab is found.

Judging the same policy twice gives the same plans and the same scores of the
package's evaluator. Graphab's scores can differ in their last digits from
one run to the next.

Judging also writes the first of these plans, the one from the policy's
first choices, as a shapefile into the run folder: `plan-….shp` with its
three companions, named in `results.json` under `plan_file`. It holds the
chosen polygons as they are in the candidates file, in the order chosen, with
two columns: `id` and `order`, 1 for the first choice. A GIS opens it beside
the case's rasters. We read it back with the library that wrote it; we did
not open it in a desktop GIS.

## Do the two scorers agree on your case

A policy is trained with one scorer and its plans are reported under
Graphab. Whether the two rank plans alike depends on the case and on the
settings. One command measures it, without training:

```bash
python -m augurl agree settings.yaml --output agreement.json --plans 30
```

It builds 30 random plans of the full budget (from the seeds `seed`,
`seed` + 1, …), scores each with the scorer of the settings and with
Graphab under the settings, and writes both scores of every plan and both
recipes into the file, which must be new. It needs Graphab, found as for
judging, and no run folder. It prints three numbers; these are from 12 plans
on a made-up case:

```text
spearman: 1.0
same_best_plan: True
one_exchange: 0.006993006993006993
```

- `spearman` is the rank correlation of the two lists of scores: 1 when both
  scorers put the plans in the same order.
- `same_best_plan` says whether the plan that is best under one is best
  under the other; with a tie for the best it is false.
- `one_exchange` is what `spearman` loses when two neighbours in rank change
  places, at this number of plans. With few plans a correlation says
  little.

The command reports and sets no limit; what is enough is yours to decide.
When all plans score alike under one of the scorers it ends with an error
and writes nothing.

## On one node of a cluster

This example was not run; we have no cluster. It is a sketch for Slurm, to be
adapted.

```bash
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=17
#SBATCH --time=12:00:00
source <path to the repository>/.venv/bin/activate
python -m augurl train <path to settings.yaml> --continue
```

- Set `num_env_runners` to one fewer than the processors of the job, and
  `hours` a little below the time of the job, so that the training ends by
  itself and judges before the job is cut off.
- Submit the first job without `--continue`, every later one with it and with
  a larger `iterations`.
- Ray keeps its own files in a short folder under `/tmp` and removes it at
  the end. When a training fails, the folder is kept and `summary.json` names
  it.

## From Python

Everything the command line does is a function:

```python
from augurl.rl.case_training import train_case
from augurl.rl.case_judging import judge_case

summary = train_case("settings.yaml")
result = judge_case("runs/first", draws=3, random_plans=2)
```

The solvers work on a problem loaded from a case folder:

```python
from augurl.families.connectivity import training_recipe
from augurl.io.load import load_problem
from augurl.solve import greedy_local

problem = load_problem("my_case", 2, training_recipe(6, 0.01, min_probability=0.001))
try:
    result = greedy_local(problem)
    print(result.selection_order, result.score.objective)
finally:
    problem.close()
```

`load_problem` works out which cells each polygon covers every time it is
called. With `cache_dir="some_folder"` it keeps them in that folder and reads
them back at the next call for the same files.

A kind of problem of your own, with its own layers, its own scorer and its
own objective, is declared in your code and needs no change to the package.
`docs/PROBLEM_SHAPE.md` says what a problem is made of, and
`docs/DEFINING_A_PROBLEM.md` builds one step by step, up to a short
training. It is used from Python; the command line reads connectivity cases.

A plan of your own becomes a shapefile with `write_plan`, which judging uses
too. It takes the case folder, the identifiers of the polygons in the order
chosen, and a new file name:

```python
from augurl.io import write_plan

write_plan("my_case", [3, 0], "my_plan.shp")
```

`greedy_local` can save its state after every choice (`on_choice`) and go on
from a saved state (`state`), so that a search of many hours survives a stop.
Things to know about it:

- It compares scores as ordinary 64-bit numbers.
- With a cutoff it measures again, after a choice, only the candidates that
  the choice can have changed, and keeps the gain of the others. A kept gain
  can differ from one measured again by the last digit of the score. This
  shows only where capacities inside one raster differ by many orders of
  magnitude, which a case folder does not give.
- With block patches and a `minarea` it keeps no gain and measures every
  candidate again after every choice (`docs/BLOCK_PATCHES.md`).
- A saved state is refused by a problem with other land, units, interventions,
  budget, objective or evaluator settings. Beyond that, giving it the same
  problem is your part.
- Scores that you hand it and that were made by full evaluations can differ
  from a continued search in their last digits.
- The same holds when the problem was built with a cache and another solver
  ran on it first.

## Limits

- On Windows, a run folder whose full path is longer than about 165
  characters fails, because Windows allows 260 for a file inside it.
- At most 16 workers, on one machine. The package computes on the CPU.
- The command line trains on one case, for restoration. Protection and the
  other solvers are used from Python.
- One training uses one seed. A second seed is a second run folder.
- No training on a real case has been run with block patches, with a
  minimum area or with `best_policy_every`; the tests train a few short
  iterations on made-up cases.

## Versions and what may change

The version is the `version` of `pyproject.toml`;
`python -m augurl --version` prints it, and
[CHANGELOG.md](CHANGELOG.md) says what each version changed. While the
version begins with 0, anything may change from one version to the next. What
we try to keep, and name in the change log when it changes:

- the command line, `python -m augurl`, and the settings file it reads;
- the files of a case folder and of a run folder, as described above;
- the functions shown under "From Python" and in the pages under `docs/`.

Everything else is internal. A run folder is meant to be continued and judged
with the version that made it or a later one; the change log says when a
version breaks that.

What has been run: Python 3.11, on Windows 11 and on Ubuntu, on the CPU, with
Ray 2.60. Python 3.12 is allowed by the package and has not been tried.

## Tests

```bash
python -m pytest tests -q -p no:cacheprovider
```

The tests need nothing but the package with its `rl` extra and the
development tools that `uv sync` installs. They take three to five minutes; a
few of them train for a few seconds. The tests that compare with Graphab are
skipped when Java and the Graphab jar are not found;
[tools/graphab/README.md](tools/graphab/README.md) says where to put them.
`python -m pytest tests/unit` runs the larger part in under a minute.

[CONTRIBUTING.md](CONTRIBUTING.md) says how to report a problem or propose a
change.

## Licence and how to cite

auguRL is under the Apache licence, version 2.0 ([LICENSE](LICENSE)). You may
use it, change it and pass it on, also commercially. When you pass it on,
changed or not, keep the files [LICENSE](LICENSE) and [NOTICE](NOTICE) with
it and say in every file you changed that you changed it.

If you use auguRL in work that you publish, please cite it.
[CITATION.cff](CITATION.cff) holds the reference, and GitHub shows it under
"Cite this repository".
