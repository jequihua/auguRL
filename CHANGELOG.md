# Changes

What changed in each version of auguRL, newest first. The version is the
`version` of `pyproject.toml`. While it begins with 0, anything may change
from one version to the next; this page names what a user has to know.

## 0.12.2

19 December 2026.

- **Training with IMPALA.** When a minibatch ends partway through a
  plan, the built-in learner now estimates future rewards from the
  plan after the last choice. It could previously use the plan at the
  start of the minibatch. This can change the policy you learn. PPO
  and the score of a given plan are unchanged.
- **Continuing an IMPALA run.** You keep the saved weights. New
  updates use the corrected calculation. The trainer records
  `"impala_bootstrap": "successor"` in each new iteration with the
  built-in IMPALA learner. You can still judge older policies.
  To compare runs that use the same calculation throughout, start
  each run from scratch.

## 0.12.1

17 December 2026.

- **Continuing an interrupted run.** When a run without a feature
  table stops after saving `first_gains.json` but before recording
  the cost of preparation, a retry now counts the original empty-plan
  requests once. It cannot recover work that left no record or
  correct an undercount already saved in an older summary. You can
  still continue and judge 0.2.0 runs that saved gains with
  `first_gain` off.
- **Training steps.** The standard environment checks which choices
  are legal once per step and shares the result with built-in
  observations. The scoring rules and rewards stay the same. Custom
  feature functions keep their usual calls.
- **Writing comparison records in Python.** `RunLog.config` now
  returns a copy. Editing it leaves the run unchanged. Assigning to
  it raises `AttributeError`. Set the methods and seed before creating
  the log. `write_plan` checks that the choices match the scored plan.
  Use a nonnegative Python integer for `evaluations` and a finite,
  nonnegative Python integer or float for `seconds`. Booleans fail
  both checks. A mismatch or invalid value raises `ValueError` before
  the log appends the row. The log still uses the score you supply.

## 0.12.0

15 December 2026.

- **Choosing a policy input.** PPO and IMPALA use the unit model
  for any supplied feature function, even a callable that tests
  false. Pass `None` for raster inputs.
- **Reusing restoration observations.** A builder reuses preparations
  for the same problem while it is alive. The next lookup releases
  entries for discarded problems. First gains you supply still bind
  the builder to one problem.
- **Designation between scores.** With end-only scoring,
  [`designation_features`][augurl.families.designation.features.designation_features]
  keeps the last scored habitat amounts.
  [`designation_plan_features`][augurl.families.designation.features.designation_plan_features]
  uses current amounts with the standard scorer and objective, without
  requesting a score or changing rewards.
- **Named observations in Python.** [`UnitFeatures`][augurl.rl.named.UnitFeatures]
  lists the preset columns and lets you add measurements by unit ID,
  values at each step and whole-plan values. Keep your function source
  and inputs. Train a new policy when the order or meaning changes,
  even at the same width.
- **Restoration tables.** Set `feature_table` to append selected CSV
  columns. Continuation and judging check the saved measurements
  against the run and reuse them without the CSV. Start a new run to
  change them. Runs without a table still use their original inputs.

## 0.11.0

14 December 2026.

- **Restoration observations.** Set `neighborhood_metric: grid` to count
  grid steps for `surroundings` and `plan_surroundings`. The default,
  `starting_cost`, uses the starting resistance. A given plan scores
  the same either way. Start a new run to switch.
- **Saved runs.** When you continue or judge a run, the loader checks
  `neighborhood_metric` in `first_gains.json` against `settings.json`
  and refuses a mismatch. Only grid runs add the key to
  `first_gains.json`. A missing key in either file means `starting_cost`.
- **Memory.** Building the sparse neighbourhood matrices uses less
  temporary memory. The finished matrices take the same space as before.
  A wide radius can cover most of the landscape, and each sampling
  worker and judge can hold a separate copy.

## 0.10.0

13 December 2026.

- **Starting Ray.** [`training_session`][augurl.rl.train.training_session]
  raises `RuntimeError` before building the algorithm if Ray has no
  local node or the driver joined a different node. The check also
  applies when you sample in the main process. It cannot prevent a
  port collision or a hang during startup.
- **Replacing a sampling worker.** If you call `training_session`
  directly with remote workers and the standard callback, each worker
  sends one extra message per completed episode and waits for the
  session to record it. If a worker stops without reporting an error,
  RLlib may replace it. The replacement takes the next scenario draw
  after that worker's last recorded completion, or starts at zero
  if there was none. An interrupted draw can repeat. The session
  cannot recover an error the worker never reported. A reported Python
  error still stops training.
- **Counting dropped episodes.** In these sessions, `scenario_sampling`
  includes completions from earlier workers, even when the learner
  has yet to receive the samples. A dropped episode counts as both
  completed and dropped. Training stops above `max_drop_fraction`
  and can continue at the limit. Each training call must be able to
  read the counts and report a positive, finite number of sampled
  steps. IMPALA can sample without updating the policy.
  Evaluation workers have separate draws and counts.
- **Copying an error.** Copies of `DroppedEpisodeLimit` keep the type,
  message, statistics and notes. This also applies to deep copies,
  `pickle` and Ray's `cloudpickle` when the contents support them.
- **Resubmitting a job.** Retry automatically only on exit status `75`.
  It means training still has iterations left after reaching a startup
  or sampling limit or running out of `hours`. Resume with `--continue`
  in the same run folder. File, worker and judging timeouts
  return `1`, including a timeout while judging after training.
  Look above the final `augurl:` line for the worker's traceback and
  the reset number, worker index and problem ID when available.
- **Closing problems.** If the training environment rejects a factory's
  problems at construction, it tries to close each distinct problem
  once. If you pass fixed problems directly to
  [`AugurlEnv`][augurl.rl.env.AugurlEnv] and construction fails, you
  still own them. If a replacement fails validation during reset, the
  environment tries to close it and keeps the previous episode available.
  If closing the previous problem fails, the environment tries to close
  the replacement too and raises the first error.
- **Reusing an empty-plan score.** The Python reference scorer warns
  before recalculating a saved score it cannot use. The message names
  the failed check. Look in the worker's log if a worker scores the
  plan. The first launch after an upgrade can recalculate the score
  because the package version has changed.
- **Rechecking pixel gains.** The local greedy search allows for
  rounding when adding up costs along a path. It rechecks choices
  tied at twice the cutoff distance. The scoring cutoff stays exact.
- **Block scores.** With a cutoff, a local update now calculates the
  grid area in the same order as a full score. The last digits of
  `PC`, its error bound and a reward based on `PC` can change. This
  can affect the order of nearly equal gains.

## 0.9.0

12 December 2026.

- **Errors on sampling workers.** When the training session checks
  for worker errors, it stops the run on the first report it finds.
  In 0.8.4 the run could continue with fewer workers or skip a
  scenario. As in training without workers, you receive the error
  raised by the problem factory, scenario factory, environment,
  feature function, policy module or callback. The main process adds
  the worker's traceback as a note if the error accepts notes. If
  the worker cannot pickle the error or the main process cannot
  unpickle it, you receive a `RuntimeError` with the original type
  and message.
  [`train_run`][augurl.rl.run_training.train_run] saves the type of
  the error you receive as the stop reason. A scoring failure during
  a step still drops the episode.
- **When you receive the error.** The session raises only the first
  reported error. [`training_session`][augurl.rl.train.training_session]
  checks for it when it builds the algorithm. During training,
  `Algorithm.train` checks when RLlib brings a worker back and at
  the end of each iteration. With PPO you receive the error from
  `Algorithm.train` when sampling for the iteration finishes.
  If your callbacks override
  `on_train_result` without calling the package's method or checking
  for reports themselves, `Algorithm.train` does not raise the
  worker's error at the end of the iteration.
- **Errors at the end of a session.** If an `Exception` leaves the
  session's block while a report is pending, the session raises the
  worker's error in its place. With IMPALA, `Algorithm.train` first
  raises RLlib's error for the lost worker. You receive the worker's
  error when RLlib's error leaves the block. IMPALA workers can
  keep sampling and report an error after the last iteration. If the
  block ends normally, the session discards any pending report.
- **Starting workers.** A session with sampling workers starts one
  extra Ray process and waits for it to load the configuration before
  building the algorithm. If workers cannot import a factory's module,
  the session ends with Ray's error, which names the module. In 0.8.4
  you received `IndexError: list index out of range`. If a worker
  could not build its environment, you received the same `IndexError`
  or training continued with fewer workers.
- **Restarting workers.** In 0.8.4 an error that interrupted an
  episode went unreported. RLlib waited 60 seconds before ending
  the worker and starting it again.
  [`build_training_config`][augurl.rl.train.build_training_config]
  removes that wait. If you use the configuration without
  `training_session`, workers send no reports and RLlib restarts a
  failed worker immediately. As before, RLlib restarts a worker
  whose process ends without a Python error.
- **Upgrading from 0.8.4.** These rules for worker errors also apply
  to raster training. They replace the behaviour described for
  sampling workers in the 0.8.4 entry. The raster order check applies
  without a feature function when there are as many actions as grid cells
  and all actions belong to one intervention. It rejects a unit with
  an available choice if the unit covers only part of a cell or
  spans several cells.
  Since 0.8.4 the environment has rejected such units at construction
  for fixed problems and the first problem from a scenario factory.
  It still checks later generated problems at reset.
- **Step errors.** If an error escapes a step, you now receive that
  error even without sampling workers. RLlib used to raise a
  `RuntimeError` without a message and give the step's error as its
  cause. If your code raises `RuntimeError()` from another error
  during sampling, you likewise receive the cause.
- **Reset errors and tracebacks.** When a reset fails, the training
  environment tries to add a note with the reset number, runner index
  and requested problem ID. The traceback shows the note if the
  exception accepts it. Otherwise the environment raises the original
  exception without the note. For `ValueError`, `TypeError`,
  `RuntimeError` and `OSError`, the command line prints the message
  without the reset note or the worker's traceback.
- **External scorers.** You can now pickle and copy
  [`ExternalToolError`][augurl.evaluate.external.tool.ExternalToolError].
  When this error reaches you through Ray during training, it keeps
  its type and message. Ray's attempt to copy it used to raise
  `TypeError: ExternalToolError.__init__() missing 2 required positional arguments`
  even without sampling workers. If a scorer raises `ExternalToolError`
  while scoring a step, the environment records the error type and
  training drops the episode. You do not receive that exception.
- **Continuing a run.** You can continue a run in its 0.8.4 run
  folder. On the first launch with 0.9.0, the Python scorer
  recomputes the empty plan's score and saves it.

## 0.8.4

12 December 2026.

- **Unit order in raster training.** If you use
  [`build_training_config`][augurl.rl.train.build_training_config] or
  [`train_run`][augurl.rl.run_training.train_run] without a feature
  function, the training environment checks unit order when it has one
  action per grid cell and all actions belong to one intervention.
  Each unit with an available choice must occupy the cell at its
  action's row-major position. If the unit occupies another cell, the
  environment raises `ValueError` and names the action and unit.
  With no sampling worker, you receive that error. With sampling
  workers, if the environment refuses a problem at construction, RLlib
  logs the `ValueError` at level `ERROR` and you receive `IndexError`.
  If a worker refuses a problem from a scenario factory at a later
  reset, training continues without that problem and you receive no error.
  Version 0.8.3 rated affected actions by the wrong cells. Retrain any
  policy trained that way. You cannot continue a run on a fixed problem
  with this mismatch in its old run folder. `Units(shape)` gives the
  required order when every problem holds the same identifiers in the
  same order. Training with unit rows, training from the command line
  and [`AugurlEnv`][augurl.rl.env.AugurlEnv] itself are unchanged.
- **The empty plan's score.** On the first launch of 0.8.4 in a run
  folder from 0.8.3, the Python scorer recomputes the empty plan's
  score and saves it.

## 0.8.3

11 December 2026.

- **Observations without scoring.** [`AugurlEnv`][augurl.rl.env.AugurlEnv]
  has a new [`observation`][augurl.rl.env.AugurlEnv.observation] method.
  It returns the observation for the episode's current score or for a
  score you supply for the same problem. The environment requests no
  score in either case.
- **Raster masks.** A raster environment now returns `unit_valid_mask`
  with one entry per unit of the first problem, as declared. In 0.8.2
  the mask had one entry per grid cell. If the first problem had more
  or fewer units than the grid had cells, the observation fell outside
  the declared space. The mask is unchanged when the counts match.
  Unit rows and training from the command line are unaffected.
- **The empty plan's score.** On the first launch of 0.8.3 in a run
  folder from 0.8.2, the Python scorer recomputes the empty plan's
  score and saves it.

## 0.8.2

11 December 2026.

- **Pairs at the exact reach.**
  [`connectivity_change`][augurl.families.connectivity.connectivity_change]
  now returns the difference between two full scores even when a
  path's cost equals the reach to the last bit. In 0.8.1 it could
  miss the pair of cells at the ends of that path. Scores for
  training, judging and solvers are unchanged.
- **A time limit that fires late.** If a library holds Python's
  interpreter lock past a limit, the timer can fire late when the
  library releases the lock. The launch then has the full 120 seconds
  for cleanup before it exits with status `75`. On Linux, the last
  resort in 0.8.1 could end the launch first with status `1`.
- **Cluster jobs.** The cluster guide's job sketch now sets
  `JOBS_LEFT` for `sbatch` itself. The sketch has not been run on Slurm.
- **The empty plan's score.** On the first launch of 0.8.2 in a run
  folder from 0.8.1, the Python scorer recomputes the empty plan's
  score and saves it.

## 0.8.1

10 December 2026.

- **Ray startup.** If a worker process exits while Ray is starting, the
  launch continues. Startup takes about a minute longer in that case.
- **A launch that cannot stop.** A library can hold Python's interpreter
  lock, or the whole process can be suspended. If this keeps the launch
  from stopping within 180 seconds after a time limit or the deadline
  set by `hours`, Python's `faulthandler` prints the stack of each thread
  and, except on Windows, ends the process with status `1`. On Windows,
  end the process yourself if it is still running. Resume the launch
  with `--continue` in the same run folder.
- **The empty plan's score.** On the first launch of 0.8.1 in a run
  folder from 0.8.0, the Python scorer recomputes the empty plan's
  score and saves it.

## 0.8.0

9 December 2026.

- **Full scores on large grids.** When each source reaches only a small
  part of the grid, the Python scorer computes a full score faster.
  Scores can differ from 0.7.0 in the last digits.
- **Updates after one choice.** With pixel patches and a cutoff above zero,
  the Python scorer can update just the affected habitat cells' shares
  of the score. After one more choice, the update matches a full score
  to the last digit.
  `scores_by_route` counts more updates as `reference-local`.
- **Reusing the empty-plan score.** The built-in Python scorer saves the
  score in `empty_reading.json` and, with a cutoff above zero, each
  habitat cell's share in `empty_reading.npy`. Sampling workers, later
  launches and judging read the saved score when the package version,
  scorer settings and case rasters match.

## 0.7.0

8 December 2026.

- **Judging and exit status.** When training ends without an error and
  the run has iterations left, `train` skips judging, reports how many
  have finished and exits with status `75`. On a training timeout,
  `train` prints the timeout message and also exits with `75`. Other
  training errors exit with `1`. Job scripts must resume the run with
  `--continue` on `75`. The launch that reaches the target judges the policy.
- **Lost episodes.** Each iteration record includes
  `undelivered_episodes_iteration`. With PPO the trainer warns when
  a reply containing finished episodes goes missing. Version 0.6.0
  turned off RLlib's timeout for sampling, so
  `rllib_worker_answers_dropped_lifetime` misses lost sampling replies.
- **Cluster jobs and logs.** The cluster guide explains how to budget
  time for judging and how to continue a run across a chain of jobs.
  The run-folder reference explains where to find Ray's logs if the
  trainer managed to copy them after a stopped launch.

## 0.6.0

8 December 2026.

- **Time limits on training.** With PPO, RLlib waits for every sampling
  worker, so a slow worker's episodes count towards the round. `sample_timeout_s`
  now limits the training step of an iteration and defaults to `auto`.
  If you already set a number, a training step that takes longer ends
  the launch. The new `start_timeout_s` limits the start of Ray and
  its workers. Either timeout gives exit status 75, and `--continue`
  resumes the run. The deadline set by `hours` can stop startup or
  the training step of an iteration.
- **Diagnosing a stopped launch.** The trainer prints progress lines
  for each stage on standard error. When it copies Ray's logs after
  a stopped launch, `ray_logs` in the launch record points to the copy
  in the run folder. If a round returns no episodes, the trainer reports
  that every sampling worker failed or was restarting.
  For an unexpected error, the command prints a traceback.
- **Judging after training.** When no iteration has finished, `train`
  skips judging and reports that there is nothing to judge.

## 0.5.2

7 December 2026.

- **Costs too large to add up.** When the costs of the cells that a
  candidate restores add up to more than a float can hold,
  `load_problem` raises `ValueError` and names the candidates, in
  place of `OverflowError`.
- **A money budget too small for the costs, in code.** The
  restoration features refuse a problem built in code whose budget
  in money is so small that a charge divided by it is not a finite
  number, before any candidate is scored, with the message that
  `load_problem` gives for a case. Before, the features held an
  infinite share and the environment refused the observation.

## 0.5.1

7 December 2026.

- **Validated settings refuse changes.** The mappings `budget`,
  `algorithm_options` and `producer_options` of validated settings,
  and the mappings and lists inside them, raise `TypeError` when they
  are changed; build new settings instead. They are private
  subclasses of `dict` and `list`; to write them with PyYAML, dump
  the settings first.
- **Clearer refusals of a budget.** A limit or a cost that is an
  integer too large for a float raises `ValueError` in place of
  `OverflowError`. A budget in money so small that the cost of a
  candidate divided by it is not a finite number is refused when the
  case is loaded.
- **Settings read from JSON.** `model_validate_json` of
  `CaseTrainingSettings` and `RunSettings` accepts the JSON that
  `model_dump_json` writes; it refused the folders before.
- **The tools of each launch.** Each launch record of a run folder
  names `graphab_jar` and `java` where the launch's settings set
  them, so that a continuation with other tools is recorded.
- **The work folder of an external scorer** is removed once a
  stopped program lets it go, within five seconds; the removal
  failed before, as seen on Windows.

## 0.5.0

6 December 2026.

- **Restoration within a money budget.** A case folder may hold a
  raster `<case>_cost.tif` with the cost of restoring each cell, on
  the grid of the habitat raster. `budget`, in the settings file and
  in `load_problem`, takes a mapping with `money`, `selections` or
  both, beside a whole number of selections as before. With money,
  the loader charges each candidate the sum of the costs of the cells
  that its restoration turns into habitat, keeps it as the attribute
  `restoration_cost`, and refuses a missing, negative or non-finite
  cost in such a cell. The
  policy sees the share left of each account and the cost of each
  candidate as a share of the money ("Restore within a Money
  Budget").
- **The made-up case** of `write_synthetic_case` holds a cost raster
  as well; its other files are as before for every size and seed.
- **A raster environment** whose budget has no `selections` showed no
  steps left in its observation; it shows the steps that the
  available choices and an action limit leave.

## 0.4.0

5 December 2026.

- **`algorithm_options`.** A new setting: a mapping of training options
  that is passed to RLlib's PPO as written, such as `clip_param`,
  `entropy_coeff` and `lambda_`. Its default, an empty mapping, trains
  as before. Three kinds of names are refused before the run folder is
  made: a name that RLlib's PPO does not know, a name that has a
  setting of its own (`lr`, `gamma`, `train_batch_size`, `num_epochs`
  and `minibatch_size`), and a few that the package keeps fixed. Of the
  values the package checks only that they are finite JSON data.
  `settings.json` of a run folder holds the mapping. A continuation
  with another mapping is refused, and a run folder made before
  continues with the empty one ("Settings File", under "The Training").
- **`algorithm`.** A new setting with the values `ppo` and `impala`.
  `ppo` is the default and trains as before. With `impala`, RLlib's
  IMPALA trains the policy, with the settings of the package and RLlib's
  own defaults for the rest. What differs with it: an iteration samples
  at least `train_batch_size` steps; the learner is updated once for
  every `train_batch_size / 50` episodes, which is several times in an
  iteration when episodes are short, and an iteration with episodes of
  more than 50 steps can pass without an update, whose record then
  holds 0 under `rllib_steps_trained`; `minibatch_size` has to be a
  multiple of 50; `sample_timeout_s` is not used; and
  `algorithm_options` takes the names of IMPALA, of which eight pass.
  The algorithm is fixed for a run folder: a continuation with the
  other one is refused, and a run folder made before continues with
  `ppo`. IMPALA was tried on one small case and nothing was tuned
  ("Settings File", under "The Training"; "Limits and Support", the
  row "Algorithms").
- **Renamed, and no old name is kept.** `PPOSettings` is now
  `TrainingSettings`, `PPOMethod` is `TrainingMethod`,
  `build_ppo_config` is `build_training_config` and `ppo_session` is
  `training_session`. Code that imports an old name fails. The method
  of a run configuration is named `training` where it was `ppo`, and a
  run configuration that names `ppo` is refused.
- **The saved policy** of an iteration is taken from the learner, with
  either algorithm. With PPO its weights are what they were.
- **Numbers with an exponent.** A settings file may write a number as
  `1e-3`. It was read as text before, and a setting such as `lr` was
  refused. A value of this form that is meant as text, such as a
  folder named `1e3`, now has to stand in quotes, also in the
  settings file of a run that is continued.
- **The designation solver** allows `1e-5` where it allowed `1e-9`
  between the solver's value, the scored shortfall of its plan and the
  bound. It refused about one right answer in 5,000 made-up tables,
  because the solver itself works to about one millionth; the plan it
  returns can be that much short of the best one ("Designation: Choose
  Sites to Protect", under "Read the Certificate").
- **Smaller changes.** `TrainingSettings` refuses a `minibatch_size`
  above `train_batch_size` when it is made, in Python and in a run
  configuration read from a file. `DEFAULT_PPO_SETTINGS` of
  `augurl.rl.train`, which nothing read, is gone. Ray's own output of
  a new launch lies in a folder `training` where it lay in `ppo`. On
  Windows, a very deeply nested folder left by an earlier training no
  longer stops the next one.

## 0.3.0

3 December 2026.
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
