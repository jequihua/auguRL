# Run Folder Files

## Files and Folders

A case [run folder](../concepts/run-folder.md) holds training records, checkpoints
and judgments. In a name, `…` stands for a number, a pair of numbers or a hash.

| Name | Type | Contents |
| --- | --- | --- |
| `settings.json` | JSON object | The first launch saves its effective settings, including defaults and resolved paths. With `auto`, `num_env_runners` holds the resulting worker count. |
| `versions.json` | JSON object | The first launch records the Python version and the versions of the libraries loaded. |
| `submitted.yaml`, `submitted-….yaml` | YAML files | Exact input when a launch takes a YAML file. Continuations add the launch and attempt numbers to the name. |
| `.training.lock` | Lock file | Allows one trainer at a time to write to the folder. The file stays between launches. |
| `footprints/` | Folder | Cached cells and fractions covered by each candidate polygon, in `footprints-v1-….npz`. |
| `empty_reading.json`, `empty_reading.npy` | JSON object, NumPy array | The Python scorer's reading of the empty plan and, with a cutoff, each habitat cell's share of it. Each launch saves them when it prepares the case. The sampling workers, judging and later launches use them in place of a new score when the package version, the scorer's recipe and the case's rasters are the same. The JSON object holds a checksum of its own content under `sha256`. A file that is missing, damaged or changed by hand is not used, and the score is computed. |
| `first_gains.json` | JSON object | Case identity, any selected CSV measurements and the [first gains](#first-gains) for candidates scored on their own. |
| `iterations/` | Folder | One numbered record, `iterations/….json`, per finished iteration. |
| `checkpoints/` | Folder | Saved policies in `iteration_…/` folders. A retry can use `iteration_…_launch_…/`. |
| `s/` | Folder | Training state for continuation, in `s/…-…/` for each launch and iteration number. |
| `ray/` | Folder | Ray's training output under the launch number. After an error, a time limit or the deadline stops a launch in Ray, the trainer tries to copy Ray's logs into `ray/…/ray-logs/`, and the launch names the copy under `ray_logs` when it has made one. |
| `summary.json` | JSON object | Training progress, score counts and launch history. |
| `results.json`, `results-….txt` | JSON object, text file | Latest judgment and its printed table. Earlier tables keep their names. |
| `plan-….shp` | Shapefile geometry | Original polygons of the judged policy's preferred plan, in choice order. |
| `plan-….shx` | Shapefile index | Location of each polygon in the geometry file. |
| `plan-….dbf` | Attribute table | Integer polygon `id` and choice `order`, starting at `1` for the first choice. |
| `plan-….prj` | Projection file | Coordinate system of the case's candidate polygons. |

## Run Summary

`summary.json` records the latest launch and the iterations finished across all launches.

| Key | Type | Meaning |
| --- | --- | --- |
| `iterations` | Integer | Number of finished iterations. |
| `in_progress_iteration` | Integer or `null` | Number of the iteration under way, if any. |
| `last_record` | String or `null` | Path to the last finished iteration's record. |
| `checkpoint`, `state_checkpoint` | String or `null`, each | Paths to that iteration's policy and training state, relative to the run folder. |
| `longest_iteration_seconds` | Number | Longest recorded iteration in seconds, once an iteration has finished. |
| `scores_first_gains` | Integer | Score requests for candidates tried on their own. |
| `feature_table_sha256` | String, optional | SHA-256 checksum of the table and its inputs, saved before training. Continuation and judging refuse a missing or different checksum for a policy trained with a table. |
| `scores_best_policy` | Integer | Preferred plans scored during training. |
| `scores_empty_plan` | Integer | Empty-plan requests from case preparation and finished iterations. A request counts even when the scorer uses a cached reading. |
| `scores_total` | Integer | Recorded training requests for first gains, preferred plans, empty plans and the `scores` in finished iteration records. Lost iterations and separate judging are excluded. |
| `launches` | Array of objects | Launch records in order, starting with the first. |
| `launch_seed_spacing` | Integer | Spacing between the seeds of successive launches. Absent in a run folder made before the key existed. Such a folder allows at most sixteen sampling workers per launch. |
| `status` | String | `training`, `finished` or `failed` for the latest launch. |
| `stop_reason` | String or `null` | `iteration_limit` means the run reached `iterations`. With `deadline_admission_reserve`, too little of `hours` remained to start another iteration. With `iteration_finished_after_deadline`, an iteration ended after `hours` elapsed and before the trainer stopped it, as one does that runs without limits outside the main thread of the process. The trainer skips its record and policy checkpoint and lists its number in the launch's `lost_iteration`. With `deadline_during_iteration`, `hours` ran out during the training step of an iteration and the trainer stopped it; its number is in `lost_iteration`. With `deadline_during_start`, `hours` ran out while Ray and the sampling workers started. On failure this field holds the exception name, such as `TimeoutError` when the start outlasted `start_timeout_s` or an iteration outlasted `sample_timeout_s`. During training it is `null`. |
| `wall_seconds` | Number | Elapsed seconds for the last launch whose end the trainer recorded. |
| `best` | Object | Highest preferred-plan `objective` (number) among periodic checks, with its `iteration` (integer) and `checkpoint` path (string). The earliest such iteration wins a tie. |
| `ray_runtime_directory` | String | Path to the Ray logs retained after a failure or a stop by a time limit or the deadline. A continuation keeps this path in the record of that launch. |
| `failure_statistics` | Object | When the run exceeds its failure limit, `completed` counts all finished episodes, `dropped` counts failures (both integers), and `drop_share` is the fraction that failed (number). `undelivered` (integer) counts the episodes of the last round in replies that did not arrive; it is absent in a run stopped before the key existed. |

### Score requests on continuation

The scorer can answer a request without a new evaluation. For sampled
steps, see `steps_sampled_iteration` in the [iteration records](#iteration-records).
For elapsed time, see `wall_seconds` and the launch records.

A new run counts one request per legal first choice when `first_gain`
is on. The main process requests the empty plan once, as does each extra
process recorded in [`first_gains.json`](#first-gains).
Each launch that reuses the file and saves its counts adds just one
empty-plan request, regardless of its sampling worker count.

If the file exists but the summary still has zero finished iterations
and all four score counters explicitly set to integer zero, a retry
counts the original preparation once. With a table, the summary must
also lack `feature_table_sha256` at this point. Four first choices and two
extra processes give seven requests in preparation and eight after the
retry, before training. If the original counts were already saved, the
same retry also brings the total to eight.

The trainer cannot recover work lost before it saved the file or count
other unrecorded attempts. If an older run without a table lacks `scores_total`, the
trainer reconstructs the earlier count from recorded first gains and
only the iterations the summary marks as finished. Missing counters
cannot establish that preparation went uncounted. An older saved total
can still be low if a retry missed the original empty-plan requests
after an interruption between saving the file and saving the counts.

### Launch records

Each entry in `launches` describes one start of training.

| Key | Type | Meaning |
| --- | --- | --- |
| `launch`, `augurl_version` | Integer, string | Launch number starting at `1`, and version of auguRL at that launch. |
| `settings` | Object | [Launch settings](settings.md) for `iterations`, `hours`, `num_env_runners`, `sample_timeout_s`, `start_timeout_s`, `log_level` and, when set, `best_policy_every`; also `graphab_jar` and `java` when set. With `auto`, `num_env_runners` holds the resulting worker count. A launch recorded before version 0.5.1 holds neither `graphab_jar` nor `java`. A launch recorded before the key existed holds no `start_timeout_s`. |
| `processors` | Integer | Number of processors available to the process at this launch. Absent in a launch recorded before the key existed. |
| `submitted_yaml` | String | Name of the archived input when the trainer received a YAML file. |
| `limit_hours`, `elapsed_hours` | Number, each | Time allowed for this launch and time recorded so far, both in hours. |
| `elapsed_hours_complete` | Boolean | Whether the trainer recorded the final elapsed time. |
| `status` | String | `training`, `finished`, `failed` or `interrupted`. A continuation marks an unfinished launch as interrupted. |
| `stop_reason` | String | Reason for stopping when the trainer recorded the end of this launch, as in the summary. |
| `lost_iteration` | Integer or `null` | Iteration still pending when the launch stopped, if any. |
| `problem_build_seconds` | Number | Seconds the launch took to prepare the case and build its problem, without the first gains. Absent in a launch that did not prepare a case. |
| `start_limit_seconds` | Number or `null` | The limit that `start_timeout_s` set for the start of Ray and its sampling workers, in seconds, or `null` when it set none. The deadline of `hours` applies besides. Absent in a launch that did not start Ray. |
| `ray_logs` | String | Folder in the run folder with a copy of Ray's logs, kept when an error, a time limit or the deadline stopped the launch. Files above 64 MiB are not copied; `skipped.txt` names them. |
| `ray_runtime_directory` | String | Folder retained for this launch after a failure or a stop by a time limit or the deadline. |

## Iteration Records

Use `iterations` in the summary to identify the finished iterations.
An interruption can leave a later `iterations/….json` file in the folder.
The run-wide counts include earlier launches.

| Key | Type | Meaning |
| --- | --- | --- |
| `iteration`, `launch` | Integer, each | Iteration number across the run and launch number that produced it. |
| `checkpoint` | String | Path to the policy saved at this iteration. |
| `impala_bootstrap` | String, optional | `successor` means the package's IMPALA learner uses the plan after the last choice in a minibatch to estimate later rewards if the episode continues. |
| `seconds` | Number | Time in seconds for the training step and, on a periodic check, for scoring the preferred plan. |
| `limit_seconds` | Number or `null` | The limit that `sample_timeout_s` set for the training step of the iteration, in seconds, or `null` when it set none. The deadline of `hours` applies besides. Absent in a record made before the key existed. |
| `steps_sampled_iteration` | Integer | Steps in the worker replies received, including steps in failed episodes. |
| `scores` | Integer | Requests to score choices with `every_step`, or complete plans with `end_only`, in those replies. |
| `scores_by_route` | Object | Number of successful scores on each route in those replies. The Python scorer uses `reference` to score the whole raster and `reference-local` to update the previous score. Absent in a record written before the key existed. |
| `scoring_seconds` | Number | Time the environments spent scoring, in seconds. With sampling workers, the record adds their times together. Absent in a record written before the key existed. |
| `scores_empty_plan` | Integer | Empty-plan scores from environments whose first episode appears in this iteration's replies. The first preferred-plan check of a launch adds one. The count includes requests that the saved reading answered without a new score. |
| `returned_episodes`, `dropped_episodes_iteration` | Integer, each | Successfully scored episodes and failed episodes in the replies received this iteration. |
| `undelivered_episodes_iteration` | Integer | Episodes that the workers finished this iteration in replies that did not arrive. With PPO the trainer waits for every worker, so a value above `0` means replies were lost, and the trainer warns. With IMPALA, an episode still on its way counts here in one iteration and is subtracted in a later one. Absent in a record written before the key existed. |
| `episode_return_min`, `episode_return_mean`, `episode_return_max` | Number, each | Lowest, mean and highest sum of rewards among those successful episodes. |
| `rllib_steps_sampled` | Integer | Steps RLlib reports sampling this iteration. |
| `rllib_steps_trained` | Integer | RLlib's `learners` → `__all_modules__` → `num_env_steps_trained`, converted to an integer. A missing or nonfinite value gives `0`. |
| `rllib_worker_answers_dropped_lifetime` | Integer | Worker replies RLlib dropped across the run. RLlib counts only replies that outlast one of its own timeouts. The trainer turns off its timeout for sampling, so the episodes of lost sampling replies show in `undelivered_episodes_iteration` instead. |
| `episodes`, `dropped_episodes` | Integer, each | All completed episodes across workers and launches, and how many failed. |
| `preferred_plan` | Object | On a periodic check, the preferred plan's `polygons` (array of integer IDs in choice order), objective value `objective` (number) and connectivity `PC` (number). |

The trainer writes `impala_bootstrap` in each `iterations/….json`
record when it uses the package's IMPALA learner, even if the policy
received no update or no minibatch ended partway through a plan.
The key identifies the rule and gives no count of updates. The trainer
omits it for PPO and custom learners and leaves older records unchanged.
An absent key alone cannot tell you which calculation a custom learner used.

Zero in `rllib_steps_trained` alone cannot tell you whether the learner
updated the policy. Do not use this field to compare learning effort.
It gives no reliable count of sampled steps, rows contributing to the
loss, calls to the loss function or learner updates.

## First Gains

`first_gains.json` identifies the case for later launches. The policy sees
the gains from restoring individual candidates only when `feature_groups`
includes `first_gain`. A file from 0.2.0 records these gains even with
the feature off and omits `seconds` and `processes`.

| Key | Type | Meaning |
| --- | --- | --- |
| `unit_ids` | Array of integers | Candidate IDs in case-file order. |
| `empty_objective` | Number | Objective of the empty plan. |
| `gains` | Array of numbers or `null` | Gain for each ID, zero for a candidate unavailable as a first choice. A new run saves `null` when `first_gain` is off. |
| `gain_scale` | String | `relative_to_empty` divides the change in objective by the empty-plan objective. `absolute` gives the change itself when the empty-plan objective is zero. |
| `scores` | Integer, optional | Number of legal first choices scored. With `first_gain` off, a new run records `0` and a 0.2.0 run counts every legal first choice. Older records without a table can omit this count. |
| `seconds` | Number | Seconds spent scoring candidates on their own. Absent in a run folder made before the key existed. |
| `processes` | Integer | Number of extra processes that scored candidates on their own. Zero when the main process scored them or none was scored. Absent in a run folder made before the key existed. |
| `case_sha256` | String | SHA-256 digest identifying the case rasters, grid and candidate polygons. |
| `feature_table` | Object, optional | Selected measurements in `values`, in `unit_ids` order and the column order in `settings.json`. The [versioned `sha256` checksum](#table-checksum) covers those values, the case, first gains and selected settings. Continuation and judging use the saved values even if the original CSV changes or disappears. |
| `neighborhood_metric` | String, optional | The trainer records `grid` even if you omit both surroundings groups and `first_gain`. It omits the key for `starting_cost`. When you continue or judge a run, the loader checks the choice against `settings.json` and refuses a mismatch. An absent key in either file means `starting_cost`. |

### Table checksum

The trainer computes the checksum with the version label `unit-table-v1`
and the following inputs.

| Source | Fields covered |
| --- | --- |
| Saved measurements | `feature_table.values` |
| Case and first gains | `case_sha256`, ordered `unit_ids`, `empty_objective`, `gains`, `gain_scale` |
| Plan and scorer settings | `budget`, `distance`, `probability`, `cutoff`, `patches`, `block_size`, `min_patch_area`, `producer`, `producer_options` |
| Observation settings | `feature_groups`, `neighborhood_metric`, the `feature_table` specification (`file`, ordered `columns` and `definition`) |
| Only when `producer` is `graphab` | `graphab_link_set`, `graphab_max_cost`, `graphab_threshold` |

The run stores a separate copy of the checksum in `summary.json` as
`feature_table_sha256`. Continuation and judging check it against the
saved table. They validate `scores`, `processes` and `seconds` separately.
These statistics and the original CSV file contents lie outside the checksum.

## Judging Results

`results.json` names the judged policy and groups the measurements by plan and scorer.

| Key | Type | Meaning |
| --- | --- | --- |
| `checkpoint` | String | Path to the policy used for this judgment. |
| `plan_file`, `table_file` | String, each | Names of the preferred plan's shapefile and the printed table. |
| `graphab` | Object | Comparison `status` (string, `found`, `unavailable` or `disabled`). The booleans `jar_found` and `java_found` say whether judging found the JAR file and Java executable. |
| `producer` | String | Training scorer when the case uses Graphab or a scorer of your own. |
| `recipes` | Object | Each scorer's recipe object, or `null` if it supplies none. The built-in scorers use the fields of [`ConnectivityRecipe`][augurl.families.connectivity.ConnectivityRecipe]. |
| `baseline` | Object | Empty-plan score record by scorer. |
| `plans` | Array of objects | Preferred plan, draws from the policy and random plans. |

### Plan records

Each entry in `plans` records how judging selected the polygons.

| Key | Type | Meaning |
| --- | --- | --- |
| `method` | String | `preferred_policy` takes the highest-rated available choice at each step, `sampled_policy` draws from the policy, and `random` draws uniformly among available choices. |
| `seed` | Integer or `null` | Seed for the draw, or `null` for the preferred plan. |
| `polygons` | Array of integers | Candidate IDs in choice order. |
| `scores` | Object | Score record for each scorer. |
| `seconds` | Number | Seconds to build the plan and finish all its scores. |

### Scorers and scores

`recipes`, `baseline` and each plan's `scores` use the same scorer names.

| Scorer key | Meaning |
| --- | --- |
| `python_training` | The Python scorer when `producer` in the settings is `reference`. |
| `training` | Graphab or your own scorer when selected for training. |
| `graphab_study` | Graphab under the study recipe when the comparison runs. |

Each scorer has a score object in `baseline` and in each plan's `scores`.

| Score key | Type | Meaning |
| --- | --- | --- |
| `PC` | Number | Probability of connectivity for the plan. |
| `gain_percent` | Number or `null` | Percentage change in PC from this scorer's empty plan, or `null` when that PC is zero. |
| `route` | String | Method the scorer used to calculate the score. |
| `seconds` | Number | Time the scorer reported for this measurement, in seconds. |
