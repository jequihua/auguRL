# Settings File

The case training settings form a YAML mapping. The package refuses
unknown settings and requires finite numbers.

## The Case and the Plan

Relative paths in the settings start at the folder containing the YAML file.

| Name | Default | Allowed values | Meaning |
| --- | --- | --- | --- |
| `case_folder` | `required` | Folder path | Folder with the habitat and resistance rasters and the candidate polygons. A budget in money also needs the cost raster here. |
| `run_folder` | `required` | Folder path | [Run folder](../concepts/run-folder.md) for settings, checkpoints and results. A first launch needs a new or empty folder. On the command line, `train` can supply this path with `--run-folder`. |
| `budget` | `required` | Positive integer, or a mapping with `selections`, `money` or both | An integer sets the maximum number of candidate polygons in a plan. In a mapping, give `selections` as a positive integer for that limit, `money` as a positive number in the currency of the cost raster, or both. A [budget in money](../guides/money-budget.md) needs the cost raster in the case folder. |

## Connectivity

The Python scorer and Graphab share the dispersal distance, probability
and patch settings.

| Name | Default | Allowed values | Meaning |
| --- | --- | --- | --- |
| `distance` | `required` | Positive number | Dispersal distance in cost units. |
| `probability` | `0.01` | Number greater than zero and less than one | Dispersal probability at `distance`. |
| `cutoff` | `0.001` | Number from zero up to but excluding one | Minimum dispersal probability the Python scorer retains. Zero keeps all patch pairs. |
| `patches` | `pixel` | `pixel`, `block` | One patch per habitat cell or one per connected group of habitat cells within a grid square. |
| `block_size` | `null` | Positive integer for `block`, `null` for `pixel` | Side length of a grid square, in cells. |
| `min_patch_area` | `null` | Positive number or `null` for `block`, only `null` for `pixel` | Minimum area of a block patch in hectares. With `null`, retain all areas. |

## Graphab

Graphab uses the same link settings for training and comparison. In
`train`, `judge` and `agree`, the options `--graphab-jar` and `--java`
replace the corresponding tool settings for the comparison and for a
Graphab training scorer, even if the tool is missing at the supplied path.

| Name | Default | Allowed values | Meaning |
| --- | --- | --- | --- |
| `graphab_link_set` | `planar` | `planar`, `complete` | Build links between neighbouring patches or between all pairs. |
| `graphab_max_cost` | `300.0` | Positive number or `none` | Largest link cost, in cost units, when building the link set. Write the word `none` for no limit. The settings reject `null`. |
| `graphab_threshold` | `distance` | Positive number, `distance` or `none` | Largest link cost in the graph, in cost units. Use `distance` for the dispersal distance or write the word `none` to keep the entire link set. The settings reject `null`. |
| `graphab_jar` | `null` | File path or `null` | Graphab JAR. With `null`, use `AUGURL_GRAPHAB_JAR`. The value may differ between launches of one run. |
| `java` | `null` | Command name, executable path or `null` | A bare name such as `java.exe` is a command. Use `./java.exe` to name a file beside the settings. With `null`, use `AUGURL_JAVA`, then look for `java` on `PATH`. The value may differ between launches of one run. |
| `require_graphab` | `false` | `true`, `false` | Require both comparison tools. `train` checks them before training and `judge` before judging. A Graphab training scorer always needs the tools. |

## The Training

These settings govern policy updates, rewards and the information the policy sees.

| Name | Default | Allowed values | Meaning |
| --- | --- | --- | --- |
| `train_batch_size` | `4000` | Positive integer | Target number of sampled steps per training iteration. With `impala`, this is the minimum. |
| `lr` | `0.0005` | Positive number | Learning rate for policy updates. |
| `gamma` | `1.0` | Number above `0` and at most `1` | Weight the learner gives a reward one step later. |
| `num_epochs` | `6` | Positive integer | Number of passes over a training batch. |
| `minibatch_size` | `500` | Positive integer up to `train_batch_size`. With `impala`, a multiple of 50. | Steps in each learner minibatch. |
| `algorithm` | `ppo` | `ppo`, `impala` | RLlib algorithm that trains the policy. |
| `algorithm_options` | `{}` | Mapping with string keys and finite JSON values | Training options passed to the chosen algorithm in RLlib as written. |
| `hidden` | `32` | Positive integer | Width of the policy's hidden layers. |
| `max_drop_fraction` | `0.05` | Number from zero to `0.05` inclusive | The trainer stops if the share of completed episodes it dropped after scoring failures exceeds this fraction. |
| `scoring` | `every_step` | `every_step`, `end_only` | Score each choice or score only the complete plan and give zero reward on earlier steps. |
| `reward_scale` | `initial_objective` | `initial_objective` for a positive empty-plan objective, `static` for any case | Scale rewards by the empty-plan objective or by the problem's fixed scale, respectively. |
| `seed` | `42` | Integer from `0` to `4294967295` inclusive | Run seed. On the first launch, the seed plus `num_env_runners` must also fit in this range. |
| `neighborhood_metric` | `starting_cost` | `starting_cost`, `grid` | For `surroundings` and `plan_surroundings`, `starting_cost` uses the starting resistance and `grid` counts grid steps. Both preserve barriers and leave scoring unchanged. Wider neighbourhoods can use more memory per worker and during judging. Start a new run to switch, even if you omit both groups. |
| `feature_table` | `null` | Mapping with `file`, `columns` and `definition`, or `null` | Append the selected CSV measurements in the listed order after the preset. Omit or set to `null` for no additions. |
| `feature_groups` | `[geometry, surroundings, plan_surroundings, first_gain]` | List drawn from `plan`, `geometry`, `surroundings`, `plan_surroundings`, `first_gain`, `attributes`. Both surroundings groups require a scorer with an eight-neighbour connectivity recipe. Use `first_gain` only when the empty-plan objective is nonzero. | Candidate features for the policy. Plan features are always present, even with `[]`. The `attributes` group adds numeric candidate fields independently of the CSV and can include identifiers. Without `first_gain`, a new run skips scoring candidates on their own. |

For `feature_table`, give a CSV filename in the case folder, a nonempty
list of column names and a version label for their meaning and units.
The UTF-8 file needs a header and one row per candidate, including those
you cannot select. Use `unit_id` to match the numeric `candidate_` field
or, in its absence, `id`. Write IDs as nonnegative integers without
leading zeros. The policy receives only the named measurements from the
CSV. Each must be a finite decimal number. Start a new run to change the
values or the declaration.

The keys in `algorithm_options` are the training keywords of the chosen
algorithm in RLlib. PPO takes `clip_param`, `entropy_coeff` and `lambda_`,
for example. RLlib's reference lists the options that
[PPO](https://docs.ray.io/en/releases-2.60.0/rllib/rllib-algorithms.html#ppo) and
[IMPALA](https://docs.ray.io/en/releases-2.60.0/rllib/rllib-algorithms.html#impala)
each add. The trainer refuses an unknown name before it
creates the run folder. Set `lr`, `gamma`, `train_batch_size`, `num_epochs`
and `minibatch_size` in their own settings. The trainer refuses these options
in the mapping and, for PPO, a few others that the package keeps fixed.
For IMPALA, the mapping accepts only `vtrace_clip_rho_threshold`,
`vtrace_clip_pg_rho_threshold`, `vf_loss_coeff`, `entropy_coeff`, `grad_clip`,
`grad_clip_by`, `learner_config_dict` and `timeout_s_sampler_manager`. The package
checks only that values are finite JSON data, and RLlib checks few of them,
so an unsuitable value may show up only during training or go unnoticed.
You can write a number with an exponent, such as `1e-3`. If you mean text,
put the value in quotes, as in `run_folder: '1e3'` for a folder named `1e3`.
If RLlib refuses a value, the first launch stops after
the trainer creates the run folder. Start a new run folder for the corrected
value because the trainer refuses a different mapping when you continue a run.

The algorithm is fixed for a run folder. The trainer refuses to continue
the run with the other algorithm. It also refuses an option name as unknown
if only the other algorithm has it. The package keeps RLlib's defaults for
each algorithm, so `entropy_coeff` defaults to `0.0` for PPO and `0.01` for
IMPALA.

With `impala`, an iteration samples at least `train_batch_size` steps and
can sample a few more. IMPALA updates the learner once for every
`train_batch_size / 50` episodes, rounding the number of episodes up to
a whole number. PPO updates the learner once per iteration. At each update,
the learner makes `num_epochs` passes in minibatches of `minibatch_size`
steps. If the episodes together contain fewer steps than a minibatch, the
learner repeats them until it fills the minibatch. With ten-step episodes,
IMPALA makes five updates per iteration. With episodes longer than 50 steps,
an iteration can finish without an update.

## The Launch

These seven settings may change when you continue a run. Of the other
settings, only `graphab_jar` and `java` may change.

| Name | Default | Allowed values | Meaning |
| --- | --- | --- | --- |
| `num_env_runners` | `0` | Integer from `0` to `4096` inclusive or `auto` | Number of sampling workers. With zero, the main process samples. `auto` uses one worker fewer than the processors available to the process, up to 4096 workers. Before training starts, the trainer refuses a number that leaves no processor for the main process. |
| `sample_timeout_s` | `auto` | `auto` or number from `1` to `604800` inclusive | Longest time the training step of one iteration may take, in seconds. With `auto`, the first iteration of a run has no limit, and each later one may take 900 seconds plus three times the longest iteration so far. A training step that takes longer ends the launch: `train` exits with status 75, and `--continue` resumes the run. The limit does not run past `hours`. |
| `log_level` | `ERROR` | `DEBUG`, `INFO`, `WARN`, `WARNING`, `ERROR`, `CRITICAL` | RLlib logging level. |
| `iterations` | `required` | Positive integer | Total target number of finished iterations across all launches. |
| `best_policy_every` | `null` | Positive integer or `null` | Interval in iterations between scores of the preferred plan to find the best policy. With `null`, skip these checks. |
| `hours` | `required` | Positive number | Wall-clock allowance in hours for this launch. |
| `start_timeout_s` | `auto` | `auto` or number from `1` to `604800` inclusive | Longest time a launch may take to start Ray and its sampling workers, in seconds. With `auto`, the limit is 900 seconds plus three times the time the launch took to build the problem, which the launch record holds as `problem_build_seconds`. A start that takes longer ends the launch: `train` exits with status 75, and `--continue` resumes the run. The limit does not run past `hours`. |

## The Scorer

The package uses the training scorer for first gains, training episodes
and the training side of comparisons in `judge` and `agree`.

| Name | Default | Allowed values | Meaning |
| --- | --- | --- | --- |
| `producer` | `reference` | `reference`, `graphab` or an external class named as `package.module:Name` | Use the Python scorer, Graphab or a [scorer of your own](../guides/scorer.md) that supplies `PC` and is importable by every scoring process. |
| `producer_options` | `{}` | Mapping with string keys and finite JSON values | Keyword arguments for the external scorer's constructor. The two built-in scorers require an empty mapping. |
