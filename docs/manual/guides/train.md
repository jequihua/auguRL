# Train, Continue and Judge

Train a policy on your restoration case, then judge the plans it chooses
against random plans with the same budget. You can judge the policy from
any finished iteration or continue training from the last one.

## Set the Budget and Training Time

Save the following settings as `settings.yaml` beside your
[case folder](case-folder.md). Replace `my_case` with the name of your
case and choose a new or empty run folder. Relative paths in the settings
start beside the file. Run the commands below from that directory with the
environment active.

```yaml
--8<-- "examples/settings/real_case.yaml"
```

| Setting | What to choose for your case |
| --- | --- |
| `budget` | Set the maximum number of candidate polygons a plan may restore to the number of sites you can fund. Each choice spends one selection. Use a [budget mapping](money-budget.md) to limit spending alone or together with the number of selections. |
| `distance` | Give the dispersal distance in cost units on your resistance raster. Choose it together with the probability of reaching that distance for the species you are modelling. |
| `probability` | Set the probability of dispersal at `distance`, between zero and one, excluding both ends. A higher value gives distant patches more weight. |
| `cutoff` | The Python scorer omits pairs below this probability. Use zero for all pairs, or a positive cutoff if you can accept the omitted contribution in exchange for shorter searches. |
| `iterations` | Set the total number of iterations you want to finish across all launches. You can examine the first policies and raise this target in a later launch. |
| `hours` | Allow enough time for a launch to finish an iteration. If your job has a time limit, leave time for judging in the launch that reaches `iterations`. |
| `num_env_runners` | Use `auto` or set a number of sampling workers that leaves one processor for the main process. With zero, the main process samples. |
| `train_batch_size` | Set the target number of sampled steps per iteration. IMPALA treats this as a minimum. Choose a batch you can collect within the launch, and keep it at least as large as `minibatch_size`. |

The [settings reference](../reference/settings.md) lists the other fields,
their defaults and the values they accept.

## Add a Measurement from a CSV File

To give the policy a fixed measurement such as betweenness, put
`sites.csv` in the case folder. Add this line to the settings of a
new run. Omit it to use the preset alone.

```yaml
feature_table: {file: sites.csv, columns: [betweenness], definition: links_v1}
```

For example, take five candidates with the undirected links
`0–1`, `0–2` and `1–3`. Candidate `4` is isolated. Give every link
unit cost and keep the graph fixed at the start of the run. For each
candidate, count the shortest paths between unordered pairs of other
candidates that pass through it. Ignore disconnected pairs and use
the raw counts without normalisation. Two paths pass through `0`,
from `2` to `1` and from `2` to `3`. Supply the results yourself.

```text
unit_id,betweenness
2,0
0,2
4,0
1,2
3,0
```

Record which sites the nodes represent, how you chose the edges,
their direction and costs, the observation date, and how you handle
endpoints, tied paths and normalisation. File order says nothing about
geography. Match `unit_id` to the numeric `candidate_` field or, if
absent, `id`. Include every candidate once, even an unavailable one.
The policy gets the measurements in `columns` order after the preset.
The CSV adds no ID column. The separate `attributes` group can include
identifiers.

The first launch reads the CSV before scoring individual candidates.
Once it saves the table in [`first_gains.json`](../reference/run-folder.md#first-gains),
you can remove the CSV. Continuation and judging use the saved values.
A retry before that write needs the CSV again. Keep `first_gains.json`
with `summary.json`, which holds the checksum. Start a fresh run for
different values, column order, file or definition.

Allow space in the run folder for the selected values and memory for
a copy on each sampling worker. Leave sensitive columns out of a run
you intend to share. [Compare the plans](../concepts/training.md#compare-observations)
before deciding whether the measurement helps.

## Choose the Algorithm

PPO trains the policy by default. To train with IMPALA, add this line
to your settings file.

```yaml
algorithm: impala
```

The algorithm is fixed for a run folder, so start a new run folder to
change it. With `impala`, `minibatch_size` must be a multiple of 50,
as the default is.
Put options for your chosen algorithm in
[`algorithm_options`](../reference/settings.md#the-training).
PPO updates the policy once per iteration. With IMPALA, the learner
can make several updates in one iteration or none at all. See
[From Episodes to a Policy](../concepts/training.md#from-episodes-to-a-policy)
for how the algorithms use the sampled episodes.
The [IMPALA trial](../reference/limits.md#platforms-and-training)
used one small case without tuning any settings.

## Start or Continue Training

Start the first launch with your settings file.

```bash
python -m augurl train settings.yaml
```

When the run reaches its `iterations`, the command judges the last saved
policy. A launch that stops earlier skips judging and exits with code
`75`. To continue, keep the same run folder. If the run has reached its
iteration target, raise `iterations` to the new total. Then start another
launch.

```bash
python -m augurl train settings.yaml --continue
```

If the first launch stopped while preparing the case, fix the cause
(for example, restore a missing input file) and retry with the command
above. If you need to change a setting that a continuation keeps fixed,
start a new run in a new or empty folder.

[The Run Folder](../concepts/run-folder.md) explains which training state
survives an interruption and which settings may change on continuation.

## Judge a Saved Policy

To judge the latest policy again, name the run folder. Set the [`--draws` and `--random-plans` options](../reference/cli.md#judge)
to choose the size of the comparison.

```bash
python -m augurl judge runs/habitat --draws 10 --random-plans 3
```

Judging builds the preferred plan by taking the policy's highest-rated
available choice at each step. Each draw samples the choices according to
the policy's probabilities. Each random plan instead samples uniformly
from the available choices. The table reports each plan's probability of
connectivity (PC) and percentage gain over the empty plan, using the
training scorer and, when available, Graphab. A scorer whose empty-plan
PC is zero has no percentage gain.

With the same case, checkpoint, seed and counts, judging reproduces the
plans and the Python scorer's PC values. Graphab's last digits can vary.
`results.json` in the run folder names the table and the shapefile of the
preferred plan.

To judge an earlier policy, pass the path to its saved checkpoint, such as
`--checkpoint checkpoints/iteration_0001`. To choose by performance,
set `best_policy_every` before the iterations you want to compare. With
the example setting of `5`, training scores the preferred plan once in
full every fifth iteration. The first check in each launch also loads the
case. The Python scorer then reads the empty plan's score saved in the
run folder; another scorer scores the empty plan again. These checks
take time in the iteration.
The earliest checked iteration with the highest objective supplies the
best policy. Once the trainer has recorded a check, you can judge that policy.

```bash
python -m augurl judge runs/habitat --checkpoint best
```

Periodic scoring is off by default. It has been tried in short trainings
on made-up cases. A training on a real case with it has not been run.

## Train and Judge from Python

Call [`train_case`][augurl.rl.case_training.train_case] to train and
[`judge_case`][augurl.rl.case_judging.judge_case] to judge the resulting
policy. The example creates its own case in a temporary folder and removes
it after judging. The tests compile the example and check its imports
without running the training.

```python
--8<-- "examples/not_run/train_from_python.py"
```

## Where Next

- [Score with Graphab](graphab.md) to compare the rankings from the two scorers on your case.
- [Run on a Cluster Node](cluster.md) to fit a launch into a batch job.
