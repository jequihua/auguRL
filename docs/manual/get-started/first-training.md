# A First Training

Train a policy to choose two polygons to restore, continue from its saved state
and see how its choices compare with random plans.

## Prepare the Case and Settings

From the activated environment, change into an empty working folder. Recreate the
made-up case from [A First Plan](first-plan.md) so its files stay available
between commands.

```bash
python -c "from augurl.io.synthetic import write_synthetic_case; write_synthetic_case('my_case', size=12, seed=1)"
```

Save the following settings as `settings.yaml` in the working folder.
Both folder paths start beside this file.

```yaml
--8<-- "examples/settings/first_training.yaml"
```

- `case_folder: my_case` tells the trainer where to find the rasters and candidate polygons.
- `run_folder: runs/first` tells it where to save the policy and the results.
- `budget: 2` allows up to two sites per plan.
- `distance: 6` sets the travel cost at which the probability of dispersal falls to 1% in this case.
- `iterations: 1` sets the run's target at one completed training iteration across all launches.
- `hours: 0.2` allows twelve minutes for each launch.
- `num_env_runners: 0` collects training steps in the main process, with no separate sampling workers.
- `train_batch_size: 32` asks for 32 sampled steps per iteration. Each step is one choice of site.
- `minibatch_size: 16` groups those steps into sets of 16 for updating the policy.
- `num_epochs: 1` makes one pass over the sampled steps to update the policy.
- `hidden: 8` sets the width of the policy's hidden layers to eight.

The [settings reference](../reference/settings.md) gives the allowed values and defaults.

These settings keep the run short.
Even after the second iteration, the policy has too little experience for its
choices to show what it can learn. [Train, Continue and Judge](../guides/train.md) gives settings
for a longer run.

## Train for One Iteration

```bash
python -m augurl train settings.yaml
```

The command prepares the case, trains the policy and judges it. During judging,
the saved policy builds plans. The scorer measures those plans alongside plans
chosen at random.

<figure markdown="span">
  ![Time line of the train command in three blocks. Prepare loads the case and scores each candidate once. Train runs iterations, each made of short episodes, and saves the policy after each iteration. Judge lets the saved policy build plans and prints a table.](../figures/train-command.svg){ width="720" }
  <figcaption>What one run of the train command does, and what it writes.</figcaption>
</figure>

The command writes the following files in `runs/first`.

- `settings.json` records the settings used, and `submitted.yaml` preserves your original file.
- `iterations/0001.json` records the steps sampled and scores requested in the first iteration.
- `checkpoints/iteration_0001` holds the saved policy, and `s/` holds the state for continuing training.
- `summary.json` gives the number of finished iterations and the path to the latest policy.
- `results.json` names the judging table under `table_file` and the preferred plan's shapefile under `plan_file`.

Before the table, Ray prints messages about token authentication and starting a
local Ray instance. RLlib reports which training interface it uses and warns
that one of its older interfaces is deprecated. These messages need no action
from you. The `judge` command prints fewer of them.

## Continue and Judge

In `settings.yaml`, change `iterations: 1` to `iterations: 2`. Keep the same
run folder. The target counts completed iterations across both launches, so
this command adds one iteration.

```bash
python -m augurl train settings.yaml --continue
```

Judge the latest saved policy again. The same seeds reproduce the policy
draws and random plans from the end of the second launch.

```bash
python -m augurl judge runs/first
```

Both `train` and `judge` print the same column headings.

```text
Plan	Seed	Evaluator	PC	Gain (%)	Seconds
```

With the defaults (`--draws 10` and `--random-plans 3`), the table lists
fourteen plans. The preferred plan comes first, followed by ten draws from
the policy and then three random plans. Each plan has one row for each scorer that measured it.
If Java or the JAR is missing, a line above the headings explains why the
Graphab comparison was skipped. For the same scorer, compare `Gain (%)` for
the preferred plan with `Gain (%)` for the three random plans.

The preferred plan and all ten draws come from one policy saved by this run.
The preferred plan is the policy's best guess, built by taking the available
choice it rates highest at each step. In a draw, the policy chooses according
to the probability it assigns to each available site. The ten draws show how
consistently it favours the same sites. A random plan ignores the policy.

<figure markdown="span">
  ![Dot chart of the gain of fourteen judged plans on one axis: the preferred plan of the policy, ten plans drawn from the policy and three random plans. It comes from one short training and is an example of how to read the table.](../figures/judged-table.svg){ width="720" }
  <figcaption>The fourteen judged plans of one short training, by their gain.</figcaption>
</figure>

| Column | How to read it |
| --- | --- |
| Plan type (first column) | The [method used to choose the sites](../guides/train.md#judge-a-saved-policy): the preferred plan (`preferred_policy`), a draw from the policy (`sampled_policy`) or a random plan (`random`). |
| `Seed` | Seed for the draw. The preferred plan uses no draw and shows `-`. |
| Scorer (third column) | The scorer that measured this plan. The Python scorer in this training appears as `python_training`. |
| `PC` | Probability of connectivity, a measure of how well habitat connects after restoring the chosen polygons. |
| `Gain (%)` | Change in PC as a percentage of the same scorer's empty-plan PC. A zero starting PC gives an undefined percentage. |
| `Seconds` | Time the scorer reports for its evaluation of the completed plan. |

## Where Next

- Read [How a Policy Is Trained](../concepts/training.md) to see how the policy learns from each choice.
- Use [The Run Folder](../concepts/run-folder.md) to find the saved policies and the training state for the next launch.
