# Run on a Cluster Node

You can split a long training across batch jobs by continuing each one
in the same run folder. This Slurm example is a sketch for a single Linux
node. Trainings with version `0.1.0` ran on a Slurm cluster in whole-node
jobs with up to 15 sampling workers. The script below has not been run as
it stands.

## Size the Job

1. Reserve one processor for the main process. In `settings.yaml`, set
   `num_env_runners: auto` to use one worker fewer than the processors the
   process may use, up to 4096 workers. Where Slurm confines the job to its
   allocated processors, the trainer counts those processors. This setting
   has not been tried on a cluster. The launch record gives the count in
   `processors`. The example requests seventeen processors for sixteen
   workers. If the run summary has no `launch_seed_spacing`, set
   `num_env_runners` to `16` or fewer for a continuation because the trainer
   refuses `auto` when it gives more.
2. Set `hours` below the job's wall-time limit. Leave time for the command
   to save the final state and judge the policy before Slurm stops the job.
3. Start a new run in the first job. For each later job, raise the total
   `iterations` in the settings file and use `--continue` with the same
   run folder.

## Size the Rounds of a Large Case

With PPO, divide `train_batch_size` by `num_env_runners` to find each
worker's share of the steps in a round. Each worker samples whole
episodes until it has its share. With `scoring: end_only`, each episode
ends with one full score. The round waits for its slowest worker, so a
single slow step can lengthen the whole iteration.

Suppose 60 workers sample 25-step episodes and each full score takes
about 25 minutes. Reducing the batch to `train_batch_size: 1500` cuts
the number of full scores each worker must finish.

| Batch size in steps | Episodes per worker | Time per iteration |
| --- | --- | --- |
| 4,000 (default) | 3 | At least 75 minutes |
| 1,500 | 1 | At least 25 minutes |

Whether the smaller batch learns as well per hour has not been tested.

Choose a batch size that is a multiple of the number of workers times
the episode length in steps. If episode lengths vary, use the shortest
one, since it gives a worker the most episodes and full scores for its
share of the steps. Keep `minibatch_size` at or below `train_batch_size`.

Allow enough `hours` for startup and at least one whole iteration. If
the deadline stops the run before its first iteration finishes, there
is no iteration to save. Continuing with the same settings can lose the
same round again. Increase `hours` for the continuation, or start a new
run with a smaller `train_batch_size`.

## Keep the Environment on the Node's Disk

Ray starts helper processes that each import Python packages. On one cluster
running auguRL `0.1.0` with Ray `2.60`, the Python environment was on a
network file system. Four of seven launches failed before the first
iteration with `node timed out during startup`. Another launch never
finished an iteration, and its cause is unknown.

When each job built its environment on the node's own disk, every launch
started. The run folder stayed on the shared file system. A small case
trained as fast with either environment.

To use the node's disk, replace the last two lines of the job script below
with these lines, adapted from the jobs that ran there. The offline build
needs the uv cache from an earlier `uv sync --frozen --extra rl`. Set
`UV_PYTHON_INSTALL_DIR` to the folder where uv keeps its Python
interpreters and `TMPDIR` to a temporary folder on the node's disk.
Set `AUGURL_CHECKOUT`, a variable used by this job, to the package folder.

```bash
ENV="$(mktemp -d "$TMPDIR/augurl-env-XXXXXXXX")"
cp -a "$UV_PYTHON_INSTALL_DIR" "$ENV/uv-python"
env -u VIRTUAL_ENV TMPDIR="$ENV" \
    UV_PYTHON_INSTALL_DIR="$ENV/uv-python" \
    UV_PROJECT_ENVIRONMENT="$ENV/venv" \
    UV_PYTHON_PREFERENCE=only-managed \
    uv sync --frozen --extra rl --offline --no-python-downloads \
            --link-mode copy --python 3.11 --project "$AUGURL_CHECKOUT"
"$ENV/venv/bin/python" -m augurl train settings.yaml "$@"
```

## Submit the Job

Make the installed package, the case files and the run folder accessible
from the node and [set up the Python environment on the node's disk](#keep-the-environment-on-the-nodes-disk).
Submit from the package folder, with your `settings.yaml` there. The script
activates the environment and passes any argument from the submission
command to the trainer.

```bash
--8<-- "examples/cluster/slurm_job.sh"
```

Submit the first job.

```bash
sbatch examples/cluster/slurm_job.sh
```

After that job finishes and you have raised `iterations`, submit a
continuation.

```bash
sbatch examples/cluster/slurm_job.sh --continue
```

## Restart a Stuck Launch

The [launch settings](../reference/settings.md#the-launch) give you two limits.
The default `start_timeout_s: auto` allows 900 seconds plus three times
the measured problem build time for Ray and its sampling workers to start.
The default `sample_timeout_s: auto` leaves the first iteration without
a sampling limit, then allows 900 seconds plus three times the longest
iteration so far for one training step. The deadline set by `hours`
still applies.

The progress lines on standard error show which stage the launch
reached. Exit status 75 means a time limit stopped it. Use
`--continue` to resume in the same run folder. Both limits also work
when the job script starts the trainer in the background.

This Slurm sketch has not been run. Copy `examples/cluster/slurm_job.sh` to
`retry-job.sh` in the submission folder and replace its training
command with the lines below. Submit it with `sbatch retry-job.sh`.
The first job can submit one continuation. That job receives
`--continue`, so it cannot submit another.

```bash
if python -m augurl train settings.yaml "$@"; then
    exit 0
else
    status=$?
fi
if [[ $status -eq 75 && $# -eq 0 ]]; then
    sbatch retry-job.sh --continue
fi
exit "$status"
```

If the same iteration times out in two successive launches, its limit
is too short or the round is too large. Raise `sample_timeout_s`
before continuing, or start a new run with a smaller `train_batch_size`.

## Find the Logs after a Failure

Ray writes its runtime files to a short temporary folder under `/tmp` on
Linux or under the system temporary directory on Windows. After a successful
run, the trainer removes the folder as far as the operating system allows.
On Windows, the folder stays because Ray holds its log files open.
A later training removes it once the process that wrote the logs has ended.
When an error, a time limit or the deadline stops the launch in Ray,
check the launch in `summary.json`. If it records
`ray_runtime_directory`, that is the temporary folder the trainer kept
on the node. The trainer never removes a folder it kept after a stop
or one left by an interrupted or killed process. Delete it when you
no longer need it.

A node may empty `/tmp` after the job. Once Ray shuts down, the trainer
tries to copy its session logs into `ray/<launch>/ray-logs/` in the run
folder. If the launch records `ray_logs`, look there for the copy.
If Ray produced no logs or the copy failed, the launch has no
`ray_logs` entry. A forced exit during shutdown can leave both paths unrecorded.
In that case, check the last progress line on standard error.

## Where Next

- [Train, Continue and Judge](train.md) explains the settings and how to judge a saved policy.
- [The Run Folder](../concepts/run-folder.md) explains which iteration a continuation can recover.
