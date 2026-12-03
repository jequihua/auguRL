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

## Find the Logs after a Failure

Ray writes its runtime files to a short temporary folder under `/tmp` on
Linux or under the system temporary directory on Windows. After a successful
run, the trainer removes the folder as far as the operating system allows.
On Windows, the folder stays because Ray holds its log files open.
A later training removes it once the process that wrote the logs has ended.
If an error escapes the Ray runtime, the trainer keeps the folder. The
failed launch in `summary.json` names it under `ray_runtime_directory`.
Look there on the node that ran the job. The trainer never removes a
folder it kept after a Ray runtime error or one left by an interrupted
or killed training process. Delete it when you no longer need it.

## Where Next

- [Train, Continue and Judge](train.md) explains the settings and how to judge a saved policy.
- [The Run Folder](../concepts/run-folder.md) explains which iteration a continuation can recover.
