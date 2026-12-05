# Install

Install auguRL and check that it can train and judge a policy on your computer.
The installation commands were tried from a fresh clone on Ubuntu 26.04 under
WSL. Trials on Windows 11 exercised package features on a made-up case.
Use Python 3.11. The package also allows Python 3.12, which has not been tried.

## Install the Package

You need Git to get the source and uv to set up its Python environment.
Follow the installation instructions for [Git](https://git-scm.com/install/)
and [uv](https://docs.astral.sh/uv/getting-started/installation/).

Open a terminal in the folder where you want to keep the source. On Windows,
you can use either Command Prompt or PowerShell.

```bash
git clone https://github.com/jequihua/auguRL.git
cd auguRL
uv sync --frozen --extra rl
```

The repository requests Python 3.11. By default, uv downloads a suitable
interpreter if it cannot find one on your computer.
[How uv selects Python](https://docs.astral.sh/uv/concepts/python-versions/).

The `rl` extra adds Ray, whose library [RLlib](https://docs.ray.io/en/releases-2.60.0/rllib/index.html)
runs the training, as well as Gymnasium and PyTorch. Without it you can
use the solvers and scorers. On 64-bit Windows with Python 3.11.9, the
dependency downloads in `uv.lock` total about 377 MB for this command if the
cache is empty. On Linux the installed environment occupies about 2 GB. The
package computes on the CPU. Only the Graphab scorer requires Java 17 and the
Graphab 2.8.8 JAR.

## Activate the Environment

Switch your shell to the environment uv created in `.venv`.

=== "Linux"

    ```bash
    source .venv/bin/activate
    ```

=== "Windows, Command Prompt"

    ```bash
    .venv\Scripts\activate.bat
    ```

=== "Windows, PowerShell"

    ```powershell
    .venv\Scripts\activate.ps1
    ```

Running the batch file from PowerShell leaves your PowerShell environment
unchanged. If PowerShell refuses to run scripts, `cmd /k .venv\Scripts\activate.bat`
opens an activated Command Prompt in the same window.

Start training from the activated shell. By default, auguRL switches off Ray's
use of uv to start its helper processes. Training waits up to 300 seconds for
the helper check and reports a startup failure if it times out. A training
launch through `uv run` has not been tried since auguRL switched off Ray's
use of uv for its helper processes.

## Check the Installation

```bash
python -m augurl check --without-graphab
```

The check creates a temporary case, trains for one iteration, continues to two
and judges the saved policy with the Python scorer. With `--without-graphab`,
judging skips the Graphab comparison that it otherwise makes when it finds
both the JAR and Java. It prints the versions
of Python and the libraries. Allow about half a minute. The last line of a
successful check is `Self-test passed.`

## Where Next

- [A First Plan](first-plan.md) uses a greedy solver to choose sites on a made-up landscape.
- [Score with Graphab](../guides/graphab.md) explains how to make the JAR and Java available for a comparison.
