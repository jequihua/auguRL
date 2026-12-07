# auguRL

auguRL is a framework for spatial planning problems with a focus on
conservation planning. At its centre is a policy trained by deep
reinforcement learning to choose sites within a budget. Ray RLlib trains
the policy with PPO unless you choose IMPALA. You can use a
solver to make a first plan without training and compare it with a plan
chosen by the policy. The package comes with two kinds of problem,
restoration for habitat connectivity and designation of sites to protect.
The third kind is a problem you define yourself.

## Install and Check auguRL

You need Git and uv on Linux or Windows. If uv cannot find Python 3.11,
it downloads it. The package has run on
Ubuntu 26.04 and Windows 11. It also allows Python 3.12, which has not been
tried. Training runs on the CPU. To score plans with Graphab, you also need
Java 17 and the Graphab 2.8.8 JAR. The [Graphab guide](https://jequihua.github.io/auguRL/guides/graphab/)
explains how to supply them.

Run these commands in a Linux shell. On Windows, replace the `source` line
with `.venv\Scripts\activate.bat` in Command Prompt or
`.venv\Scripts\activate.ps1` in PowerShell.

```bash
git clone https://github.com/jequihua/auguRL.git
cd auguRL
uv sync --frozen --extra rl
source .venv/bin/activate
python -m augurl check --without-graphab
```

The `rl` extra installs the training libraries. The check creates a temporary
case, trains for one iteration, continues to a second iteration and judges the saved
policy. A successful check ends with `Self-test passed.`

## Choose Two Sites to Restore

On this made-up landscape the greedy solver chooses two of four candidate
polygons. The gain compares connectivity after restoration with connectivity
in the empty plan.

```python
from contextlib import closing
from tempfile import TemporaryDirectory

from augurl.families.connectivity import training_recipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.solve import greedy

with TemporaryDirectory() as folder:
    case = write_synthetic_case(folder, size=12, seed=1)
    recipe = training_recipe(6, 0.01, min_probability=0.001)
    with closing(load_problem(case, budget=2, recipe=recipe)) as problem:
        result = greedy(problem)
        candidates = sorted(unit for _, unit in result.plan.choices)
        gain = result.score.objective / problem.initial_score.objective - 1
        print("Chosen candidates:", candidates)
        print(f"Gain in connectivity: {gain:.1%}")
```

```text
Chosen candidates: [0, 3]
Gain in connectivity: 135.1%
```

## Read the Manual

Read the manual online at
[https://jequihua.github.io/auguRL/](https://jequihua.github.io/auguRL/).
It has lessons on making a first plan and training a policy, guides for
working with your own cases, and the command and Python references.
To read it locally, run `zensical serve` from the repository folder with
the environment active. Open the address it prints in your browser.

## Run the Tests

The install command above includes the `rl` extra and the development tools
for the tests. With the environment active, run this from the repository
folder.

```bash
python -m pytest tests -q -p no:cacheprovider
```

Allow about three to five minutes. Some tests train a policy for a few
seconds. The Graphab comparisons are skipped when the tests cannot find
Java or the JAR. See [where to put Graphab and Java](tools/graphab/README.md).
For a shorter run, use `python -m pytest tests/unit`.

To report a problem or propose a change, see [Contributing](CONTRIBUTING.md).

## Licence and Citation

You may use, modify and redistribute auguRL, including commercially, under
the [Apache Licence, version 2.0](LICENSE). When you redistribute the
software, include `LICENSE` and [NOTICE](NOTICE) and mark each file you
changed.

If you use auguRL in published work, cite the version you used. GitHub's
**Cite this repository** gives the reference from [CITATION.cff](CITATION.cff).
