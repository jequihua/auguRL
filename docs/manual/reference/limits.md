# Limits and Support

## Platforms and Training

| Subject | Limit or evidence |
| --- | --- |
| Python and Ray | The package has run with Python 3.11 and Ray 2.60 on Windows 11 and Ubuntu 26.04, using the CPU. It also allows Python 3.12, which has not been tried. |
| Sampling workers | Training runs on one machine. The worker limit is the number of processors available to the process minus one, up to 4096 workers. On Windows the processor count is for the whole machine, even if the process is confined to fewer processors. The only test above sixteen workers trains with 17 on a machine with fewer processors. It checks that training finishes without measuring speed. With zero workers, the main process samples the episodes. |
| Algorithms | PPO is the default and the self-test trains with it. On one case with 79 candidates and ten-step episodes, three IMPALA runs of about twenty minutes used eight sampling workers, the Python scorer and seeds 42, 43 and 44, alongside three PPO runs under the same conditions. Each run measured the median gain of plans sampled from its trained policy. Taking the middle run median for each algorithm gave 369 per cent for IMPALA and 356 per cent for PPO. For random plans the same calculation gave 138 per cent. The trial ran both algorithms without tuning their options. IMPALA has not been tried with a Graphab training scorer, with more than eight workers or against PPO on a second case. With episodes longer than 50 steps, IMPALA ran for only five iterations. With sampling workers, two IMPALA runs with the same seed differed in mean return from the first iteration. Two PPO runs with the same seed and eight workers gave the same mean return in each of 19 iterations. With no sampling workers, a short IMPALA run repeated exactly. |
| Case and seed | The training command takes one restoration case and one seed per run. Use another run folder for a second seed. Use Python for designation problems and the other solvers. |
| Training settings untried on real cases | Short tests on made-up cases exercise block patches, minimum patch area and periodic best-policy checks. No training on a real case has been run with any of those settings. |
| Money budgets | A trial on the [guide's made-up case](../guides/money-budget.md) of 12 by 12 cells with four candidates used a money budget for the guide's solvers and for training. Training ran for two iterations and continued to three, with the Python scorer and no sampling worker. No training with a money budget has run on a real case, with a Graphab training scorer or with sampling workers. |
| Windows paths | A run-folder path longer than about 165 characters can put a checkpoint beyond the Windows path limit. On Windows, training stops before Ray starts if the system temporary folder's path is longer than 108 characters. Keep both paths short. |

The comparison on the case with 79 candidates used the earlier IMPALA
learner. It cannot tell you how well IMPALA performs when it uses
[the plan after the last choice in a minibatch](../concepts/training.md#from-episodes-to-a-policy)
or how that rule would have changed a particular saved policy.

## Public Interfaces and Versions

`python -m augurl --version` prints the installed version. While the
major version is zero, interfaces can change between releases. The
public interfaces are the [command line](cli.md), the [settings file](settings.md),
the [case format](../guides/case-folder.md), the [run-folder format](run-folder.md), and the names listed in
the [Python API](api/index.md). Changes to these interfaces are recorded
in the [Change Log](changelog.md).

A run folder is intended for continuation and judging with the version
that created it or a later compatible version. Check the change log
before opening it with a later release. For example, when continuing a
`0.1.0` run with `0.2.0`, the new records count score requests from
that point on. Earlier iterations have no such count.
