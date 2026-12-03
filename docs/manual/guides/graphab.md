# Score with Graphab

Use Graphab to score the plans you intend to report under the same recipe
as a Graphab study. Before training, you can check whether the Python scorer
and Graphab rank plans alike on your case.

## Locate the JAR and Java

You need the Graphab 2.8.8 JAR and Java 17. The package takes the first
value supplied for each tool in the table below, both for the comparison
in `judge`, at the end of `train` and in `agree`, and for a Graphab
training scorer in `train` and `judge`.

| Source | Graphab JAR | Java executable |
| --- | --- | --- |
| Command-line option | `--graphab-jar` | `--java` |
| [Case setting](../reference/settings.md#graphab) | `graphab_jar` | `java` |
| Environment variable | `AUGURL_GRAPHAB_JAR` | `AUGURL_JAVA` |
| Executable search path | No search for the JAR | `java` on `PATH` |

If an option points to a missing tool, the package treats it as missing
even when the case setting names a working tool. For `judge`, the case
settings come from the run folder, where the first launch saved them.
Editing the original settings file afterwards has no effect on a later
`judge` command. At the end of `train`, judging uses each tool the launch
names through an option, its settings or the environment (including Java
on `PATH`) and takes any tool the launch leaves unspecified from the saved
settings.

This command uses a JAR under `tools/` and a Java executable on `PATH`.
Adapt the JAR path to your machine.

```bash
python -m augurl judge runs/habitat --graphab-jar tools/graphab.jar --java java --require-graphab
```

With `--require-graphab` or `require_graphab: true`, `judge` stops if
either comparison tool is missing. When the comparison is required,
`train` checks both tools named by the current launch before training.
If either is missing, it stops without creating or changing the run folder.

If an optional comparison tool is missing but the training scorer works,
`judge` names the missing tool above the table and gives the training
scores alone. A policy trained with `producer: graphab` needs the JAR and
Java for its training scores too. `judge` checks the training scorer's
tools after any required comparison check. If it finds no JAR file, or if
no Java command was named and none is on `PATH`, it exits with code `1`
before printing or saving a table. The message begins
`the Graphab training scorer needs its tools:`. Earlier results stay in the
run folder. Supply the tools with `--graphab-jar` and `--java`, in the
saved settings or, for a setting you omitted, through its environment
variable.

## Choose Which Patches Graphab Links

Use the Graphab recipe of the study you want to compare with. Three
settings control how it builds and filters links.

| Setting | Default | Effect |
| --- | --- | --- |
| `graphab_link_set` | `planar` | Link neighbouring patches. Choose `complete` to consider every pair. |
| `graphab_max_cost` | `300` | Limit the cost of a link while building the link set. Supply a positive cost or `none` for no limit. |
| `graphab_threshold` | `distance` | Keep links in the graph up to the dispersal distance. Supply a positive cost for a different threshold, or `none` to keep the entire link set. |

To compare the two implementations of the same score, keep the same
patches, dispersal distance and probability. Use complete links, remove
both Graphab limits and set the Python scorer's `cutoff` to zero. Save the
following file as `graphab_same.yaml` beside your case and adjust the case
name, budget and dispersal settings.

```yaml
--8<-- "examples/settings/graphab_same.yaml"
```

With these settings, the scores agreed to about fifteen digits on made-up
cases. A patch very close to a minimum area can fall on different sides
of the threshold through rounding. Linking every pair can be slow when
patches are numerous and has not been timed on a real case.

## Compare the Rankings

Run `agree` with a complete training settings file and a new output
filename. Include the required `run_folder` field even though `agree`
neither reads nor creates that folder. It compares the scorer selected
by `producer` with Graphab on the same plans. Use the default
(`reference`) to check the Python scorer. The command refuses
`producer: graphab` because both scores would come from Graphab.

```bash
python -m augurl agree graphab_same.yaml --output agreement.json --plans 30
```

The command builds complete random plans using successive seeds, starting
with the run seed. It writes each plan's seed, candidate identifiers and
two PC scores to the JSON file, along with the recipes and comparison
results. To test whether the settings you intend to use for a study give
similar rankings, run the command with that settings file and a different
output filename.

| Printed result | How to read it |
| --- | --- |
| `spearman` | Rank correlation of the two lists of scores. A value of `1` means the rankings agree. |
| `same_best_plan` | `True` when the same sampled plan ranks first under both scorers and neither has a tie for first. |
| `one_exchange` | How far the correlation falls from `1` when two adjacent ranks swap in a ranking without ties. Use it to judge how much a single swap matters at this sample size. |

Use at least three plans. If every plan scores alike under either scorer,
the correlation is undefined and the command writes no output file. For
other results you decide whether the agreement is sufficient for your case.

## Use Graphab during Training

To score the first gains and training choices with Graphab, select it in
the settings before the first launch.

```yaml
producer: graphab
```

The training scorer uses the same [order of sources](#locate-the-jar-and-java)
for its tools as the comparison. A continuation may
name different tools. The run's `settings.json` keeps the tool settings
from the first launch, and `judge` uses them unless you supply other tools
with its options.
Graphab uses the same link recipe as in judging and starts a new
measurement for every score. The package's tests score the empty plan
of a made-up case with this setting. Training has also run for one
iteration on a made-up case. These runs were not timed.

## Where Next

- [Connectivity and Its Scorers](../concepts/connectivity.md) explains how a pair of patches contributes to PC.
- [Train, Continue and Judge](train.md) shows how to judge a saved policy.
