# Command Line

## Program Options and Exit Codes

`python -m augurl` exits with code `0` on success, `1` if the command
fails while running, `2` if the parser rejects the arguments and `75` if
a time limit, `start_timeout_s` or `sample_timeout_s`, or the deadline
set by `hours` stopped a launch of `train` before the run reached its
`iterations`; continue such a run with `--continue`.
Errors go to standard error on one line beginning with `augurl:`. For an
error that the package does not raise for a user's input, such as
`KeyError`, Python's traceback comes first and the line names the type
of the error. A launch that cannot stop itself at a time limit or the
deadline prints no such line: Python prints the stack of each thread,
as [Troubleshooting](../guides/troubleshooting.md) describes.

| Option | Default | Meaning |
| --- | --- | --- |
| `-h`, `--help` | Off | Print the commands and program options, then exit. After a command name, print help for that command. |
| `--version` | Off | Print the installed package version and exit. |

## `train`

Train a restoration policy, then judge its last saved checkpoint.
While it trains, it prints a line with the time for each stage on standard
error. When the run has not reached its `iterations`, it skips judging,
says how many iterations have finished and exits with code `75`.

```text
usage: python -m augurl train [-h] [--run-folder RUN_FOLDER] [--continue]
                              [--draws DRAWS] [--random-plans RANDOM_PLANS]
                              [--require-graphab] [--graphab-jar GRAPHAB_JAR]
                              [--java JAVA] SETTINGS
```

| Argument or option | Default | Meaning |
| --- | --- | --- |
| `SETTINGS` | Required | Path to the [settings file](settings.md). |
| `--run-folder` `RUN_FOLDER` | `run_folder` in the settings file | Supply or override the run folder. A relative path here starts at the working folder. |
| `--continue` | Off | Resume the run from its last finished iteration or retry a first launch that stopped during case preparation. A new run needs a new or empty folder. |
| `--draws` `DRAWS` | `10` | Number of plans to draw from the policy when judging, zero or more. |
| `--random-plans` `RANDOM_PLANS` | `3` | Number of random plans to score when judging, zero or more. |
| `--require-graphab` | `require_graphab` setting | Refuse to train if either comparison tool is missing. |
| `--graphab-jar` `GRAPHAB_JAR` | `graphab_jar`, then `AUGURL_GRAPHAB_JAR` | Path to the JAR for the comparison and for a Graphab training scorer. |
| `--java` `JAVA` | `java` setting, then `AUGURL_JAVA`, then `java` on `PATH` | Java command or executable path for the comparison and for a Graphab training scorer. |
| `-h`, `--help` | Off | Print training options and exit. |

## `judge`

Score a saved policy on its training case using the settings saved
at the first launch. Judging scores the preferred plan as well as the
requested policy draws and random plans.

```text
usage: python -m augurl judge [-h] [--checkpoint CHECKPOINT] [--draws DRAWS]
                              [--random-plans RANDOM_PLANS] [--require-graphab]
                              [--graphab-jar GRAPHAB_JAR] [--java JAVA] RUN_FOLDER
```

| Argument or option | Default | Meaning |
| --- | --- | --- |
| `RUN_FOLDER` | Required | Path to the run folder that holds the policy. |
| `--checkpoint` `CHECKPOINT` | Last saved policy | Path to a saved policy under `checkpoints/`, absolute or relative to the run folder. Use `best` for the recorded best policy. |
| `--draws` `DRAWS` | `10` | Number of plans to draw from the policy, zero or more. |
| `--random-plans` `RANDOM_PLANS` | `3` | Number of random plans to score, zero or more. |
| `--require-graphab` | Saved `require_graphab` | Return an error if judging cannot find the comparison tools. |
| `--graphab-jar` `GRAPHAB_JAR` | Saved `graphab_jar`, then `AUGURL_GRAPHAB_JAR` | Path to the JAR for the comparison and for a Graphab training scorer. |
| `--java` `JAVA` | Saved `java`, then `AUGURL_JAVA`, then `java` on `PATH` | Java command or executable path for the comparison and for a Graphab training scorer. |
| `-h`, `--help` | Off | Print judging options and exit. |

## `agree`

Compare how the training scorer and Graphab rank the same random plans.
The command needs a complete training settings file but neither reads nor
creates a run folder.

```text
usage: python -m augurl agree [-h] --output FILE [--plans N]
                              [--graphab-jar GRAPHAB_JAR] [--java JAVA] SETTINGS
```

| Argument or option | Default | Meaning |
| --- | --- | --- |
| `SETTINGS` | Required | Path to the settings file that names the case and training scorer. The command refuses `producer: graphab`. |
| `--output` `FILE` | Required | New JSON file for plans, scores and ranking statistics. Its parent folder must exist. |
| `--plans` `N` | `30` | Number of complete random plans, at least three. |
| `--graphab-jar` `GRAPHAB_JAR` | `graphab_jar`, then `AUGURL_GRAPHAB_JAR` | Path to the JAR for the comparison only. |
| `--java` `JAVA` | `java` setting, then `AUGURL_JAVA`, then `java` on `PATH` | Java command or executable path for the comparison only. |
| `-h`, `--help` | Off | Print agreement options and exit. |

## `check`

Test the installation on a temporary case. The check trains for one
iteration, continues to two and judges the policy.

```text
usage: python -m augurl check [-h] [--without-graphab]
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--without-graphab` | Off | Skip the Graphab comparison and judge with the Python scorer alone. By default the check includes Graphab when it finds the tools. |
| `-h`, `--help` | Off | Print installation check options and exit. |
