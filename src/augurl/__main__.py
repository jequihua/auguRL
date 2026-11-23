"""Train and judge restoration plans from the command line."""

import argparse
import sys
from pathlib import Path

from augurl import __version__


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"augurl: {message}\n")


def main(argv=None):
    parser = _Parser(prog="python -m augurl", description=__doc__)
    parser.add_argument("--version", action="version", version=f"augurl {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train a policy and judge its last checkpoint")
    train.add_argument("settings", type=Path, metavar="SETTINGS", help="case training YAML")
    train.add_argument("--run-folder", type=Path, help="override the run folder in the YAML")
    train.add_argument(
        "--continue",
        dest="continue_run",
        action="store_true",
        help="resume the last completed iteration in the run folder",
    )
    judge = commands.add_parser("judge", help="judge a trained policy")
    judge.add_argument("run_folder", type=Path, metavar="RUN_FOLDER")
    judge.add_argument("--checkpoint", help="checkpoint to judge (default: last)")
    for command in (train, judge):
        command.add_argument("--draws", type=int, default=10, help="number of sampled policy plans")
        command.add_argument("--random-plans", type=int, default=3, help="number of random plans")
        command.add_argument(
            "--graphab-jar",
            type=Path,
            help="Graphab JAR for the judging comparison. The graphab producer reads graphab_jar from the settings.",
        )
        command.add_argument(
            "--java",
            help="Java executable for the judging comparison. The graphab producer reads java from the settings.",
        )
        command.add_argument(
            "--require-graphab", action="store_true", default=None, help="fail if Graphab is unavailable"
        )
    check = commands.add_parser("check", help="test the installation on a temporary case")
    check.add_argument("--without-graphab", action="store_true", help="use only the Python evaluator")
    options = parser.parse_args(argv)
    try:
        if options.command == "check":
            from augurl.rl.selftest import run_self_test

            run_self_test(use_graphab=not options.without_graphab)
        else:
            if options.draws < 0 or options.random_plans < 0:
                raise ValueError("--draws and --random-plans must be nonnegative")
            from augurl.rl.case_judging import judge_case

            folder = options.run_folder
            checkpoint = None
            if options.command == "train":
                from augurl.rl.case_training import train_from_yaml

                settings, _ = train_from_yaml(options.settings, run_folder=folder, continue_run=options.continue_run)
                folder = settings.run_folder
            else:
                checkpoint = options.checkpoint
            judge_case(
                folder,
                checkpoint,
                draws=options.draws,
                random_plans=options.random_plans,
                graphab_jar=options.graphab_jar,
                java=options.java,
                require_graphab=options.require_graphab,
            )
    except Exception as error:
        message = " ".join(str(error).splitlines()).strip() or type(error).__name__
        print(f"augurl: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
