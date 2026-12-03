"""Train restoration policies, judge plans and compare scorers from the command line."""

import argparse
import sys
from pathlib import Path

from augurl import __version__


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"augurl: {message}\n")


def build_parser():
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
        help=(
            "resume the run from its last completed iteration, or retry a first launch "
            "that failed while the case was prepared"
        ),
    )
    judge = commands.add_parser("judge", help="judge a trained policy")
    judge.add_argument("run_folder", type=Path, metavar="RUN_FOLDER")
    judge.add_argument("--checkpoint", help="saved checkpoint path or 'best' (default: last)")
    agree = commands.add_parser("agree", help="compare training and Graphab rankings on random plans")
    agree.add_argument("settings", type=Path, metavar="SETTINGS", help="case training YAML")
    agree.add_argument(
        "--output", type=Path, required=True, metavar="FILE", help="new JSON file for the scores and rankings"
    )
    agree.add_argument(
        "--plans", type=int, default=30, metavar="N", help="number of random plans, at least 3 (default: 30)"
    )
    for command in (train, judge):
        command.add_argument("--draws", type=int, default=10, help="number of sampled policy plans")
        command.add_argument("--random-plans", type=int, default=3, help="number of random plans")
        command.add_argument(
            "--require-graphab", action="store_true", default=None, help="fail if Graphab is unavailable"
        )
    for command in (train, judge, agree):
        command.add_argument(
            "--graphab-jar",
            help="Graphab JAR, in place of graphab_jar in the settings",
        )
        command.add_argument(
            "--java",
            help="Java command or executable, in place of java in the settings",
        )
    check = commands.add_parser("check", help="test the installation on a temporary case")
    check.add_argument("--without-graphab", action="store_true", help="use only the Python evaluator")
    return parser


def main(argv=None):
    options = build_parser().parse_args(argv)
    try:
        if options.command == "check":
            from augurl.rl.selftest import run_self_test

            run_self_test(use_graphab=not options.without_graphab)
        elif options.command == "agree":
            from augurl.rl.case_agreement import agree_case

            result = agree_case(
                options.settings,
                options.output,
                plans=options.plans,
                graphab_jar=options.graphab_jar,
                java=options.java,
            )
            for key in ("spearman", "same_best_plan", "one_exchange"):
                print(f"{key}: {result[key]}")
        else:
            if options.draws < 0 or options.random_plans < 0:
                raise ValueError("--draws and --random-plans must be nonnegative")
            from augurl.rl.case_judging import judge_case

            folder = options.run_folder
            checkpoint = None
            graphab_jar, java = options.graphab_jar, options.java
            if options.command == "train":
                from augurl.families.connectivity.graphab import graphab_paths
                from augurl.rl.case_training import train_from_yaml

                settings, _ = train_from_yaml(
                    options.settings,
                    run_folder=folder,
                    continue_run=options.continue_run,
                    graphab_jar=graphab_jar,
                    java=java,
                    require_graphab=options.require_graphab,
                )
                folder = settings.run_folder
                graphab_jar, java = graphab_paths(settings.graphab_jar, settings.java)
            else:
                checkpoint = options.checkpoint
            judge_case(
                folder,
                checkpoint,
                draws=options.draws,
                random_plans=options.random_plans,
                graphab_jar=graphab_jar,
                java=java,
                require_graphab=options.require_graphab,
            )
    except Exception as error:
        message = " ".join(str(error).splitlines()).strip() or type(error).__name__
        print(f"augurl: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
