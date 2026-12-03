"""Exercise case training and checkpoint judging on a generated landscape."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from augurl.io.synthetic import write_synthetic_case

from .case_judging import judge_case
from .case_training import train_case


def run_self_test(*, use_graphab: bool = True) -> None:
    """Train for one iteration, continue to two and judge the policy.

    The self-test uses a synthetic case in a temporary folder and prints
    the library versions, judging table and tool availability.

    Parameters
    ----------
    use_graphab : bool
        Compare scores with Graphab during judging if the JAR and Java
        are available.

    Raises
    ------
    RuntimeError
        The first launch or its continuation finishes with a different
        iteration count from the requested target.
    """
    with TemporaryDirectory(prefix="ac-") as temporary:
        root = Path(temporary)
        write_synthetic_case(root / "case", size=5, seed=42)
        settings = {
            "case_folder": "case",
            "run_folder": "run",
            "budget": 2,
            "distance": 6,
            "iterations": 1,
            "hours": 0.2,
            "num_env_runners": 0,
            "train_batch_size": 8,
            "minibatch_size": 4,
            "num_epochs": 1,
            "hidden": 8,
        }
        config = root / "train.yaml"
        config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        summary = train_case(config)
        if summary["iterations"] != 1:
            raise RuntimeError("self-test did not finish its first iteration")
        settings["iterations"] = 2
        continuation = root / "continue.yaml"
        continuation.write_text(yaml.safe_dump(settings), encoding="utf-8")
        summary = train_case(continuation, continue_run=True)
        if summary["iterations"] != 2:
            raise RuntimeError(f"self-test continued to iteration {summary['iterations']} of two")

        run = root / "run"
        versions = json.loads((run / "versions.json").read_text(encoding="utf-8"))
        print("Python", versions["python"])
        print("Libraries", ", ".join(f"{name} {version}" for name, version in versions["libraries"].items()))
        result = judge_case(run, draws=2, random_plans=1, use_graphab=use_graphab)
        tools = result["graphab"]
        print("Java", "found" if tools["java_found"] else "missing")
        print("Graphab JAR", "found" if tools["jar_found"] else "missing")
    print("Self-test passed.")
