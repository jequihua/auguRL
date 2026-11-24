"""Compare how the training scorer and Graphab rank complete random restoration plans."""

import json
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from augurl.core import Plan
from augurl.families.connectivity.graphab import GraphabEvaluator

from .case_features import _load_training_problem
from .case_settings import CaseTrainingSettings, case_graphab_tools, case_study_recipe


def _random_plan(problem, seed):
    rng = np.random.default_rng(seed)
    plan = Plan()
    polygons = []
    while actions := sorted(problem.available_actions(plan)):
        action = actions[rng.choice(len(actions))]
        plan = plan.add(action)
        polygons.append(action[1])
    return plan, polygons


def _statistics(training, graphab):
    if len(set(training)) == 1 or len(set(graphab)) == 1:
        raise ValueError("agreement is undefined: all plans score alike")
    best_training = np.flatnonzero(np.equal(training, max(training)))
    best_graphab = np.flatnonzero(np.equal(graphab, max(graphab)))
    n = len(training)
    # SciPy returns a SignificanceResult for these two one-dimensional samples.
    correlation = spearmanr(training, graphab).statistic  # pyright: ignore[reportAttributeAccessIssue]
    return {
        "spearman": float(correlation),
        "same_best_plan": len(best_training) == len(best_graphab) == 1 and bool(best_training[0] == best_graphab[0]),
        "one_exchange": 12 / (n * (n * n - 1)),
    }


def agree_case(settings_path, output, *, plans=30, graphab_jar=None, java=None):
    """Score seeded random plans and publish their rank agreement to a new JSON file."""
    if type(plans) is not int or plans < 3:
        raise ValueError("--plans must be an integer of at least 3")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    settings = CaseTrainingSettings.from_yaml(settings_path)
    jar, command = case_graphab_tools(settings, graphab_jar, java)
    missing = [message for tool, message in ((jar, "Graphab JAR missing"), (command, "Java missing")) if tool is None]
    if missing:
        raise ValueError(", ".join(missing))

    recipe = case_study_recipe(settings)
    rows = []
    with (
        closing(_load_training_problem(settings)) as problem,
        closing(GraphabEvaluator(recipe, jar, command)) as comparison,
    ):
        comparison.prepare(problem)
        training_recipe = problem.initial_score.indicators.recipe
        for k in range(plans):
            seed = settings.seed + k
            plan, polygons = _random_plan(problem, seed)
            score = problem.score(plan, use_cache=False)
            rows.append(
                {
                    "seed": seed,
                    "polygons": polygons,
                    "training_pc": float(score.indicators.values["PC"]),
                    "graphab_pc": float(comparison.evaluate(score.state).values["PC"]),
                }
            )
    stats = _statistics([row["training_pc"] for row in rows], [row["graphab_pc"] for row in rows])
    result = {
        "plans": rows,
        "recipes": {
            "training": dict(training_recipe) if training_recipe is not None else None,
            "graphab": recipe.to_mapping(),
        },
        "count": plans,
        **stats,
    }
    # Finish serialization before claiming the output. Exclusive creation also
    # protects a file that appeared while the plans were being scored.
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    stream = output.open("x", encoding="utf-8")
    try:
        with stream:
            stream.write(content)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return result
