"""Judge a trained restoration policy on the case that produced it."""

import json
import re
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.rl_module import RLModule

from augurl.families.connectivity.graphab import GraphabEvaluator
from augurl.io.plan import PLAN_SUFFIXES, write_plan
from augurl.io.runlog import write_json

from .case_features import case_problem_factory, load_case_features
from .case_settings import CaseTrainingSettings, apply_graphab_options, case_graphab_tools, case_study_recipe
from .env import AugurlEnv


def _choose(module, observation, available, rng):
    if module is None:
        return int(rng.choice(available))
    batch = {Columns.OBS: {name: torch.from_numpy(value[None]) for name, value in observation.items()}}
    with torch.inference_mode():
        output = module.forward_inference(batch)[Columns.ACTION_DIST_INPUTS]
        if tuple(output.shape) != (1, len(observation["action_mask"])):
            raise ValueError("policy output does not match the case action space")
        logits = output[0].cpu().numpy()[available].astype(np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("policy produced a nonfinite rating for an available polygon")
    if rng is None:
        return int(available[logits.argmax()])
    weights = np.exp(logits - logits.max())
    return int(rng.choice(available, p=weights / weights.sum()))


def _plan(env, module, seed):
    """Use end-only scoring so the last step supplies the training producer's full evaluation."""
    rng = np.random.default_rng(seed) if seed is not None else None
    observation, _ = env.reset(options={"problem_id": 0})
    polygons = []
    done = False
    while not done:
        available = np.flatnonzero(observation["action_mask"] * observation["unit_valid_mask"])
        index = _choose(module, observation, available, rng)
        polygons.append(env.actions[index][1])
        observation, _, done, _, _ = env.step(index)
    assert env.score is not None
    return polygons, env.score


def _score_record(indicators, baseline):
    pc = indicators.values["PC"]
    gain = float(100 * (pc / baseline - 1)) if baseline else None
    return {"PC": float(pc), "gain_percent": gain, "seconds": float(indicators.seconds), "route": indicators.route}


def _table(result):
    status = result["graphab"]
    comparison, training = "Graphab", "Python"
    if "producer" in result:
        comparison, training = "Graphab comparison", "Training"
    lines = []
    if status["status"] == "unavailable":
        missing = [name for name, key in (("Graphab JAR", "jar_found"), ("Java", "java_found")) if not status[key]]
        lines.append(f"{comparison} unavailable ({', '.join(missing)} missing). {training} scores follow.")
    elif status["status"] == "disabled":
        lines.append(f"{comparison} disabled. {training} scores follow.")
    lines.append("Plan\tSeed\tEvaluator\tPC\tGain (%)\tSeconds")
    for row in result["plans"]:
        seed = "-" if row["seed"] is None else str(row["seed"])
        for name, score in row["scores"].items():
            gain = score["gain_percent"]
            percent = f"{gain:.6g}" if gain is not None else "undefined (empty PC is zero)"
            lines.append(f"{row['method']}\t{seed}\t{name}\t{score['PC']:.8g}\t{percent}\t{score['seconds']:.4f}")
    return "\n".join(lines) + "\n"


def _publish(folder, result, table):
    """Publish the plan and table before switching the JSON that names them."""
    content = table.encode("utf-8")
    digest = sha256(content)
    with TemporaryDirectory(dir=folder) as temporary:
        stage = Path(temporary)
        if "plans" in result:
            polygons = next(row["polygons"] for row in result["plans"] if row["method"] == "preferred_policy")
            case = json.loads((folder / "settings.json").read_bytes())["case_folder"]
            staged_plan = stage / "plan.shp"
            write_plan(case, polygons, staged_plan)
            # Distinct plans can print identical rounded scores and timings in the table.
            digest.update(b"\0" + json.dumps(polygons).encode("ascii"))
            plan = folder / f"plan-{digest.hexdigest()}.shp"
            for suffix in PLAN_SUFFIXES:
                staged_plan.with_suffix(suffix).replace(plan.with_suffix(suffix))
            result["plan_file"] = plan.name
        result["table_file"] = f"results-{digest.hexdigest()}.txt"
        (stage / "table.txt").write_bytes(content)
        write_json(stage / "results.json", result)
        (stage / "table.txt").replace(folder / result["table_file"])
        (stage / "results.json").replace(folder / "results.json")


def _published_checkpoint(folder, checkpoint):
    summary = json.loads((folder / "summary.json").read_bytes())
    if checkpoint == "best":
        if not summary.get("best"):
            raise ValueError("the run has no best policy checkpoint")
        checkpoint = summary["best"]["checkpoint"]
    if checkpoint is None:
        checkpoint = summary["checkpoint"]
    if not checkpoint:
        raise ValueError("the run has no saved policy checkpoint")
    path = (folder / checkpoint).resolve()
    if path.parent != folder / "checkpoints" or not path.is_dir():
        raise ValueError("checkpoint must be an existing policy directory inside this run's checkpoints")
    match = re.fullmatch(r"iteration_([0-9]+)(?:_launch_[0-9]+)?", path.name)
    if match is None or not 1 <= (number := int(match[1])) <= summary["iterations"]:
        raise ValueError("checkpoint does not belong to a completed iteration")
    row = json.loads((folder / "iterations" / f"{number:04d}.json").read_bytes())
    # Pre-continuation runs always published the ordinary iteration name.
    published = row.get("checkpoint", f"checkpoints/iteration_{number:04d}")
    if row["iteration"] != number or path.relative_to(folder).as_posix() != published:
        raise ValueError("checkpoint differs from the policy saved for that iteration")
    return path


def _load_policy(path):
    module = RLModule.from_checkpoint(path.as_posix())
    module.eval()  # pyright: ignore[reportAttributeAccessIssue]  # RLlib restores a Torch module for this run.
    return module


@contextmanager
def _policy_environment(settings, folder):
    features = load_case_features(
        folder, settings.feature_groups, settings.neighborhood_metric, settings=settings, require_binding=True
    )
    with closing(case_problem_factory(settings, folder, features.identity)()) as problem:
        env = AugurlEnv(problem, feature_function=features, scoring="end_only", reward_scale=settings.reward_scale)
        yield problem, env


@contextmanager
def preferred_plan_scorer(settings):
    """Share the case across a launch and report which checkpoint first needed it."""
    with ExitStack() as stack:
        env = None

        def score_preferred_plan(path):
            nonlocal env
            module = _load_policy(path)
            built = env is None
            if env is None:
                _, env = stack.enter_context(_policy_environment(settings, settings.run_folder))
            polygons, score = _plan(env, module, None)
            return {
                "polygons": polygons,
                "objective": float(score.objective),
                "PC": float(score.indicators.values["PC"]),
            }, built

        yield score_preferred_plan


def _graphab_comparison(settings, require_graphab, use_graphab):
    jar, command = case_graphab_tools(settings)
    jar_found = jar is not None
    java_found = command is not None
    available = jar_found and java_found
    required = settings.require_graphab if require_graphab is None else require_graphab
    if required and not (use_graphab and available):
        raise ValueError("Graphab is required: enable it and supply its JAR and Java executable")
    status = "disabled" if not use_graphab else ("found" if available else "unavailable")
    return jar, command, {"status": status, "jar_found": jar_found, "java_found": java_found}


def judge_case(
    run_folder,
    checkpoint=None,
    *,
    draws=10,
    random_plans=3,
    graphab_jar=None,
    java=None,
    require_graphab=None,
    use_graphab=True,
):
    """Judge a saved policy checkpoint on its training case.

    Alongside the preferred plan, judging scores plans drawn from the
    policy and plans drawn uniformly from available choices. Each series
    starts at the run seed. The training scorer uses the run's settings
    with any overrides supplied by `graphab_jar` and `java`.
    A separate Graphab comparison uses its own recipe when enabled and
    available.

    Parameters
    ----------
    run_folder : str or Path
        Run folder with the case settings and a saved policy.
    checkpoint : str or Path or None
        Saved policy directory for a completed iteration, absolute
        or relative to the run folder. Omit for the last checkpoint or
        pass `"best"` for the highest recorded preferred-plan objective.
    draws : int
        Number of seeded plans drawn from the policy, zero or more.
    random_plans : int
        Number of seeded random plans for comparison, zero or more.
    graphab_jar : str or Path or None
        Graphab JAR for the comparison and for a Graphab training scorer.
        A relative path starts at the working directory.
    java : str or None
        Java command or executable for the comparison and for a Graphab
        training scorer. A relative path starts at the working directory.
    require_graphab : bool or None
        Require the Graphab comparison. Omit to use the run's setting.
    use_graphab : bool
        Attempt the Graphab comparison when the tools are available.

    Returns
    -------
    dict
        Results saved in `results.json`. Each scorer reports gain
        against its own empty-plan PC, or `None` if that PC is zero.
        Times per plan include construction and all final evaluations, in
        seconds. `table_file` names the printed table and `plan_file` the
        preferred plan's polygons in choice order. Earlier judgments'
        tables and shapefiles remain in the run folder.

    Raises
    ------
    ValueError
        A count is not a nonnegative integer, the checkpoint is not a
        saved policy of this run, or a required comparison is disabled
        or missing its JAR or Java executable. A Graphab training scorer
        also requires its JAR file and a Java command.
    FileNotFoundError
        The run folder lacks `settings.json`, `summary.json`, the selected
        iteration's record or `first_gains.json`.
    """
    for name, value in (("draws", draws), ("random_plans", random_plans)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    folder = Path(run_folder).resolve()
    values = json.loads((folder / "settings.json").read_bytes())
    if isinstance(values, dict):
        apply_graphab_options(values, graphab_jar, java)
    settings = CaseTrainingSettings.model_validate(values)
    path = _published_checkpoint(folder, checkpoint)
    jar, command, comparison = _graphab_comparison(settings, require_graphab, use_graphab)
    result = {
        "checkpoint": path.relative_to(folder).as_posix(),
        "graphab": comparison,
        "recipes": {},
        "baseline": {},
        "plans": [],
    }
    training_key = "python_training"
    if settings.producer != "reference":
        training_key = "training"
        result["producer"] = settings.producer
    with ExitStack() as stack:
        module = _load_policy(path)
        problem, env = stack.enter_context(_policy_environment(settings, folder))
        initial = problem.initial_score
        baseline = {training_key: initial.indicators}
        graphab = None
        if comparison["status"] == "found":
            graphab = stack.enter_context(
                closing(GraphabEvaluator(case_study_recipe(settings), jar=jar, java=command, work_dir=folder))
            )
            graphab.prepare(problem)
            baseline["graphab_study"] = graphab.evaluate(initial.state)
        for name, indicators in baseline.items():
            result["recipes"][name] = dict(indicators.recipe) if indicators.recipe is not None else None
            result["baseline"][name] = _score_record(indicators, indicators.values["PC"])
        for method, count in (("preferred_policy", 1), ("sampled_policy", draws), ("random", random_plans)):
            for number in range(count):
                seed = None if method == "preferred_policy" else settings.seed + number
                started = perf_counter()
                polygons, final = _plan(env, None if method == "random" else module, seed)
                scores = {training_key: _score_record(final.indicators, initial.indicators.values["PC"])}
                if graphab is not None:
                    scores["graphab_study"] = _score_record(
                        graphab.evaluate(final.state), baseline["graphab_study"].values["PC"]
                    )
                result["plans"].append(
                    {
                        "method": method,
                        "seed": seed,
                        "polygons": polygons,
                        "scores": scores,
                        "seconds": perf_counter() - started,
                    }
                )
    table = _table(result)
    _publish(folder, result, table)
    print(table, end="")
    return result
