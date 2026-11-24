"""Train a restoration policy on one user-supplied case folder."""

import json
import platform
from pathlib import Path
from time import monotonic

from augurl.io import PPOSettings
from augurl.io.runlog import library_versions, write_json

from .callbacks import DroppedEpisodeLimit
from .case_features import prepare_case
from .case_judging import preferred_plan_scorer
from .case_metrics import configure_case_callbacks, iteration_record, launch_seed
from .case_resume import read_resume, run_writer, save_checkpoints, start_launch
from .case_settings import CaseTrainingSettings
from .train import build_ppo_config, ppo_session


def can_start_iteration(elapsed, limit_seconds, longest_iteration):
    """Reserve 125 percent of the longest observed iteration plus ten seconds."""
    return elapsed + 1.25 * longest_iteration + 10 < limit_seconds


def run_iterations(algo, settings, started, summary):
    """Publish each eligible checkpoint and its metrics before advancing the summary."""
    folder = settings.run_folder
    limit = settings.hours * 3600
    longest = summary.get("longest_iteration_seconds", 0.0)
    launch = summary["launches"][-1]
    every = getattr(settings, "best_policy_every", None)
    with preferred_plan_scorer(settings) as score_preferred_plan:
        for iteration in range(summary["iterations"] + 1, settings.iterations + 1):
            before = monotonic()
            if not can_start_iteration(before - started, limit, longest):
                return "deadline_admission_reserve"
            launch["elapsed_hours"] = (before - started) / 3600
            summary["in_progress_iteration"] = iteration
            write_json(folder / "summary.json", summary)
            training_started = monotonic() if every is not None else before
            result = algo.train()
            finished = monotonic()
            seconds = finished - training_started
            if finished - started > limit:
                return "iteration_finished_after_deadline"
            row = iteration_record(result, iteration, seconds)
            row["launch"] = launch["launch"]
            paths = save_checkpoints(algo, folder, launch["launch"], iteration)
            row["checkpoint"] = paths["checkpoint"]
            record = f"iterations/{iteration:04d}.json"
            committed = summary.copy()
            committed.update(paths, iterations=iteration, in_progress_iteration=None, last_record=record)
            empty_scores = row.get("scores_empty_plan", 0)
            preferred_count = 0
            if every and iteration % every == 0:
                scoring_started = monotonic()
                preferred, built = score_preferred_plan(folder / paths["checkpoint"])
                finished = monotonic()
                seconds += finished - scoring_started
                row.update(preferred_plan=preferred, seconds=seconds)
                empty_scores += int(built)
                preferred_count = 1
                if "best" not in summary or preferred["objective"] > summary["best"]["objective"]:
                    committed["best"] = {
                        "iteration": iteration,
                        "checkpoint": paths["checkpoint"],
                        "objective": preferred["objective"],
                    }
            row["scores_empty_plan"] = empty_scores
            write_json(folder / record, row)
            longest = max(longest, seconds)
            launch["elapsed_hours"] = (finished - started) / 3600
            committed.update(
                longest_iteration_seconds=longest,
                scores_best_policy=summary.get("scores_best_policy", 0) + preferred_count,
                scores_empty_plan=summary.get("scores_empty_plan", 0) + empty_scores,
                scores_total=summary.get("scores_total", 0) + row.get("scores", 0) + preferred_count + empty_scores,
            )
            write_json(folder / "summary.json", committed)
            summary.update(committed)
    return "iteration_limit"


def train_from_yaml(path: Path, *, run_folder: Path | None = None, continue_run: bool = False):
    """Train from the submitted YAML and return the effective settings and summary."""
    submitted = path.read_bytes()
    settings = CaseTrainingSettings.from_yaml(path, content=submitted, run_folder=run_folder)
    return settings, _train_case(settings, submitted, continue_run=continue_run)


def train_case(settings: CaseTrainingSettings | str | Path, *, continue_run: bool = False) -> dict:
    """Train PPO on one case and return the final summary.

    Pass a CaseTrainingSettings model or the path to a YAML file (relative
    paths in it resolve beside the file). Use a new or empty run_folder
    or pass continue_run=True to restore its last committed training state.
    The iteration setting is the total target. The hours limit is per launch.
    Each launch seeds the sampling workers separately, so a continuation
    does not reproduce the numbers of an unbroken training.
    CaseTrainingSettings documents all training settings and their defaults.
    summary.json points to the latest fully published iteration and policy.
    Each entry in its launches list records the continuation settings for that
    launch. For YAML launches, submitted_yaml names the exact copy
    in the run folder. settings.json holds the first launch's effective settings.
    Ray writes its logs in a fresh short directory under /tmp on Linux or
    the system temporary directory on Windows. Success removes it as far
    as the OS permits. On failure summary.json names the retained directory
    in ray_runtime_directory and in the failed launch's own record.
    """
    if isinstance(settings, (str, Path)):
        _, summary = train_from_yaml(Path(settings), continue_run=continue_run)
        return summary
    return _train_case(CaseTrainingSettings.model_validate(settings.model_dump()), None, continue_run=continue_run)


def _new_run(settings):
    folder = settings.run_folder
    with (folder / "settings.json").open("x", encoding="utf-8") as stream:
        stream.write(settings.model_dump_json(indent=2) + "\n")
    write_json(folder / "versions.json", {"python": platform.python_version(), "libraries": library_versions()})
    (folder / "iterations").mkdir()
    return {
        "iterations": 0,
        "checkpoint": None,
        "state_checkpoint": None,
        "last_record": None,
        "in_progress_iteration": None,
        "launches": [],
        "scores_first_gains": 0,
        "scores_best_policy": 0,
        "scores_empty_plan": 0,
        "scores_total": 0,
    }


def _first_gain_scores(folder):
    return json.loads((folder / "first_gains.json").read_bytes()).get("scores", 0)


def _restore_score_counts(folder, summary):
    """Recover missing totals using only iterations committed in the summary."""
    first = _first_gain_scores(folder)
    best_scores = samples = empty_scores = 0
    for iteration in range(1, summary["iterations"] + 1):
        row = json.loads((folder / "iterations" / f"{iteration:04d}.json").read_bytes())
        samples += row.get("scores", 0)
        best_scores += int("preferred_plan" in row)
        empty_scores += row.get("scores_empty_plan", 0)
    summary.update(
        scores_first_gains=first,
        scores_best_policy=best_scores,
        scores_empty_plan=empty_scores,
        scores_total=first + samples + best_scores + empty_scores,
    )


def _train_case(settings, submitted, *, continue_run):
    # Only the first launch gives the original seed directly to RLlib, which
    # adds each worker's index before passing it to numpy.random.seed.
    if not continue_run and settings.seed + settings.num_env_runners >= 2**32:
        raise ValueError("seed + num_env_runners must fit in an unsigned 32-bit integer")
    with run_writer(settings.run_folder, continue_run):
        if continue_run:
            summary, last_record, state = read_resume(settings)
            if "scores_total" not in summary:
                _restore_score_counts(settings.run_folder, summary)
        else:
            summary, last_record, state = _new_run(settings), None, None
        return _launch(settings, summary, last_record, state, continue_run, submitted)


def _launch(settings, summary, last_record, state, continuing, submitted):
    started = monotonic()
    folder = settings.run_folder
    summary_path = folder / "summary.json"
    launch = start_launch(settings, summary, submitted)
    number = launch["launch"]
    try:
        factory, features = prepare_case(settings, reuse_gains=continuing)
        summary["scores_empty_plan"] = summary.get("scores_empty_plan", 0) + 1
        summary["scores_total"] += 1
        if summary["iterations"] == 0:
            # A first launch can stop after publishing the gains but before updating its summary.
            first = _first_gain_scores(folder)
            summary["scores_total"] += first - summary.get("scores_first_gains", 0)
            summary["scores_first_gains"] = first
        write_json(summary_path, summary)
        options = settings.model_dump(include=set(PPOSettings.model_fields))
        config = build_ppo_config(
            factory, seed=launch_seed(settings.seed, number), feature_function=features, **options
        )
        configure_case_callbacks(config, last_record)
        limit = settings.hours * 3600
        reason = "deadline_admission_reserve"
        if settings.iterations <= summary["iterations"]:
            reason = "iteration_limit"
        elif can_start_iteration(monotonic() - started, limit, summary.get("longest_iteration_seconds", 0)):

            def retain_diagnostics(path):
                summary["ray_runtime_directory"] = path
                launch["ray_runtime_directory"] = path

            with ppo_session(config, folder / "ray" / str(number), on_runtime_error=retain_diagnostics) as algo:
                if state is not None:
                    algo.restore_from_path(state.as_posix())
                reason = run_iterations(algo, settings, started, summary)
        summary.update(status="finished", stop_reason=reason)
    except BaseException as error:
        summary.update(status="failed", stop_reason=type(error).__name__)
        if isinstance(error, DroppedEpisodeLimit):
            summary["failure_statistics"] = error.statistics
        raise
    finally:
        launch.update(
            status=summary["status"],
            stop_reason=summary["stop_reason"],
            lost_iteration=summary["in_progress_iteration"],
            elapsed_hours_complete=True,
        )
        summary["wall_seconds"] = monotonic() - started
        launch["elapsed_hours"] = summary["wall_seconds"] / 3600
        summary["in_progress_iteration"] = None
        write_json(summary_path, summary)
    return summary
