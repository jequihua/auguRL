"""Train a policy and publish its checkpoints and iteration records in a run folder."""

import platform
from contextlib import nullcontext
from time import monotonic

from augurl.io import TrainingSettings
from augurl.io import config as io_config
from augurl.io.runlog import library_versions, write_json

from .callbacks import DroppedEpisodeLimit
from .case_metrics import configure_case_callbacks, iteration_record, launch_seed
from .case_resume import read_resume, run_writer, save_checkpoints, start_launch
from .train import build_training_config, check_algorithm_options, training_session


def can_start_iteration(elapsed, limit_seconds, longest_iteration):
    """Reserve 125 percent of the longest observed iteration plus ten seconds."""
    return elapsed + 1.25 * longest_iteration + 10 < limit_seconds


def run_iterations(algo, settings, started, summary, policy_scorer=None):
    """Publish each eligible checkpoint and its metrics before advancing the summary."""
    folder = settings.run_folder
    limit = settings.hours * 3600
    longest = summary.get("longest_iteration_seconds", 0.0)
    launch = summary["launches"][-1]
    every = getattr(settings, "best_policy_every", None)
    scorer = policy_scorer(settings) if policy_scorer is not None else nullcontext()
    with scorer as score_preferred_plan:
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
            if every and iteration % every == 0 and score_preferred_plan is not None:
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
        "launch_seed_spacing": io_config.MAX_ENV_RUNNERS + 1,
        "scores_first_gains": 0,
        "scores_best_policy": 0,
        "scores_empty_plan": 0,
        "scores_total": 0,
    }


def train_run(
    settings,
    prepare,
    *,
    continue_run=False,
    submitted=None,
    on_resume=None,
    policy_scorer=None,
    build_config=build_training_config,
):
    """Train a policy, record its iterations and save its checkpoints.

    Parameters
    ----------
    settings : RunSettings or CaseTrainingSettings
        Run folder, training options, seed, total target iteration and hours
        available for this launch. The settings model may add fields
        needed to prepare the problem.
    prepare : callable
        `prepare(settings, continuing, summary)` returns a problem
        factory and a feature function (or `None` for raster observations).
        It may update the summary with counts from preparation.
    continue_run : bool
        Restore the last recorded iteration of an existing run. A new
        run requires a new or empty folder.
    submitted : bytes or None
        Original settings file contents to save with the launch.
    on_resume : callable or None
        Optional `on_resume(settings, summary)` hook for validating or
        restoring problem-specific state before recording a continuation.
    policy_scorer : callable or None
        `policy_scorer(settings)` supplies a context manager. Its callable
        takes a policy checkpoint path and returns a preferred-plan record
        with an `objective` and a flag for an additional empty-plan score.
        Required when `best_policy_every` is set.
    build_config : callable
        Build the algorithm's configuration from the problem factory, launch seed,
        feature function and training options. Defaults to `build_training_config`.

    Returns
    -------
    dict
        Saved summary with the stop reason, launch records, completed
        iteration count and checkpoint paths.

    Raises
    ------
    ValueError
        The requested sampling worker count exceeds the process or run
        folder limit, periodic preferred-plan scoring lacks a scorer, or
        the first launch's seed plus its sampling worker count exceeds the
        unsigned 32-bit range. The package also refuses invalid names in
        `algorithm_options`.
    """
    runners = io_config.resolve_env_runners(settings.num_env_runners)
    if settings.num_env_runners == "auto":
        settings = settings.model_copy(update={"num_env_runners": runners})
    check_algorithm_options(settings.algorithm_options, settings.algorithm)
    if getattr(settings, "best_policy_every", None) is not None and policy_scorer is None:
        raise ValueError("best_policy_every requires a policy_scorer")
    # Only the first launch gives the original seed directly to RLlib, which
    # adds each worker's index before passing it to numpy.random.seed.
    if not continue_run and settings.seed + runners >= 2**32:
        raise ValueError("seed + num_env_runners must fit in an unsigned 32-bit integer")
    with run_writer(settings.run_folder, continue_run):
        if continue_run:
            summary, last_record, state = read_resume(settings)
            if on_resume is not None:
                on_resume(settings, summary)
        else:
            summary, last_record, state = _new_run(settings), None, None
        return _launch(
            settings, summary, last_record, state, continue_run, submitted, prepare, policy_scorer, build_config
        )


def _launch(settings, summary, last_record, state, continuing, submitted, prepare, policy_scorer, build_config):
    started = monotonic()
    folder = settings.run_folder
    summary_path = folder / "summary.json"
    launch = start_launch(settings, summary, submitted)
    number = launch["launch"]
    try:
        factory, features = prepare(settings, continuing, summary)
        write_json(summary_path, summary)
        options = settings.model_dump(include=set(TrainingSettings.model_fields))
        seed = launch_seed(settings.seed, number, summary.get("launch_seed_spacing", 17))
        config = build_config(factory, seed=seed, feature_function=features, **options)
        configure_case_callbacks(config, last_record)
        limit = settings.hours * 3600
        reason = "deadline_admission_reserve"
        if settings.iterations <= summary["iterations"]:
            reason = "iteration_limit"
        elif can_start_iteration(monotonic() - started, limit, summary.get("longest_iteration_seconds", 0)):

            def retain_diagnostics(path):
                summary["ray_runtime_directory"] = path
                launch["ray_runtime_directory"] = path

            with training_session(config, folder / "ray" / str(number), on_runtime_error=retain_diagnostics) as algo:
                if state is not None:
                    algo.restore_from_path(state.as_posix())
                reason = run_iterations(algo, settings, started, summary, policy_scorer)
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
