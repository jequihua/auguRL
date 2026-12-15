"""Train a restoration policy on one user-supplied case folder."""

import json
from pathlib import Path
from time import perf_counter

from .case_features import prepare_case
from .case_judging import preferred_plan_scorer
from .case_settings import CaseTrainingSettings, case_graphab_tools
from .case_table import check_binding, check_table_summary
from .run_training import train_run


def train_from_yaml(
    path: Path,
    *,
    run_folder: Path | None = None,
    continue_run: bool = False,
    graphab_jar: str | Path | None = None,
    java: str | None = None,
    require_graphab: bool | None = False,
):
    """Train a case from YAML and archive the submitted bytes with the launch.

    Parameters
    ----------
    path : Path
        Flat YAML settings file. Relative paths in it start beside the file.
    run_folder : Path or None
        Override the output folder in the file. Relative overrides start at
        the current working directory.
    continue_run : bool
        Resume the run with its saved settings and state. A new run needs
        a new or empty folder. A continuation also retries a first launch
        that failed while the case was prepared.
    graphab_jar : str or Path or None
        Graphab JAR to use in place of the YAML setting. A relative path
        starts at the working directory.
    java : str or None
        Java command or executable to use in place of the YAML setting.
        A relative executable path starts at the working directory.
    require_graphab : bool or None
        Check for both comparison tools before training when true. False
        skips the check. Pass `None` to use the YAML setting.

    Returns
    -------
    tuple of CaseTrainingSettings and dict
        The settings read from YAML, including any output-folder override
        and the requested worker count or `auto`, and the final launch summary.

    Raises
    ------
    ValueError
        The launch requires a Graphab comparison and either tool is missing.
    """
    submitted = path.read_bytes()
    settings = CaseTrainingSettings.from_yaml(
        path, content=submitted, run_folder=run_folder, graphab_jar=graphab_jar, java=java
    )
    required = settings.require_graphab if require_graphab is None else require_graphab
    if required and None in case_graphab_tools(settings):
        raise ValueError("Graphab is required: supply its JAR and Java executable before training")
    return settings, _train_case(settings, submitted, continue_run=continue_run)


def train_case(settings: CaseTrainingSettings | str | Path, *, continue_run: bool = False) -> dict:
    """Train a restoration policy on one case.

    Ray writes its logs in a fresh short directory under `/tmp` on Linux or
    the system temporary directory on Windows. After success the runtime
    removes it as far as the operating system permits. On Windows a later
    launch removes what remains after a successful training process exits.
    When a launch fails, or a time limit or the deadline of `hours` stops it,
    `ray_runtime_directory` in `summary.json` and in the launch record
    names the retained directory, and the launch's `ray_logs` names the
    copy of Ray's logs in the run folder.

    Parameters
    ----------
    settings : CaseTrainingSettings or str or Path
        Validated settings or the path to a YAML file. Relative paths in
        the file start beside it. A new run requires a new or empty folder.
    continue_run : bool
        Continue from the last saved training state. `iterations` is
        the total target and `hours` applies to this launch. Each launch
        seeds its sampling workers separately, so results can differ from
        uninterrupted training. A continuation also retries a first launch
        that failed while the case was prepared.

    Returns
    -------
    dict
        Run summary as saved in `summary.json`, including completed
        iterations, the latest saved policy and each launch's settings.
        For a YAML launch, `submitted_yaml` names the archived input.
        `settings.json` holds the first launch's effective settings.
    """
    if isinstance(settings, (str, Path)):
        _, summary = train_from_yaml(Path(settings), continue_run=continue_run)
        return summary
    return _train_case(CaseTrainingSettings.model_validate(settings.model_dump()), None, continue_run=continue_run)


def _first_gain_counts(folder):
    """Read the singleton and worker counts recorded during case preparation."""
    gains = folder / "first_gains.json"
    if not gains.is_file():
        return 0, 0
    record = json.loads(gains.read_bytes())
    return record.get("scores", 0), record.get("processes", 0)


def _first_gain_seconds(folder):
    gains = folder / "first_gains.json"
    return json.loads(gains.read_bytes()).get("seconds", 0.0) if gains.is_file() else 0.0


def _restore_score_counts(folder, summary):
    """Recover missing totals using only iterations committed in the summary."""
    first, _ = _first_gain_counts(folder)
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


def _needs_record(summary):
    return summary["iterations"] > 0 or "feature_table_sha256" in summary


def _prepare(settings, continuing, summary):
    reuse_gains = continuing and (_needs_record(summary) or (settings.run_folder / "first_gains.json").is_file())
    started = perf_counter()
    prepared = prepare_case(settings, reuse_gains=reuse_gains)
    built = perf_counter() - started
    table = None
    if getattr(settings, "feature_table", None) is not None:
        table = prepared[1].table
        assert table is not None
    if not reuse_gains:
        # The preparation also scored the first gains; their record holds the time they took.
        built -= table.seconds if table is not None else _first_gain_seconds(settings.run_folder)
    if summary.get("launches"):
        summary["launches"][-1]["problem_build_seconds"] = max(built, 0.0)
    _record_preparation(settings.run_folder, summary, table, reuse_gains)
    return prepared


def _record_preparation(folder, summary, table, reuse_gains):
    """Keep the binding and the counts together even if the launch stops."""
    updates = {}
    if table is not None:
        check_binding(summary, table)
        updates["feature_table_sha256"] = table.sha256
    empty_scores = 1
    total = summary["scores_total"]
    if not reuse_gains or summary["iterations"] == 0:
        first, processes = _first_gain_counts(folder) if table is None else (table.scores, table.processes)
        if not reuse_gains:
            empty_scores += processes
        elif table is not None and "feature_table_sha256" not in summary:
            # The interrupted launch published the table after scoring in the parent and workers.
            empty_scores += 1 + processes
        total += first - summary.get("scores_first_gains", 0)
        updates["scores_first_gains"] = first
    summary.update(
        updates,
        scores_empty_plan=summary.get("scores_empty_plan", 0) + empty_scores,
        scores_total=total + empty_scores,
    )


def _on_resume(settings, summary):
    if _needs_record(summary) and not (settings.run_folder / "first_gains.json").is_file():
        raise ValueError("cannot continue: first_gains.json is missing from the run folder")
    if settings.feature_table is not None:
        check_table_summary(summary)
    elif "scores_total" not in summary:
        _restore_score_counts(settings.run_folder, summary)


def _train_case(settings, submitted, *, continue_run):
    return train_run(
        settings,
        _prepare,
        continue_run=continue_run,
        submitted=submitted,
        on_resume=_on_resume,
        policy_scorer=lambda current: preferred_plan_scorer(current),
    )
