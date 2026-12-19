"""Train a policy and publish its checkpoints and iteration records in a run folder."""

import _thread
import faulthandler
import logging
import os
import platform
import shutil
import signal
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from time import monotonic, sleep

from augurl.io import TrainingSettings
from augurl.io import config as io_config
from augurl.io.runlog import library_versions, write_json

from .callbacks import DroppedEpisodeLimit
from .case_metrics import configure_case_callbacks, iteration_record, launch_seed
from .case_resume import read_resume, run_writer, save_checkpoints, start_launch
from .train import _uses_successor_bootstrap, build_training_config, check_algorithm_options, training_session

_CONTINUE_LATER = 75
_LAUNCH_LIMIT = object()
_CLEANUP_SECONDS: float = 120
_LAST_RESORT_SECONDS: float = 60
_LOG = logging.getLogger(__name__)
_LOG_FILE_BYTES: int = 64 * 2**20


class _Watchdog:
    """Interrupt the main thread when a stage outlasts its limit; end the process if the cleanup then hangs.

    Neither can run while a library keeps the interpreter lock. `faulthandler` needs no lock: it prints every thread's
    stack then and, except on Windows, ends the process.
    """

    def __init__(self):
        self.active = threading.current_thread() is threading.main_thread()
        self.fired = None
        self.seconds = None
        self._lock = threading.Lock()
        self._timer = None
        self._exit = None
        self._handler = None

    def __enter__(self):
        if self.active:
            # A handler that ignores SIGINT, as a shell sets for a job in the background, would mute the interrupt.
            self._handler = signal.signal(signal.SIGINT, self._interrupt)
        return self

    def __exit__(self, *exception):
        try:
            self.close()
        finally:
            if self.active:
                signal.signal(signal.SIGINT, signal.default_int_handler if self._handler is None else self._handler)
        return False

    def arm(self, seconds, stage):
        with self._lock:
            self._cancel()
            if self.active and self.fired is None:
                # Windows' timers refuse more than about 49 days.
                self.seconds = min(max(seconds, 0.0), threading.TIMEOUT_MAX)
                self._timer = threading.Timer(self.seconds, self._fire, args=(stage,))
                self._timer.daemon = True
                self._timer.start()
                _arm_last_resort(self.seconds + _CLEANUP_SECONDS + _LAST_RESORT_SECONDS)

    def disarm(self):
        with self._lock:
            self._cancel()
            fired = self.fired
        while fired is not None:
            # The limit passed as the stage ended: take the interrupt here, before anything is written.
            sleep(0.01)

    def cancel(self):
        """Stop the stage's timer without waiting, so that an error that ended the stage keeps its own message."""
        with self._lock:
            self._cancel()

    def close(self):
        """Stop every timer: Ray has shut down, and only the package's own cleanup is left."""
        with self._lock:
            self._cancel()
            if self._exit is not None:
                self._exit.cancel()
                self._exit = None
            if self.active:
                faulthandler.cancel_dump_traceback_later()

    def _interrupt(self, number, frame):
        """Raise the interrupt of a limit; leave a SIGINT from outside to the handler that was there before."""
        if self.fired is None:
            if callable(self._handler):
                return self._handler(number, frame)
            if self._handler == signal.SIG_IGN:
                return None
        raise KeyboardInterrupt

    def _cancel(self):
        if self._timer is not None:
            # The stage ended before its limit. After the limit, the last resort stays until `close`.
            self._timer.cancel()
            self._timer = None
            faulthandler.cancel_dump_traceback_later()

    def _fire(self, stage):
        with self._lock:
            if threading.current_thread() is not self._timer:
                return
            self._timer = None
            self.fired = stage
            self._exit = threading.Timer(_CLEANUP_SECONDS, _exit_after_cleanup)
            self._exit.daemon = True
            self._exit.start()
            # A limit that fires late, once a library lets go of the lock, still leaves the exit above its time.
            _arm_last_resort(_CLEANUP_SECONDS + _LAST_RESORT_SECONDS)
            # Under the lock, so that the main thread, once it holds the lock, knows the interrupt is on its way.
            _thread.interrupt_main()


def _exit_after_cleanup():
    print(
        f"augurl: the launch did not end within {_CLEANUP_SECONDS:.0f} seconds after its time limit; "
        "the process exits. Continue the run with --continue.",
        file=sys.stderr,
        flush=True,
    )
    os._exit(_CONTINUE_LATER)


def _arm_last_resort(seconds):
    """Have `faulthandler` print every thread's stack after `seconds` and, except on Windows, end the process."""
    try:
        # On Windows the exit does not end a process that has loaded torch while the main thread keeps the lock.
        faulthandler.dump_traceback_later(seconds, exit=os.name != "nt")
    except Exception:
        # Standard error has no file descriptor, or the time is beyond what the timer takes. No refusal fails a launch.
        pass


def _start_limit(settings, launch):
    if settings.start_timeout_s != "auto":
        return float(settings.start_timeout_s)
    built = launch.get("problem_build_seconds")
    return None if built is None else 900 + 3 * built


def _iteration_limit(settings, summary):
    if settings.sample_timeout_s != "auto":
        return float(settings.sample_timeout_s)
    if not summary["iterations"]:
        return None
    return 900 + 3 * summary.get("longest_iteration_seconds", 0.0)


def _arm(watchdog, limit, deadline, stage):
    """Arm the stage's limit, or the deadline of `hours` when it comes first."""
    left = deadline - monotonic()
    if limit is None or left < limit:
        watchdog.arm(left, f"deadline_during_{stage}")
    else:
        watchdog.arm(limit, stage)


def _seconds(value):
    return "none" if value is None else f"{value:.0f} s"


def _copy_ray_logs(runtime, target):
    """Copy the logs of Ray's session into the run folder, skipping files above 64 MiB."""
    sessions = sorted(
        path
        for path in Path(runtime).glob("session_*")
        if path.is_dir() and not path.is_symlink() and path.name != "session_latest"
    )
    if not sessions:
        return False
    source = sessions[-1] / "logs"
    skipped = []
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        name = path.relative_to(source)
        if path.stat().st_size > _LOG_FILE_BYTES:
            skipped.append(name.as_posix())
            continue
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target / name)
    if skipped:
        target.mkdir(parents=True, exist_ok=True)
        (target / "skipped.txt").write_text("".join(f"{name}\n" for name in skipped), encoding="utf-8", newline="\n")
    return target.is_dir()


def can_start_iteration(elapsed, limit_seconds, longest_iteration):
    """Reserve 125 percent of the longest observed iteration plus ten seconds."""
    return elapsed + 1.25 * longest_iteration + 10 < limit_seconds


def _train_step(algo, watchdog, limit, deadline):
    """Run the algorithm's training step within its limit or the deadline."""
    if watchdog is None:
        return algo.train()
    _arm(watchdog, limit, deadline, "iteration")
    try:
        result = algo.train()
    except BaseException:
        # Cleanup that the exception passes through, the scorer's among it, can outlast the limit.
        watchdog.cancel()
        raise
    watchdog.disarm()
    return result


def run_iterations(algo, settings, started, summary, policy_scorer=None, watchdog=None):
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
            iteration_limit = _iteration_limit(settings, summary) if watchdog is not None and watchdog.active else None
            result = _train_step(algo, watchdog, iteration_limit, started + limit)
            finished = monotonic()
            seconds = finished - training_started
            if finished - started > limit:
                return "iteration_finished_after_deadline"
            row = iteration_record(result, iteration, seconds)
            row["launch"] = launch["launch"]
            row["limit_seconds"] = iteration_limit
            if _uses_successor_bootstrap(algo, getattr(settings, "algorithm", None)):
                row["impala_bootstrap"] = "successor"
            paths = save_checkpoints(algo, folder, launch["launch"], iteration)
            row["checkpoint"] = paths["checkpoint"]
            lost = row["undelivered_episodes_iteration"]
            if lost > 0 and settings.algorithm == "ppo":
                total = row["returned_episodes"] + row["dropped_episodes_iteration"] + lost
                _LOG.warning(
                    "iteration %d: replies with %d of %d finished episodes did not arrive", iteration, lost, total
                )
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
            _LOG.info("iteration %d done in %.0f s", iteration, seconds)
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

    In the main thread, each time limit and the deadline of `hours` arm the
    one timer of `faulthandler.dump_traceback_later`, in the place of a timer
    that the caller armed. If a library keeps Python's interpreter lock, or
    the process is suspended, until 180 seconds past one of them, Python
    prints the stack of every thread and, except on Windows, ends the process
    with status 1.

    Parameters
    ----------
    settings : RunSettings or CaseTrainingSettings
        Run folder, training options, seed, total target iteration and hours
        available for this launch. The settings model may add fields
        needed to prepare the problem.
    prepare : callable
        `prepare(settings, continuing, summary)` returns a problem
        factory and a feature function (or `None` for raster observations).
        It may update the summary with counts from preparation, and record in
        `summary["launches"][-1]` the `problem_build_seconds` from which
        `start_timeout_s: auto` derives the start's limit.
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
    TimeoutError
        The start outlasted `start_timeout_s` or an iteration outlasted
        `sample_timeout_s`. The launch is recorded
        as failed, and the run can be continued. If Ray's cleanup then
        hangs for 120 seconds, the process exits with status 75.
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
        _LOG.info("launch %d: preparing the problem", number)
        factory, features = prepare(settings, continuing, summary)
        if "problem_build_seconds" in launch:
            _LOG.info("launch %d: problem built in %.0f s", number, launch["problem_build_seconds"])
        write_json(summary_path, summary)
        options = settings.model_dump(include=set(TrainingSettings.model_fields) - {"sample_timeout_s"})
        seed = launch_seed(settings.seed, number, summary.get("launch_seed_spacing", 17))
        config = build_config(factory, seed=seed, feature_function=features, **options)
        # Wait for every sampling worker: RLlib drops an answer that outlasts its own timeout.
        config.env_runners(sample_timeout_s=None)
        configure_case_callbacks(config, last_record)
        limit = settings.hours * 3600
        reason = "deadline_admission_reserve"
        if settings.iterations <= summary["iterations"]:
            reason = "iteration_limit"
        elif can_start_iteration(monotonic() - started, limit, summary.get("longest_iteration_seconds", 0)):
            reason = _train_in_session(settings, config, launch, summary, state, started, policy_scorer)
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
        _LOG.info("launch %d stopped: %s", number, launch["stop_reason"])
    return summary


def _train_in_session(settings, config, launch, summary, state, started, policy_scorer):
    """Start Ray, train, and turn a stage that outlasts its limit into a stop at the deadline or a TimeoutError."""
    folder, number = settings.run_folder, launch["launch"]
    deadline = started + settings.hours * 3600

    def retain_diagnostics(path):
        # Ray has shut down: no timer may replace the error or cut the copy of the logs.
        watchdog.close()
        summary["ray_runtime_directory"] = path
        launch["ray_runtime_directory"] = path
        logs = Path("ray", str(number), "ray-logs")
        try:
            if _copy_ray_logs(path, folder / logs):
                launch["ray_logs"] = logs.as_posix()
        except OSError as error:
            _LOG.warning("launch %d: Ray's logs could not be copied: %s", number, error)

    with _Watchdog() as watchdog:
        start_limit = _start_limit(settings, launch) if watchdog.active else None
        launch["start_limit_seconds"] = start_limit
        _LOG.info(
            "launch %d: starting Ray with %d sampling workers; start limit %s",
            number,
            settings.num_env_runners,
            _seconds(start_limit),
        )
        session_started = monotonic()
        try:
            _arm(watchdog, start_limit, deadline, "start")
            with training_session(config, folder / "ray" / str(number), on_runtime_error=retain_diagnostics) as algo:
                try:
                    if state is not None:
                        algo.restore_from_path(state.as_posix())
                    watchdog.disarm()
                    _LOG.info("launch %d: sampling workers ready after %.0f s", number, monotonic() - session_started)
                    return run_iterations(algo, settings, started, summary, policy_scorer, watchdog=watchdog)
                except BaseException:
                    # The session's cleanup can outlast the limit, which must not replace the error.
                    watchdog.cancel()
                    raise
        except KeyboardInterrupt:
            if watchdog.fired is None:
                raise
            if watchdog.fired.startswith("deadline_during_"):
                return watchdog.fired
            error = TimeoutError(_timeout_message(watchdog, launch, summary))
            vars(error)["_augurl_launch_limit"] = _LAUNCH_LIMIT
            raise error from None


def is_launch_limit(error):
    """Only this process's watchdog can mark a timeout for continuation."""
    return vars(error).get("_augurl_launch_limit") is _LAUNCH_LIMIT


def _timeout_message(watchdog, launch, summary):
    if watchdog.fired == "start":
        text = f"start_timeout_s: Ray and the sampling workers were not ready after {watchdog.seconds:.0f} seconds."
    else:
        iteration = summary["in_progress_iteration"]
        text = f"sample_timeout_s: iteration {iteration} did not finish within {watchdog.seconds:.0f} seconds."
    logs = launch.get("ray_logs")
    where = f" Ray's logs are in {logs} in the run folder." if logs else ""
    return f"{text}{where} Continue the run with --continue."
