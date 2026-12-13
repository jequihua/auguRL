"""Keep a session's worker reports across replacements of sampling workers."""

import traceback
from collections import Counter, defaultdict
from contextlib import ContextDecorator, contextmanager, suppress
from functools import wraps

import ray
from ray import cloudpickle
from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner

_STORE_NAME = "augurl-worker-errors"


class WorkerErrors:
    """Keep the first worker error and the completions reported by direct training."""

    def __init__(self):
        self.first = None
        self.taken = False
        self.completed = defaultdict(Counter)
        self.dropped = defaultdict(Counter)
        self.next_draw = {}

    def loaded(self, config):
        """Return once Ray has loaded the configuration in this process, as each sampling worker has to."""

    def record(self, report):
        if self.first is None:
            self.first = report

    def take(self):
        """Return the first report, once. The session raises one error of its workers and no second."""
        if self.taken or self.first is None:
            return None
        self.taken = True
        return self.first

    def complete(self, runner, scenario, number, failed):
        self.completed[runner][scenario] += 1
        if failed:
            self.dropped[runner][scenario] += 1
        # Gymnasium can return a NumPy scalar in the final step's info.
        self.next_draw[runner] = int(number) + 1

    def next_episode(self, runner):
        return self.next_draw.get(runner, 0)

    def snapshot(self, workers):
        """Include every configured worker in one turn of this serial actor."""
        return [
            {
                "runner": index,
                "completed": dict(self.completed.get(index, {})),
                "dropped": dict(self.dropped.get(index, {})),
            }
            for index in range(1, workers + 1)
        ]


def worker_store():
    """Look up the session's actor. Lost counts must end direct training."""
    if not ray.is_initialized():
        raise RuntimeError("no Ray runtime for the training session's worker reports")
    return ray.get_actor(_STORE_NAME)


class _WorkerReport(BaseException):
    """Carry a worker error past the generator protocol for StopIteration and RuntimeError."""


class _ReportContext(ContextDecorator):
    def __init__(self, make, args, kwargs):
        self.make, self.args, self.kwargs = make, args, kwargs
        self.manager = make(*args, **kwargs)

    def _recreate_cm(self):
        return _ReportContext(self.make, self.args, self.kwargs)

    def __enter__(self):
        del self.make, self.args, self.kwargs
        try:
            return self.manager.__enter__()
        except _WorkerReport as report:
            error = report.args[0]
        raise error

    def __exit__(self, *exc):
        try:
            return self.manager.__exit__(*exc)
        except _WorkerReport as report:
            error = report.args[0]
        raise error


def deliver_worker_errors(make):
    """Raise the worker's error outside the generator that manages the block."""

    @wraps(make)
    def create(*args, **kwargs):
        return _ReportContext(make, args, kwargs)

    return create


@contextmanager
def reporting_block(config):
    """Keep the reports of the sampling workers for the block.

    An error that leaves the block while a worker's report waits is replaced by the worker's error, which names it as
    its cause. A report that still waits when the block ends without an error is dropped: with IMPALA the workers
    sample past the last iteration, and no iteration used what failed then.

    Parameters
    ----------
    config : AlgorithmConfig
        The training configuration. Without sampling workers there is nothing to keep.

    Raises
    ------
    ray.exceptions.RayError
        A process of Ray cannot load the configuration, as when a factory lies in a module that only the main
        process can import.
    """
    if config.num_env_runners:
        # The actor lives, and its name stays taken, while `store` refers to it: until the block has ended.
        store = ray.remote(  # pyright: ignore[reportCallIssue]  # Ray's overload omits the name option.
            num_cpus=0, name=_STORE_NAME
        )(WorkerErrors).remote()
        # A sampling worker that cannot load the configuration fails before any code of this module runs on it.
        ray.get(store.loaded.remote(config))
    try:
        yield
    except Exception as error:
        raise_worker_error_in_context(error)
        raise


worker_error_reports = deliver_worker_errors(reporting_block)


def raise_worker_error_in_context(cause=None):
    """Keep the original error and its cause until the outermost generator has finished."""
    try:
        raise_worker_error(cause)
    except (StopIteration, RuntimeError) as error:
        # A generator turns StopIteration into RuntimeError. When StopIteration leaves the block,
        # contextlib can mistake a worker's RuntimeError raised from it for that same conversion.
        raise _WorkerReport(error) from error


def _report(error, runner_index):
    """Send the error to the training session. A report that fails leaves the error as it is."""
    try:
        if not runner_index:
            return
        store = worker_store()
        try:
            pickled = cloudpickle.dumps(error)  # pyright: ignore[reportPrivateImportUsage]  # Ray's stubs omit it.
        except Exception:
            pickled = None
        try:
            summary = f"{type(error).__name__}: {error}"
        except Exception:
            summary = type(error).__name__
        ray.get(store.record.remote((runner_index, pickled, summary, "".join(traceback.format_exception(error)))))
    except Exception:
        # No session of this package runs the worker, or its actor is gone: RLlib goes on as without a report.
        pass


def raise_worker_error(cause=None):
    """Raise the first error that a sampling worker reported in this session, if there is one and it was not raised.

    Without the actor of a training session there is no report and nothing is raised.

    Parameters
    ----------
    cause : BaseException or None
        The error that the report explains, set as the cause of the raised one.

    Raises
    ------
    Exception
        The worker's error, with its traceback on the worker as a note. `RuntimeError` with the error's type and
        message when the error itself cannot be sent between processes.
    """
    try:
        report = ray.get(worker_store().take.remote())
    except Exception:
        # No session of this package trains, or its actor is gone: there is nothing to add to what happened.
        return
    if report is None:
        return
    runner_index, pickled, summary, trace = report
    try:
        error = cloudpickle.loads(pickled)
    except Exception:
        error = None
    if not isinstance(error, Exception):
        # The error could not be sent, or what was sent loads as something else.
        error = RuntimeError(summary)
    with suppress(Exception):
        # An error class may refuse a note; the error is raised without it then.
        error.add_note(f"Raised on sampling worker {runner_index}:\n{trace}")
    raise error from cause


class ReportingEnvRunner(SingleAgentEnvRunner):
    """A sampling worker that reports an error to the training session before RLlib ends the worker's process."""

    def __init__(self, *, config, **kwargs):
        try:
            super().__init__(config=config, **kwargs)
        except Exception as error:
            _report(error, kwargs.get("worker_index"))
            raise

    def sample(self, **kwargs):
        try:
            return super().sample(**kwargs)
        except RuntimeError as error:
            cause = error.__cause__
            if type(error) is not RuntimeError or error.args or cause is None:
                raise
        # RLlib raises an error of a step as the cause of a `RuntimeError` without a message.
        raise cause

    def apply(self, func, *args, **kwargs):
        def reporting(runner, *args, **kwargs):
            try:
                return func(runner, *args, **kwargs)
            except Exception as error:
                _report(error, runner.worker_index)
                raise

        return super().apply(reporting, *args, **kwargs)
