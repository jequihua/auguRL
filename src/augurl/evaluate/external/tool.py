"""Three hooks turn a command-line program into an evaluator."""

import math
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from time import monotonic, perf_counter, sleep

from ..base import Indicators, validate_indicators


class ExternalToolError(RuntimeError):
    """Failure of an external scorer with the command and its last lines of output.

    Parameters
    ----------
    command : sequence of str
        Executable and arguments for the failed measurement.
    output_tail : str
        Up to twelve lines from the end of the command's combined standard
        output and standard error.
    reason : str
        Explanation of the failure, included in the error message.
    """

    def __init__(self, command, output_tail, reason):
        self.command = tuple(command)
        self.output_tail = output_tail
        super().__init__(f"{reason}\n{subprocess.list2cmdline(command)}\n{output_tail}".rstrip())

    def __reduce__(self):
        # A copy or a pickle must not call `__init__` again: `args` holds the message alone.
        return type(self).__new__, (type(self), *self.args), self.__dict__


class ExternalToolEvaluator(ABC):
    """Base class for a scorer that measures a state with an external program.

    Give the scorer a short `name`, a tuple of signal names in `provides` and
    a unit for each signal in `units`. Implement `write_inputs`, `command`
    and `read_outputs`. Each measurement runs in a fresh temporary folder
    that the scorer removes when the call ends.

    Parameters
    ----------
    timeout : float
        Time limit for the command in seconds. Must be finite and positive.
    work_dir : str or pathlib.Path or None
        Parent directory for the temporary folders. The default uses the
        system's temporary directory.
    """

    name: str
    provides: tuple[str, ...]
    units: dict[str, str]

    def __init__(self, *, timeout: float = 600.0, work_dir=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.timeout, self.work_dir = timeout, work_dir

    def prepare(self, problem) -> None:
        """Accept the problem without reserving resources between measurements.

        Parameters
        ----------
        problem : Problem
            Problem whose states the external program will measure.

        Returns
        -------
        None
            The base class needs no preparation.
        """
        return None

    @abstractmethod
    def write_inputs(self, state, folder: Path) -> None:
        """Write the input files the program needs to measure the state.

        Parameters
        ----------
        state : RenderedState
            State of the plan to measure.
        folder : pathlib.Path
            Fresh working directory for this measurement.
        """
        ...

    @abstractmethod
    def command(self, folder: Path) -> list[str]:
        """Build the command that measures the state in the working directory.

        Parameters
        ----------
        folder : pathlib.Path
            Working directory containing the files from `write_inputs`.

        Returns
        -------
        list[str]
            The executable followed by its arguments, one list element per argument.
            The scorer passes this list to the program without a shell.
        """
        ...

    @abstractmethod
    def read_outputs(self, folder: Path) -> dict[str, float]:
        """Read the signal values after the command exits successfully.

        Parameters
        ----------
        folder : pathlib.Path
            Working directory containing the program's output.

        Returns
        -------
        dict[str, float]
            Finite values keyed by the signal names declared in `provides`.
        """
        ...

    def evaluate(self, state) -> Indicators:
        """Run the program on one state and check its signals.

        On Windows, a stopped program can hold the work folder for a moment;
        its removal is retried for up to five seconds.

        Parameters
        ----------
        state : RenderedState
            State to write as input, including the grid used for the domain area.

        Returns
        -------
        Indicators
            Signal values with their declared units, the state's domain area,
            the scorer's name as the route and the elapsed time in seconds.

        Raises
        ------
        ExternalToolError
            If the command fails to start, times out or exits with an error,
            or an `OSError` or `ValueError` occurs while reading or checking
            the program's results.
        """
        started = perf_counter()
        temporary = tempfile.TemporaryDirectory(prefix="augurl_tool_", dir=self.work_dir)
        try:
            folder = Path(temporary.name)
            self.write_inputs(state, folder)
            command = tuple(map(str, self.command(folder)))
            with (folder / "output.log").open("w+", encoding="utf-8", errors="replace") as output:
                try:
                    subprocess.run(
                        command,
                        cwd=folder,
                        stdin=subprocess.DEVNULL,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        timeout=self.timeout,
                        check=True,
                    )
                    result = Indicators(
                        self.read_outputs(folder), self.units, state.domain_area, self.name, perf_counter() - started
                    )
                    return validate_indicators(result, self.provides)
                except (subprocess.SubprocessError, OSError, ValueError) as error:
                    output.seek(0)
                    tail = "".join(deque(output, maxlen=12)).rstrip()
                    raise ExternalToolError(command, tail, str(error)) from error
        finally:
            _clean_up(temporary)

    def close(self) -> None:
        """Finish using the scorer after its measurements.

        Returns
        -------
        None
            Each measurement cleans up its own files.
        """
        return None


def _clean_up(temporary, wait=5.0):
    deadline = monotonic() + wait
    while True:
        try:
            temporary.cleanup()
            return
        except PermissionError:
            if monotonic() >= deadline:
                raise
            sleep(0.1)
