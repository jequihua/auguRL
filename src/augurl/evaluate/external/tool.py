"""Three hooks turn a command-line program into an evaluator."""

import math
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from time import perf_counter

from ..base import Indicators, validate_indicators


class ExternalToolError(RuntimeError):
    """A failed command and its last twelve combined stdout/stderr lines."""

    def __init__(self, command, output_tail, reason):
        self.command = tuple(command)
        self.output_tail = output_tail
        super().__init__(f"{reason}\n{subprocess.list2cmdline(command)}\n{output_tail}".rstrip())


class ExternalToolEvaluator(ABC):
    """Declare name, provides and units, then implement the three file hooks.

    Commands run without a shell, with the fresh folder as their working
    directory. read_outputs returns named numbers; metadata and validation
    belong here. No files survive an evaluation, successful or otherwise.
    """

    name: str
    provides: tuple[str, ...]
    units: dict[str, str]

    def __init__(self, *, timeout: float = 600.0, work_dir=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.timeout, self.work_dir = timeout, work_dir

    def prepare(self, problem) -> None:
        """No resources are retained between calls."""
        return None

    @abstractmethod
    def write_inputs(self, state, folder: Path) -> None: ...

    @abstractmethod
    def command(self, folder: Path) -> list[str]: ...

    @abstractmethod
    def read_outputs(self, folder: Path) -> dict[str, float]: ...

    def evaluate(self, state) -> Indicators:
        started = perf_counter()
        with tempfile.TemporaryDirectory(prefix="augurl_tool_", dir=self.work_dir) as temporary:
            folder = Path(temporary)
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

    def close(self) -> None:
        """Each call already removed its temporary folder."""
        return None
