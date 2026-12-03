"""Keep scored plans and their outcomes in an ordered JSON-lines archive."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from augurl.core import Plan
from augurl.core.plan import Action

from .fronts import front

if TYPE_CHECKING:
    from augurl.objective import Criteria
    from augurl.problem import Score


def _json_object(value: Mapping) -> dict:
    if not all(isinstance(key, str) for key in value):
        raise ValueError("note keys must be strings")
    return {key: _plain_json(item) for key, item in value.items()}


def _plain_json(value):
    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    if isinstance(value, Mapping):
        return _json_object(value)
    raise ValueError("notes must contain finite JSON data with string keys")


@dataclass(frozen=True)
class Record:
    """A measurement of one plan and its outcomes.

    Attributes
    ----------
    plan : tuple of pairs
        Choices in the plan, sorted by intervention name and unit ID in an archive.
    outcome : tuple of float
        One value per criterion, in the archive's criterion order and units.
    note : dict
        Named JSON data supplied with the measurement.
    """

    plan: tuple[Action, ...]
    outcome: tuple[float, ...]
    note: dict


def _read_record(row, dimensions: int) -> Record:
    if not isinstance(row, dict) or row.keys() != {"plan", "outcome", "note"}:
        raise ValueError("archive records require plan, outcome and note")
    plan, outcome, note = row["plan"], row["outcome"], row["note"]
    if not isinstance(plan, list) or not all(isinstance(pair, list) and len(pair) == 2 for pair in plan):
        raise ValueError("record plan must be an array of choices")
    choices = tuple((name, unit_id) for name, unit_id in plan)
    if tuple(sorted(Plan(choices).choices)) != choices:
        raise ValueError("record choices must be sorted and unique")
    if not isinstance(outcome, list) or len(outcome) != dimensions or not all(type(v) in (float, int) for v in outcome):
        raise ValueError("record outcome must contain one number per criterion")
    try:
        values = tuple(map(float, outcome))
    except OverflowError as exc:
        raise ValueError("record outcome must contain finite numbers") from exc
    if not all(map(math.isfinite, values)):
        raise ValueError("record outcome must contain finite numbers")
    if not isinstance(note, dict):
        raise ValueError("record note must be an object")
    return Record(choices, values, _json_object(note))


class Archive:
    """An ordered collection of plan measurements under common criteria.

    Parameters
    ----------
    names : sequence of str
        Two or more distinct, nonempty criterion names in outcome order.
    """

    def __init__(self, names: Sequence[str]):
        if isinstance(names, str) or not isinstance(names, Sequence):
            raise ValueError("archive names must be a sequence of criterion names")
        self.names = tuple(names)
        if len(self.names) < 2 or not all(isinstance(name, str) and name for name in self.names):
            raise ValueError("archive needs at least two nonempty criterion names")
        if len(set(self.names)) != len(self.names):
            raise ValueError("criterion names must be unique")
        self._records: list[Record] = []

    @property
    def records(self) -> tuple[Record, ...]:
        """The recorded measurements in insertion order, including repeated plans."""
        return tuple(self._records)

    def add(self, score: Score, criteria: Criteria, /, **note) -> Record:
        """Append a plan, its criterion values and any notes to the archive.

        Parameters
        ----------
        score : Score
            Scored plan supplying the signals and account balances.
        criteria : Criteria
            Criteria whose names and order match the archive.
        **note : JSON data
            Named notes with finite numbers and string keys in nested objects.

        Returns
        -------
        Record
            The measurement added to the end of the archive.
        """
        if criteria.names != self.names:
            raise ValueError("criteria names must match the archive")
        try:
            data = _json_object(note)
        except RecursionError as exc:
            raise ValueError("notes must contain finite JSON data") from exc
        record = Record(tuple(sorted(score.plan.choices)), criteria.of(score), data)
        self._records.append(record)
        return record

    def front(self) -> tuple[Record, ...]:
        """Find nondominated plans using each plan's first measurement.

        Returns
        -------
        tuple of Record
            Nondominated records in insertion order. Distinct plans with equal
            nondominated outcomes each retain their place.
        """
        first = {}
        for record in self._records:
            first.setdefault(record.plan, record)
        candidates = list(first.values())
        return tuple(candidates[i] for i in front([record.outcome for record in candidates]))

    def save(self, path: str | Path) -> None:
        """Write all measurements and replace the target when writing succeeds.

        Parameters
        ----------
        path : str or Path
            Destination JSON-lines file in an existing folder.
        """
        path = Path(path)
        with TemporaryDirectory(dir=path.parent) as folder:
            new_file = Path(folder) / "archive.jsonl"
            with new_file.open("w", encoding="utf-8") as stream:
                print(json.dumps({"names": self.names}), file=stream)
                for record in self._records:
                    print(json.dumps(vars(record), allow_nan=False), file=stream)
            new_file.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> Archive:
        """Load the criterion names and measurements from an archive file.

        Parameters
        ----------
        path : str or Path
            UTF-8 JSON-lines file written in the archive format.

        Returns
        -------
        Archive
            The archive with its original criterion and record order.
        """
        with Path(path).open(encoding="utf-8") as stream:
            try:
                header = json.loads(stream.readline())
                if not isinstance(header, dict) or header.keys() != {"names"}:
                    raise ValueError("archive must start with its criterion names")
                archive = cls(header["names"])
                archive._records.extend(_read_record(json.loads(line), len(archive.names)) for line in stream)
            except RecursionError as exc:
                raise ValueError("archive data is nested too deeply to read") from exc
            return archive
