"""Keep ordered measurements, filter first records per plan and read them back."""

import json
import sys
from collections import UserDict
from contextlib import closing
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from outcome_cases import PARCEL_CRITERIA, three_parcels

from augurl.core import Plan
from augurl.objective import Criteria
from augurl.solve import Archive
from augurl.solve.archive import Record


@pytest.fixture
def scores():
    with closing(three_parcels(PARCEL_CRITERIA.objectives[0])) as problem:
        yield (problem.initial_score, *(problem.score(Plan((("protect", cell),))) for cell in range(3)))


@pytest.fixture
def archive(scores):
    result = Archive(PARCEL_CRITERIA.names)
    for score in scores:
        result.add(score, PARCEL_CRITERIA, score="first")
    result.add(scores[2], PARCEL_CRITERIA, nested=UserDict({"values": (None, True, False, 7, [1.25, "second"])}))
    return result


def test_archive_records_are_a_tuple(archive):
    assert isinstance(archive.records, tuple)


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("plan", [(), (("protect", 0),), (("protect", 1),), (("protect", 2),), (("protect", 1),)]),
        ("outcome", [(0, 0), (10, 0), (4, 4), (0, 10), (4, 4)]),
    ],
)
def test_archive_keeps_measurements_in_order(archive, field, expected):
    assert [getattr(record, field) for record in archive.records] == expected


@pytest.mark.parametrize(
    ("index", "expected"),
    [(2, {"score": "first"}), (4, {"nested": {"values": [None, True, False, 7, [1.25, "second"]]}})],
)
def test_archive_keeps_notes_with_their_records(archive, index, expected):
    assert archive.records[index].note == expected


@pytest.fixture
def added_record(scores):
    archive = Archive(PARCEL_CRITERIA.names)
    record = archive.add(scores[2], PARCEL_CRITERIA)
    return archive, record


def test_add_returns_a_record(added_record):
    _, record = added_record
    assert isinstance(record, Record)


def test_add_returns_the_first_record(added_record):
    archive, record = added_record
    assert record is archive.records[0]


def test_added_record_is_frozen(added_record):
    _, record = added_record
    with pytest.raises(FrozenInstanceError):
        record.outcome = ()


def test_front_returns_the_first_record_for_each_nondominated_plan(archive):
    assert archive.front() == archive.records[1:4]
    assert archive.front()[1].note == {"score": "first"}


def test_first_outcome_of_a_plan_determines_front_membership(scores):
    archive = Archive(PARCEL_CRITERIA.names)
    archive.add(scores[1], PARCEL_CRITERIA)
    archive.add(scores[3], PARCEL_CRITERIA)
    different = Criteria(dict.fromkeys(PARCEL_CRITERIA.names, PARCEL_CRITERIA.objectives[0]))
    archive.add(scores[1], different)
    assert archive.front() == archive.records[:2]


def test_archive_round_trip_preserves_record_fields(archive, tmp_path):
    path = tmp_path / "plans.jsonl"
    archive.save(path)
    loaded = Archive.load(path)
    assert loaded.names == ("A", "B")
    assert loaded.records == archive.records
    for record in loaded.records:
        assert isinstance(record, Record)
        assert isinstance(record.plan, tuple)
        assert all(isinstance(pair, tuple) and type(pair[0]) is str and type(pair[1]) is int for pair in record.plan)
        assert isinstance(record.outcome, tuple)
        assert all(type(value) is float for value in record.outcome)
    assert type(loaded.records[-1].note["nested"]["values"][3]) is int
    assert type(loaded.records[-1].note["nested"]["values"][4][0]) is float


def test_save_replaces_previous_records(archive, tmp_path):
    path = tmp_path / "plans.jsonl"
    archive.save(path)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 6
    Archive(archive.names).save(path)
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [{"names": ["A", "B"]}]


def test_note_preserves_json_text_with_a_custom_display_name(scores, tmp_path):
    class Method(str):
        def __str__(self):
            return "Search method"

    archive = Archive(PARCEL_CRITERIA.names)
    name = Method("search")
    record = archive.add(scores[0], PARCEL_CRITERIA, method={name: name})
    assert record.note == {"method": {"search": "search"}}
    path = tmp_path / "notes.jsonl"
    archive.save(path)
    assert Archive.load(path).records == (record,)


def test_archive_rejects_other_criterion_names(scores):
    other = Criteria(dict(zip(("X", "Y"), PARCEL_CRITERIA.objectives, strict=True)))
    archive = Archive(PARCEL_CRITERIA.names)
    with pytest.raises(ValueError):
        archive.add(scores[0], other)
    assert archive.records == ()


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"), np.int64(1), b"text", {1}, {1: 2}])
def test_add_rejects_data_outside_json(scores, invalid):
    archive = Archive(PARCEL_CRITERIA.names)
    with pytest.raises(ValueError):
        archive.add(scores[0], PARCEL_CRITERIA, nested=[invalid])
    assert archive.records == ()


def test_add_rejects_a_circular_note(scores):
    values = []
    values.append(values)
    with pytest.raises(ValueError):
        Archive(PARCEL_CRITERIA.names).add(scores[0], PARCEL_CRITERIA, values=values)


@pytest.mark.parametrize(
    "header",
    ["", "broken", "[]", "{}", '{"names":"AB"}', '{"names":[1,2]}', '{"names":["A"]}', '{"names":["A","A"]}'],
)
def test_load_rejects_files_without_criterion_names(tmp_path, header):
    path = tmp_path / "plans.jsonl"
    path.write_text(header, encoding="utf-8")
    with pytest.raises(ValueError):
        Archive.load(path)


@pytest.mark.parametrize(
    "row",
    [
        "broken",
        "[]",
        '{"plan":[],"outcome":[1,2]}',
        *(
            json.dumps({"plan": [], "outcome": [1, 2], "note": {}, **fields})
            for fields in (
                {"plan": "xx"},
                {"plan": [1]},
                {"plan": [["protect"]]},
                {"plan": [[3, 1]]},
                {"plan": [["protect", True]]},
                {"plan": [["protect", -1]]},
                {"plan": [["protect", 0], ["protect", 0]]},
                {"plan": [["protect", 1], ["protect", 0]]},
                {"outcome": "xy"},
                {"outcome": [1]},
                {"outcome": [True, 0]},
                {"outcome": [float("inf"), 1]},
                {"note": []},
                {"note": {"bad": float("nan")}},
            )
        ),
    ],
)
def test_load_rejects_malformed_record_lines(tmp_path, row):
    path = tmp_path / "plans.jsonl"
    path.write_text('{"names":["A","B"]}\n' + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        Archive.load(path)


@pytest.mark.parametrize("prefix", ["", '{"names":["A","B"]}\n'], ids=["header", "record"])
def test_load_rejects_excessive_json_nesting(tmp_path, prefix):
    depth = sys.getrecursionlimit() + 1
    path = tmp_path / "plans.jsonl"
    path.write_text(prefix + "[" * depth + "]" * depth, encoding="utf-8")
    with pytest.raises(ValueError, match="nested too deeply"):
        Archive.load(path)
