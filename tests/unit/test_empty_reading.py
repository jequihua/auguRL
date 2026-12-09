"""Later builds of a run take the empty plan's reading that the launch saved, and nothing else."""

import errno
import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from augurl.core import Plan
from augurl.families.connectivity import adapter
from augurl.io.synthetic import write_synthetic_case
from augurl.rl import case_features
from augurl.rl.case_features import case_problem_factory, prepare_case
from augurl.rl.case_settings import CaseTrainingSettings


def _settings(tmp_path, **extra):
    case = write_synthetic_case(tmp_path / "case", size=20, seed=17)
    values = dict(distance=10, probability=0.2, cutoff=0.01, budget=2, iterations=1, hours=1)
    # Without first gains, preparing the case scores the empty plan alone.
    values |= dict(feature_groups=("geometry",)) | extra
    return CaseTrainingSettings(case_folder=case, run_folder=tmp_path / "run", **values)


def _change_record(path, **changes):
    """Rewrite the record as the package would have saved it with these values."""
    record = json.loads(path.read_bytes()) | changes
    del record["sha256"]
    record["sha256"] = case_features._record_sha256(record)
    path.write_text(json.dumps(record), encoding="utf-8")


def _count_full_scores(monkeypatch):
    calls = []
    for name in ("pixel_terms", "block_terms", "connectivity"):
        native = getattr(adapter, name)

        def counted(*args, _native=native, **kwargs):
            calls.append(1)
            return _native(*args, **kwargs)

        monkeypatch.setattr(adapter, name, counted)
    return calls


@pytest.mark.parametrize("extra", [{}, {"patches": "block", "block_size": 4}, {"cutoff": 0}])
def test_later_builds_reuse_the_saved_reading(tmp_path, monkeypatch, extra):
    settings = _settings(tmp_path, **extra)
    calls = _count_full_scores(monkeypatch)
    factory, _ = prepare_case(settings)
    assert len(calls) == 1
    saved = json.loads((settings.run_folder / "empty_reading.json").read_bytes())
    assert saved["terms"] == (settings.cutoff > 0)
    assert (settings.run_folder / "empty_reading.npy").is_file() == (settings.cutoff > 0)
    with closing(factory()) as first, closing(factory()) as second:
        assert len(calls) == 1
        for name in ("values", "units", "domain_area", "route", "settings", "recipe", "error_bounds"):
            assert getattr(second.initial_score.indicators, name) == getattr(first.initial_score.indicators, name)
        plan = second.apply(Plan(), sorted(second.available_actions(Plan()))[0])
        updated = second.score(plan, previous=second.initial_score)
        full = second.score(plan, use_cache=False)
    assert updated.indicators.values == full.indicators.values
    assert updated.indicators.route == ("reference-local" if settings.cutoff else "reference")


@pytest.mark.parametrize("change", ["version", "recipe", "digest"])
def test_a_reading_of_another_version_recipe_or_landscape_is_not_used(tmp_path, monkeypatch, change):
    settings = _settings(tmp_path)
    prepare_case(settings)
    path = settings.run_folder / "empty_reading.json"
    if change == "version":
        monkeypatch.setattr(case_features, "__version__", "0.0.0")
    elif change == "recipe":
        settings = settings.model_copy(update={"distance": 11})
    else:
        _change_record(path, digest="0" * 64)
    calls = _count_full_scores(monkeypatch)
    with closing(case_problem_factory(settings, settings.run_folder)()):
        assert len(calls) == 1


def test_a_continuation_renews_a_reading_of_another_version(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    prepare_case(settings)
    path = settings.run_folder / "empty_reading.json"
    _change_record(path, version="0.0.0")
    calls = _count_full_scores(monkeypatch)
    prepare_case(settings, reuse_gains=True)
    assert len(calls) == 1
    assert json.loads(path.read_bytes())["version"] == case_features.__version__


def test_the_reading_is_saved_before_the_first_gains(tmp_path, monkeypatch):
    settings = _settings(tmp_path, feature_groups=("first_gain",), num_env_runners=2)
    seen = []

    def score_in_processes(factory, actions, count, work):
        seen.append((settings.run_folder / "empty_reading.json").is_file())
        return [1.0] * len(actions), 0.0

    monkeypatch.setattr(case_features, "_score_in_processes", score_in_processes)
    prepare_case(settings)
    assert seen == [True]


class _OtherUnits(adapter.ReferenceEvaluator):
    """A scorer derived from the Python scorer that changes what it returns."""

    def evaluate(self, state):
        reading = super().evaluate(state)
        scale = {"PC": 4, "EC": 2, "N": 4}
        return replace(reading, values={name: value / scale[name] for name, value in reading.values.items()})


def _derive_the_scorer(monkeypatch):
    native = case_features.build_case_producer
    monkeypatch.setattr(case_features, "build_case_producer", lambda settings: _OtherUnits(native(settings).recipe))


def test_a_scorer_derived_from_the_python_scorer_scores_for_itself(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    _derive_the_scorer(monkeypatch)
    calls = _count_full_scores(monkeypatch)
    factory, _ = prepare_case(settings)
    assert not (settings.run_folder / "empty_reading.json").exists()
    assert not (settings.run_folder / "empty_reading.npy").exists()
    with closing(case_problem_factory(settings, None)()) as alone, closing(factory()) as later:
        assert len(calls) == 3
        assert later.initial_score.indicators.values == alone.initial_score.indicators.values


def test_a_derived_scorer_does_not_take_the_python_scorers_reading(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    prepare_case(settings)
    _derive_the_scorer(monkeypatch)
    calls = _count_full_scores(monkeypatch)
    with closing(case_problem_factory(settings, settings.run_folder)()):
        assert len(calls) == 1


@pytest.mark.parametrize(
    "damage",
    [
        "terms of another reading",
        "no terms",
        "a record cut short",
        "a record that is no object",
        "a record changed by hand",
        "a record without its checksum",
    ],
)
def test_a_saved_reading_that_is_not_whole_is_not_used(tmp_path, monkeypatch, damage):
    settings = _settings(tmp_path)
    prepare_case(settings)
    path = settings.run_folder / "empty_reading.npy"
    record = settings.run_folder / "empty_reading.json"
    if damage == "terms of another reading":
        np.save(path, np.load(path)[:-1])
    elif damage == "no terms":
        path.unlink()
    elif damage == "a record cut short":
        record.write_bytes(record.read_bytes()[:40])
    elif damage == "a record that is no object":
        record.write_text("null", encoding="utf-8")
    else:
        saved = json.loads(record.read_bytes()) | {"values": {}, "error_bounds": {}}
        if damage == "a record without its checksum":
            del saved["sha256"]
        record.write_text(json.dumps(saved), encoding="utf-8")
    calls = _count_full_scores(monkeypatch)
    with closing(case_problem_factory(settings, settings.run_folder)()) as problem:
        assert len(calls) == 1
        plan = problem.apply(Plan(), sorted(problem.available_actions(Plan()))[0])
        updated = problem.score(plan, previous=problem.initial_score)
        full = problem.score(plan, use_cache=False)
    assert updated.indicators.values == full.indicators.values
    prepare_case(settings, reuse_gains=True)
    with closing(case_problem_factory(settings, settings.run_folder)()):
        assert len(calls) == 3


@pytest.mark.parametrize("refused_file", ["empty_reading.json", "empty_reading.npy"])
def test_a_reading_that_the_file_system_refuses_is_not_used(tmp_path, monkeypatch, refused_file):
    settings = _settings(tmp_path)
    prepare_case(settings)
    for name in ("stat", "open"):
        native = getattr(Path, name)

        def refused(path, *args, _native=native, **kwargs):
            if path.name == refused_file:
                raise OSError(errno.ESTALE, "Stale file handle")
            return _native(path, *args, **kwargs)

        monkeypatch.setattr(Path, name, refused)
    calls = _count_full_scores(monkeypatch)
    with closing(case_problem_factory(settings, settings.run_folder)()):
        assert len(calls) == 1


def test_the_checksum_follows_every_field_of_the_record(tmp_path):
    settings = _settings(tmp_path)
    prepare_case(settings)
    record = json.loads((settings.run_folder / "empty_reading.json").read_bytes())
    sealed = record.pop("sha256")
    assert case_features._record_sha256(record) == sealed
    for name in record:
        assert case_features._record_sha256(record | {name: [record[name]]}) != sealed, name


def test_a_record_rewritten_as_saved_is_used(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    prepare_case(settings)
    _change_record(settings.run_folder / "empty_reading.json")
    calls = _count_full_scores(monkeypatch)
    with closing(case_problem_factory(settings, settings.run_folder)()):
        assert len(calls) == 0


def test_an_interrupt_while_the_record_is_read_passes_through(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    prepare_case(settings)

    def interrupted(record):
        raise KeyboardInterrupt

    monkeypatch.setattr(case_features, "_record_sha256", interrupted)
    with pytest.raises(KeyboardInterrupt):
        case_problem_factory(settings, settings.run_folder)()


_LAYERS = {"habitat": np.eye(3), "resistance": np.zeros((3, 3)), "capacity": np.eye(3)}


@pytest.mark.parametrize(
    "change",
    [
        {"cell_size": 20.0},
        {"habitat": np.ones((3, 3))},
        {"resistance": np.ones((3, 3))},
        {"capacity": np.ones((3, 3))},
        {"resistance": np.zeros((1, 9))},
        {"resistance": np.zeros((3, 3), dtype=np.int64)},
    ],
    ids=["cell size", "habitat", "resistance", "capacity", "shape", "type"],
)
def test_the_digest_follows_all_that_a_score_reads(change):
    def digest(cell_size=10.0, **layers):
        return adapter._inputs_digest(SimpleNamespace(cell_size=cell_size, layers=_LAYERS | layers))

    assert digest(**change) != digest()
    assert digest(**change) == digest(**change)
