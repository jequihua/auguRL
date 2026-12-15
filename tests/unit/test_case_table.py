"""Import by explicit candidate ID and replay only the selected measurements."""

import hashlib
import json
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import shapefile
from ray import cloudpickle

from augurl.families.connectivity.features import RestorationFeatures
from augurl.io.synthetic import write_synthetic_case
from augurl.rl import case_features, case_judging
from augurl.rl.case_features import prepare_case
from augurl.rl.case_settings import CaseTrainingSettings
from augurl.rl.case_table import FeatureTable, _table_digest, read_table

_SPEC = {"file": "sites.csv", "columns": ["bridge", "soil"], "definition": "contacts_v1"}
_CSV = "unit_id,soil,bridge\n42,80,0.3\n7,60,0.1\n"
_ROWS = [[0.1, 60.0], [0.3, 80.0], [-4.0, 0.0], [0.0, 5.0]]


def _case(tmp_path, **options):
    folder = write_synthetic_case(tmp_path / "case", 5, 17)
    path = folder / "case_candidates.shp"
    with shapefile.Reader(str(path)) as source:
        shapes = source.shapes()
    with shapefile.Writer(str(path), shapeType=shapefile.POLYGON) as writer:
        writer.field("id", "N", decimal=0)
        writer.field("candidate_", "N", decimal=0)
        for i, (polygon, unit_id) in enumerate(zip(shapes, (7, 42, 0, 5), strict=True)):
            writer.shape(polygon)
            writer.record(i, unit_id)
    (folder / "sites.csv").write_text(_CSV + "5,5,+0e0\n0,0,-.4E+1\n", encoding="utf-8-sig")
    return CaseTrainingSettings(
        case_folder=folder,
        run_folder=tmp_path / "run",
        distance=10,
        budget=2,
        iterations=1,
        hours=1,
        feature_table=_SPEC,
        **options,
    )


def test_yaml_declaration_is_strict_ordered_and_frozen(tmp_path):
    path = tmp_path / "train.yaml"
    base = b"case_folder: case\nrun_folder: run\ndistance: 10\nbudget: 2\niterations: 1\nhours: 1\n"
    for extra in (b"", b"feature_table: null\n"):
        assert CaseTrainingSettings.from_yaml(path, content=base + extra).feature_table is None
    data = base + b"feature_table:\n  file: sites.csv\n  columns: [bridge, soil]\n  definition: contacts_v1\n"
    settings = CaseTrainingSettings.from_yaml(path, content=data)
    table = settings.feature_table
    assert table.columns == ("bridge", "soil")
    assert table.file == "sites.csv"
    assert table.definition == "contacts_v1"
    assert settings.model_dump(mode="json")["feature_table"] == _SPEC
    with pytest.raises(ValueError):
        table.file = "other.csv"
    for field in _SPEC:
        with pytest.raises(ValueError):
            FeatureTable.model_validate({k: v for k, v in _SPEC.items() if k != field})
    with pytest.raises(ValueError):
        FeatureTable.model_validate(dict(_SPEC, extra=True))
    for field, invalid in {
        "file": ["../x.csv", "/x.csv", "a/b.csv", "a\\b.csv", "https://x.csv", ".x.csv", "a.CSV", "a.csv\n", 9],
        "definition": ["", " ", " x", "x ", 2],
        "columns": [
            "x",
            [],
            {"x"},
            ["x", "X"],
            ["a-b"],
            ["id"],
            ["unit_id"],
            ["Candidate_"],
            ["action_mask"],
            ["unit_valid_mask"],
            ["selected"],
            ["FIRST_GAIN"],
            ["starting_fraction"],
            ["relative_cost"],
            ["plan_surroundings_extra"],
            ["Surroundings_more"],
            ["available"],
            ["x", 1],
        ],
    }.items():
        for value in invalid:
            with pytest.raises(ValueError):
                FeatureTable.model_validate({**_SPEC, field: value})


def test_explicit_id_field_and_local_regular_file(tmp_path, monkeypatch):
    folder = tmp_path / "case"
    folder.mkdir()
    settings = SimpleNamespace(case_folder=folder, feature_table=FeatureTable(**_SPEC))
    units = SimpleNamespace(ids=(7, 42), attributes={"id": (7.0, 42.0)})
    path = folder / "sites.csv"
    with pytest.raises(FileNotFoundError):
        read_table(settings, units)
    path.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        read_table(settings, units)
    path.rmdir()
    path.write_text(_CSV)
    assert read_table(settings, units) == _ROWS[:2]
    for fields in [{}, {"id": (42, 7)}, {"id": ("7", "42")}, {"id": (7.2, 42)}, {"candidate_": (0, 1), "id": (7, 42)}]:
        with pytest.raises(ValueError):
            read_table(settings, SimpleNamespace(ids=units.ids, attributes=fields))
    # Simulate the resolved destination of a link even on hosts without symlink privileges.
    outside = tmp_path / "other.csv"
    outside.write_text(_CSV)
    resolve = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda p, **kw: outside if p == path else resolve(p, **kw))
    with pytest.raises(ValueError, match="inside"):
        read_table(settings, units)


def test_csv_requires_exact_headers_rows_ids_and_finite_selected_values(tmp_path):
    settings = SimpleNamespace(case_folder=tmp_path, feature_table=FeatureTable(**_SPEC))
    units = SimpleNamespace(ids=(7, 42), attributes={"candidate_": (7, 42)})
    path = tmp_path / "sites.csv"
    path.write_text('note,unit_id,bridge,soil\n"old, site",7,1e-1,+60.\nunknown,42,0.3,8E1\n')
    assert read_table(settings, units) == _ROWS[:2]
    for header in [
        "id,soil,bridge",
        "unit_id,soil,Bridge",
        "unit_id,soil,soil",
        "unit_id,soil,bridge,SOIL",
        "unit_id,soil,bridge,unit_id",
        "unit_id,soil,bridge,",
        "unit_id,soil,bridge, x",
    ]:
        extra = ",0" if header.count(",") == 3 else ""
        path.write_text(f"{header}\n42,80,0.3{extra}\n7,60,0.1{extra}\n")
        with pytest.raises(ValueError):
            read_table(settings, units)
    last = ["", "7,60", "7,60,0.1,0", "42,60,0.1", "8,60,0.1", '7,60,"0.1', "7,60,0.1\n\n"]
    last += [f"{i},60,0.1" for i in ("", "07", "-7", "7.0", " 7", "+7", "٧")]
    last += [f"7,60,{v}" for v in ("", "nan", "-inf", "1e999", "0x1", "True", "1_0", " 0.1", "1,2")]
    for row in last:
        path.write_text("unit_id,soil,bridge\n42,80,0.3\n" + row, encoding="utf-8")
        with pytest.raises(ValueError):
            read_table(settings, units)


def test_invalid_csv_stops_before_singletons(tmp_path, monkeypatch):
    settings = _case(tmp_path)
    (settings.case_folder / "sites.csv").write_text(_CSV)
    monkeypatch.setattr(case_features, "_score_actions", lambda *args: pytest.fail("scored before CSV validation"))
    with pytest.raises(ValueError, match="unit IDs"):
        prepare_case(settings)
    assert not (settings.run_folder / "first_gains.json").exists()


@pytest.mark.parametrize("metric", ["starting_cost", "grid"])
@pytest.mark.parametrize("gains", [True, False])
def test_saved_table_survives_workers_and_source_changes(tmp_path, metric, gains):
    groups = ("attributes", "surroundings") + (("first_gain",) if gains else ())
    settings = _case(tmp_path, neighborhood_metric=metric, feature_groups=groups)
    factory, features = prepare_case(settings)
    path = settings.run_folder / "first_gains.json"
    original = path.read_bytes()
    record = json.loads(original)
    assert record["unit_ids"] == [7, 42, 0, 5]
    assert record["scores"] == (4 if gains else 0)
    assert (record["gains"] is not None) == gains
    assert record["feature_table"] == {"values": _ROWS, "sha256": features.table.sha256}
    source = settings.case_folder / "sites.csv"
    source.write_text(_CSV.replace("60", "62") + "5,5,0\n0,0,-4\n")
    _, reused = prepare_case(settings, reuse_gains=True)
    _, fresh = prepare_case(settings.model_copy(update={"run_folder": tmp_path / "fresh"}))
    assert fresh.table.rows[0, 1] == 62
    assert fresh.table.sha256 != features.table.sha256
    source.unlink()
    _, missing = prepare_case(settings, reuse_gains=True)
    assert path.read_bytes() == original
    with closing(factory()) as problem:
        initial = problem.initial_score
        after = problem.score(problem.apply(initial.plan, ("restore", 7)))
        native = RestorationFeatures(
            groups=groups, attributes=tuple(problem.units.attributes), neighborhood_metric=metric
        )
        if gains:
            native.supply_first_gains(problem, features.gains)
        expected = [native(problem, score) for score in (initial, after)]
        features(problem, initial)
        worker = cloudpickle.loads(cloudpickle.dumps(features))
        assert worker._problem is None
        for builder in [features, reused, missing, worker, deepcopy(features)]:
            array = builder.table.rows
            for score, (prefix, glob) in zip((initial, after), expected, strict=True):
                actual, actual_glob = builder(problem, score)
                np.testing.assert_array_equal(actual[:, :-2], prefix)
                np.testing.assert_array_equal(actual[:, -2:], _ROWS)
                np.testing.assert_array_equal(actual_glob, glob)
                assert builder.table.rows is array
                assert not np.shares_memory(array, actual)
                actual[:, -2:] = 0


def _independent_digest(settings, record):
    names = [
        "budget",
        "distance",
        "probability",
        "cutoff",
        "patches",
        "block_size",
        "min_patch_area",
        "producer",
        "producer_options",
        "feature_groups",
        "neighborhood_metric",
        "feature_table",
    ]
    if settings.producer == "graphab":
        names += ["graphab_link_set", "graphab_max_cost", "graphab_threshold"]
    saved_settings = json.loads(settings.model_dump_json())
    recipe = {key: saved_settings[key] for key in names}
    inputs = {key: record[key] for key in ("case_sha256", "unit_ids", "empty_objective", "gains", "gain_scale")}
    payload = ["unit-table-v1", recipe, inputs, record["feature_table"]["values"]]
    return hashlib.sha256(json.dumps(payload, allow_nan=False, sort_keys=True).encode("utf-8")).hexdigest()


def test_recipe_binds_graphab_options_only_for_a_graphab_producer(tmp_path):
    settings = _case(tmp_path)
    prepare_case(settings)
    record = json.loads((settings.run_folder / "first_gains.json").read_bytes())
    original = _independent_digest(settings, record)
    assert original == record["feature_table"]["sha256"]
    graphab = settings.model_copy(update={"producer": "graphab"})
    expected = _independent_digest(graphab, record)
    assert expected != original
    values = record["feature_table"]["values"]
    assert _table_digest(graphab, record, values) == expected
    for name, value in [("graphab_link_set", "complete"), ("graphab_max_cost", 20.0), ("graphab_threshold", "none")]:
        varied = graphab.model_copy(update={name: value})
        assert _table_digest(varied, record, values) == _independent_digest(varied, record)
        assert _table_digest(varied, record, values) != expected
        assert _table_digest(settings.model_copy(update={name: value}), record, values) == original
    for name, value in [("hours", 2), ("iterations", 3), ("java", "alternate"), ("graphab_jar", tmp_path / "x.jar")]:
        assert _table_digest(graphab.model_copy(update={name: value}), record, values) == expected


def _reuse(settings):
    _, builder = prepare_case(settings, reuse_gains=True)
    return builder.table.rows


def _judge(settings):
    with case_judging._policy_environment(settings, settings.run_folder) as (_, env):
        return env.reset()[0]["units"][:, -2:]


def _checked_run(settings, reader):
    _, features = prepare_case(settings)
    path = settings.run_folder / "first_gains.json"
    summary = {
        "iterations": 1,
        "feature_table_sha256": features.table.sha256,
        "scores_first_gains": features.table.scores,
        "scores_empty_plan": 1,
        "scores_best_policy": 0,
        "scores_total": features.table.scores + 1,
    }
    (settings.run_folder / "summary.json").write_text(json.dumps(summary))
    (settings.case_folder / "sites.csv").unlink()
    np.testing.assert_array_equal(reader(settings), _ROWS)
    return reader, settings, path


@pytest.fixture(params=[_reuse, _judge])
def checked_run(tmp_path, request):
    return _checked_run(_case(tmp_path), request.param)


@pytest.mark.parametrize(
    "field, value",
    [
        ("scores_first_gains", 3),
        ("scores_empty_plan", 0),
        ("scores_best_policy", False),
        ("scores_total", 4),
        ("scores_total", -1),
    ],
)
def test_reader_refuses_inconsistent_summary_counts(checked_run, field, value):
    reader, settings, _ = checked_run
    path = settings.run_folder / "summary.json"
    summary = json.loads(path.read_bytes())
    summary[field] = value
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="summary.json"):
        reader(settings)


@pytest.mark.parametrize(
    "change",
    [
        {"feature_table": dict(_SPEC, columns=["a", "soil"])},
        {"feature_table": dict(_SPEC, columns=["soil", "bridge"])},
        {"feature_table": dict(_SPEC, definition="v2")},
        {"feature_table": None},
        {"budget": 3},
        {"distance": 3},
    ],
)
def test_reader_refuses_changed_settings(checked_run, change):
    reader, settings, _ = checked_run
    changed = CaseTrainingSettings.model_validate(settings.model_dump() | change)
    with pytest.raises(ValueError, match="feature_table"):
        reader(changed)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"values": [[0.2, 60], *_ROWS[1:]]}, id="value"),
        pytest.param({"values": [[0.1], *_ROWS[1:]]}, id="width"),
        pytest.param({"values": _ROWS[:-1]}, id="height"),
        pytest.param({"values": [[float("inf"), 60], *_ROWS[1:]]}, id="nonfinite"),
        pytest.param({"values": [*_ROWS[:-1], [False, 5]]}, id="boolean"),
        pytest.param({"sha256": "1" * 64}, id="checksum"),
        pytest.param({"extra": 1}, id="extra"),
    ],
)
def test_reader_refuses_damaged_table(checked_run, change):
    reader, settings, path = checked_run
    record = json.loads(path.read_bytes())
    record["feature_table"].update(change)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        reader(settings)


@pytest.mark.parametrize("fault", ["identity", "gains", "ids", "scale", "metric", "omitted"])
def test_reader_refuses_damaged_record(checked_run, fault):
    reader, settings, path = checked_run
    record = json.loads(path.read_bytes())
    if fault == "identity":
        record["case_sha256"] = "0" * 64
    elif fault == "gains":
        record["gains"][0] += 1
    elif fault == "ids":
        record["unit_ids"].reverse()
    elif fault == "scale":
        record["gain_scale"] = "absolute"
    elif fault == "metric":
        record["neighborhood_metric"] = "grid"
    else:
        del record["feature_table"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        reader(settings)


@pytest.mark.parametrize(
    "field, value",
    [
        ("scores", -1),
        ("scores", False),
        ("scores", 4.0),
        ("scores", 3),
        ("scores", 5),
        ("processes", -1),
        ("processes", False),
        ("processes", 2.0),
        ("processes", 1),
        ("processes", 5),
        ("seconds", -0.5),
        ("seconds", True),
        ("seconds", "0"),
        ("seconds", float("inf")),
        ("seconds", float("nan")),
    ],
)
def test_reader_refuses_invalid_preparation_statistics(checked_run, field, value):
    reader, settings, path = checked_run
    record = json.loads(path.read_bytes())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=field):
        reader(settings)


@pytest.mark.parametrize("reader", [_reuse, _judge])
def test_no_singletons_require_zero_counts_and_time(tmp_path, reader):
    _, settings, path = _checked_run(_case(tmp_path, feature_groups=("geometry",)), reader)
    record = json.loads(path.read_bytes())
    for field in ("scores", "processes", "seconds"):
        path.write_text(json.dumps(record | {field: 2}))
        with pytest.raises(ValueError, match=field):
            reader(settings)


def test_reader_requires_complete_record(checked_run):
    reader, settings, path = checked_run
    path.write_bytes(b"{")
    with pytest.raises(json.JSONDecodeError):
        reader(settings)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        reader(settings)
