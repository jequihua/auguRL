"""A refused launch preserves the durable state of the original run."""

import json
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import yaml
from learner_algorithm import algorithm_with_learner
from ray.rllib.core.columns import Columns

from augurl import __version__
from augurl.__main__ import main
from augurl.io.synthetic import write_synthetic_case
from augurl.rl import case_features, case_judging, case_training, run_training
from augurl.rl.case_judging import _published_checkpoint
from augurl.rl.case_settings import CaseTrainingSettings


@pytest.fixture
def mock_session(monkeypatch):
    def save(path, **kwargs):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "saved").write_text("complete")
        return str(path)

    module = MagicMock()
    module.save_to_path.side_effect = save
    algorithm = algorithm_with_learner(module)
    algorithm.save_to_path.side_effect = save
    session = MagicMock()
    session.return_value.__enter__.return_value = algorithm
    monkeypatch.setattr(run_training, "training_session", session)
    monkeypatch.setattr(run_training, "library_versions", lambda: {})
    monkeypatch.setattr(
        run_training,
        "iteration_record",
        lambda result, iteration, seconds: {
            "iteration": iteration,
            "seconds": seconds,
            "episodes": 4 * iteration,
            "dropped_episodes": 0,
            "rllib_worker_answers_dropped_lifetime": 0,
            "undelivered_episodes_iteration": 0,
        },
    )
    return algorithm


@pytest.fixture
def completed(tmp_path, monkeypatch, request, mock_session):
    settings = CaseTrainingSettings(
        case_folder=tmp_path / "case",
        run_folder=tmp_path / "run",
        budget=2,
        distance=6,
        iterations=1,
        hours=1,
        seed=2**32 - 1,
        **getattr(request, "param", {}),
    )

    def prepare(settings, *, reuse_gains):
        gains = settings.run_folder / "first_gains.json"
        if reuse_gains:
            assert gains.read_bytes() == b"{}"
        else:
            gains.write_bytes(b"{}")
        return lambda: None, None

    monkeypatch.setattr(case_training, "prepare_case", prepare)
    algorithm = mock_session
    summary = case_training.train_case(settings)
    return settings, summary, algorithm


@pytest.fixture
def table_settings(tmp_path):
    folder = write_synthetic_case(tmp_path / "case", 5, 42)
    (folder / "sites.csv").write_text("unit_id,a,b\n2,3,7\n1,2,6\n3,4,8\n0,1,5\n")
    return CaseTrainingSettings(
        case_folder=folder,
        run_folder=tmp_path / "run",
        budget=2,
        distance=6,
        iterations=1,
        hours=1,
        feature_table={"file": "sites.csv", "columns": ["b", "a"], "definition": "sites_v1"},
    )


def _judge(settings):
    return case_judging.judge_case(settings.run_folder, draws=0, random_plans=0, use_graphab=False)


@pytest.mark.parametrize("algorithm", ["ppo", "impala"])
def test_training_best_continuation_and_judging_read_original_rows(
    table_settings, mock_session, monkeypatch, algorithm
):
    settings = table_settings.model_copy(update={"algorithm": algorithm, "best_policy_every": 1})
    folder = settings.run_folder
    policy = MagicMock()
    policy.forward_inference.return_value = {Columns.ACTION_DIST_INPUTS: torch.arange(4)[None]}
    monkeypatch.setattr(case_judging, "_load_policy", lambda path: policy)
    source = settings.case_folder / "sites.csv"
    expected = [[5, 1], [6, 2], [7, 3], [8, 4]]

    def check_at_start(*args, **kwargs):
        digest = json.loads((folder / "first_gains.json").read_bytes())["feature_table"]["sha256"]
        assert json.loads((folder / "summary.json").read_bytes())["feature_table_sha256"] == digest
        if source.exists():
            source.unlink()
        return mock_session

    run_training.training_session.return_value.__enter__.side_effect = check_at_start
    first = case_training.train_case(settings)
    assert first["scores_first_gains"] == 4
    assert first["scores_best_policy"] == 1
    assert first["best"]["iteration"] == 1
    resumed = case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    assert resumed["scores_first_gains"] == 4
    assert resumed["scores_best_policy"] == 2
    assert resumed["feature_table_sha256"] == first["feature_table_sha256"]
    assert mock_session.train.call_count == 2
    for call in run_training.training_session.call_args_list:
        config = call.args[0].env_config
        with closing(config["problem_factory"]()) as problem:
            rows, _ = config["feature_function"](problem, problem.initial_score)
            np.testing.assert_array_equal(rows[:, -2:], expected)
    assert _judge(settings)["plans"][0]["polygons"] == [3, 2]
    assert policy.forward_inference.call_count == 6
    for call in policy.forward_inference.call_args_list:
        np.testing.assert_array_equal(call.args[0][Columns.OBS]["units"][0, :, -2:], expected)


@pytest.mark.parametrize("published", [False, True])
@pytest.mark.parametrize("workers, first", [(0, 4), (2, 4), (0, 0)])
def test_retry_either_side_of_atomic_gains_write(table_settings, mock_session, monkeypatch, published, workers, first):
    settings = table_settings.model_copy(update={"num_env_runners": workers})
    if not first:
        settings = settings.model_copy(update={"feature_groups": ()})
    folder = settings.run_folder
    write = case_features.write_json

    def score(factory, actions, processes, work):
        assert processes == 2
        return [1.0] * len(actions), 0.0

    monkeypatch.setattr("augurl.io.config.available_processors", lambda: 3)
    monkeypatch.setattr(case_features, "_score_in_processes", score)

    def interrupt(path, data):
        if path.name != "first_gains.json":
            return write(path, data)
        if published:
            write(path, data)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(case_features, "write_json", interrupt)
        with pytest.raises(KeyboardInterrupt):
            case_training.train_case(settings)
    assert (folder / "first_gains.json").exists() is published
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["iterations"] == 0
    assert "feature_table_sha256" not in summary
    assert summary["scores_first_gains"] == 0
    assert summary["scores_empty_plan"] == 0
    assert summary["scores_total"] == 0
    mock_session.train.assert_not_called()
    source = settings.case_folder / "sites.csv"
    if published:
        source.unlink()
        path = folder / "first_gains.json"
        original = path.read_bytes()
        path.write_text(json.dumps(json.loads(original) | {"processes": -1}))
        with pytest.raises(ValueError, match="processes"):
            case_training.train_case(settings, continue_run=True)
        refused = json.loads((folder / "summary.json").read_bytes())
        assert "feature_table_sha256" not in refused
        assert refused["scores_total"] == 0
        run_training.training_session.assert_not_called()
        path.write_bytes(original)
        _, features = case_features.prepare_case(settings, reuse_gains=True)
        assert features.table.sha256 == json.loads(original)["feature_table"]["sha256"]
        assert "feature_table_sha256" not in json.loads((folder / "summary.json").read_bytes())
        run_training.training_session.side_effect = RuntimeError("stopped after binding")
        with pytest.raises(RuntimeError, match="stopped after binding"):
            case_training.train_case(settings, continue_run=True)
        rebound = json.loads((folder / "summary.json").read_bytes())
        assert rebound["iterations"] == 0
        assert rebound["feature_table_sha256"] == features.table.sha256
        assert rebound["scores_first_gains"] == first
        assert rebound["scores_empty_plan"] == 2 + workers
        assert rebound["scores_total"] == first + 2 + workers
        run_training.training_session.side_effect = None
    else:
        source.write_text(source.read_text().replace("0,1,5", "0,1,9"))
    resumed = case_training.train_case(settings, continue_run=True)
    record = json.loads((folder / "first_gains.json").read_bytes())
    assert record["processes"] == workers
    assert record["feature_table"]["values"][0] == [5 if published else 9, 1]
    assert resumed["feature_table_sha256"] == record["feature_table"]["sha256"]
    assert resumed["scores_first_gains"] == first
    assert resumed["scores_empty_plan"] == (3 if published else 1) + workers
    assert resumed["scores_total"] == first + (3 if published else 1) + workers
    mock_session.train.assert_called_once()


@pytest.mark.parametrize("first", [4, 0])
@pytest.mark.parametrize("bound", [False, True])
def test_retry_either_side_of_summary_binding(table_settings, mock_session, monkeypatch, first, bound):
    settings = table_settings if first else table_settings.model_copy(update={"feature_groups": ()})
    path = settings.run_folder / "summary.json"
    write = run_training.write_json

    def interrupt(target, data):
        # A hard stop also prevents the launch's final write from repairing the summary.
        if target == path and "feature_table_sha256" in data:
            if bound and data["status"] == "training":
                write(target, data)
            raise KeyboardInterrupt
        write(target, data)

    with monkeypatch.context() as patch:
        patch.setattr(run_training, "write_json", interrupt)
        with pytest.raises(KeyboardInterrupt):
            case_training.train_case(settings)
    run_training.training_session.assert_not_called()
    before = path.read_bytes()
    summary = json.loads(before)
    assert summary["iterations"] == 0
    assert ("feature_table_sha256" in summary) is bound
    assert summary["scores_first_gains"] == (first if bound else 0)
    assert summary["scores_empty_plan"] == int(bound)
    assert summary["scores_total"] == (first + 1 if bound else 0)
    (settings.case_folder / "sites.csv").unlink()
    _, features = case_features.prepare_case(settings, reuse_gains=True)
    assert path.read_bytes() == before
    resumed = case_training.train_case(settings, continue_run=True)
    assert resumed["feature_table_sha256"] == features.table.sha256
    assert resumed["scores_first_gains"] == first
    assert resumed["scores_empty_plan"] == 2
    assert resumed["scores_best_policy"] == 0
    assert resumed["scores_total"] == first + 2
    mock_session.train.assert_called_once()


@pytest.mark.parametrize("first", [4, 0])
@pytest.mark.parametrize(
    "missing", ["feature_table_sha256", "scores_first_gains", "scores_empty_plan", "scores_best_policy", "scores_total"]
)
def test_bound_zero_iteration_table_needs_complete_summary(table_settings, mock_session, first, missing):
    settings = table_settings if first else table_settings.model_copy(update={"feature_groups": ()})
    run_training.training_session.side_effect = RuntimeError("stopped after binding")
    with pytest.raises(RuntimeError, match="stopped after binding"):
        case_training.train_case(settings)
    run_training.training_session.side_effect = None
    path = settings.run_folder / "summary.json"
    summary = json.loads(path.read_bytes())
    assert summary["iterations"] == 0
    assert summary["scores_first_gains"] == first
    assert summary["scores_empty_plan"] == 1
    assert summary["scores_best_policy"] == 0
    assert summary["scores_total"] == first + 1
    (settings.case_folder / "sites.csv").unlink()
    _, features = case_features.prepare_case(settings, reuse_gains=True)
    assert features.table.sha256 == summary["feature_table_sha256"]

    del summary[missing]
    path.write_text(json.dumps(summary))
    damaged = path.read_bytes()
    with pytest.raises(ValueError, match=missing):
        case_features.prepare_case(settings, reuse_gains=True)
    with pytest.raises(ValueError, match=missing):
        case_training.train_case(settings, continue_run=True)
    assert path.read_bytes() == damaged
    run_training.training_session.assert_called_once()
    mock_session.train.assert_not_called()


def test_bound_zero_iteration_run_cannot_reimport(table_settings, mock_session):
    settings = table_settings
    run_training.training_session.side_effect = RuntimeError("stopped after preparation")
    with pytest.raises(RuntimeError, match="stopped"):
        case_training.train_case(settings)
    path = settings.run_folder / "summary.json"
    before = path.read_bytes()
    assert json.loads(before)["iterations"] == 0
    assert "feature_table_sha256" in json.loads(before)
    (settings.run_folder / "first_gains.json").unlink()
    with pytest.raises(ValueError, match="first_gains.json is missing"):
        case_training.train_case(settings, continue_run=True)
    assert path.read_bytes() == before
    mock_session.train.assert_not_called()


def test_reuse_cannot_treat_a_run_with_a_lost_summary_as_standalone_preparation(table_settings, mock_session):
    case_training.train_case(table_settings)
    (table_settings.run_folder / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="summary.json"):
        case_features.prepare_case(table_settings, reuse_gains=True)


@pytest.mark.parametrize("fault", ["missing", "wrong", "swapped"])
def test_both_policy_readers_require_original_binding(table_settings, mock_session, monkeypatch, fault):
    settings = table_settings
    folder = settings.run_folder
    summary = case_training.train_case(settings)
    if fault == "swapped":
        source = settings.case_folder / "sites.csv"
        source.write_text(source.read_text().replace("0,1,5", "0,1,9"))
        other = settings.model_copy(update={"run_folder": folder.parent / "other"})
        case_features.prepare_case(other)
        (folder / "first_gains.json").write_bytes((other.run_folder / "first_gains.json").read_bytes())
    else:
        if fault == "missing":
            del summary["feature_table_sha256"]
        else:
            summary["feature_table_sha256"] = "0" * 64
        (folder / "summary.json").write_text(json.dumps(summary))
    policy = MagicMock()
    monkeypatch.setattr(case_judging, "_load_policy", lambda path: policy)
    with pytest.raises(ValueError, match="feature_table_sha256"):
        _judge(settings)
    policy.forward_inference.assert_not_called()
    with pytest.raises(ValueError, match="feature_table_sha256"):
        case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    after = json.loads((folder / "summary.json").read_bytes())
    assert after.get("feature_table_sha256") == summary.get("feature_table_sha256")
    assert after["iterations"] == 1
    run_training.training_session.assert_called_once()
    mock_session.train.assert_called_once()


def test_continuation_checks_table_declaration_before_launch(table_settings, mock_session):
    settings = table_settings
    case_training.train_case(settings)
    path = settings.run_folder / "summary.json"
    original = path.read_bytes()
    for change in (None, {"file": "other.csv"}, {"columns": ("a", "b")}, {"definition": "sites_v2"}):
        table = settings.feature_table.model_copy(update=change) if change else None
        changed = settings.model_copy(update={"iterations": 2, "feature_table": table})
        with pytest.raises(ValueError, match="cannot change feature_table"):
            case_training.train_case(changed, continue_run=True)
        assert path.read_bytes() == original
    mock_session.train.assert_called_once()


@pytest.mark.parametrize("fault", ["sha256", "processes"])
def test_preparation_binds_its_own_digest_even_if_file_replaced(table_settings, mock_session, monkeypatch, fault):
    settings = table_settings
    prepare = case_features.prepare_case
    returned = []

    def change_file(current, **options):
        factory, features = prepare(current, **options)
        returned.append(features.table.sha256)
        path = current.run_folder / "first_gains.json"
        data = json.loads(path.read_bytes())
        if fault == "sha256":
            data["feature_table"]["sha256"] = "0" * 64
        else:
            data["processes"] = -1
        path.write_text(json.dumps(data))
        return factory, features

    monkeypatch.setattr(case_training, "prepare_case", change_file)
    summary = case_training.train_case(settings)
    assert summary["feature_table_sha256"] == returned[0]
    assert summary["feature_table_sha256"] != "0" * 64
    assert summary["scores_empty_plan"] == 1
    assert summary["scores_total"] == 5


def test_old_settings_without_table_continue_without_new_data_keys(completed):
    settings, _, _ = completed
    path = settings.run_folder / "settings.json"
    data = json.loads(path.read_bytes())
    del data["feature_table"]
    path.write_text(json.dumps(data))
    summary = case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    assert "feature_table_sha256" not in summary
    assert "feature_table" not in json.loads((settings.run_folder / "first_gains.json").read_bytes())


@pytest.fixture
def refused_without_gains(completed):
    settings, _, algorithm = completed
    folder = settings.run_folder
    (folder / "first_gains.json").unlink()
    summary_path = folder / "summary.json"
    before = summary_path.read_bytes()
    with pytest.raises(ValueError) as error:
        case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    return error.value, before, summary_path, algorithm


def test_continuation_requires_saved_first_gains(refused_without_gains):
    error, _, _, _ = refused_without_gains
    assert str(error) == "cannot continue: first_gains.json is missing from the run folder"


def test_missing_first_gains_preserves_summary(refused_without_gains):
    _, before, summary_path, _ = refused_without_gains
    assert summary_path.read_bytes() == before


def test_missing_first_gains_prevents_training(refused_without_gains):
    _, _, _, algorithm = refused_without_gains
    algorithm.train.assert_called_once()


@pytest.fixture
def failed_preparation(tmp_path, monkeypatch):
    settings = CaseTrainingSettings(
        case_folder=tmp_path / "case", run_folder=tmp_path / "run", budget=2, distance=6, iterations=1, hours=1
    )

    def prepare(current, *, reuse_gains):
        if not reuse_gains:
            (current.run_folder / "first_gains.json").write_bytes(b"{}")
        return lambda: None, None

    prepare_case = MagicMock(wraps=prepare, side_effect=FileNotFoundError("missing case input"))
    monkeypatch.setattr(case_training, "prepare_case", prepare_case)
    monkeypatch.setattr(run_training, "library_versions", lambda: {})
    session = MagicMock()
    session.return_value.__enter__.return_value = algorithm_with_learner()
    monkeypatch.setattr(run_training, "training_session", session)
    monkeypatch.setattr(
        run_training,
        "iteration_record",
        lambda result, iteration, seconds: {
            "iteration": iteration,
            "episodes": iteration,
            "dropped_episodes": 0,
            "rllib_worker_answers_dropped_lifetime": 0,
            "undelivered_episodes_iteration": 0,
        },
    )
    with pytest.raises(FileNotFoundError, match="missing case input"):
        case_training.train_case(settings)
    assert json.loads((settings.run_folder / "summary.json").read_bytes())["iterations"] == 0
    assert not (settings.run_folder / "first_gains.json").exists()
    prepare_case.reset_mock(side_effect=True)
    return settings, prepare_case


@pytest.mark.parametrize("missing_counts", [False, True])
def test_retry_prepares_case_and_finishes_first_iteration(failed_preparation, missing_counts):
    settings, prepare_case = failed_preparation
    if missing_counts:
        path = settings.run_folder / "summary.json"
        summary = json.loads(path.read_bytes())
        for key in ("scores_first_gains", "scores_best_policy", "scores_empty_plan", "scores_total"):
            del summary[key]
        path.write_text(json.dumps(summary))

    resumed = case_training.train_case(settings, continue_run=True)
    prepare_case.assert_called_once_with(settings, reuse_gains=False)
    assert resumed["iterations"] == 1
    assert [launch["status"] for launch in resumed["launches"]] == ["failed", "finished"]


def test_continuation_after_retry_reuses_saved_gains(failed_preparation):
    settings, prepare_case = failed_preparation
    case_training.train_case(settings, continue_run=True)
    prepare_case.reset_mock()
    extended = settings.model_copy(update={"iterations": 2})
    resumed = case_training.train_case(extended, continue_run=True)
    prepare_case.assert_called_once_with(extended, reuse_gains=True)
    assert resumed["iterations"] == 2


@pytest.mark.parametrize(
    "changes, options, error_type, message",
    [
        ({}, {}, FileExistsError, "run_folder must be new or empty: {folder}"),
        ({"budget": 3}, {"continue_run": True}, ValueError, "cannot change budget when continuing a run"),
    ],
)
def test_refused_retry_preserves_failed_summary(failed_preparation, changes, options, error_type, message):
    settings, _ = failed_preparation
    path = settings.run_folder / "summary.json"
    before = path.read_bytes()
    with pytest.raises(error_type) as error:
        case_training.train_case(settings.model_copy(update=changes), **options)
    assert str(error.value) == message.format(folder=settings.run_folder)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "resume, changes, exception, field",
    [
        (False, {}, FileExistsError, "run_folder"),
        (True, {"lr": 0.001}, ValueError, "lr"),
    ],
)
def test_refused_launch_leaves_original_run_intact(completed, resume, changes, exception, field):
    settings, _, algorithm = completed
    folder = settings.run_folder
    names = {path.name for path in folder.iterdir()}
    originals = {name: (folder / name).read_bytes() for name in ("summary.json", "settings.json")}
    with pytest.raises(exception, match=field):
        case_training.train_case(settings.model_copy(update=changes), continue_run=resume)
    assert {path.name for path in folder.iterdir()} == names
    for name, content in originals.items():
        assert (folder / name).read_bytes() == content
    assert algorithm.train.call_count == 1


@pytest.mark.parametrize(
    "completed, changes, field",
    [
        ({}, {"patches": "block", "block_size": 3}, "patches"),
        ({"patches": "block", "block_size": 3}, {"block_size": 5}, "block_size"),
        ({"patches": "block", "block_size": 3}, {"min_patch_area": 0.025}, "min_patch_area"),
        ({}, {"graphab_link_set": "complete"}, "graphab_link_set"),
        ({}, {"graphab_max_cost": "none"}, "graphab_max_cost"),
        ({}, {"graphab_threshold": 6.0}, "graphab_threshold"),
    ],
    indirect=["completed"],
)
def test_continuation_refuses_changed_recipe_settings(completed, changes, field):
    settings, _, algorithm = completed
    with pytest.raises(ValueError) as error:
        case_training.train_case(settings.model_copy(update=changes), continue_run=True)
    assert str(error.value) == f"cannot change {field} when continuing a run"
    assert algorithm.train.call_count == 1


@pytest.mark.parametrize(
    "completed, link_set, max_cost, threshold",
    [
        ({}, "planar", 300.0, "distance"),
        (
            dict(graphab_link_set="complete", graphab_max_cost="none", graphab_threshold="none"),
            "complete",
            "none",
            "none",
        ),
        (dict(graphab_max_cost=12, graphab_threshold=2.5), "planar", 12.0, 2.5),
    ],
    indirect=["completed"],
)
def test_run_persists_graphab_settings(completed, link_set, max_cost, threshold):
    settings, _, _ = completed
    saved = json.loads((settings.run_folder / "settings.json").read_bytes())
    assert saved["graphab_link_set"] == link_set
    assert saved["graphab_max_cost"] == max_cost
    assert type(saved["graphab_max_cost"]) is type(max_cost)
    assert saved["graphab_threshold"] == threshold


@pytest.mark.parametrize("completed", [dict(graphab_jar="first.jar", java="first-java")], indirect=True)
def test_continuation_can_change_tools_and_records_them_in_the_launch(completed, tmp_path):
    settings, _, algorithm = completed
    path = settings.run_folder / "settings.json"
    original = path.read_bytes()
    updated = settings.model_copy(
        update={"iterations": 2, "graphab_jar": tmp_path / "second.jar", "java": "second-java"}
    )
    summary = case_training.train_case(updated, continue_run=True)
    assert algorithm.train.call_count == 2
    assert path.read_bytes() == original
    first, second = summary["launches"]
    assert first["settings"]["graphab_jar"] == str(Path("first.jar").resolve())
    assert first["settings"]["java"] == "first-java"
    assert second["settings"]["graphab_jar"] == str(tmp_path / "second.jar")
    assert second["settings"]["java"] == "second-java"


@pytest.mark.parametrize(
    "completed, other",
    [
        ({"neighborhood_metric": "grid"}, "starting_cost"),
        ({"neighborhood_metric": "starting_cost"}, "grid"),
        ({}, "grid"),
    ],
    indirect=["completed"],
    ids=["grid", "cost", "legacy"],
)
def test_continuation_keeps_neighborhood_metric(completed, other):
    settings, _, algorithm = completed
    path = settings.run_folder / "settings.json"
    saved = json.loads(path.read_bytes())
    assert saved["neighborhood_metric"] == settings.neighborhood_metric
    if "neighborhood_metric" not in settings.model_fields_set:
        del saved["neighborhood_metric"]
        path.write_text(json.dumps(saved), encoding="utf-8")
    updated = settings.model_copy(update={"iterations": 2})
    with pytest.raises(ValueError) as error:
        case_training.train_case(updated.model_copy(update={"neighborhood_metric": other}), continue_run=True)
    assert str(error.value) == "cannot change neighborhood_metric when continuing a run"
    algorithm.train.assert_called_once()
    resumed = case_training.train_case(updated, continue_run=True)
    assert resumed["iterations"] == 2
    assert algorithm.train.call_count == 2


@pytest.mark.parametrize("completed", [{"gamma": 0.9}], indirect=True)
def test_continuation_refuses_a_changed_discount(completed):
    settings, _, algorithm = completed
    saved = json.loads((settings.run_folder / "settings.json").read_bytes())
    assert saved["gamma"] == 0.9
    with pytest.raises(ValueError) as error:
        case_training.train_case(settings.model_copy(update={"gamma": 1.0}), continue_run=True)
    assert str(error.value) == "cannot change gamma when continuing a run"
    algorithm.train.assert_called_once()


@pytest.mark.parametrize(
    "completed, other_algorithm",
    [({"algorithm": "impala"}, "ppo"), ({}, "impala")],
    indirect=["completed"],
    ids=["impala", "legacy"],
)
def test_continuation_keeps_original_algorithm(completed, other_algorithm):
    settings, _, _ = completed
    if "algorithm" not in settings.model_fields_set:
        path = settings.run_folder / "settings.json"
        saved = json.loads(path.read_bytes())
        del saved["algorithm"]
        path.write_text(json.dumps(saved), encoding="utf-8")
    updated = settings.model_copy(update={"iterations": 2})
    with pytest.raises(ValueError) as error:
        case_training.train_case(updated.model_copy(update={"algorithm": other_algorithm}), continue_run=True)
    assert str(error.value) == "cannot change algorithm when continuing a run"
    resumed = case_training.train_case(updated, continue_run=True)
    assert resumed["iterations"] == 2


@pytest.mark.parametrize("completed", [{"algorithm_options": {"clip_param": 0.2, "kl_coeff": 0.3}}], indirect=True)
def test_continuation_accepts_reordered_algorithm_options(completed):
    settings, _, _ = completed
    updated = settings.model_copy(update={"iterations": 2, "algorithm_options": {"kl_coeff": 0.3, "clip_param": 0.2}})
    resumed = case_training.train_case(updated, continue_run=True)
    assert resumed["iterations"] == 2


@pytest.mark.parametrize("completed", [{"algorithm_options": {"clip_param": 0.2, "kl_coeff": 0.3}}], indirect=True)
@pytest.mark.parametrize("options", [{"clip_param": 0.3, "kl_coeff": 0.3}, {}])
def test_continuation_refuses_changed_algorithm_options(completed, options):
    settings, _, _ = completed
    with pytest.raises(ValueError) as error:
        case_training.train_case(settings.model_copy(update={"algorithm_options": options}), continue_run=True)
    assert str(error.value) == "cannot change algorithm_options when continuing a run"


@pytest.fixture
def run_saved_without_algorithm_options(completed):
    settings, _, _ = completed
    path = settings.run_folder / "settings.json"
    path.write_text(settings.model_dump_json(exclude={"algorithm_options"}), encoding="utf-8")
    return settings


def test_continuation_without_saved_algorithm_options_uses_default(run_saved_without_algorithm_options):
    settings = run_saved_without_algorithm_options.model_copy(update={"iterations": 2})
    resumed = case_training.train_case(settings, continue_run=True)
    assert resumed["iterations"] == 2


def test_continuation_without_saved_algorithm_options_refuses_new_option(run_saved_without_algorithm_options):
    settings = run_saved_without_algorithm_options.model_copy(update={"algorithm_options": {"clip_param": 0.2}})
    with pytest.raises(ValueError) as error:
        case_training.train_case(settings, continue_run=True)
    assert str(error.value) == "cannot change algorithm_options when continuing a run"


def test_run_saved_before_discount_setting_continues(completed):
    settings, _, algorithm = completed
    path = settings.run_folder / "settings.json"
    path.write_text(settings.model_dump_json(exclude={"gamma"}))
    resumed = case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    assert run_training.training_session.call_args.args[0].gamma == 1.0
    assert resumed["iterations"] == 2
    assert algorithm.train.call_count == 2


def test_run_saved_before_patch_and_link_settings_continues(completed):
    settings, _, algorithm = completed
    path = settings.run_folder / "settings.json"
    path.write_text(
        settings.model_dump_json(
            exclude={"patches", "block_size", "graphab_link_set", "graphab_max_cost", "graphab_threshold"}
        )
    )
    resumed = case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    assert resumed["iterations"] == 2
    assert resumed["status"] == "finished"
    assert algorithm.train.call_count == 2


def test_partial_iteration_is_ignored_on_continuation(completed):
    settings, summary, algorithm = completed
    folder = settings.run_folder
    summary["status"] = "training"
    summary["launches"][-1]["status"] = "training"
    summary["in_progress_iteration"] = 2
    (folder / "summary.json").write_text(json.dumps(summary))
    (folder / "s/1-2").mkdir()
    orphan = folder / "checkpoints/iteration_0002"
    orphan.mkdir()
    original = (folder / "iterations/0001.json").read_bytes()

    resumed = case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    algorithm.restore_from_path.assert_called_once_with((folder / summary["state_checkpoint"]).as_posix())
    assert resumed["iterations"] == 2
    assert resumed["launches"][0]["lost_iteration"] == 2
    assert resumed["launches"][0]["status"] == "interrupted"
    assert resumed["launches"][1]["status"] == "finished"
    assert resumed["checkpoint"] != orphan.relative_to(folder).as_posix()
    with pytest.raises(ValueError, match="^checkpoint differs from the policy saved for that iteration$"):
        _published_checkpoint(folder, orphan)
    assert _published_checkpoint(folder, None) == folder / resumed["checkpoint"]
    assert (folder / resumed["state_checkpoint"] / "saved").is_file()
    assert (folder / "iterations/0001.json").read_bytes() == original
    assert json.loads((folder / "iterations/0002.json").read_bytes())["launch"] == 2


def test_continuation_reconstructs_missing_counts_from_committed_records(completed, monkeypatch):
    settings, _, _ = completed
    folder = settings.run_folder
    summary = case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    (folder / "settings.json").write_text(settings.model_dump_json(exclude={"best_policy_every"}))
    for key in ("scores_first_gains", "scores_best_policy", "scores_total"):
        summary.pop(key)
    summary["scores_empty_plan"] = 30  # Recovery can use only committed records.
    (folder / "summary.json").write_text(json.dumps(summary))

    # Only the second of the two committed records contains a count.
    records = folder / "iterations"
    first = json.loads((records / "0001.json").read_bytes())
    assert "scores" not in first
    first.pop("scores_empty_plan")
    (records / "0001.json").write_text(json.dumps(first))
    second = json.loads((records / "0002.json").read_bytes())
    (records / "0002.json").write_text(json.dumps(dict(second, scores=7, scores_empty_plan=2)))
    (records / "0003.json").write_text(
        json.dumps({"scores": 90, "scores_empty_plan": 10, "preferred_plan": {"objective": 0.9}})
    )
    make_record = run_training.iteration_record
    monkeypatch.setattr(run_training, "iteration_record", lambda *args: dict(make_record(*args), scores=4))

    resumed = case_training.train_case(settings.model_copy(update={"iterations": 3}), continue_run=True)
    assert resumed["iterations"] == 3
    assert resumed["scores_first_gains"] == 0
    assert resumed["scores_best_policy"] == 0
    assert resumed["scores_empty_plan"] == 3
    assert resumed["scores_total"] == 14
    assert "best" not in resumed
    third = json.loads((records / "0003.json").read_bytes())
    assert third["scores"] == 4
    assert "preferred_plan" not in third


def test_continuation_preserves_total_saved_before_empty_plan_counts(completed, monkeypatch):
    settings, summary, _ = completed
    folder = settings.run_folder
    # The fixture has no counted first gains or preferred plan, only these sampled steps.
    record_path = folder / summary["last_record"]
    row = json.loads(record_path.read_bytes())
    row.pop("scores_empty_plan")
    record_path.write_text(json.dumps(dict(row, scores=6)))
    summary.pop("scores_empty_plan")
    summary["scores_total"] = 6
    (folder / "summary.json").write_text(json.dumps(summary))

    make_record = run_training.iteration_record
    monkeypatch.setattr(
        run_training, "iteration_record", lambda *args: dict(make_record(*args), scores=3, scores_empty_plan=1)
    )
    resumed = case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    assert resumed["scores_empty_plan"] == 2
    assert resumed["scores_total"] == 11


def test_best_survives_lower_and_tied_scores_and_a_launch_with_scoring_off(completed, monkeypatch):
    settings, _, _ = completed
    folder = settings.run_folder
    values = iter((0.2, 0.8, 0.4, 0.8))

    def score_preferred(path):
        objective = next(values)
        return {"polygons": [1, 2], "objective": objective, "PC": objective}, False

    monkeypatch.setattr(case_training, "preferred_plan_scorer", lambda settings: nullcontext(score_preferred))

    def resume(iterations, every):
        return case_training.train_case(
            settings.model_copy(update={"iterations": iterations, "best_policy_every": every}), continue_run=True
        )

    first = resume(2, 1)
    assert first["best"] == {"iteration": 2, "checkpoint": "checkpoints/iteration_0002", "objective": 0.2}
    later = resume(5, 1)
    assert later["best"] == {"iteration": 3, "checkpoint": "checkpoints/iteration_0003", "objective": 0.8}
    final = resume(6, None)
    assert final["best"] == later["best"]
    assert final["scores_best_policy"] == 4
    assert final["scores_empty_plan"] == 4
    assert final["scores_total"] == 8
    assert "preferred_plan" not in json.loads((folder / "iterations/0006.json").read_bytes())
    launches = [launch["settings"] for launch in final["launches"]]
    assert "best_policy_every" not in launches[0]
    assert launches[1]["best_policy_every"] == 1
    assert launches[2]["best_policy_every"] == 1
    assert "best_policy_every" not in launches[3]


@pytest.mark.parametrize("source", ["model", "yaml"])
def test_continuation_adds_workers_at_maximum_run_seed(completed, source, tmp_path, monkeypatch):
    monkeypatch.setattr("augurl.io.config.available_processors", lambda: 2)
    settings, _, algorithm = completed
    updated = CaseTrainingSettings(**dict(settings.model_dump(), iterations=2, num_env_runners=1))
    if source == "yaml":
        path = tmp_path / "continue.yaml"
        path.write_text(yaml.safe_dump(updated.model_dump(mode="json")), encoding="utf-8")
        updated = path
    summary = case_training.train_case(updated, continue_run=True)
    assert summary["iterations"] == 2
    assert summary["launches"][1]["status"] == "finished"
    assert algorithm.train.call_count == 2
    first, second = [call.args[0] for call in run_training.training_session.call_args_list]
    assert (first.seed, first.num_env_runners) == (2**32 - 1, 0)
    assert (second.seed, second.num_env_runners) == (8192, 1)


@pytest.mark.parametrize("source", ["cli", "model"])
def test_launch_history_preserves_both_requests(source, tmp_path, monkeypatch):
    monkeypatch.setattr("augurl.io.config.available_processors", lambda: 3)
    folder = tmp_path / "run"
    case = write_synthetic_case(tmp_path / "case", size=5, seed=42)
    fixed = dict(case_folder=str(case), run_folder=str(folder), budget=2, distance=6)
    # Both deadlines expire at admission, before Ray starts.
    requests = [
        dict(
            iterations=3, hours=0.0001, num_env_runners=0, sample_timeout_s=60, start_timeout_s=600, log_level="ERROR"
        ),
        dict(
            iterations=5, hours=0.0002, num_env_runners=2, sample_timeout_s=90, start_timeout_s="auto", log_level="INFO"
        ),
    ]
    submitted = []
    for number, request in enumerate(requests, 1):
        values = dict(fixed, **request)
        if source == "cli":
            path = tmp_path / "train.yaml"
            content = f"# request {number}\n{yaml.safe_dump(values)}".replace("\n", "\r\n").encode()
            submitted.append(content)
            path.write_bytes(content)
            args = ["train", str(path)]
            assert main(args if number == 1 else args + ["--continue"]) == 75
        else:
            case_training.train_case(CaseTrainingSettings(**values), continue_run=number > 1)
        summary = json.loads((folder / "summary.json").read_bytes())
        assert summary["scores_empty_plan"] == number
        assert summary["scores_first_gains"] == 4
        assert summary["scores_total"] == 4 + number
        if number == 1:
            original = (folder / "settings.json").read_bytes()

    launches = json.loads((folder / "summary.json").read_bytes())["launches"]
    assert [launch["augurl_version"] for launch in launches] == [__version__, __version__]
    assert [launch["settings"] for launch in launches] == requests
    assert [launch["limit_hours"] for launch in launches] == [0.0001, 0.0002]
    assert (folder / "settings.json").read_bytes() == original
    if source == "cli":
        paths = [folder / launch["submitted_yaml"] for launch in launches]
        assert paths[0] == folder / "submitted.yaml"
        assert paths[1].parent == folder
        assert [path.read_bytes() for path in paths] == submitted
    else:
        assert all("submitted_yaml" not in launch for launch in launches)
        assert list(folder.glob("*.yaml")) == []


def test_failed_launch_keeps_ray_directory_after_retry(completed, monkeypatch, tmp_path):
    settings, _, _ = completed
    retained = str(tmp_path / "ray-logs")

    def failed_session(config, directory, *, on_runtime_error):
        on_runtime_error(retained)
        raise RuntimeError("worker failed")

    monkeypatch.setattr(run_training, "training_session", failed_session)
    with pytest.raises(RuntimeError, match="worker failed"):
        case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    path = settings.run_folder / "summary.json"
    failed = json.loads(path.read_bytes())
    assert failed["ray_runtime_directory"] == retained
    assert failed["launches"][1]["ray_runtime_directory"] == retained

    case_training.train_case(settings, continue_run=True)
    resumed = json.loads(path.read_bytes())
    assert [launch["status"] for launch in resumed["launches"]] == ["finished", "failed", "finished"]
    assert resumed["launches"][1] == failed["launches"][1]
    assert "ray_runtime_directory" not in resumed
    assert "ray_runtime_directory" not in resumed["launches"][-1]


def test_pre_correction_failed_summary_can_be_continued(completed, tmp_path):
    settings, summary, _ = completed
    retained = str(tmp_path / "old-ray-logs")
    old_launch = dict(
        launch=1,
        limit_hours=1,
        elapsed_hours=0.1,
        elapsed_hours_complete=True,
        status="failed",
        stop_reason="RuntimeError",
        lost_iteration=2,
    )
    summary.update(launches=[old_launch], status="failed", stop_reason="RuntimeError", ray_runtime_directory=retained)
    folder = settings.run_folder
    (folder / "summary.json").write_text(json.dumps(summary))
    assert _published_checkpoint(folder, None) == folder / summary["checkpoint"]

    resumed = case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    assert resumed["iterations"] == 2
    assert resumed["launches"][0] == dict(old_launch, ray_runtime_directory=retained)
    assert resumed["launches"][1]["augurl_version"] == __version__
    assert resumed["launches"][1]["settings"]["iterations"] == 2
    assert "ray_runtime_directory" not in resumed
