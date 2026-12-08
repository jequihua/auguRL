"""The caller supplies the policy scorer for a run."""

import json
from contextlib import nullcontext
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
from learner_algorithm import algorithm_with_learner

from augurl.io import RunSettings, TrainingSettings
from augurl.rl import run_training
from augurl.rl.case_settings import CaseTrainingSettings


@pytest.fixture
def scoring_settings(tmp_path):
    return CaseTrainingSettings(
        case_folder=tmp_path / "case",
        run_folder=tmp_path / "run",
        budget=2,
        distance=6,
        iterations=1,
        hours=1,
        best_policy_every=1,
    )


def test_train_run_requires_a_scorer_for_periodic_scoring(scoring_settings):
    with pytest.raises(ValueError):
        run_training.train_run(scoring_settings, Mock())


def test_missing_scorer_leaves_run_folder_absent(scoring_settings):
    with pytest.raises(ValueError):
        run_training.train_run(scoring_settings, Mock())
    assert not scoring_settings.run_folder.exists()


def test_iteration_without_a_scorer_publishes_no_preferred_plan(scoring_settings, monkeypatch):
    folder = scoring_settings.run_folder
    (folder / "iterations").mkdir(parents=True)
    monkeypatch.setattr(
        run_training, "iteration_record", lambda result, iteration, seconds: {"undelivered_episodes_iteration": 0}
    )
    summary = {"iterations": 0, "launches": [{"launch": 1}]}
    run_training.run_iterations(algorithm_with_learner(), scoring_settings, monotonic(), summary)
    row = json.loads((folder / "iterations/0001.json").read_bytes())
    assert "preferred_plan" not in row


class TileSettings(RunSettings):
    tiles: int = 3
    shape: tuple[int, int] = (1, 3)
    layer: Path = Path("a/b")
    options: dict[str, int] = {}


@pytest.fixture
def training_session(monkeypatch):
    session = MagicMock()
    session.return_value.__enter__.return_value = algorithm_with_learner()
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
            "scores": 5,
            "undelivered_episodes_iteration": 0,
        },
    )
    return session


@pytest.fixture
def first_launch(tmp_path, training_session):
    settings = TileSettings(run_folder=tmp_path / "run", iterations=1, hours=1)

    def factory():
        pass

    def prepare(settings, continuing, summary):
        summary["scores_total"] += 2
        return factory, None

    prepare_calls = Mock(wraps=prepare)
    build = Mock(wraps=run_training.build_training_config)
    summary = run_training.train_run(settings, prepare_calls, build_config=build)
    return SimpleNamespace(
        settings=settings,
        summary=summary,
        factory=factory,
        prepare=prepare_calls,
        build=build,
        session=training_session,
    )


def test_auto_workers_reach_preparation_training_and_run_files(tmp_path, monkeypatch, training_session):
    monkeypatch.setattr("augurl.io.config.available_processors", lambda: 5)
    settings = TileSettings(run_folder=tmp_path, iterations=1, hours=1, num_env_runners="auto")
    prepare = Mock(return_value=(lambda: None, None))
    build = Mock()
    run_training.train_run(settings, prepare, build_config=build)
    assert settings.num_env_runners == "auto"
    assert prepare.call_args.args[0].num_env_runners == 4
    assert build.call_args.kwargs["num_env_runners"] == 4
    training_session.return_value.__enter__.return_value.train.assert_called_once()
    assert json.loads((tmp_path / "settings.json").read_bytes())["num_env_runners"] == 4
    summary = json.loads((tmp_path / "summary.json").read_bytes())
    assert summary["launch_seed_spacing"] == 4097
    assert summary["launches"][0]["settings"]["num_env_runners"] == 4
    assert summary["launches"][0]["processors"] == 5


def test_unknown_algorithm_option_is_refused_before_preparation(tmp_path):
    folder = tmp_path / "run"
    settings = RunSettings(
        run_folder=folder, iterations=1, hours=1, algorithm_options={"clip_parm": 0.2}, best_policy_every=1
    )
    prepare = Mock()
    with pytest.raises(ValueError) as error:
        run_training.train_run(settings, prepare, build_config=Mock())
    assert str(error.value) == "algorithm_options holds clip_parm, which is no training option of RLlib's PPO"
    prepare.assert_not_called()
    assert not folder.exists()


def test_algorithm_options_reach_builder_and_settings_file(tmp_path, training_session):
    options = {"clip_param": 0.2}
    settings = RunSettings(run_folder=tmp_path, iterations=1, hours=1, algorithm_options=options)
    build = Mock()
    summary = run_training.train_run(settings, Mock(return_value=(lambda: None, None)), build_config=build)
    assert build.call_args.kwargs["algorithm_options"] == options
    assert json.loads((tmp_path / "settings.json").read_bytes())["algorithm_options"] == options
    assert "algorithm_options" not in summary["launches"][0]["settings"]


def test_impala_reaches_builder_and_settings_file(tmp_path, training_session):
    settings = RunSettings(run_folder=tmp_path, iterations=1, hours=1, algorithm="impala")
    build = Mock()
    run_training.train_run(settings, Mock(return_value=(lambda: None, None)), build_config=build)
    assert build.call_args.kwargs["algorithm"] == "impala"
    assert json.loads((tmp_path / "settings.json").read_bytes())["algorithm"] == "impala"


def test_impala_refuses_clip_param_before_preparation(tmp_path):
    folder = tmp_path / "run"
    settings = RunSettings(
        run_folder=folder, iterations=1, hours=1, algorithm="impala", algorithm_options={"clip_param": 0.2}
    )
    prepare = Mock()
    with pytest.raises(ValueError) as error:
        run_training.train_run(settings, prepare, build_config=Mock())
    assert str(error.value) == "algorithm_options holds clip_param, which is no training option of RLlib's IMPALA"
    prepare.assert_not_called()
    assert not folder.exists()


@pytest.mark.parametrize("existing", [False, True])
def test_excess_workers_leave_the_run_folder_as_it_was(tmp_path, monkeypatch, existing):
    monkeypatch.setattr("augurl.io.config.available_processors", lambda: 5)
    folder = tmp_path / "run"
    if existing:
        folder.mkdir()
    settings = TileSettings(run_folder=folder, iterations=1, hours=1, num_env_runners=5, best_policy_every=1)
    prepare = Mock()
    with pytest.raises(ValueError) as error:
        run_training.train_run(settings, prepare)
    assert str(error.value) == (
        "num_env_runners is 5, but the limit here is 4: one fewer than the processors "
        "this process may use (5); lower it or set auto"
    )
    prepare.assert_not_called()
    assert folder.exists() == existing
    if existing:
        assert list(folder.iterdir()) == []


def test_continuation_without_seed_spacing_keeps_its_worker_limit_and_seeds(first_launch, monkeypatch):
    monkeypatch.setattr("augurl.io.config.available_processors", lambda: 32)
    settings = first_launch.settings
    path = settings.run_folder / "summary.json"
    summary = json.loads(path.read_bytes())
    del summary["launch_seed_spacing"]
    before = json.dumps(summary).encode()
    path.write_bytes(before)
    prepare = Mock(return_value=(first_launch.factory, None))
    build = Mock()
    with pytest.raises(ValueError) as error:
        run_training.train_run(
            settings.model_copy(update={"num_env_runners": 17}), prepare, continue_run=True, submitted=b"workers: 17"
        )
    assert str(error.value) == (
        "this run folder has room for 16 sampling workers a launch: set num_env_runners "
        "to at most 16, or start a new run folder for more"
    )
    prepare.assert_not_called()
    assert path.read_bytes() == before
    assert list(settings.run_folder.glob("*.yaml")) == []

    updated = settings.model_copy(update={"num_env_runners": 16, "iterations": 2})
    resumed = run_training.train_run(updated, prepare, continue_run=True, build_config=build)
    assert prepare.call_args.args[0] is updated
    assert build.call_args.kwargs["num_env_runners"] == 16
    assert build.call_args.kwargs["seed"] == 59
    assert resumed["iterations"] == 2
    assert resumed["launches"][1]["processors"] == 32


def test_first_launch_writes_run_files(first_launch):
    assert {item.name for item in first_launch.settings.run_folder.iterdir()} == {
        ".training.lock",
        "checkpoints",
        "iterations",
        "s",
        "settings.json",
        "summary.json",
        "versions.json",
    }


@pytest.mark.parametrize(
    "field, expected",
    [
        ("iterations", 1),
        ("status", "finished"),
        ("stop_reason", "iteration_limit"),
        ("scores_first_gains", 0),
        ("scores_total", 7),
    ],
)
def test_first_launch_summary(first_launch, field, expected):
    assert first_launch.summary[field] == expected


def test_saved_settings_restore_custom_fields(first_launch):
    saved = (first_launch.settings.run_folder / "settings.json").read_text(encoding="utf-8")
    assert TileSettings.model_validate(json.loads(saved), strict=False) == first_launch.settings


@pytest.fixture
def continued(first_launch):
    settings = first_launch.settings.model_copy(update={"iterations": 4, "best_policy_every": 1})
    objectives = iter((0.2, 0.8, 0.8))

    def score(path):
        return {"objective": next(objectives), "policy": path.name}, False

    summary = run_training.train_run(
        settings,
        first_launch.prepare,
        continue_run=True,
        policy_scorer=lambda settings: nullcontext(score),
        build_config=first_launch.build,
    )
    return settings, summary


@pytest.mark.parametrize(
    "field, expected",
    [
        ("iterations", 4),
        ("scores_best_policy", 3),
        ("scores_empty_plan", 0),
        ("scores_total", 27),
        ("best", {"iteration": 3, "checkpoint": "checkpoints/iteration_0003", "objective": 0.8}),
    ],
)
def test_continuation_summary(continued, field, expected):
    _, summary = continued
    assert summary[field] == expected


def test_iteration_publishes_preferred_plan(continued):
    settings, _ = continued
    record = json.loads((settings.run_folder / "iterations/0003.json").read_bytes())
    assert record["preferred_plan"] == {"objective": 0.8, "policy": "iteration_0003"}


def test_each_launch_prepares_its_problem(first_launch, continued):
    assert [invocation.args[1] for invocation in first_launch.prepare.call_args_list] == [False, True]


def test_first_launch_builds_one_config(first_launch):
    first_launch.build.assert_called_once()


def test_both_launches_build_their_config(first_launch, continued):
    settings, _ = continued
    options = settings.model_dump(include=set(TrainingSettings.model_fields) - {"sample_timeout_s"})
    assert first_launch.build.call_args_list == [
        call(first_launch.factory, feature_function=None, seed=42, **options),
        call(first_launch.factory, feature_function=None, seed=4139, **options),
    ]
    first, second = first_launch.session.call_args_list
    assert first.args[0].sample_timeout_s is None
    assert second.args[0].sample_timeout_s is None


FIXED_SETTINGS = [("tiles", 4), ("shape", (3, 1)), ("options", {"a": 1}), ("lr", 0.001), ("seed", 7)]
REFUSALS = [*FIXED_SETTINGS, ("on_resume", None), ("policy_scorer", None)]


def saved_bytes(folder):
    return {
        "settings": (folder / "settings.json").read_bytes(),
        "summary": (folder / "summary.json").read_bytes(),
        "records": {p.name: p.read_bytes() for p in (folder / "iterations").iterdir()},
    }


@pytest.fixture
def refused(continued, first_launch, request):
    settings, _ = continued
    field, value = request.param
    hook_error = ValueError("custom state is unavailable")
    hook = Mock(side_effect=hook_error)
    if field not in {"on_resume", "policy_scorer"}:
        settings = settings.model_copy(update={field: value})
    before = saved_bytes(settings.run_folder)
    first_launch.prepare.reset_mock()
    first_launch.session.reset_mock()
    with pytest.raises(ValueError) as caught:
        run_training.train_run(
            settings,
            first_launch.prepare,
            continue_run=True,
            on_resume=hook if field == "on_resume" else None,
            policy_scorer=None if field == "policy_scorer" else Mock(),
        )
    return SimpleNamespace(
        field=field, settings=settings, before=before, error=caught.value, hook_error=hook_error, hook=hook
    )


@pytest.mark.parametrize("refused", FIXED_SETTINGS, indirect=True)
def test_changed_setting_names_the_refused_field(refused):
    assert str(refused.error) == f"cannot change {refused.field} when continuing a run"


@pytest.mark.parametrize("refused", [("on_resume", None)], indirect=True)
def test_continuation_propagates_hook_error(refused):
    assert refused.error is refused.hook_error


@pytest.mark.parametrize("refused", [("on_resume", None)], indirect=True)
def test_resume_hook_receives_requested_settings(refused):
    assert refused.hook.call_args.args[0] is refused.settings


@pytest.mark.parametrize("refused", [("on_resume", None)], indirect=True)
def test_resume_hook_receives_last_iteration(refused):
    assert refused.hook.call_args.args[1]["iterations"] == 4


@pytest.mark.parametrize("refused", REFUSALS, indirect=True)
@pytest.mark.parametrize("part", ["settings", "summary", "records"])
def test_refusal_preserves_published_bytes(refused, part):
    assert saved_bytes(refused.settings.run_folder)[part] == refused.before[part]


@pytest.mark.parametrize("refused", REFUSALS, indirect=True)
@pytest.mark.parametrize("callback", ["prepare", "session"])
def test_refusal_skips_launch_callbacks(refused, first_launch, callback):
    getattr(first_launch, callback).assert_not_called()


def test_new_run_refuses_used_folder(continued, first_launch):
    settings, _ = continued
    with pytest.raises(FileExistsError):
        run_training.train_run(settings, first_launch.prepare, policy_scorer=Mock())


@pytest.fixture(params=["missing_continuation", "overflowing_worker_seed"])
def refused_new_folder(tmp_path, request, monkeypatch):
    monkeypatch.setattr("augurl.io.config.available_processors", lambda: 2)
    folder = tmp_path / "run"
    continuing = request.param == "missing_continuation"
    options = {} if continuing else {"seed": 2**32 - 1, "num_env_runners": 1}
    settings = TileSettings(run_folder=folder, iterations=1, hours=1, **options)
    with pytest.raises(ValueError) as error:
        run_training.train_run(settings, Mock(), continue_run=continuing)
    return folder, error.value


def test_invalid_launch_is_refused(refused_new_folder):
    _, error = refused_new_folder
    assert isinstance(error, ValueError)


def test_invalid_launch_preserves_absent_folder(refused_new_folder):
    folder, _ = refused_new_folder
    assert not folder.exists()


@pytest.fixture
def deadline(continued, first_launch):
    settings, _ = continued
    settings = settings.model_copy(update={"iterations": 9, "hours": 0.0001, "best_policy_every": None})
    first_launch.prepare.reset_mock()
    first_launch.session.reset_mock()
    return run_training.train_run(settings, first_launch.prepare, continue_run=True)


@pytest.mark.parametrize("field, expected", [("stop_reason", "deadline_admission_reserve"), ("iterations", 4)])
def test_deadline_summary(deadline, field, expected):
    assert deadline[field] == expected


def test_deadline_finishes_third_launch(deadline):
    assert deadline["launches"][2]["status"] == "finished"


def test_deadline_prepares_the_problem(deadline, first_launch):
    first_launch.prepare.assert_called_once()


def test_deadline_skips_the_session(deadline, first_launch):
    first_launch.session.return_value.__enter__.assert_not_called()
