import os
from contextlib import suppress
from decimal import Decimal
from fractions import Fraction
from inspect import Parameter, signature
from types import MappingProxyType
from unittest.mock import Mock

import pytest
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.algorithms.impala import IMPALA, IMPALAConfig
from ray.rllib.algorithms.ppo import PPO, PPOConfig

from augurl.io import RunSettings, TrainingSettings
from augurl.io.config import available_processors, resolve_env_runners
from augurl.rl.train import build_training_config, check_algorithm_options


def test_training_settings_defaults_match_builder():
    parameters = signature(build_training_config).parameters
    for name, default in TrainingSettings().model_dump().items():
        expected = None if name == "algorithm_options" else default
        assert parameters[name].default == expected, name


@pytest.mark.parametrize(
    "fields, algorithm, minibatch",
    [
        ({}, "ppo", 500),
        ({"algorithm": "impala"}, "impala", 500),
        ({"algorithm": "impala", "minibatch_size": 500}, "impala", 500),
        ({"algorithm": "ppo", "minibatch_size": 120}, "ppo", 120),
    ],
)
def test_training_algorithm_and_minibatch(fields, algorithm, minibatch):
    settings = TrainingSettings(**fields)
    assert settings.algorithm == algorithm
    assert settings.minibatch_size == minibatch


@pytest.mark.parametrize("algorithm", ["PPO", "appo", None, 1])
def test_training_settings_refuse_unknown_algorithm(algorithm):
    with pytest.raises(ValueError, match="algorithm"):
        TrainingSettings(algorithm=algorithm)


@pytest.mark.parametrize("settings_type", [TrainingSettings, RunSettings])
def test_impala_refuses_incomplete_fragment_in_minibatch(settings_type, tmp_path):
    fields = dict(run_folder=tmp_path, iterations=1, hours=1) if settings_type is RunSettings else {}
    with pytest.raises(ValueError, match="with algorithm impala, minibatch_size must be a multiple of 50"):
        settings_type(algorithm="impala", minibatch_size=120, **fields)


@pytest.mark.parametrize("fields", [{"minibatch_size": 5000}, {"algorithm": "impala", "minibatch_size": 4025}])
def test_training_minibatch_must_fit_batch(fields):
    with pytest.raises(ValueError, match="minibatch_size must not exceed train_batch_size") as error:
        TrainingSettings(**fields)
    assert "multiple of 50" not in str(error.value)


def test_impala_rollout_fragment_length():
    assert IMPALAConfig().rollout_fragment_length == 50


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {
            "algorithm_options": {
                "clip_param": 0.2,
                "grad_clip": 40,
                "use_kl_loss": False,
                "vf_clip_param": None,
                "grad_clip_by": "norm",
                "entropy_coeff": [[0, 0.01], [1000, 0.0]],
                "learner_config_dict": {"a": {"b": 1}},
            }
        },
    ],
)
def test_training_settings_keep_algorithm_options(fields):
    assert TrainingSettings(**fields).algorithm_options == fields.get("algorithm_options", {})


@pytest.mark.parametrize(
    "options",
    [
        None,
        [1, 2],
        MappingProxyType({"a": 1}),
        {1: 2},
        {"a": (1, 2)},
        {"a": object()},
        {"a": float("nan")},
        {"a": [1.0, float("inf")]},
        {"a": {"b": float("-inf")}},
    ],
)
def test_training_settings_refuse_invalid_algorithm_options(options):
    with pytest.raises((ValueError, TypeError)):
        TrainingSettings(algorithm_options=options)


def test_run_settings_refuse_nonfinite_algorithm_option(tmp_path):
    with pytest.raises((ValueError, TypeError)):
        RunSettings(run_folder=tmp_path, iterations=1, hours=1, algorithm_options={"a": float("nan")})


ALLOWED_ALGORITHM_OPTIONS = {
    "use_critic",
    "use_gae",
    "lambda_",
    "use_kl_loss",
    "kl_coeff",
    "kl_target",
    "vf_loss_coeff",
    "entropy_coeff",
    "clip_param",
    "vf_clip_param",
    "grad_clip",
    "grad_clip_by",
    "shuffle_batch_per_epoch",
    "learner_config_dict",
}


@pytest.mark.parametrize("options", [None, {}, dict.fromkeys(ALLOWED_ALGORITHM_OPTIONS)])
def test_known_algorithm_options_pass(options):
    assert check_algorithm_options(options) is None


@pytest.mark.parametrize(
    "name, setting",
    [
        ("lr", "lr"),
        ("gamma", "gamma"),
        ("train_batch_size", "train_batch_size"),
        ("train_batch_size_per_learner", "train_batch_size"),
        ("num_epochs", "num_epochs"),
        ("num_sgd_iter", "num_epochs"),
        ("minibatch_size", "minibatch_size"),
    ],
)
def test_algorithm_option_with_own_setting_names_that_setting(name, setting):
    with pytest.raises(ValueError) as error:
        check_algorithm_options({name: None})
    assert str(error.value) == f"algorithm_options cannot set {name}: use the setting {setting}"


@pytest.mark.parametrize(
    "name",
    [
        "learner_class",
        "learner_connector",
        "add_default_connectors_to_learner_pipeline",
        "num_aggregator_actors_per_learner",
        "max_requests_in_flight_per_aggregator_actor",
        "max_requests_in_flight_per_sampler_worker",
        "lr_schedule",
        "entropy_coeff_schedule",
        "model",
        "optimizer",
        "vf_share_layers",
    ],
)
def test_algorithm_options_refuse_unsupported_training_option(name):
    with pytest.raises(ValueError) as error:
        check_algorithm_options({name: None})
    assert str(error.value) == f"algorithm_options cannot set {name}: this training does not take it"


@pytest.mark.parametrize(
    "options, message",
    [
        ({"clip_parm": 0.2}, "algorithm_options holds clip_parm, which is no training option of RLlib's PPO"),
        ({"zeta": 1, "lr": 1, "model": {}}, "algorithm_options cannot set lr: use the setting lr"),
        ({"clip_parm": 1, "lr": 1}, "algorithm_options holds clip_parm, which is no training option of RLlib's PPO"),
    ],
)
def test_algorithm_options_name_the_first_refused_option(options, message):
    with pytest.raises(ValueError) as error:
        check_algorithm_options(options)
    assert str(error.value) == message


def test_allowed_options_of_installed_training_library():
    known = {
        parameter.name
        for method in (PPOConfig.training, AlgorithmConfig.training)
        for parameter in signature(method).parameters.values()
        if parameter.name != "self" and parameter.kind != Parameter.VAR_KEYWORD
    }
    accepted = set()
    for name in known:
        with suppress(ValueError):
            check_algorithm_options({name: None})
            accepted.add(name)
    assert accepted == ALLOWED_ALGORITHM_OPTIONS


ALLOWED_IMPALA_OPTIONS = {
    "vtrace_clip_rho_threshold",
    "vtrace_clip_pg_rho_threshold",
    "vf_loss_coeff",
    "entropy_coeff",
    "grad_clip",
    "grad_clip_by",
    "learner_config_dict",
    "timeout_s_sampler_manager",
}


@pytest.mark.parametrize("options", [None, {}, dict.fromkeys(ALLOWED_IMPALA_OPTIONS)])
def test_known_impala_options_pass(options):
    assert check_algorithm_options(options, "impala") is None


@pytest.mark.parametrize(
    "name, setting",
    [
        ("lr", "lr"),
        ("gamma", "gamma"),
        ("train_batch_size", "train_batch_size"),
        ("train_batch_size_per_learner", "train_batch_size"),
        ("num_epochs", "num_epochs"),
        ("num_sgd_iter", "num_epochs"),
        ("minibatch_size", "minibatch_size"),
    ],
)
def test_impala_option_with_own_setting_names_that_setting(name, setting):
    with pytest.raises(ValueError) as error:
        check_algorithm_options({name: None}, "impala")
    assert str(error.value) == f"algorithm_options cannot set {name}: use the setting {setting}"


@pytest.mark.parametrize(
    "name",
    [
        "learner_class",
        "learner_connector",
        "add_default_connectors_to_learner_pipeline",
        "num_aggregator_actors_per_learner",
        "max_requests_in_flight_per_aggregator_actor",
        "max_requests_in_flight_per_sampler_worker",
        "lr_schedule",
        "entropy_coeff_schedule",
        "vtrace",
        "replay_proportion",
        "model",
        "optimizer",
        "num_gpu_loader_threads",
        "num_multi_gpu_tower_stacks",
        "opt_type",
        "decay",
        "momentum",
        "epsilon",
        "minibatch_buffer_size",
        "replay_buffer_num_slots",
        "learner_queue_timeout",
        "timeout_s_aggregator_manager",
        "_separate_vf_optimizer",
        "_lr_vf",
        "num_aggregation_workers",
        "max_requests_in_flight_per_aggregator_worker",
        "broadcast_interval",
        "learner_queue_size",
        "shuffle_batch_per_epoch",
    ],
)
def test_impala_refuses_unsupported_training_option(name):
    with pytest.raises(ValueError) as error:
        check_algorithm_options({name: None}, "impala")
    assert str(error.value) == f"algorithm_options cannot set {name}: this training does not take it"


@pytest.mark.parametrize(
    "algorithm, options, message",
    [
        (
            "impala",
            {"clip_param": 0.2},
            "algorithm_options holds clip_param, which is no training option of RLlib's IMPALA",
        ),
        (
            "ppo",
            {"vtrace_clip_rho_threshold": 1.0},
            "algorithm_options holds vtrace_clip_rho_threshold, which is no training option of RLlib's PPO",
        ),
        ("appo", None, "algorithm must be ppo or impala"),
        ("appo", {"entropy_coeff": 0.0}, "algorithm must be ppo or impala"),
    ],
)
def test_option_validation_names_the_algorithm(algorithm, options, message):
    with pytest.raises(ValueError) as error:
        check_algorithm_options(options, algorithm)
    assert str(error.value) == message


def test_allowed_options_of_installed_impala():
    known = {
        parameter.name
        for method in (IMPALAConfig.training, AlgorithmConfig.training)
        for parameter in signature(method).parameters.values()
        if parameter.name != "self" and parameter.kind != Parameter.VAR_KEYWORD
    }
    accepted = set()
    for name in known:
        with suppress(ValueError):
            check_algorithm_options({name: None}, "impala")
            accepted.add(name)
    assert accepted == ALLOWED_IMPALA_OPTIONS


def _problem_factory():
    return None


def test_builder_configures_impala_sampling_and_training():
    config = build_training_config(_problem_factory, algorithm="impala", train_batch_size=1000, minibatch_size=100)
    assert type(config) is IMPALAConfig
    assert config.algo_class is IMPALA
    assert config.min_sample_timesteps_per_iteration == 1000
    assert config.min_time_s_per_iteration is None
    assert config.train_batch_size_per_learner == 1000
    assert config.minibatch_size == 100
    assert config.num_epochs == 6


def test_builder_applies_impala_option():
    config = build_training_config(_problem_factory, algorithm="impala", algorithm_options={"entropy_coeff": 0.02})
    assert config.entropy_coeff == 0.02


@pytest.mark.parametrize(
    "fields, message",
    [
        (
            {"algorithm": "impala", "algorithm_options": {"clip_param": 0.1}},
            "algorithm_options holds clip_param, which is no training option of RLlib's IMPALA",
        ),
        ({"algorithm": "appo"}, "algorithm must be ppo or impala"),
    ],
)
def test_builder_rejects_unknown_algorithm_or_option(fields, message):
    with pytest.raises(ValueError) as error:
        build_training_config(_problem_factory, **fields)
    assert str(error.value) == message


def test_builder_explicit_ppo_matches_default():
    config = build_training_config(_problem_factory, algorithm="ppo")
    assert type(config) is PPOConfig
    assert config.algo_class is PPO
    assert config.to_dict() == build_training_config(_problem_factory).to_dict()


@pytest.mark.parametrize("options", [None, {}, {"clip_param": 0.1, "entropy_coeff": 0.01}])
def test_builder_changes_only_the_supplied_algorithm_options(options):
    baseline = build_training_config(_problem_factory).to_dict()
    config = build_training_config(_problem_factory, algorithm_options=options)
    actual = config.to_dict()
    expected = options or {}
    for name, value in expected.items():
        assert getattr(config, name) == value
    assert actual.keys() == baseline.keys()
    assert {name: value for name, value in actual.items() if value != baseline[name]} == expected


@pytest.mark.parametrize(
    "options, message",
    [
        ({"lr": 0.1}, "^algorithm_options cannot set lr: use the setting lr$"),
        ({"grad_clip_by": "nonsense"}, "grad_clip_by"),
    ],
)
def test_builder_refuses_invalid_algorithm_options(options, message):
    with pytest.raises(ValueError, match=message):
        build_training_config(_problem_factory, algorithm_options=options)


@pytest.mark.parametrize("value", [1.0, 0.5, 1e-9])
def test_training_settings_accept_discount(value):
    assert TrainingSettings(gamma=value).gamma == value


@pytest.mark.parametrize("value", [0, 1.5, -1, True, float("nan"), "later"])
def test_training_settings_and_builder_refuse_invalid_discount(value):
    with pytest.raises(ValueError, match="gamma"):
        TrainingSettings(gamma=value)
    with pytest.raises(ValueError) as error:
        build_training_config(lambda: None, gamma=value)
    assert str(error.value) == "gamma must be above 0 and at most 1"


@pytest.mark.parametrize("options, expected", [({}, 1.0), ({"gamma": 0.9}, 0.9)])
def test_learner_discount(options, expected):
    assert build_training_config(lambda: None, **options).gamma == expected


@pytest.mark.parametrize("timeout", [1, 1800, 604800])
def test_training_settings_reach_builder_at_worker_limit(timeout):
    settings = TrainingSettings(num_env_runners=16, sample_timeout_s=timeout, log_level="WARN")
    config = build_training_config(lambda: None, **settings.model_dump())
    assert config.num_env_runners == 16
    assert config.sample_timeout_s == timeout
    assert config.log_level == "WARN"


@pytest.mark.parametrize("workers", ["auto", 0, 4096])
def test_training_settings_accept_worker_count(workers):
    assert TrainingSettings(num_env_runners=workers).num_env_runners == workers


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_env_runners", 4097),
        ("num_env_runners", -1),
        ("num_env_runners", True),
        ("num_env_runners", "many"),
        ("num_env_runners", 1.5),
        ("sample_timeout_s", 0),
        ("sample_timeout_s", 0.999),
        ("sample_timeout_s", 604800.001),
        ("sample_timeout_s", float("inf")),
        ("sample_timeout_s", True),
        ("sample_timeout_s", Decimal("1.5")),
        ("sample_timeout_s", Fraction(3, 2)),
        ("log_level", "TRACE"),
    ],
)
def test_training_settings_and_builder_reject_invalid_value(field, value):
    with pytest.raises(ValueError, match=field):
        TrainingSettings(**{field: value})
    with pytest.raises(ValueError, match=field):
        build_training_config(lambda: None, **{field: value})


@pytest.mark.parametrize(
    "workers, available, expected",
    [("auto", 72, 71), ("auto", 1, 0), ("auto", 5000, 4096), (71, 72, 71), (72, 72, None), (0, 1, 0)],
)
def test_resolve_env_runners(workers, available, expected):
    if expected is None:
        with pytest.raises(ValueError) as error:
            resolve_env_runners(workers, available)
        assert str(error.value) == (
            "num_env_runners is 72, but the limit here is 71: one fewer than the processors "
            "this process may use (72); lower it or set auto"
        )
    else:
        assert resolve_env_runners(workers, available) == expected


def test_available_processors_prefers_affinity(monkeypatch):
    affinity = Mock(return_value={1, 3, 5, 7, 9})
    monkeypatch.setattr(os, "sched_getaffinity", affinity, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 72)
    assert available_processors() == 5
    affinity.assert_called_once_with(0)


@pytest.mark.parametrize("count, expected", [(7, 7), (None, 1)])
def test_available_processors_without_affinity(monkeypatch, count, expected):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: count)
    assert available_processors() == expected
