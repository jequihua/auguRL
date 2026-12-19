"""Check the reference against the parser, case settings and first training run."""

import json
import re
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml
from manual_markdown import page_blocks
from markdown import Markdown

from augurl.__main__ import build_parser
from augurl.rl.case_settings import CaseTrainingSettings

PACKAGE = Path(__file__).resolve().parents[2]
REFERENCE = PACKAGE / "docs" / "manual" / "reference"

SETTINGS = {
    "The Case and the Plan": ["case_folder", "run_folder", "budget"],
    "Connectivity": ["distance", "probability", "cutoff", "patches", "block_size", "min_patch_area"],
    "Graphab": ["graphab_link_set", "graphab_max_cost", "graphab_threshold", "graphab_jar", "java", "require_graphab"],
    "The Training": [
        "train_batch_size",
        "lr",
        "gamma",
        "num_epochs",
        "minibatch_size",
        "algorithm",
        "algorithm_options",
        "hidden",
        "max_drop_fraction",
        "scoring",
        "reward_scale",
        "seed",
        "neighborhood_metric",
        "feature_table",
        "feature_groups",
    ],
    "The Launch": [
        "num_env_runners",
        "sample_timeout_s",
        "log_level",
        "iterations",
        "best_policy_every",
        "hours",
        "start_timeout_s",
    ],
    "The Scorer": ["producer", "producer_options"],
}

RUN_KEYS = [
    "PC",
    "augurl_version",
    "baseline",
    "case_sha256",
    "checkpoint",
    "dropped_episodes",
    "dropped_episodes_iteration",
    "elapsed_hours",
    "elapsed_hours_complete",
    "empty_objective",
    "episode_return_max",
    "episode_return_mean",
    "episode_return_min",
    "episodes",
    "gain_percent",
    "gain_scale",
    "gains",
    "graphab",
    "in_progress_iteration",
    "iteration",
    "iterations",
    "jar_found",
    "java_found",
    "last_record",
    "launch",
    "launch_seed_spacing",
    "launches",
    "limit_hours",
    "limit_seconds",
    "longest_iteration_seconds",
    "lost_iteration",
    "method",
    "plan_file",
    "plans",
    "polygons",
    "problem_build_seconds",
    "processes",
    "processors",
    "python_training",
    "recipes",
    "returned_episodes",
    "rllib_steps_sampled",
    "rllib_steps_trained",
    "rllib_worker_answers_dropped_lifetime",
    "route",
    "scores",
    "scores_best_policy",
    "scores_by_route",
    "scores_empty_plan",
    "scores_first_gains",
    "scores_total",
    "scoring_seconds",
    "seconds",
    "seed",
    "settings",
    "start_limit_seconds",
    "state_checkpoint",
    "status",
    "steps_sampled_iteration",
    "stop_reason",
    "submitted_yaml",
    "table_file",
    "undelivered_episodes_iteration",
    "unit_ids",
    "wall_seconds",
]
RUN_NAMES = [
    ".training.lock",
    "checkpoints",
    "empty_reading.json",
    "empty_reading.npy",
    "first_gains.json",
    "footprints",
    "iterations",
    "plan-….dbf",
    "plan-….prj",
    "plan-….shp",
    "plan-….shx",
    "ray",
    "results-….txt",
    "results.json",
    "s",
    "settings.json",
    "submitted-….yaml",
    "submitted.yaml",
    "summary.json",
    "versions.json",
]


def _page(name):
    source = (REFERENCE / name).read_text(encoding="utf-8")
    html = Markdown(extensions=["tables", "pymdownx.superfences"]).convert(source)
    page = ElementTree.fromstring(f"<div>{html}</div>")
    for block in page.iter("pre"):
        block.clear()  # Only inline code spans belong to the reference lists.
    return page


def _sections(page):
    sections = []
    for element in page:
        if element.tag == "h2":
            sections.append((element, []))
        elif sections:
            sections[-1][1].append(element)
    return sections


def _code_names(elements):
    return {"".join(span.itertext()).removesuffix("/") for element in elements for span in element.iter("code")}


def _help_text(*args):
    output = StringIO()
    with redirect_stdout(output), pytest.raises(SystemExit) as stopped:
        build_parser().parse_args([*args, "--help"])
    assert stopped.value.code == 0
    return output.getvalue()


def _help_options(*args):
    options = set(re.findall(r"(?<![\w-])--?[A-Za-z][\w-]*", _help_text(*args))) - {"-m"}
    return sorted(options - {"-h", "--help"} if args else options)


COMMANDS = re.search(r"\{([^{}]+)\}", build_parser().format_usage())[1].split(",")


def test_cli_help_uses_saved_policy_wording():
    assert "publish" not in _help_text().casefold()
    for command in COMMANDS:
        assert "publish" not in _help_text(command).casefold(), command


@pytest.fixture(scope="module")
def cli_page():
    return _page("cli.md")


@pytest.fixture(scope="module")
def command_sections(cli_page):
    return {name: _code_names(body) for heading, body in _sections(cli_page) for name in _code_names([heading])}


@pytest.mark.parametrize("command", COMMANDS)
def test_command_has_heading(command, command_sections):
    assert command in command_sections


@pytest.mark.parametrize(("command", "option"), [(cmd, opt) for cmd in COMMANDS for opt in _help_options(cmd)])
def test_command_option_in_its_section(command, option, command_sections):
    assert option in command_sections[command]


@pytest.mark.parametrize("option", _help_options())
def test_program_option_on_page(option, cli_page):
    assert option in _code_names([cli_page])


def test_settings_groups_cover_model_fields_once():
    assert sorted(name for group in SETTINGS.values() for name in group) == sorted(CaseTrainingSettings.model_fields)


def _cell_code(cell):
    (span,) = cell.iter("code")
    text = "".join(span.itertext())
    assert text == "".join(cell.itertext()).strip()
    return text


@pytest.fixture(scope="module")
def settings_rows():
    rows = {}
    for heading, body in _sections(_page("settings.md")):
        title = "".join(heading.itertext())
        assert title not in rows
        (table,) = (element for element in body if element.tag == "table")
        rows[title] = [(_cell_code(row[0]).removesuffix("/"), _cell_code(row[1])) for row in table.findall("tbody/tr")]
    assert rows.keys() == SETTINGS.keys()
    return rows


@pytest.fixture(scope="module")
def setting_defaults():
    examples = {"case_folder": "case", "run_folder": "run", "budget": 1, "distance": 1, "iterations": 1, "hours": 1}
    required = {
        name: examples[name] for name, field in CaseTrainingSettings.model_fields.items() if field.is_required()
    }
    values = CaseTrainingSettings.model_validate(required).model_dump(mode="json")
    return {
        name: "required" if name in required else yaml.safe_dump(value, default_flow_style=True).splitlines()[0]
        for name, value in values.items()
    }


@pytest.mark.parametrize(
    ("heading", "name"), [(heading, name) for heading, fields in SETTINGS.items() for name in fields]
)
def test_field_and_default_in_settings_table(heading, name, setting_defaults, settings_rows):
    assert (name, setting_defaults[name]) in settings_rows[heading]


@pytest.mark.parametrize("heading", SETTINGS)
def test_settings_rows_follow_model_order(heading, settings_rows):
    expected = [name for name in CaseTrainingSettings.model_fields if name in SETTINGS[heading]]
    assert [name for name, _ in settings_rows[heading]] == expected


def _record_keys(value):
    if isinstance(value, list):
        for item in value:
            yield from _record_keys(item)
    elif isinstance(value, dict):
        for key, child in value.items():
            yield key
            if key in {"settings", "scores_by_route"} and isinstance(child, dict):
                continue
            if key == "recipes" and isinstance(child, dict):
                for scorer, recipe in child.items():
                    yield scorer
                    if not isinstance(recipe, dict):
                        yield from _record_keys(recipe)
            else:
                yield from _record_keys(child)


def test_first_training_lesson(first_training):
    _check_training_commands_succeed(first_training)
    _check_continued_training_summary(first_training)
    _check_judging_publishes_plan_file(first_training)
    _check_run_keys_match_training_records(first_training)
    _check_run_names_match_training_folder(first_training)


def _check_training_commands_succeed(first_training):
    _, results = first_training
    for result in results:
        assert result.returncode == 0, (result.args, result.stdout, result.stderr)
    assert len(results) == 4


def _check_continued_training_summary(first_training):
    run, _ = first_training
    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["iterations"] == 2
    assert len(summary["launches"]) == 2
    assert summary["status"] == "finished"


def _check_judging_publishes_plan_file(first_training):
    run, _ = first_training
    results = json.loads((run / "results.json").read_bytes())
    assert (run / results["plan_file"]).is_file()


def _check_run_keys_match_training_records(first_training):
    folder, _ = first_training
    found = set()
    for path in ("summary.json", "iterations/0002.json", "first_gains.json", "results.json"):
        found.update(_record_keys(json.loads((folder / path).read_bytes())))
    assert sorted(RUN_KEYS) == sorted(found)


def _check_run_names_match_training_folder(first_training):
    folder, _ = first_training
    names = set()
    for path in folder.iterdir():
        name = path.name
        if name.startswith(("plan-", "results-", "submitted-")):
            name = f"{name.partition('-')[0]}-…{path.suffix}"
        names.add(name)
    assert set(RUN_NAMES) == names


@pytest.fixture(scope="module")
def run_folder_spans():
    return _code_names([_page("run-folder.md")])


@pytest.mark.parametrize(
    "key", [*RUN_KEYS, "neighborhood_metric", "feature_table", "feature_table_sha256", "impala_bootstrap"]
)
def test_run_key_on_page(key, run_folder_spans):
    assert key in run_folder_spans


@pytest.mark.parametrize("name", RUN_NAMES)
def test_run_name_on_page(name, run_folder_spans):
    assert name in run_folder_spans


def test_changelog_include_starts_at_first_second_level_heading():
    lines = (PACKAGE / "CHANGELOG.md").read_text(encoding="utf-8").splitlines()
    first_heading = next(number for number, line in enumerate(lines, 1) if line.startswith("## "))
    outside, _ = page_blocks((REFERENCE / "changelog.md").read_text(encoding="utf-8"))
    includes = [line for line in outside if line.startswith('--8<-- "CHANGELOG.md')]
    assert includes == [f'--8<-- "CHANGELOG.md:{first_heading}:"']
