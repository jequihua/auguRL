"""Import selected case measurements once and check their saved values on replay."""

import csv
import hashlib
import json
import re
from typing import NamedTuple

import numpy as np
from pydantic import field_validator

from augurl.io.config import MAX_ENV_RUNNERS, _ConfigModel
from augurl.io.load import _case_id_field, _dbf_id

from .unit_columns import check_definition, check_names, checked_id, finite_value, in_unit_order

_PRESET = {
    "selected",
    "available",
    "restorable_cells",
    "starting_fraction",
    "mean_resistance",
    "first_gain",
    "relative_cost",
    "selected_fraction",
    "surroundings",
    "plan_surroundings",
}
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_SETTINGS = {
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
}
_GRAPHAB = {"graphab_link_set", "graphab_max_cost", "graphab_threshold"}
_INPUTS = {"case_sha256", "unit_ids", "empty_objective", "gains", "gain_scale"}


class FeatureTable(_ConfigModel):
    """Select fixed measurements to append to the restoration observations.

    Attributes
    ----------
    file : str
        CSV filename in the case folder. The first preparation joins its
        `unit_id` column to the numeric `candidate_` or `id` field.
    columns : tuple[str, ...]
        Measurement names in policy order. Each candidate needs one
        finite value per column, including unavailable candidates.
    definition : str
        Version label for the meaning, units and transformations of
        these measurements. Start a new run to change them.
    """

    file: str
    columns: tuple[str, ...]
    definition: str

    @field_validator("file")
    @classmethod
    def _filename(cls, value):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\.csv", value):
            raise ValueError("feature_table file must be a local CSV filename ending in .csv")
        return value

    @field_validator("columns", mode="before")
    @classmethod
    def _ordered(cls, value):
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError("feature_table requires a nonempty list of columns")
        check_names(value, _PRESET)
        if any(name.casefold().startswith(("surroundings_", "plan_surroundings_")) for name in value):
            raise ValueError("reserved restoration column prefix")
        return tuple(value)

    @field_validator("definition")
    @classmethod
    def _version(cls, value):
        check_definition(value)
        return value


class PreparedTable(NamedTuple):
    rows: np.ndarray
    sha256: str
    scores: int
    processes: int
    seconds: float


def _header(labels, columns):
    if any(not label or label.strip() != label for label in labels):
        raise ValueError("empty or padded feature_table header")
    if len(set(map(str.casefold, labels))) != len(labels):
        raise ValueError("duplicate feature_table header")
    if "unit_id" not in labels or not set(columns) <= set(labels):
        raise ValueError("feature_table needs unit_id and all requested columns with exact spelling")
    return labels.index("unit_id"), [labels.index(name) for name in columns]


def _csv_rows(reader, columns):
    labels = next(reader, [])
    key, positions = _header(labels, columns)
    for row in reader:
        if len(row) != len(labels):
            raise ValueError(f"wrong feature_table row width at line {reader.line_num}")
        if not re.fullmatch(r"0|[1-9][0-9]*", row[key]):
            raise ValueError(f"invalid unit_id at line {reader.line_num}")
        values = []
        for index in positions:
            if not _DECIMAL.fullmatch(row[index]):
                raise ValueError(f"invalid measurement in {labels[index]} at line {reader.line_num}")
            values.append(finite_value(float(row[index])))
        yield int(row[key]), values


def read_table(settings, units):
    spec = settings.feature_table
    if spec is None:
        return None
    field = _case_id_field(units.attributes)
    if field is None or tuple(checked_id(_dbf_id(i)) for i in units.attributes[field]) != units.ids:
        raise ValueError("feature_table needs a numeric candidate_ or id field matching the unit IDs")
    folder = settings.case_folder.resolve()
    path = (folder / spec.file).resolve(strict=True)
    if not path.is_relative_to(folder) or not path.is_file():
        raise ValueError("feature_table must be a regular file inside the case folder")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        try:
            rows = _csv_rows(csv.reader(stream, strict=True), spec.columns)
            return in_unit_order(units.ids, rows)
        except csv.Error as error:
            raise ValueError("invalid feature_table CSV") from error


def _table_digest(settings, record, values):
    fields = _SETTINGS | _GRAPHAB if settings.producer == "graphab" else _SETTINGS
    recipe = settings.model_dump(mode="json", include=fields)
    inputs = {key: record[key] for key in _INPUTS}
    payload = ["unit-table-v1", recipe, inputs, values]
    return hashlib.sha256(json.dumps(payload, allow_nan=False, sort_keys=True).encode("utf-8")).hexdigest()


def _prepare_table(settings, record, values):
    digest = _table_digest(settings, record, values)
    rows = np.asarray(values, dtype=np.float64).reshape(len(values), len(settings.feature_table.columns))
    return PreparedTable(rows, digest, record["scores"], record["processes"], record["seconds"])


def add_table(settings, record, values):
    if values is None:
        return None
    table = _prepare_table(settings, record, values)
    record["feature_table"] = {"values": values, "sha256": table.sha256}
    return table


def check_table_summary(summary):
    """Only a launch with all its initial counts can still be waiting to bind the table."""
    for key in ("scores_first_gains", "scores_empty_plan", "scores_best_policy", "scores_total"):
        value = summary.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"missing or invalid {key} in summary.json")
    iterations = summary["iterations"]
    total = summary["scores_total"]
    counted = summary["scores_first_gains"] + summary["scores_empty_plan"] + summary["scores_best_policy"]
    if total < counted or (iterations == 0 and total != counted) or summary["scores_best_policy"] > iterations:
        raise ValueError("inconsistent score counts in summary.json")
    if "feature_table_sha256" not in summary and (iterations or total):
        raise ValueError("feature_table_sha256 is missing from summary.json")


def check_binding(summary, table, *, required=False):
    check_table_summary(summary)
    if not required and "feature_table_sha256" not in summary:
        return
    if summary.get("feature_table_sha256") != table.sha256:
        raise ValueError("feature_table_sha256 is missing or differs from the prepared table")
    if summary["scores_first_gains"] != table.scores:
        raise ValueError("scores_first_gains in summary.json differs from scores in first_gains.json")
    if summary["scores_empty_plan"] < 1 + table.processes:
        raise ValueError("scores_empty_plan in summary.json omits preparation requests")


def check_statistics(record, *, with_gains):
    """Check the preparation fields outside the measurement checksum."""
    scores = record.get("scores")
    limit = len(record["unit_ids"]) if with_gains else 0
    if type(scores) is not int or not 0 <= scores <= limit:
        raise ValueError("invalid scores in first_gains.json")
    processes = record.get("processes")
    if type(processes) is not int or processes == 1 or not 0 <= processes <= min(scores, MAX_ENV_RUNNERS):
        raise ValueError("invalid processes in first_gains.json")
    try:
        seconds = finite_value(record.get("seconds"))
    except ValueError as error:
        raise ValueError("invalid seconds in first_gains.json") from error
    if seconds < 0 or (scores == 0 and seconds != 0):
        raise ValueError("invalid seconds in first_gains.json")
    return scores, processes, seconds


def _check_inputs(record, settings):
    keys = _INPUTS | {"scores", "seconds", "processes", "feature_table"}
    if settings.neighborhood_metric == "grid":
        keys.add("neighborhood_metric")
    if record.keys() != keys:
        raise ValueError("unexpected or missing keys in first_gains.json")
    ids = record["unit_ids"]
    if not isinstance(ids, list) or len({checked_id(i) for i in ids}) != len(ids):
        raise ValueError("invalid unit IDs in first_gains.json")
    identity = record["case_sha256"]
    if not isinstance(identity, str) or not re.fullmatch("[0-9a-f]{64}", identity):
        raise ValueError("invalid case identity in first_gains.json")
    scale = "relative_to_empty" if finite_value(record["empty_objective"]) else "absolute"
    if record["gain_scale"] != scale:
        raise ValueError("invalid gain scale in first_gains.json")
    gains = record["gains"]
    if "first_gain" in settings.feature_groups:
        if not isinstance(gains, list) or len(gains) != len(ids):
            raise ValueError("invalid gains in first_gains.json")
        for gain in gains:
            finite_value(gain)
    elif gains is not None:
        raise ValueError("unexpected gains in first_gains.json")
    check_statistics(record, with_gains=gains is not None)


def load_table(settings, record, folder, *, require_binding):
    spec = getattr(settings, "feature_table", None)
    if spec is None:
        if "feature_table" in record:
            raise ValueError("first_gains.json has an unrequested feature_table")
        return None
    _check_inputs(record, settings)
    saved = record["feature_table"]
    if not isinstance(saved, dict) or saved.keys() != {"values", "sha256"}:
        raise ValueError("invalid feature_table in first_gains.json")
    values = saved["values"]
    if not isinstance(values, list) or len(values) != len(record["unit_ids"]):
        raise ValueError("wrong feature_table row count")
    rows = []
    for row in values:
        if not isinstance(row, list) or len(row) != len(spec.columns):
            raise ValueError("wrong feature_table column count")
        rows.append([finite_value(value) for value in row])
    table = _prepare_table(settings, record, rows)
    if table.sha256 != saved["sha256"]:
        raise ValueError("feature_table checksum does not match the saved values and recipe")
    path = folder / "summary.json"
    if require_binding or path.exists() or (folder / ".training.lock").exists():
        check_binding(json.loads(path.read_bytes()), table, required=require_binding)
    return table
