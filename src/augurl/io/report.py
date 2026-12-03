"""Rebuild a comparison table from ordinary run folders, without rerunning solvers."""

import csv
import json
from collections.abc import Iterable
from pathlib import Path

TABLE_FIELDS = (
    "method",
    "seed",
    "instance_id",
    "objective",
    "indicators",
    "domain_area",
    "account_balances",
    "evaluations",
    "seconds",
)


def rebuild_table(run_folders: str | Path | Iterable[str | Path], output: str | Path | None = None) -> list[dict]:
    """Read one comparison row per recorded final plan.

    Parameters
    ----------
    run_folders : path or iterable of paths
        One run folder or a series in the desired order. Each must contain
        `plans.jsonl` with the recorded measurements.
    output : str or Path or None
        Optional CSV file to write or replace. Dictionary values become
        JSON cells and a missing instance ID becomes an empty cell.

    Returns
    -------
    list of dict
        Rows in folder and record order with the method, seed, instance ID,
        objective, signals, domain area, remaining balances, score-request
        count and solver time in seconds. Missing instance IDs are `None`.
    """
    if isinstance(run_folders, (str, Path)):
        run_folders = [run_folders]
    rows = []
    for folder in run_folders:
        with (Path(folder) / "plans.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                plan = json.loads(line)
                plan.setdefault("instance_id", None)
                rows.append({field: plan[field] for field in TABLE_FIELDS})
    if output is not None:
        with Path(output).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=TABLE_FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: json.dumps(value, sort_keys=True, allow_nan=False) if isinstance(value, dict) else value
                        for key, value in row.items()
                    }
                )
    return rows
