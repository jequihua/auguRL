"""Collect stored Graphab 2.8.8 results into one small JSON file for the tests.

Only needed to rebuild `graphab_2_8_8.json`; the tests themselves need neither Java nor rasterio.
Kept as the record of where the stored numbers come from. It cannot be run from the development
bundle: the Graphab run folders it reads (`evidence/*/runs/`, about 270 MB) stayed in the research
project. There it is run from the project root with a Python that has rasterio:
    python tests/fixtures/build_graphab_fixtures.py

Every case is a real Graphab run kept in `evidence/`: single-cell patches, complete link set,
`-proc 1`, Windows, Temurin 17.0.21+9. Stored: capacity per cell, resistance per cell (null where a
cell cannot be entered), the kernel, and the PC (and EC where Graphab was asked for it).
"""

import csv
import json
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]
ST = "evidence/stress_test_2026-11-11/runs"
F8 = "evidence/iteration3_2026-11-10/native_graphab/runs/F8"

# name, run folder, d, p, declared nodata code of the land raster (or None)
RUNS = [
    ("block and cell, uniform resistance, d=5", f"{ST}/S1/r1_d5_pixel_before", 5, 0.5, None),
    ("after restoring a cell, habitat resistance 5, d=5", f"{ST}/S1/r5_d5_pixel_after", 5, 0.5, None),
    ("after restoring a cell, uniform resistance, d=20", f"{ST}/S1/r1_d20_pixel_after", 20, 0.5, None),
    ("50 scattered cells, mixed resistance", f"{ST}/S2/n50_complete", 20, 0.5, None),
    ("200 scattered cells, mixed resistance", f"{ST}/S2/n200_complete", 20, 0.5, None),
    ("six cells in one clump", "evidence/one_patch_2026-11-11/runs/pixel_after_join", 10, 0.5, None),
    ("wall of declared nodata with a gap", f"{F8}/wall_land_nodata_declared_cost1", 5, 0.5, 255),
    ("wall of NaN in the cost raster", f"{F8}/wall_cost_NaN_land_ok", 5, 0.5, None),
]


def last_value(path):
    return float(path.read_text().splitlines()[-1].split("\t")[-1])


def rasters(folder, nodata):
    with rasterio.open(folder / "land.tif") as f:
        land, cell = f.read(1), float(f.res[0])
    with rasterio.open(folder / "cost.tif") as f:
        cost = f.read(1).astype(float)
    if nodata is not None:
        cost[land == nodata] = np.nan  # Graphab: declared nodata cells block movement
    return land, cost, cell


def as_list(a):
    return [[None if np.isnan(v) else float(v) for v in row] for row in a]


def main():
    cases = []
    for name, rel, d, p, nodata in RUNS:
        folder = ROOT / rel
        land, cost, cell = rasters(folder, nodata)
        habitat = np.isin(land, [1, 2, 3, 4])
        case = {
            "name": name,
            "source": rel,
            "cell_size": cell,
            "d": d,
            "p": p,
            "capacity": as_list(habitat * cell * cell),
            "resistance": as_list(cost),
            "pc": last_value(folder / "p" / "PC.txt"),
        }
        if (folder / "p" / "EC.txt").exists():
            case["ec"] = last_value(folder / "p" / "EC.txt")
        cases.append(case)

    # capacities supplied to Graphab from a file (protection changes capacities, not the graph)
    folder = ROOT / ST / "S5" / "quadratic_form"
    land, cost, cell = rasters(folder, None)
    with rasterio.open(folder / "p" / "patches.tif") as f:
        ids = f.read(1)[1:-1, 1:-1]  # Graphab adds a one-cell border
    for trial in (0, 3, 5):
        with open(folder / f"capa_{trial}.csv", newline="") as f:
            capa = {int(r["Id"]): float(r["Capa"]) for r in csv.DictReader(f)}
        capacity = np.zeros(land.shape)
        for pid, value in capa.items():
            capacity[ids == pid] = value
        cases.append(
            {
                "name": f"supplied capacities, plan {trial}",
                "source": f"{ST}/S5/quadratic_form (capa_{trial}.csv)",
                "cell_size": cell,
                "d": 10,
                "p": 0.5,
                "capacity": as_list(capacity),
                "resistance": as_list(cost),
                "pc": last_value(folder / "p" / f"PC_{trial}.txt"),
                "nodes": as_list((ids > 0).astype(float)),
            }
        )

    out = Path(__file__).with_name("graphab_2_8_8.json")
    out.write_text(json.dumps({"graphab": "2.8.8, jar sha256 8830e486...3221456, -proc 1", "cases": cases}))
    print(f"{len(cases)} cases -> {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
