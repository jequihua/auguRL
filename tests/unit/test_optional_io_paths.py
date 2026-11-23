import json
import re
from contextlib import closing
from unittest.mock import Mock

import numpy as np
import pytest
import rasterio
import shapefile

from augurl.families.connectivity.recipe import training_recipe
from augurl.io import RunConfig, RunLog, load_problem, runlog
from augurl.io.footprints import load_footprints
from augurl.io.load import CaseIdentity
from augurl.io.synthetic import write_synthetic_case


def test_uncached_footprints_match_kept_arrays_and_source_hash(tmp_path):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    candidate_file = case / "case_candidates.shp"
    with rasterio.open(case / "case_habitat.tif") as habitat:
        shape, transform = habitat.shape, habitat.transform
    inputs = set(tmp_path.rglob("*"))
    fresh = load_footprints(candidate_file, shape, transform)
    assert set(tmp_path.rglob("*")) == inputs
    assert fresh.cache_path is None
    assert not fresh.cache_hit

    folder = tmp_path / "footprints"
    written = load_footprints(candidate_file, shape, transform, cache_dir=folder)
    kept = load_footprints(candidate_file, shape, transform, cache_dir=folder)
    assert written.cache_path.parent == folder
    assert not written.cache_hit
    assert kept.cache_hit
    assert re.fullmatch(r"[0-9a-f]{64}", fresh.source_hash)
    for result in (written, kept):
        assert fresh.source_hash == result.source_hash
        for name in ("cells", "fractions", "starts", "outside_areas"):
            np.testing.assert_array_equal(getattr(fresh, name), getattr(result, name))


def test_uncached_case_identity_refuses_changed_candidate_attribute(tmp_path):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    dbf = case / "case_candidates.dbf"

    def write_attributes(first_cost):
        with shapefile.Writer(dbf=str(dbf)) as writer:
            writer.field("id", "N", decimal=0)
            writer.field("cost", "N", decimal=0)
            for unit_id, cost in enumerate((first_cost, 1, 1, 1)):
                writer.record(unit_id, cost)

    write_attributes(2)
    identity = CaseIdentity()
    with closing(load_problem(case, 2, training_recipe(), case_identity=identity)):
        pass
    write_attributes(3)
    with pytest.raises(ValueError, match="case_folder inputs differ"):
        with closing(load_problem(case, 2, training_recipe(), case_identity=identity)):
            pass


def test_run_without_repository_records_no_commit(tmp_path, monkeypatch):
    git = Mock()
    monkeypatch.setattr(runlog.subprocess, "check_output", git)
    config = RunConfig(name="local", methods=[{"name": "random"}])
    with RunLog(tmp_path, config) as run:
        pass
    git.assert_not_called()
    versions = json.loads((run.folder / "versions.txt").read_text())
    assert versions["git_commit"] is None
