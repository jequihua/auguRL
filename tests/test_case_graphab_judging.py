"""Judge a known policy under the training and Graphab block recipes."""

import json
from dataclasses import replace

import pytest

from augurl.families.connectivity import study_recipe
from augurl.rl.case_judging import judge_case
from test_graphab_binding import HAVE_GRAPHAB, JAR, JAVA
from unit.test_case_judging import make_judging_run


@pytest.mark.skipif(not HAVE_GRAPHAB, reason="Graphab JAR or Java not found")
@pytest.mark.parametrize(
    ("link_settings", "expected_links"),
    [
        pytest.param({}, {}, id="legacy"),
        pytest.param(
            dict(graphab_link_set="complete", graphab_max_cost="none", graphab_threshold="none"),
            dict(link_set="complete", max_cost=None, graph_threshold=None),
            id="complete-without-limits",
        ),
    ],
)
def test_judge_block_patches_with_graphab(tmp_path, monkeypatch, link_settings, expected_links):
    folder, _, _ = make_judging_run(tmp_path, monkeypatch, patches="block", block_size=3, **link_settings)
    judge_case(folder, draws=0, random_plans=0, graphab_jar=JAR, java=JAVA, require_graphab=True)
    result = json.loads((folder / "results.json").read_bytes())
    for name in ("python_training", "graphab_study"):
        assert result["recipes"][name]["patches"] == "block"
        assert result["recipes"][name]["block_size"] == 3
    expected = replace(study_recipe(6, 0.2), patches="block", block_size=3, **expected_links)
    assert result["recipes"]["graphab_study"] == expected.to_mapping()
    assert result["baseline"]["graphab_study"]["route"] == "graphab"
    (preferred,) = result["plans"]
    assert preferred["scores"]["graphab_study"]["route"] == "graphab"
