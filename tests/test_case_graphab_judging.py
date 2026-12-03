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


@pytest.mark.skipif(not HAVE_GRAPHAB, reason="Graphab JAR or Java not found")
def test_judge_replaces_missing_jar_of_graphab_training_scorer(tmp_path, monkeypatch):
    folder, _, _ = make_judging_run(tmp_path, monkeypatch, producer="graphab", graphab_jar=JAR, java=JAVA)
    path = folder / "settings.json"
    saved = json.loads(path.read_bytes())
    missing = tmp_path / "missing.jar"
    saved["graphab_jar"] = str(missing)
    path.write_text(json.dumps(saved), encoding="utf-8")

    result = judge_case(folder, draws=0, random_plans=0, graphab_jar=JAR, java=JAVA)
    assert result["producer"] == "graphab"
    assert result["graphab"]["status"] == "found"
    with pytest.raises(ValueError) as error:
        judge_case(folder, draws=0, random_plans=0)
    assert str(error.value) == f"the Graphab training scorer needs its tools: Graphab JAR not found: {missing}"
