from pathlib import Path

import pytest

from augurl.families.connectivity import study_recipe
from augurl.families.connectivity.graphab import GraphabEvaluator, graphab_paths


@pytest.mark.parametrize(
    ("jar_arg", "java_arg", "jar_env", "java_env", "expected_jar", "expected_java"),
    [
        ("arg.jar", "arg-java", "env.jar", "env-java", "arg.jar", "arg-java"),
        (None, None, "env.jar", "env-java", "env.jar", "env-java"),
        (None, None, None, None, None, "path-java"),
    ],
)
def test_graphab_path_precedence(
    tmp_path, monkeypatch, jar_arg, java_arg, jar_env, java_env, expected_jar, expected_java
):
    monkeypatch.chdir(tmp_path)
    for key, value in (("AUGURL_GRAPHAB_JAR", jar_env), ("AUGURL_JAVA", java_env)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.setattr("shutil.which", {"java": "path-java"}.__getitem__)
    jar, java = graphab_paths(jar_arg, java_arg)
    assert jar == (Path(expected_jar) if expected_jar else None)
    assert java == expected_java


def test_graphab_prepare_names_how_to_supply_missing_jar(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AUGURL_GRAPHAB_JAR", raising=False)
    with pytest.raises(FileNotFoundError) as exc:
        GraphabEvaluator(study_recipe(), java="unused-java").prepare(None)
    assert str(exc.value) == "Graphab JAR missing. Pass jar= or set AUGURL_GRAPHAB_JAR."
