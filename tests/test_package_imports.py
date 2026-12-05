"""The package skeleton and the boundary around optional RL dependencies."""

import importlib
import re
import subprocess
import sys
import textwrap
import tomllib
from datetime import datetime
from pathlib import Path

import augurl


def test_package_version_matches_project_file():
    with (Path(__file__).parents[1] / "pyproject.toml").open("rb") as stream:
        assert augurl.__version__ == tomllib.load(stream)["project"]["version"]


def test_release_files_match_project_version_and_date():
    root = Path(__file__).parents[1]
    with (root / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    citation = (root / "CITATION.cff").read_text(encoding="utf-8").splitlines()
    assert [line for line in citation if line.startswith("version: ")] == [f"version: {version}"]

    changes = (root / "CHANGELOG.md").read_text(encoding="utf-8").splitlines()
    heading = next(i for i, line in enumerate(changes) if re.fullmatch(r"## [0-9]+\.[0-9]+\.[0-9]+", line))
    assert changes[heading] == f"## {version}"
    assert changes[heading + 1] == ""
    date_line = changes[heading + 2]
    assert re.fullmatch(r"[1-9][0-9]? [A-Z][a-z]+ [0-9]{4}\.", date_line)
    date = datetime.strptime(date_line[:-1], "%d %B %Y").date()
    assert [line for line in citation if line.startswith("date-released:")] == [f'date-released: "{date.isoformat()}"']


def test_architecture_packages_import():
    for name in ("core", "evaluate", "objective", "solve", "rl", "io"):
        package = importlib.import_module(f"augurl.{name}")
        assert package.__path__


def test_core_import_loads_no_other_augurl_packages():
    script = textwrap.dedent("""\
        import sys

        import augurl.core

        loaded = sorted(name for name in sys.modules
                        if name.startswith("augurl.")
                        and name != "augurl.core"
                        and not name.startswith("augurl.core."))
        assert not loaded, loaded
        """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_non_rl_modules_import_without_rl_dependencies():
    # iter_modules lets us prune rl before importing it; walk_packages would
    # import each package itself while discovering its children.
    script = textwrap.dedent("""\
        import importlib
        import pkgutil
        import sys

        import augurl

        def import_tree(package):
            for info in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
                if info.name == "augurl.rl" or info.name.startswith("augurl.rl."):
                    continue
                module = importlib.import_module(info.name)
                if info.ispkg:
                    import_tree(module)

        import_tree(augurl)
        forbidden = ("gymnasium", "ray", "torch", "augurl.rl")
        loaded = sorted(name for name in sys.modules
                        if any(name == root or name.startswith(root + ".")
                               for root in forbidden))
        assert not loaded, loaded
        """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_installed_rl_libraries_import():
    import gymnasium
    import ray
    import ray.rllib
    import torch

    for library in (gymnasium, ray, torch):
        assert library.__version__
    assert ray.rllib.__name__ == "ray.rllib"
    print(f"gymnasium={gymnasium.__version__}, ray={ray.__version__}, torch={torch.__version__}")
