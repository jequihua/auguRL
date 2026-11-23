import ast
from pathlib import Path

import augurl


def test_package_does_not_locate_inputs_from_source_files():
    for path in Path(augurl.__file__).parent.rglob("*.py"):
        assert "__file__" not in path.read_text(encoding="utf-8"), path


def test_package_is_independent_of_studies():
    package = Path(augurl.__file__).parent
    for path in package.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for number, line in enumerate(source.lower().splitlines(), 1):
            assert "gecot" not in line and "prioriti" not in line, f"{path}:{number}"
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                modules = [node.module]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # A dynamic import can name an external study module in a string.
                modules = [node.value]
            else:
                continue
            assert all(m.split(".")[0] != "experiments" for m in modules), f"{path}:{node.lineno}"
