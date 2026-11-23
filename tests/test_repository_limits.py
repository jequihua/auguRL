"""Keep private Ray and Gymnasium access inside the compatibility module."""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]


def private_accesses(tree, owned_names):
    """Reject private dependency accesses, exempting package-owned attributes.

    Checking all receivers also catches aliases and unannotated callback/test
    arguments.
    """
    failures = []
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
            modules += [f"{node.module}.{alias.name}" for alias in node.names]
        for module in modules:
            parts = module.split(".")
            if parts[0] in {"ray", "gymnasium"} and any(
                part.startswith("_") or part in {"internal", "private"} for part in parts[1:]
            ):
                failures.append((node.lineno, module))
        attribute = node.attr if isinstance(node, ast.Attribute) else None
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            if name in {"getattr", "setattr", "hasattr", "delattr"} and len(node.args) >= 2:
                argument = node.args[1]
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    attribute = argument.value
        if attribute and attribute.startswith("_") and not attribute.startswith("__"):
            if attribute not in owned_names:
                failures.append((node.lineno, attribute))
    return failures


def test_ray_and_gymnasium_private_access_stays_in_compatibility_module():
    sources = {
        path: ast.parse(path.read_text(encoding="utf-8"))
        for directory in ("src", "tests")
        for path in (PACKAGE / directory).rglob("*.py")
    }
    compat = PACKAGE / "src/augurl/rl/ray_compat.py"
    # The package owns these methods and fields; they are not private library APIs.
    owned = {
        node.name
        for path, tree in sources.items()
        if path.is_relative_to(PACKAGE / "src") and path != compat
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    owned.update(
        node.attr
        for path, tree in sources.items()
        if path.is_relative_to(PACKAGE / "src") and path != compat
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Store)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )
    owned.update(
        node.target.id
        for path, tree in sources.items()
        if path.is_relative_to(PACKAGE / "src") and path != compat
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    )
    violations = {}
    for path, tree in sources.items():
        if path == compat:
            continue
        found = private_accesses(tree, owned)
        if found:
            violations[path.relative_to(PACKAGE).as_posix()] = found
    assert not violations, violations
    for forbidden in (
        "from ray._private import worker",
        "import ray.train._internal.storage",
        "from ray import _private",
        "alias._done_episodes_for_metrics",
        "getattr(alias, '_np_random')",
        "patch.setattr(alias, '_learner', None)",
    ):
        assert private_accesses(ast.parse(forbidden), owned), forbidden
