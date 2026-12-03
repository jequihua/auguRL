"""Check public docstrings against their definitions in the package source."""

import ast
import dataclasses
import re
from functools import cache
from itertools import pairwise
from pathlib import Path

import pytest
from public_api import public_names

SOURCE = Path(__file__).resolve().parents[2] / "src"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


@cache
def _module_body(module):
    path = SOURCE.joinpath(*module.split("."))
    source = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
    return ast.parse(source.read_text(encoding="utf-8")).body


def _class_members(body):
    for item in body:
        if isinstance(item, ast.If):
            yield from _class_members(item.body)
            yield from _class_members(item.orelse)
        elif isinstance(item, FUNCTIONS):
            yield item


def _definitions():
    for entry in public_names():
        module, name = entry.definition.rsplit(".", 1)
        body = _module_body(module)
        if entry.public == "augurl.evaluate.EVALUATORS":
            index = next(
                i
                for i, node in enumerate(body)
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name
            )
            following = body[index + 1 : index + 2]
            doc = following[0].value if following and isinstance(following[0], ast.Expr) else None
            yield pytest.param(
                None, entry.value, doc.value if isinstance(doc, ast.Constant) else None, False, id=entry.public
            )
            continue
        node = next(node for node in body if isinstance(node, (*FUNCTIONS, ast.ClassDef)) and node.name == name)
        yield pytest.param(node, entry.value, ast.get_docstring(node), True, id=entry.public)
        if isinstance(node, ast.ClassDef):
            for method in _class_members(node.body):
                if not method.name.startswith("_"):
                    yield pytest.param(
                        method, None, ast.get_docstring(method), False, id=f"{entry.public}.{method.name}"
                    )


def _sections(doc):
    lines = doc.splitlines()
    headings = [i for i in range(len(lines) - 1) if lines[i].strip() and re.fullmatch(r"-+", lines[i + 1])]
    return {
        lines[start]: [line.strip().partition(" :")[0] for line in lines[start + 2 : end]]
        for start, end in pairwise([*headings, len(lines)])
    }


def _parameters(args):
    names = [arg.arg for arg in (*args.posonlyargs, *args.args) if arg.arg not in {"self", "cls"}]
    if args.vararg:
        names.append("*" + args.vararg.arg)
    names.extend(arg.arg for arg in args.kwonlyargs)
    if args.kwarg:
        names.append("**" + args.kwarg.arg)
    return names


def _check_parameters(args, sections):
    expected = _parameters(args)
    actual = [name for name in sections.get("Parameters", []) if name in expected]
    assert actual == expected


def _own_nodes(node):
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (*FUNCTIONS, ast.ClassDef, ast.Lambda)):
            yield child
            yield from _own_nodes(child)


def test_public_docstrings_use_saved_policy_wording():
    for definition in _definitions():
        _, _, doc, _ = definition.values
        assert "publish" not in doc.casefold(), definition.id


@pytest.mark.parametrize(("node", "value", "doc", "top_level"), list(_definitions()))
def test_public_docstring(node, value, doc, top_level):
    assert isinstance(doc, str) and doc.strip()
    assert doc.splitlines()[0].endswith(".")
    sections = _sections(doc)
    if isinstance(node, ast.ClassDef):
        if dataclasses.is_dataclass(value):
            declared = set(sections.get("Attributes", []) + sections.get("Parameters", []))
            for field in dataclasses.fields(value):
                if not field.name.startswith("_"):
                    assert field.name in declared, field.name
        for field in getattr(value, "model_fields", {}):
            assert field in sections.get("Attributes", []), field
        for method in _class_members(node.body):
            if method.name == "__init__":
                _check_parameters(method.args, sections)
    elif isinstance(node, FUNCTIONS):
        _check_parameters(node.args, sections)
        is_property = any(isinstance(d, ast.Name) and d.id == "property" for d in node.decorator_list)
        if is_property:
            assert "Returns" not in sections and "Yields" not in sections
        for statement in _own_nodes(node):
            if not is_property and isinstance(statement, ast.Return) and statement.value is not None:
                assert "Returns" in sections
            if not is_property and isinstance(statement, (ast.Yield, ast.YieldFrom)):
                assert "Yields" in sections
            if top_level and isinstance(statement, ast.Raise) and isinstance(statement.exc, ast.Call):
                exception = statement.exc.func
                if isinstance(exception, ast.Name):
                    assert exception.id in sections.get("Raises", []), exception.id
