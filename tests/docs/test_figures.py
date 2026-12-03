"""Check each manual figure against its brief, its page and its source data."""

import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
from fractions import Fraction
from functools import partial
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

PACKAGE = Path(__file__).resolve().parents[2]
WORKSHOP = PACKAGE / "docs" / "figures"
MANUAL = PACKAGE / "docs" / "manual"
DRAWINGS = MANUAL / "figures"
SVG = "{http://www.w3.org/2000/svg}"
TEXT = {SVG + "text", SVG + "tspan"}
NUMBER = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
SEPARATOR = r"(?:\s*,\s*|\s+)"
COLOUR_PROPERTIES = {"fill", "stroke", "stop-color", "color", "flood-color"}
STYLE_PROPERTIES = COLOUR_PROPERTIES | {
    "font-family",
    "font-size",
    "font-weight",
    "opacity",
    "stroke-dasharray",
    "stroke-dashoffset",
    "stroke-linecap",
    "stroke-linejoin",
    "stroke-opacity",
    "stroke-width",
    "text-anchor",
}
PLAIN_DECLARATION = re.compile(r"[ \t\r\n]*([a-z-]+)[ \t\r\n]*:([A-Za-z0-9#.,% \t\r\n-]*)")
PLAIN_RULES = re.compile(r"(?:[A-Za-z0-9*.#,>_ \t\r\n-]*\{[^{}]*\})*[ \t\r\n]*")


@pytest.fixture(params=sorted(DRAWINGS.glob("*.svg")), ids=lambda path: path.stem, scope="module")
def drawing(request):
    return request.param


@pytest.fixture(scope="module")
def svg(drawing):
    return drawing.read_bytes()


@pytest.fixture(scope="module")
def builder(tmp_path_factory):
    with pytest.MonkeyPatch.context() as env:
        env.setenv("MPLCONFIGDIR", str(tmp_path_factory.mktemp("matplotlib")))
        yield runpy.run_path(str(WORKSHOP / "build.py"))


@pytest.fixture(scope="module")
def brief(drawing):
    path = WORKSHOP / drawing.stem / "brief.md"
    assert path.is_file(), path
    introduction, *sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    heading = introduction.splitlines()[0]
    assert heading.startswith("# Figure: ")
    content = {"title": heading.removeprefix("# Figure: ")}
    for section in sections:
        name, _, body = section.partition("\n")
        content[name] = " ".join(line.strip() for line in body.splitlines() if line.strip())
    return content


@pytest.fixture(scope="module")
def pages():
    return {path: path.read_text(encoding="utf-8") for path in MANUAL.rglob("*.md")}


def _svg_root(svg):
    assert ET.fromstring(svg).tag == SVG + "svg"


def _dimensions(svg):
    root = ET.fromstring(svg)
    values = re.split(SEPARATOR, root.get("viewBox", "").strip())
    assert len(values) == 4
    assert all(re.fullmatch(NUMBER, value) for value in values)
    assert float(values[2]) == 720
    width = root.get("width", "720").strip()
    assert re.fullmatch(NUMBER, width)
    assert float(width) == 720


def _accessible_text(svg, title, alternative):
    children = ET.fromstring(svg)[:2]
    assert [element.tag for element in children] == [SVG + "title", SVG + "desc"]
    for element, expected in zip(children, (title, alternative), strict=True):
        actual = "".join(element.itertext())
        assert actual.split() == expected.split()


def _elements(svg, generated):
    forbidden = {"script", "foreignObject", "image"}
    if not generated:
        forbidden.add("style")
    for element in ET.fromstring(svg).iter():
        assert element.tag.rsplit("}", 1)[-1] not in forbidden
        if not generated:
            assert all(name.rsplit("}", 1)[-1] != "style" for name in element.attrib)


def _local_references(svg):
    source = re.sub(r'xmlns(:[a-z]+)?="[^"]*"', "", svg.decode("utf-8"))
    for token in ("http:", "https:", "data:", "@import", "<!DOCTYPE"):
        assert token not in source
    assert not re.search(r"url\((?!#)", source)


def _readable_type(svg):
    source = svg.decode("utf-8")
    assert "font:" not in source
    for size in re.findall(r"""font-size\s*[:=]\s*["']?\s*([0-9.]+)""", source):
        assert float(size) >= 13
    rotation = rf"rotate\(\s*{NUMBER}(?:{SEPARATOR}{NUMBER}{SEPARATOR}{NUMBER})?\s*\)"
    for element in ET.fromstring(svg).iter():
        if "transform" in element.attrib:
            if element.tag in TEXT:
                assert re.fullmatch(rotation, element.attrib["transform"].strip())
            for child in element:
                assert all(descendant.tag not in TEXT for descendant in child.iter())


def _resistance_shade(colour, low, high):
    # Intersect the shares allowed by each channel, including both endpoints.
    first, last = 0, 1
    for channel, start, end in zip(colour, low, high, strict=True):
        offset = channel - start
        if start == end:
            if abs(offset) > 1:
                return False
            continue
        limits = sorted((Fraction(offset - 1, end - start), Fraction(offset + 1, end - start)))
        first = max(first, limits[0])
        last = min(last, limits[1])
    return first <= last


def _plain_declarations(text):
    """Read style text of the plain form that the drawings use; any other text is refused."""
    for part in text.split(";"):
        if part.strip(" \t\r\n"):
            declaration = PLAIN_DECLARATION.fullmatch(part)
            assert declaration and declaration[1] in STYLE_PROPERTIES, part
            yield declaration.groups()


def _style_declarations(element):
    yield from element.attrib.items()
    for name, value in element.attrib.items():
        if name.rsplit("}", 1)[-1] == "style":
            yield from _plain_declarations(value)
    if element.tag.rsplit("}", 1)[-1] == "style":
        rules = element.text or ""
        assert len(element) == 0 and PLAIN_RULES.fullmatch(rules), rules
        for block in re.findall(r"\{([^{}]*)\}", rules):
            yield from _plain_declarations(block)


def _figure_style(svg):
    guide = (WORKSHOP / "STYLE.md").read_text(encoding="utf-8")
    table = guide.split("## Palette and Marks\n\n", 1)[1].split("\n\n", 1)[0]
    palette = {
        role: bytes.fromhex(digits)
        for role, digits in re.findall(r"^\| ([^|]+?) \| `#([a-fA-F0-9]{6})` \|", table, re.MULTILINE)
    }
    for element in ET.fromstring(svg).iter():
        for name, value in _style_declarations(element):
            value = value.strip(" \t\r\n")
            if name == "font-size":
                assert re.fullmatch(r"(14|16|18)(px)?", value), value
            elif name in COLOUR_PROPERTIES and value != "none":
                assert re.fullmatch(r"#[a-fA-F0-9]{6}", value), value
                colour = bytes.fromhex(value[1:])
                assert colour in palette.values() or _resistance_shade(
                    colour, palette["Low resistance"], palette["High resistance"]
                ), value


def _byte_size(svg):
    assert len(svg) <= 200_000


def test_svg_root(svg):
    _svg_root(svg)


def test_svg_dimensions(svg):
    _dimensions(svg)


def test_svg_title_and_description(svg, brief):
    _accessible_text(svg, brief["title"], brief["Alternative Text"])


def test_svg_elements(svg, drawing, builder):
    draw = builder.get("draw_" + drawing.stem.replace("-", "_"))
    _elements(svg, generated=callable(draw))


def test_svg_references_are_local(svg):
    _local_references(svg)


def test_svg_type_is_readable(svg):
    _readable_type(svg)


def test_svg_colours_and_type_sizes_match_style_guide(svg):
    _figure_style(svg)


def test_svg_byte_size(svg):
    _byte_size(svg)


def _label_parts(element):
    # A child's tail belongs to its parent. Descriptive children can hold
    # accessible text that is never painted as part of the label.
    if element.tag in TEXT and element.text:
        yield element.text
    for child in element:
        yield from _label_parts(child)
        if element.tag in TEXT and child.tail:
            yield child.tail


def test_svg_labels_match_whole_text_elements(svg, drawing, brief):
    required = re.findall(r"`([^`]+)`", brief["Labels"])
    data = WORKSHOP / drawing.stem / "data.json"
    if data.is_file():
        required.extend(json.loads(data.read_text(encoding="utf-8"))["labels"])
    labels = {" ".join(" ".join(_label_parts(node)).split()) for node in ET.fromstring(svg).iter(SVG + "text")}
    for label in required:
        assert label in labels


def test_svg_appears_once_on_its_page(drawing, brief, pages):
    page = MANUAL / re.findall(r"`([^`]+)`", brief["Where It Stands"])[0]
    relative = Path(os.path.relpath(drawing, page.parent)).as_posix()
    block = (
        '\n\n<figure markdown="span">\n'
        f'  ![{brief["Alternative Text"]}]({relative}){{ width="720" }}\n'
        f"  <figcaption>{brief['Caption']}</figcaption>\n"
        "</figure>\n\n"
    )
    assert block in pages[page]
    assert sum(source.count(f"figures/{drawing.name}") for source in pages.values()) == 1


def test_every_figure_named_on_a_page_exists(pages):
    for page, source in pages.items():
        for name in re.findall(r"""\bfigures/([^/\s<>"'`()\[\]]+\.svg)\b""", source):
            assert (DRAWINGS / name).is_file(), (page, name)


def test_manual_figure_inventory():
    diagrams = {"problem-to-plan", "kinds-of-problems", "train-command", "problem-parts", "episode", "run-folder"}
    package_data = {
        "case-map",
        "plan-before-after",
        "greedy-steps",
        "cost-to-probability",
        "pairs-add-up",
        "designation-plans",
        "front",
        "preferences-on-front",
    }
    recorded_data = {"judged-table"}
    for name in diagrams | package_data | recorded_data:
        assert (DRAWINGS / f"{name}.svg").is_file(), name
        assert (WORKSHOP / name / "brief.md").is_file(), name
    for name in package_data | recorded_data:
        assert (WORKSHOP / name / "data.json").is_file(), name


@pytest.mark.parametrize("path", sorted(WORKSHOP.glob("*/data.json")), ids=lambda path: path.parent.name)
def test_figure_data_matches_source(path, builder, tmp_path, monkeypatch):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["figure"] == path.parent.name
    assert data["source"] in {"package", "recorded"}
    if data["source"] == "package":
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        make_data = builder["data_" + path.parent.name.replace("-", "_")]
        assert json.loads(json.dumps(make_data())) == data


@pytest.mark.parametrize("options", [("check",), ("format", "--check")], ids=["lint", "format"])
def test_figures_ruff(options):
    result = subprocess.run(
        [sys.executable, "-m", "ruff", *options, "docs/figures", "--no-cache"],
        cwd=PACKAGE,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("check", "old", "new"),
    [
        pytest.param(_svg_root, "/svg>", "/g>", id="malformed-xml"),
        pytest.param(_svg_root, "www.w3.org/2000/svg", "other", id="namespace"),
        pytest.param(_dimensions, "0 0 720 30", "0 0 720", id="viewbox-length"),
        pytest.param(_dimensions, "720 30", "720 height", id="viewbox-number"),
        pytest.param(_dimensions, "720 30", "360 30", id="viewbox-width"),
        pytest.param(_dimensions, 'width="720"', 'width="360"', id="width"),
        pytest.param(partial(_accessible_text, title="Map", alternative="Case"), "Map", "Plan", id="title"),
        pytest.param(partial(_accessible_text, title="Map", alternative="Case"), "Case", "Grid", id="description"),
        pytest.param(partial(_accessible_text, title="Map", alternative="Case"), "<title>", "<g/><title>", id="order"),
        pytest.param(partial(_elements, generated=True), "<g/>", "<foreignObject/>", id="foreign-object"),
        pytest.param(partial(_elements, generated=True), "<g/>", "<script/>", id="script"),
        pytest.param(partial(_elements, generated=True), "<g/>", "<image/>", id="image"),
        pytest.param(partial(_elements, generated=False), "<g/>", "<style/>", id="diagram-style"),
        pytest.param(partial(_elements, generated=False), "<g/>", '<g style="fill:none"/>', id="diagram-attribute"),
        pytest.param(_local_references, "<g/>", '<g fill="url(paint)"/>', id="nonlocal-paint"),
        *[
            pytest.param(_local_references, "<g/>", token, id=token)
            for token in ("http:", "https:", "data:", "@import")
        ],
        pytest.param(_local_references, "<svg ", "<!DOCTYPE svg><svg ", id="doctype"),
        pytest.param(_readable_type, 'font-size="14"', 'font-size="12"', id="small-text"),
        pytest.param(_readable_type, 'font-size="14"', 'style="font:14px serif"', id="font-shorthand"),
        pytest.param(_readable_type, "<text ", '<text transform="rotate(0) scale(.5)" ', id="text-transform"),
        pytest.param(_readable_type, "Map key", '<tspan transform="scale(.5)">Map key</tspan>', id="tspan-transform"),
        pytest.param(_readable_type, "<g>", '<g transform="rotate(0)">', id="transformed-ancestor"),
        pytest.param(_figure_style, "<g/>", '<g fill="#f27962"/>', id="outside-palette"),
        pytest.param(_figure_style, "<g/>", "<style>g, .label {fill: blue}</style>", id="named-colour"),
        pytest.param(_figure_style, "<g/>", '<g style="fill: #172c32; font-size: 15px"/>', id="other-type-size"),
        pytest.param(_figure_style, "<g/>", r'<g style="font-family: a\62"/>', id="style-escape"),
        pytest.param(_figure_style, "<g/>", '<g style="FILL: #172c32"/>', id="style-capital-name"),
        pytest.param(_figure_style, "<g/>", '<g style="font: 14px serif"/>', id="style-other-property"),
        pytest.param(_figure_style, "<g/>", '<g style="opacity: 1 !important"/>', id="style-priority"),
        pytest.param(_figure_style, "<g/>", '<g style="stroke-width: calc(1px)"/>', id="style-function"),
        pytest.param(_figure_style, "<g/>", '<g style="opacity: 1 /* */"/>', id="style-comment"),
        pytest.param(_figure_style, "<g/>", """<g style="font-family: 'serif'"/>""", id="style-string"),
        pytest.param(_figure_style, "<g/>", '<g xmlns:x="urn:x" x:style="fill: blue"/>', id="style-other-namespace"),
        pytest.param(_figure_style, "<g/>", "<style>--a.b:hover, g {fill: #172c32}</style>", id="rule-colon"),
        pytest.param(_figure_style, "<g/>", "<style>@page {fill: #172c32}</style>", id="rule-at"),
        pytest.param(_figure_style, "<g/>", "<style>[id] {fill: #172c32}</style>", id="rule-bracket"),
        pytest.param(_figure_style, "<g/>", "<style>g {fill: #172c32} g</style>", id="rule-outside"),
        pytest.param(_figure_style, "<g/>", "<style>g {fill: #172c32} text {fill: blue}</style>", id="rule-second"),
        pytest.param(
            _figure_style, "<g/>", "<style>g {fill: #172c32}<g/>text {fill: blue}</style>", id="rule-child-element"
        ),
        pytest.param(
            _figure_style,
            "<g/>",
            '<style xmlns="http://www.w3.org/1999/xhtml">g {fill: blue}</style>',
            id="rule-other-namespace",
        ),
        pytest.param(_byte_size, "Map key", "x" * 200_001, id="file-size"),
    ],
)
def test_invalid_svg_is_refused(check, old, new):
    source = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 30" width="720">'
        '<title>Map</title><desc>Case</desc><g/><g><text font-size="14">Map key</text></g></svg>'
    )
    check(source.encode("utf-8"))
    with pytest.raises((AssertionError, ET.ParseError)):
        check(source.replace(old, new, 1).encode("utf-8"))
