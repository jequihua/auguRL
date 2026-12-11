"""Check the manual's source pages and the site a reader opens."""

import ast
import inspect
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

import pytest
from manual_markdown import page_blocks
from markdown import Markdown
from markdown.treeprocessors import Treeprocessor
from mkdocs_autorefs import AutorefsExtension
from public_api import public_names

from augurl.__main__ import build_parser

PACKAGE = Path(__file__).resolve().parents[2]
MANUAL = PACKAGE / "docs" / "manual"
CONFIG = tomllib.loads((PACKAGE / "zensical.toml").read_text(encoding="utf-8"))
PAGES = sorted(path.relative_to(MANUAL).as_posix() for path in MANUAL.rglob("*.md"))
SITE_ADDRESS = "https://jequihua.github.io/auguRL/"

PAGE_ORDER = [
    ("Home", "index.md"),
    ("Get Started", "get-started/index.md"),
    ("Install", "get-started/install.md"),
    ("A First Plan", "get-started/first-plan.md"),
    ("A First Training", "get-started/first-training.md"),
    ("Concepts", "concepts/index.md"),
    ("What a Problem Is", "concepts/problem.md"),
    ("Kinds of Problems", "concepts/kinds.md"),
    ("Connectivity and Its Scorers", "concepts/connectivity.md"),
    ("How a Policy Is Trained", "concepts/training.md"),
    ("The Run Folder", "concepts/run-folder.md"),
    ("Several Outcomes of One Plan", "concepts/several-outcomes.md"),
    ("How-To Guides", "guides/index.md"),
    ("Prepare a Case Folder", "guides/case-folder.md"),
    ("Train, Continue and Judge", "guides/train.md"),
    ("Score with Graphab", "guides/graphab.md"),
    ("Use Block Patches", "guides/block-patches.md"),
    ("Restore within a Money Budget", "guides/money-budget.md"),
    ("Run on a Cluster Node", "guides/cluster.md"),
    ("Solve Without Learning", "guides/solvers.md"),
    ("Designation: Choose Sites to Protect", "guides/designation.md"),
    ("Write a Scorer", "guides/scorer.md"),
    ("Define a Problem of Your Own", "guides/own-problem.md"),
    ("Plan for Several Aims", "guides/several-aims.md"),
    ("Write a Plan as a Shapefile", "guides/plan-file.md"),
    ("Troubleshooting", "guides/troubleshooting.md"),
    ("Reference", "reference/index.md"),
    ("Command Line", "reference/cli.md"),
    ("Settings File", "reference/settings.md"),
    ("Run Folder Files", "reference/run-folder.md"),
    ("API", "reference/api/index.md"),
    ("augurl.core", "reference/api/core.md"),
    ("augurl.problem", "reference/api/problem.md"),
    ("augurl.evaluate", "reference/api/evaluate.md"),
    ("augurl.objective", "reference/api/objective.md"),
    ("augurl.solve", "reference/api/solve.md"),
    ("augurl.io", "reference/api/io.md"),
    ("augurl.rl", "reference/api/rl.md"),
    ("Connectivity Family", "reference/api/connectivity.md"),
    ("Designation Family", "reference/api/designation.md"),
    ("Glossary", "reference/glossary.md"),
    ("Limits and Support", "reference/limits.md"),
    ("Change Log", "reference/changelog.md"),
    ("Licence and Citation", "reference/licence.md"),
]

PAGE_LINKS = [
    ("index.md", "get-started/index.md"),
    ("index.md", "concepts/index.md"),
    ("index.md", "guides/index.md"),
    ("index.md", "reference/index.md"),
    ("get-started/install.md", "get-started/first-plan.md"),
    ("get-started/install.md", "guides/graphab.md"),
    ("get-started/first-plan.md", "get-started/first-training.md"),
    ("get-started/first-plan.md", "concepts/problem.md"),
    ("get-started/first-plan.md", "guides/solvers.md"),
    ("get-started/first-training.md", "guides/train.md"),
    ("get-started/first-training.md", "concepts/training.md"),
    ("get-started/first-training.md", "concepts/run-folder.md"),
    ("concepts/index.md", "concepts/kinds.md"),
    ("concepts/problem.md", "concepts/training.md"),
    ("concepts/problem.md", "guides/own-problem.md"),
    ("concepts/problem.md", "guides/scorer.md"),
    ("concepts/kinds.md", "concepts/connectivity.md"),
    ("concepts/kinds.md", "guides/train.md"),
    ("concepts/kinds.md", "guides/designation.md"),
    ("concepts/kinds.md", "guides/own-problem.md"),
    ("concepts/kinds.md", "guides/solvers.md"),
    ("concepts/kinds.md", "concepts/training.md"),
    ("concepts/connectivity.md", "guides/block-patches.md"),
    ("concepts/connectivity.md", "guides/graphab.md"),
    ("concepts/training.md", "reference/settings.md"),
    ("concepts/training.md", "guides/train.md"),
    ("concepts/run-folder.md", "reference/run-folder.md"),
    ("concepts/run-folder.md", "reference/settings.md"),
    ("concepts/run-folder.md", "guides/own-problem.md"),
    ("concepts/run-folder.md", "guides/train.md"),
    ("concepts/run-folder.md", "get-started/first-training.md"),
    ("concepts/several-outcomes.md", "guides/several-aims.md"),
    ("guides/case-folder.md", "guides/train.md"),
    ("guides/train.md", "concepts/run-folder.md"),
    ("guides/train.md", "reference/settings.md"),
    ("guides/train.md", "reference/cli.md"),
    ("guides/train.md", "guides/graphab.md"),
    ("guides/graphab.md", "concepts/connectivity.md"),
    ("guides/graphab.md", "reference/settings.md"),
    ("guides/block-patches.md", "concepts/connectivity.md"),
    ("guides/cluster.md", "guides/train.md"),
    ("guides/solvers.md", "guides/designation.md"),
    ("guides/solvers.md", "concepts/problem.md"),
    ("guides/designation.md", "guides/solvers.md"),
    ("guides/scorer.md", "concepts/problem.md"),
    ("guides/scorer.md", "guides/own-problem.md"),
    ("guides/own-problem.md", "concepts/problem.md"),
    ("guides/own-problem.md", "guides/scorer.md"),
    ("guides/own-problem.md", "concepts/run-folder.md"),
    ("guides/own-problem.md", "concepts/training.md"),
    ("guides/several-aims.md", "concepts/several-outcomes.md"),
    ("guides/plan-file.md", "guides/train.md"),
    ("guides/troubleshooting.md", "reference/limits.md"),
    ("reference/settings.md", "concepts/run-folder.md"),
    ("reference/run-folder.md", "concepts/run-folder.md"),
    ("reference/api/core.md", "concepts/problem.md"),
    ("reference/api/problem.md", "concepts/problem.md"),
    ("reference/api/evaluate.md", "guides/scorer.md"),
    ("reference/api/objective.md", "concepts/several-outcomes.md"),
    ("reference/api/solve.md", "guides/solvers.md"),
    ("reference/api/io.md", "guides/case-folder.md"),
    ("reference/api/rl.md", "concepts/training.md"),
    ("reference/api/connectivity.md", "concepts/connectivity.md"),
    ("reference/api/designation.md", "guides/designation.md"),
    ("guides/money-budget.md", "guides/case-folder.md"),
    ("guides/case-folder.md", "guides/money-budget.md"),
    ("guides/money-budget.md", "reference/settings.md"),
]

GLOSSARY_TERMS = [
    "account",
    "algorithm",
    "anchors",
    "best policy",
    "block patch",
    "budget",
    "candidate",
    "capacity",
    "case folder",
    "cell",
    "checkpoint",
    "choice",
    "complete plan",
    "cost unit",
    "criterion",
    "cutoff",
    "dispersal distance",
    "draw",
    "EC",
    "empty plan",
    "environment",
    "episode",
    "feature group",
    "first gains",
    "front",
    "gain",
    "Graphab",
    "habitat",
    "intervention",
    "iteration",
    "judging",
    "landscape",
    "launch",
    "layer",
    "N",
    "objective",
    "observation",
    "outcome",
    "patch",
    "PC",
    "pixel patch",
    "plan",
    "policy",
    "preference",
    "preferred plan",
    "problem family",
    "protect",
    "recipe",
    "reference value",
    "resistance",
    "restore",
    "reward",
    "reward scale",
    "run folder",
    "sampling worker",
    "score",
    "scorer",
    "seed",
    "settings file",
    "shortfall",
    "signal",
    "solver",
    "state",
    "target",
    "unit",
]


def _nav_pages(entries, section=None):
    for position, entry in enumerate(entries):
        if isinstance(entry, str):
            assert position == 0 and section is not None and entry.endswith("/index.md"), entry
            yield section, entry
            continue
        ((title, target),) = entry.items()
        if isinstance(target, list):
            yield from _nav_pages(target, title)
        else:
            yield title, target


@pytest.fixture(scope="module")
def navigation():
    return list(_nav_pages(CONFIG["project"]["nav"]))


def test_navigation_lists_each_page_once(navigation):
    assert sorted(path for _, path in navigation) == PAGES


def test_navigation_follows_page_order(navigation):
    assert navigation == PAGE_ORDER


def test_navigation_groups():
    assert CONFIG["project"]["nav"] == [
        {"Home": "index.md"},
        {
            "Get Started": [
                "get-started/index.md",
                {"Install": "get-started/install.md"},
                {"A First Plan": "get-started/first-plan.md"},
                {"A First Training": "get-started/first-training.md"},
            ]
        },
        {
            "Concepts": [
                "concepts/index.md",
                {"What a Problem Is": "concepts/problem.md"},
                {"Kinds of Problems": "concepts/kinds.md"},
                {"Connectivity and Its Scorers": "concepts/connectivity.md"},
                {"How a Policy Is Trained": "concepts/training.md"},
                {"The Run Folder": "concepts/run-folder.md"},
                {"Several Outcomes of One Plan": "concepts/several-outcomes.md"},
            ]
        },
        {
            "How-To Guides": [
                "guides/index.md",
                {"Prepare a Case Folder": "guides/case-folder.md"},
                {"Train, Continue and Judge": "guides/train.md"},
                {"Score with Graphab": "guides/graphab.md"},
                {"Use Block Patches": "guides/block-patches.md"},
                {"Restore within a Money Budget": "guides/money-budget.md"},
                {"Run on a Cluster Node": "guides/cluster.md"},
                {"Solve Without Learning": "guides/solvers.md"},
                {"Designation: Choose Sites to Protect": "guides/designation.md"},
                {"Write a Scorer": "guides/scorer.md"},
                {"Define a Problem of Your Own": "guides/own-problem.md"},
                {"Plan for Several Aims": "guides/several-aims.md"},
                {"Write a Plan as a Shapefile": "guides/plan-file.md"},
                {"Troubleshooting": "guides/troubleshooting.md"},
            ]
        },
        {
            "Reference": [
                "reference/index.md",
                {"Command Line": "reference/cli.md"},
                {"Settings File": "reference/settings.md"},
                {"Run Folder Files": "reference/run-folder.md"},
                {
                    "API": [
                        "reference/api/index.md",
                        {"augurl.core": "reference/api/core.md"},
                        {"augurl.problem": "reference/api/problem.md"},
                        {"augurl.evaluate": "reference/api/evaluate.md"},
                        {"augurl.objective": "reference/api/objective.md"},
                        {"augurl.solve": "reference/api/solve.md"},
                        {"augurl.io": "reference/api/io.md"},
                        {"augurl.rl": "reference/api/rl.md"},
                        {"Connectivity Family": "reference/api/connectivity.md"},
                        {"Designation Family": "reference/api/designation.md"},
                    ]
                },
                {"Glossary": "reference/glossary.md"},
                {"Limits and Support": "reference/limits.md"},
                {"Change Log": "reference/changelog.md"},
                {"Licence and Citation": "reference/licence.md"},
            ]
        },
    ]


@pytest.fixture(params=PAGES, scope="module")
def parsed_page(request):
    source = (MANUAL / request.param).read_text(encoding="utf-8")
    outside, blocks = page_blocks(source)
    return request.param, outside, blocks


@pytest.mark.parametrize("language", ["python", "mermaid"])
def test_fence_attributes_and_matching_delimiter(language):
    source = f"# Title\n~~~ {{#example .{language}}}\n~~~~\n# Inside the fence\n~~~"
    outside, blocks = page_blocks(source)
    assert [line for line in outside if line.startswith("# ")] == ["# Title"]
    assert blocks == [(language, "~~~~\n# Inside the fence")]


def test_page_title(parsed_page, navigation):
    page, outside, _ = parsed_page
    headings = [line for line in outside if line.startswith("# ")]
    title = next(title for title, path in navigation if path == page)
    assert headings == [f"# {title}"]


@pytest.fixture(
    scope="module",
    params=[*(f"docs/manual/{page}" for page in PAGES), "README.md", "examples/README.md", "tests/docs/README.md"],
)
def site_file(request):
    return request.param, (PACKAGE / request.param).read_text(encoding="utf-8")


def test_no_tool_marker(site_file):
    path, source = site_file
    text = source.casefold()
    credit = "https://github.com/jlevy/practical-prose"
    assert text.count(credit) == (1 if path == "docs/manual/reference/licence.md" else 0)
    outside_credit = text.replace(credit, "")
    for marker in ("common-doc-guidelines", "pprose", "review guidelines before editing", "practical-prose", "jlevy"):
        assert marker not in outside_credit


def test_python_scorer_name(site_file):
    _, source = site_file
    text = " ".join(source.casefold().split())
    for name in (
        "package's own scorer",
        "package's scorer",
        "package scorer",
        "built-in python scorer",
        "package's python scorer",
        "package's python connectivity scorer",
    ):
        assert name not in text


def test_saved_policy_wording(site_file):
    _, source = site_file
    assert "publish" not in source.casefold().replace("published work", "")


def test_straight_apostrophes(site_file):
    _, source = site_file
    assert "\u2019" not in source


def test_python_blocks_include_example_files(parsed_page):
    page, _, blocks = parsed_page
    include = re.compile(r'--8<-- "examples/(?:[a-z0-9_]+/)*[a-z0-9_]+\.py(?::[\w-]+)?"')
    for language, body in blocks:
        if language in {"python", "py"}:
            assert include.fullmatch(body), (page, body)


def test_page_has_no_mermaid_block(parsed_page):
    _, _, blocks = parsed_page
    assert all(language != "mermaid" for language, _ in blocks)


def test_documented_cli_commands_parse(parsed_page):
    page, _, blocks = parsed_page
    _check_cli_commands(page, blocks)


def _check_cli_commands(page, blocks):
    parser = build_parser()
    for language, body in blocks:
        if language == "bash":
            for line in body.splitlines():
                if line.startswith("python -m augurl "):
                    try:
                        parser.parse_args(shlex.split(line)[3:])
                    except SystemExit as exc:
                        assert exc.code == 0, (page, line)


def test_readme_example_and_commands():
    _, blocks = page_blocks((PACKAGE / "README.md").read_text(encoding="utf-8"))
    example = (PACKAGE / "examples" / "home.py").read_text(encoding="utf-8").splitlines()
    assert [body.splitlines() for language, body in blocks if language == "python"] == [example]
    _check_cli_commands("README.md", blocks)


def test_ray_documentation_links_match_project_series():
    project = tomllib.loads((PACKAGE / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = project["project"]["optional-dependencies"]["rl"]
    requirement = next(dep for dep in dependencies if dep.startswith("ray[rllib]>="))
    match = re.match(r"ray\[rllib\]>=(\d+\.\d+)", requirement)
    assert match, requirement
    prefix = f"https://docs.ray.io/en/releases-{match.group(1)}."
    pattern = re.compile(r"""https://docs\.ray\.io/[^\s)>"']*""")
    manual_count = 0
    readme = PACKAGE / "README.md"
    for path in [readme, *(MANUAL / page for page in PAGES)]:
        links = pattern.findall(path.read_text(encoding="utf-8"))
        for link in links:
            assert link.startswith(prefix), (path, link)
        if path != readme:
            manual_count += len(links)
    assert manual_count >= 5


def _troubleshooting_messages():
    source = (MANUAL / "guides" / "troubleshooting.md").read_text(encoding="utf-8")
    table_html = Markdown(extensions=["tables"]).convert(source)
    page = ElementTree.fromstring(f"<div>{table_html}</div>")
    return ["".join(span.itertext()) for row in page.findall(".//table//tr") for span in row[0].iter("code")]


@pytest.fixture(scope="module")
def package_string_literals():
    literals = set()
    for path in (PACKAGE / "src" / "augurl").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        literals.update(
            node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)
        )
    return literals


@pytest.mark.parametrize("message", _troubleshooting_messages())
def test_troubleshooting_message_in_source(message, package_string_literals):
    if message in {"Extra inputs are not permitted", "Timeout (…)!"}:
        return  # Pydantic and Python's faulthandler supply these messages.
    for piece in message.split("…"):
        if len(piece) >= 3:
            assert any(piece in literal for literal in package_string_literals), piece


class AuthoredPage(Treeprocessor):
    """Keep the authored Markdown tree before raw HTML is inserted."""

    def run(self, root):
        self.root = root


def test_pages_name_the_seconds_of_the_last_resort():
    from augurl.rl import run_training

    seconds = f"{run_training._CLEANUP_SECONDS + run_training._LAST_RESORT_SECONDS:.0f} seconds"
    assert seconds == "180 seconds"
    for page in ("guides/troubleshooting.md", "guides/cluster.md"):
        assert seconds in " ".join((MANUAL / page).read_text(encoding="utf-8").split()), page


def _markdown_tree(source):
    extensions = dict(CONFIG["project"]["markdown_extensions"])
    extensions.pop("toc", None)  # Only links written by the author count.
    pymdown = extensions.pop("pymdownx")
    extensions.update(
        {f"pymdownx.{name}": options for name, options in pymdown.items() if name not in {"snippets", "inlinehilite"}}
    )
    parser = Markdown(extensions=[*extensions, AutorefsExtension()], extension_configs=extensions)
    page = AuthoredPage(parser)
    parser.treeprocessors.register(page, "authored_page", 1)
    parser.convert(source)
    return page.root


def _first_code_links(source):
    links = {}

    def visit(node, target=None):
        if node.tag in {"h1", "h2", "h3", "h4", "h5", "h6", "pre"}:
            return
        if node.tag == "autoref":
            target = node.get("identifier")
        if node.tag == "code":
            links.setdefault("".join(node.itertext()), target)
        for child in node:
            visit(child, target)

    visit(_markdown_tree(source))
    return links


@pytest.fixture(scope="module")
def page_trees():
    return {page: _markdown_tree((MANUAL / page).read_text(encoding="utf-8")) for _, page in PAGE_ORDER}


def _linked_pages(page, tree):
    for link in tree.iter("a"):
        target = urlsplit(link.get("href", ""))
        if target.path and not target.scheme and not target.netloc:
            yield posixpath.normpath(posixpath.join(posixpath.dirname(page), unquote(target.path)))


@pytest.mark.parametrize(("page", "target"), PAGE_LINKS)
def test_page_links_to_related_page(page, target, page_trees):
    assert target in set(_linked_pages(page, page_trees[page]))


LESSONS_AND_GUIDES = [
    page for _, page in PAGE_ORDER if page.startswith(("get-started/", "guides/")) and not page.endswith("/index.md")
]


@pytest.mark.parametrize("page", LESSONS_AND_GUIDES)
def test_where_next_links(page, page_trees):
    root = page_trees[page]
    headings = [(index, element) for index, element in enumerate(root) if element.tag == "h2"]
    index, last = headings[-1]
    assert "".join(last.itertext()) == "Where Next"
    (listing,) = root[index + 1 :]
    assert listing.tag in {"ol", "ul"}
    assert 1 <= len(listing) <= 3
    for item in listing:
        assert item.tag == "li"
        assert any(link.get("href") for link in item.iter("a"))


@pytest.fixture(scope="module")
def glossary_definitions(page_trees):
    page = "reference/glossary.md"
    definitions = {}
    for entries in page_trees[page].iter("dl"):
        for term, definition in zip(entries.findall("dt"), entries.findall("dd"), strict=True):
            definitions["".join(term.itertext())] = set(_linked_pages(page, definition))
    return definitions


@pytest.mark.parametrize("term", GLOSSARY_TERMS)
def test_glossary_definition_links_to_another_page(term, glossary_definitions):
    assert glossary_definitions[term].intersection(PAGES) - {"reference/glossary.md"}


def test_first_code_link_ignores_headings_and_fences():
    source = (
        "# `Plan`\n\n"
        "~~~text\n`Plan`\n~~~\n\n"
        "[`Plan`][augurl.core.Plan] and `Problem`.\n\n"
        "`Plan` and [`Problem`][augurl.problem.Problem]."
    )
    assert _first_code_links(source) == {"Plan": "augurl.core.Plan", "Problem": None}


@pytest.fixture(scope="module")
def api_link_targets():
    exempt = {"render", "reward", "connectivity"}
    targets = {}
    for entry in public_names():
        short = entry.public.rsplit(".", 1)[-1]
        if short not in exempt and (inspect.isclass(entry.value) or inspect.isfunction(entry.value)):
            targets[short] = {entry.public, entry.definition}
    return targets


@pytest.mark.parametrize("page", [page for page in PAGES if not page.startswith("reference/api/")])
def test_first_public_name_links_to_api(page, api_link_targets):
    source = (MANUAL / page).read_text(encoding="utf-8")
    for name, target in _first_code_links(source).items():
        if name in api_link_targets:
            assert target in api_link_targets[name], (page, name, target)


def _config_keys(value):
    if isinstance(value, dict):
        yield from value
        for child in value.values():
            yield from _config_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _config_keys(child)


def test_site_configuration_uses_local_assets():
    assert CONFIG["project"]["theme"]["font"] is False
    assert not {"repo_url", "extra_javascript", "extra_css"}.intersection(_config_keys(CONFIG))


def test_site_address():
    assert CONFIG["project"]["site_url"] == SITE_ADDRESS
    with (PACKAGE / "pyproject.toml").open("rb") as stream:
        assert tomllib.load(stream)["project"]["urls"]["Documentation"] == SITE_ADDRESS
    citation = (PACKAGE / "CITATION.cff").read_text(encoding="utf-8").splitlines()
    assert [line for line in citation if line.startswith("url: ")] == [f'url: "{SITE_ADDRESS}"']
    readme = (PACKAGE / "README.md").read_text(encoding="utf-8")
    assert readme.count(f"]({SITE_ADDRESS})") == 1


@pytest.fixture(scope="module")
def built_site(tmp_path_factory):
    copy = tmp_path_factory.mktemp("manual")
    for name in ("zensical.toml", "CHANGELOG.md", "CITATION.cff"):
        shutil.copy2(PACKAGE / name, copy / name)
    for name in ("docs/manual", "examples", "src"):
        shutil.copytree(PACKAGE / name, copy / name, ignore=shutil.ignore_patterns("__pycache__"))
    result = subprocess.run(
        [sys.executable, "-m", "zensical", "build", "--strict"],
        cwd=copy,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    return copy / "site", result


def test_strict_build(built_site):
    _, result = built_site
    assert result.returncode == 0, result.stdout


class ResourceParser(HTMLParser):
    resource_attributes = {
        "script.src",
        "img.src",
        "iframe.src",
        "source.src",
        "audio.src",
        "video.src",
        "embed.src",
        "object.data",
    }
    resource_relations = {"stylesheet", "icon", "preload", "modulepreload", "prefetch", "preconnect", "manifest"}
    remote = re.compile(r"^(?:https?:)?//", re.I)
    css_url = re.compile(r"""\burl\(\s*['"]?((?:https?:)?//[^)'"\s]*)""", re.I)

    def __init__(self):
        super().__init__()
        self.in_style = False
        self.external = []

    def handle_starttag(self, tag, attrs):
        values = {name: value or "" for name, value in attrs}
        relations = values.get("rel", "").lower().split()
        for name, value in values.items():
            selector = f"{tag}.{name}"
            if selector in self.resource_attributes or (
                selector == "link.href" and self.resource_relations.intersection(relations)
            ):
                if self.remote.match(value.strip()):
                    self.external.append((selector, value))
            elif name == "srcset":
                for candidate in value.split(","):
                    if self.remote.match(candidate.lstrip()):
                        self.external.append((selector, candidate.strip()))
            elif name == "style":
                self.external.extend((selector, url) for url in self.css_url.findall(value))
        if tag == "style":
            self.in_style = True

    def handle_endtag(self, tag):
        if tag == "style":
            self.in_style = False

    def handle_data(self, content):
        if self.in_style:
            self.external.extend(("style", url) for url in self.css_url.findall(content))


def test_built_resources_are_local(built_site):
    site, _ = built_site
    pages = sorted(site.rglob("*.html"))
    assert pages
    for page in pages:
        parser = ResourceParser()
        parser.feed(page.read_text(encoding="utf-8"))
        parser.close()
        assert not parser.external, (page.relative_to(site), parser.external)


def test_built_site_lives_under_its_address(built_site):
    site, _ = built_site
    expected = []
    for _, page in PAGE_ORDER:
        path = page.removesuffix(".md")
        if posixpath.basename(path) == "index":
            path = path.removesuffix("index")
        else:
            path += "/"
        expected.append(SITE_ADDRESS + path)
    sitemap = (site / "sitemap.xml").read_text(encoding="utf-8")
    assert sorted(re.findall(r"<loc>([^<]+)</loc>", sitemap)) == sorted(expected)

    error_page = (site / "404.html").read_text(encoding="utf-8")
    paths = re.findall(r'(?:href|src)="(/[^"]*)"', error_page)
    assert paths
    for path in paths:
        assert path.startswith("/auguRL/"), path


class ReferenceParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.terms = []
        self.in_term = False

    def handle_starttag(self, tag, attrs):
        identifier = dict(attrs).get("id")
        if identifier:
            self.ids.add(identifier)
        if tag == "dt":
            self.terms.append("")
            self.in_term = True

    def handle_endtag(self, tag):
        if tag == "dt":
            self.in_term = False

    def handle_data(self, content):
        if self.in_term:
            self.terms[-1] += content


def _reference_page(site, path):
    parser = ReferenceParser()
    parser.feed((site / "reference" / path / "index.html").read_text(encoding="utf-8"))
    parser.close()
    return parser


@pytest.fixture(scope="module")
def glossary(built_site):
    site, _ = built_site
    return _reference_page(site, "glossary")


def test_glossary_terms(glossary):
    assert [term.strip() for term in glossary.terms] == sorted(GLOSSARY_TERMS, key=str.casefold)


@pytest.mark.parametrize("term", GLOSSARY_TERMS)
def test_glossary_anchor(term, glossary):
    assert "-".join(term.lower().split()) in glossary.ids


@pytest.fixture(scope="module")
def api_ids(built_site):
    site, _ = built_site
    return {page: _reference_page(site, f"api/{page}").ids for page in {entry.page for entry in public_names()}}


@pytest.mark.parametrize("entry", list(public_names()), ids=lambda entry: entry.public)
def test_public_api_entry(entry, api_ids):
    assert {entry.public, entry.definition} & api_ids[entry.page], entry.public
