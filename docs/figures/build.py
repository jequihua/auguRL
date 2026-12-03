"""Rebuild the manual's data and drawings from the figure briefs."""

import json
import re
import runpy
from collections import Counter
from contextlib import closing, contextmanager, redirect_stdout
from io import StringIO
from itertools import combinations, pairwise
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from augurl.core import Plan
from augurl.families.connectivity import connectivity, training_recipe
from augurl.families.designation.exact import solve_designation
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.solve import greedy, iter_all_scores

BRIEFS = Path(__file__).resolve().parent
DRAWINGS = BRIEFS.parent / "manual" / "figures"
PALETTE = {
    "surface": "#faf8f2",
    "ink": "#172c32",
    "muted": "#455d61",
    "rule": "#8e9c96",
    "habitat": "#31775f",
    "resistance_low": "#f2e9d4",
    "resistance_high": "#9b7962",
    "candidate": "#a4421e",
    "chosen": "#087477",
    "protected": "#416d36",
    "solver": "#345c86",
    "policy": "#804c79",
}


def configure():
    mpl.use("svg")
    mpl.rcParams.update(
        {
            "figure.figsize": (10, 6),
            "figure.dpi": 72,
            "savefig.dpi": 72,
            "svg.fonttype": "none",
            "svg.hashsalt": "augurl-manual",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 16,
            "text.color": PALETTE["ink"],
            "text.parse_math": False,
        }
    )


def canvas(height):
    """Make a surface with one drawing unit per SVG unit, measured from the top left."""
    figure = Figure(figsize=(10, height / 72), facecolor="none")
    axes = figure.add_axes((0, 0, 1, 1), xlim=(0, 720), ylim=(height, 0), aspect="equal")
    axes.set_axis_off()
    axes.add_patch(
        FancyBboxPatch(
            (0, 0), 720, height, boxstyle="round,pad=0,rounding_size=16", facecolor=PALETTE["surface"], linewidth=0
        )
    )
    return figure, axes


def finish_svg(figure, name):
    """Keep Matplotlib's drawing and give it the dimensions and description of the brief."""
    buffer = StringIO()
    figure.savefig(buffer, format="svg", metadata=dict.fromkeys(("Date", "Creator", "Type", "Format")))
    root = ET.fromstring(buffer.getvalue())  # Parsing discards the document type declaration.
    svg = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root.set("width", "720")
    root.set("height", root.attrib["viewBox"].split()[3])
    # Matplotlib measures with its local font. Let the browser resolve the generic family.
    for label in root.iter(f"{{{svg}}}text"):
        style = re.sub(r"font-family: [^;]+", "font-family: system-ui, sans-serif", label.attrib["style"])
        label.set("style", style)
    brief = (BRIEFS / name / "brief.md").read_text(encoding="utf-8")
    title = brief.splitlines()[0].removeprefix("# Figure: ")
    description = brief.split("## Alternative Text\n", 1)[1].split("\n## ", 1)[0]
    for index, (tag, text) in enumerate((("title", title), ("desc", " ".join(description.split())))):
        child = ET.Element(f"{{{svg}}}{tag}")
        child.text = text
        root.insert(index, child)
    return ET.tostring(root, encoding="unicode") + "\n"


@contextmanager
def first_plan_problem():
    with TemporaryDirectory() as folder:
        case = write_synthetic_case(Path(folder) / "my_case", size=12, seed=1)
        recipe = training_recipe(d=6, p=0.01, min_probability=0.001)
        with closing(load_problem(case, budget=2, recipe=recipe)) as problem:
            yield problem


def map_candidates(problem):
    candidates = []
    for unit_id in problem.units.ids:
        cells, _ = problem.units.footprint(unit_id)
        candidates.append({"id": unit_id, "cells": [divmod(int(cell), problem.landscape.shape[1]) for cell in cells]})
    return candidates


def data_case_map():
    with first_plan_problem() as problem:
        landscape = problem.landscape
        candidates = map_candidates(problem)
        return {
            "figure": "case-map",
            "source": "package",
            "labels": [str(unit["id"]) for unit in candidates],
            "shape": landscape.shape,
            "resistance": landscape.layers["resistance"].tolist(),
            "habitat": landscape.layers["habitat"].astype(int).tolist(),
            "candidates": candidates,
        }


def habitat_square(axes, x, y, size, *, restored=False):
    axes.add_patch(Rectangle((x, y), size, size, facecolor=PALETTE["habitat"], edgecolor=PALETTE["ink"], lw=2.5))
    for offset in (0.10, 0.28) if restored else (0.30, 0.52):
        axes.plot(
            [x + size * offset, x + size * (offset + 0.18)],
            [y + size * 0.66, y + size * 0.34],
            color=PALETTE["surface"],
            lw=1.5,
        )
    if restored:
        chosen_diamond(axes, x + size * 0.74, y + size / 2, size * 0.28)


def candidate_square(axes, x, y, size):
    axes.add_patch(
        Rectangle((x + 1.5, y + 1.5), size - 3, size - 3, fill=False, edgecolor=PALETTE["candidate"], lw=2.5)
    )
    axes.add_patch(Circle((x + size / 2, y + size / 2), size * 0.33, color=PALETTE["surface"]))


def draw_case_map(data):
    figure, axes = canvas(460)
    rows, columns = data["shape"]
    cell = 420 / max(rows, columns)
    resistance = np.asarray(data["resistance"])
    habitat = np.asarray(data["habitat"], dtype=bool)
    costs = np.unique(resistance[~habitat])
    scale = Normalize(min(costs), max(costs))
    ramp = LinearSegmentedColormap.from_list("resistance", [PALETTE["resistance_low"], PALETTE["resistance_high"]])
    for row, column in np.ndindex(rows, columns):
        x, y = 20 + column * cell, 20 + row * cell
        colour = ramp(scale(resistance[row, column]))
        axes.add_patch(Rectangle((x, y), cell, cell, facecolor=colour, edgecolor=PALETTE["surface"], lw=1))
    for row, column in np.argwhere(habitat):
        habitat_square(axes, 20 + column * cell, 20 + row * cell, cell)
    for candidate in data["candidates"]:
        ((row, column),) = candidate["cells"]
        x, y = 20 + column * cell, 20 + row * cell
        candidate_square(axes, x, y, cell)
        axes.text(x + cell / 2, y + cell / 2, str(candidate["id"]), ha="center", va="center", size=14, weight="bold")

    axes.plot([468, 468], [92, 368], color=PALETTE["rule"], lw=1)
    habitat_square(axes, 496, 120, 28)
    axes.text(540, 134, "Habitat", va="center", weight="bold")
    candidate_square(axes, 496, 176, 28)
    axes.text(540, 190, "Candidate", va="center", weight="bold")
    axes.text(496, 266, "Resistance", va="center", weight="bold")
    width = 188 / len(costs)
    for index, value in enumerate(costs):
        axes.add_patch(
            Rectangle((496 + index * width, 286), width, 20, fc=ramp(scale(value)), ec=PALETTE["surface"], lw=1)
        )
    axes.text(496, 326, "low", va="center", size=14, color=PALETTE["muted"])
    axes.text(684, 326, "high", ha="right", va="center", size=14, color=PALETTE["muted"])
    return finish_svg(figure, data["figure"])


def gain_percent(objective, empty):
    return round(100 * (objective - empty) / empty, 1)


def data_plan_before_after():
    with first_plan_problem() as problem:
        candidates = map_candidates(problem)
        empty = problem.initial_score.objective
        result = greedy(problem)
        gain = gain_percent(result.score.objective, empty)
        return {
            "figure": "plan-before-after",
            "source": "package",
            "labels": [
                *(str(unit["id"]) for unit in candidates),
                f"{empty:.8f}",
                f"{result.score.objective:.8f}",
                f"{gain:.1f}%",
            ],
            "shape": problem.landscape.shape,
            "habitat": problem.landscape.layers["habitat"].astype(int).tolist(),
            "candidates": candidates,
            "chosen": sorted(unit_id for _, unit_id in result.plan.choices),
            "pc_empty": round(empty, 8),
            "pc_plan": round(result.score.objective, 8),
            "gain_percent": gain,
        }


def chosen_diamond(axes, x, y, size):
    axes.plot(x, y, marker="D", ms=size, color=PALETTE["chosen"], mec=PALETTE["surface"], mew=1, zorder=3)


def draw_plan_before_after(data):
    figure, axes = canvas(472)
    rows, columns = data["shape"]
    cell = 312 / max(rows, columns)
    top = 56
    for centre, title, restored, pc in (
        (176, "Empty plan", (), data["pc_empty"]),
        (544, "Chosen plan", data["chosen"], data["pc_plan"]),
    ):
        left = centre - columns * cell / 2
        bottom = top + rows * cell
        axes.text(centre, 28, title, ha="center", va="center", size=18, weight="bold")
        for row in range(rows + 1):
            axes.plot(
                [left, left + columns * cell], [top + row * cell] * 2, color=PALETTE["rule"], lw=1, alpha=0.5, zorder=1
            )
        for column in range(columns + 1):
            axes.plot([left + column * cell] * 2, [top, bottom], color=PALETTE["rule"], lw=1, alpha=0.5, zorder=1)
        for row, column in np.argwhere(data["habitat"]):
            habitat_square(axes, left + column * cell, top + row * cell, cell)
        for candidate in data["candidates"]:
            unit_id = candidate["id"]
            for row, column in candidate["cells"]:
                x, y = left + column * cell, top + row * cell
                if unit_id in restored:
                    habitat_square(axes, x, y, cell, restored=True)
                else:
                    candidate_square(axes, x, y, cell)
                    axes.text(
                        x + cell / 2, y + cell / 2, str(unit_id), ha="center", va="center", size=14, weight="bold"
                    )
        axes.text(centre - 48, 396, "PC", va="center", ha="right", weight="bold")
        axes.text(centre - 36, 396, f"{pc:.8f}", va="center", size=18)
    axes.plot([20, 700], [420, 420], color=PALETTE["rule"], lw=1)
    axes.text(20, 448, "Gain", va="center", weight="bold")
    axes.text(72, 448, f"{data['gain_percent']:.1f}%", va="center", size=18, weight="bold")
    habitat_square(axes, 592, 436, 24, restored=True)
    axes.text(628, 448, "restored", va="center")
    return finish_svg(figure, data["figure"])


def step_ticks(steps):
    maximum = max(site["gain_percent"] for step in steps for site in step)
    return range(0, ceil(maximum / 50) * 50 + 1, 50)


def data_greedy_steps():
    with first_plan_problem() as problem:
        empty = problem.initial_score.objective
        plan = Plan()
        steps, chosen = [], []
        while actions := problem.available_actions(plan):
            objectives = {action: problem.score(problem.apply(plan, action)).objective for action in sorted(actions)}
            best = max(objectives, key=objectives.get)
            steps.append(
                [{"id": action[1], "gain_percent": gain_percent(value, empty)} for action, value in objectives.items()]
            )
            chosen.append(best[1])
            plan = problem.apply(plan, best)
    labels = [str(tick) for tick in step_ticks(steps)]
    for step in steps:
        for site in step:
            labels.extend((str(site["id"]), f"{site['gain_percent']:.1f}"))
    return {
        "figure": "greedy-steps",
        "source": "package",
        "labels": list(dict.fromkeys(labels)),
        "step_1": steps[0],
        "first": chosen[0],
        "step_2": steps[1],
        "second": chosen[1],
    }


def draw_greedy_steps(data):
    figure, axes = canvas(348)
    axes.text(20, 28, "Gain over the empty plan (%)", va="center", weight="bold")
    chosen_diamond(axes, 620, 28, 12)
    axes.text(640, 28, "chosen", va="center")
    top, baseline = 100, 272
    ticks = step_ticks((data["step_1"], data["step_2"]))
    for left, right, title, step, chosen in (
        (64, 352, "Step 1", data["step_1"], data["first"]),
        (388, 700, "Step 2", data["step_2"], data["second"]),
    ):
        axes.text((left + right) / 2, 68, title, ha="center", va="center", size=18, weight="bold")
        for tick in ticks:
            y = baseline - (baseline - top) * tick / ticks[-1]
            axes.plot([left, right], [y, y], color=PALETTE["rule"], lw=1, alpha=0.55, zorder=1)
            if title == "Step 1":
                axes.text(left - 12, y, str(tick), ha="right", va="center", size=14, color=PALETTE["muted"])
        spacing = (right - left) / len(step)
        for index, site in enumerate(step):
            x = left + (index + 0.5) * spacing
            y = baseline - (baseline - top) * site["gain_percent"] / ticks[-1]
            axes.add_patch(
                Rectangle((x - 20, y), 40, baseline - y, fc=PALETTE["surface"], ec=PALETTE["candidate"], lw=2.5)
            )
            if site["id"] == chosen:
                chosen_diamond(axes, x, y + 16, 12)
            axes.text(
                x,
                y - 14,
                f"{site['gain_percent']:.1f}",
                ha="center",
                va="center",
                size=14,
                weight="bold",
                bbox={"facecolor": PALETTE["surface"], "edgecolor": "none", "pad": 2},
            )
            axes.text(x, baseline + 20, str(site["id"]), ha="center", va="center", size=14)
    axes.text(360, 324, "Candidate", ha="center", va="center")
    return finish_svg(figure, data["figure"])


def draw_judged_table(data):
    figure, axes = canvas(340)
    ticks = [int(label) for label in data["labels"]]
    left, right, baseline = 252, 680, 224

    def x_position(gain):
        return left + (gain - ticks[0]) / (ticks[-1] - ticks[0]) * (right - left)

    for tick in ticks:
        x = x_position(tick)
        axes.plot([x, x], [20, baseline], color=PALETTE["rule"], alpha=0.4, lw=1)
        axes.plot([x, x], [baseline, baseline + 6], color=PALETTE["ink"], lw=1)
        axes.text(x, baseline + 24, str(tick), ha="center", va="center", size=14, color=PALETTE["muted"])
    axes.plot([left, right], [baseline, baseline], color=PALETTE["ink"], lw=1)
    for kind, label, centre, marker, size, role in (
        ("preferred", "Preferred plan", 44, "*", 24, "policy"),
        ("draw", "Ten draws from the policy", 116, "o", 8, "policy"),
        ("random", "Three random plans", 188, "s", 9, "solver"),
    ):
        axes.text(20, centre, label, va="center", weight="bold")
        counts = Counter(row["gain_percent"] for row in data["rows"] if row["kind"] == kind)
        for gain, count in counts.items():
            for level in range(count):
                y = centre + 14 * (level - (count - 1) / 2)
                axes.plot(x_position(gain), y, marker=marker, ms=size, color=PALETTE[role], mec=PALETTE["ink"], mew=1)
    axes.text((left + right) / 2, 276, "Gain over the empty plan (%)", ha="center", va="center", weight="bold")
    axes.plot([20, 700], [300, 300], color=PALETTE["rule"], lw=1)
    axes.text(20, 320, "one short training; yours will differ", va="center", size=14, color=PALETTE["muted"])
    return finish_svg(figure, data["figure"])


def cost_sum(steps, total):
    return " + ".join(f"{cost:g}" for cost in steps) + f" = {total:g}"


def data_cost_to_probability():
    with redirect_stdout(StringIO()):
        example = runpy.run_path(str(BRIEFS.parents[1] / "examples" / "connectivity_by_hand.py"))
    (row,) = example["resistance"]
    steps = [(first + second) / 2 for first, second in pairwise(row)]
    total = sum(steps)
    distance, probability = example["distance"], example["probability"]
    curve = [(cost, round(probability ** (cost / distance), 4)) for cost in np.arange(0, 12.5, 0.5).tolist()]
    path_probability = round(example["across"], 3)
    labels = [f"{value:g}" for value in (*row, *steps, total, distance, probability, path_probability, 0, curve[-1][0])]
    return {
        "figure": "cost-to-probability",
        "source": "package",
        "labels": [*dict.fromkeys(labels), cost_sum(steps, total)],
        "resistance": row,
        "step_costs": steps,
        "path_cost": total,
        "distance": distance,
        "probability": probability,
        "path_probability": path_probability,
        "curve": curve,
    }


def draw_cost_to_probability(data):
    figure, axes = canvas(292)
    axes.plot([316, 316], [20, 272], color=PALETTE["rule"], lw=1)
    axes.text(20, 32, "Resistance", va="center", weight="bold")
    habitat_square(axes, 208, 20, 24)
    axes.text(244, 32, "Habitat", va="center", size=14)

    row = data["resistance"]
    cell, top = 256 / len(row), 76
    centres = []
    for index, value in enumerate(row):
        x = 28 + index * cell
        centres.append(x + cell / 2)
        if index in (0, len(row) - 1):
            habitat_square(axes, x, top, cell)
        else:
            axes.add_patch(Rectangle((x, top), cell, cell, fc=PALETTE["resistance_high"], ec=PALETTE["ink"], lw=1))
        badge_x, badge_y = x + cell / 4, top + cell / 4
        axes.add_patch(Circle((badge_x, badge_y), 11, fc=PALETTE["surface"], ec="none"))
        axes.text(badge_x, badge_y, f"{value:g}", ha="center", va="center", weight="bold", size=14)
    for x in centres:
        axes.plot([x, x], [148, 160], color=PALETTE["muted"], lw=1.5)
    for (x1, x2), step in zip(pairwise(centres), data["step_costs"], strict=True):
        axes.plot([x1, x2], [156, 156], color=PALETTE["muted"], lw=1.5)
        axes.text((x1 + x2) / 2, 176, f"{step:g}", ha="center", va="center", size=14)
    axes.text(156, 200, "Step costs", ha="center", va="center", color=PALETTE["muted"], size=14)
    axes.plot([20, 292], [224, 224], color=PALETTE["rule"], lw=1)
    axes.text(20, 252, "Path total", va="center", weight="bold")
    axes.text(292, 252, cost_sum(data["step_costs"], data["path_cost"]), ha="right", va="center", size=18)

    left, right, top, baseline = 396, 692, 60, 224
    costs, probabilities = np.asarray(data["curve"]).T
    x_scale, y_scale = (right - left) / costs[-1], (baseline - top) / probabilities[0]
    axes.text(left, 32, "Dispersal probability", va="center", weight="bold")
    axes.plot([left, left, right], [top, baseline, baseline], color=PALETTE["ink"], lw=1.5)
    for cost in (0, data["distance"], data["path_cost"], costs[-1]):
        x = left + cost * x_scale
        axes.plot([x, x], [baseline, baseline + 4], color=PALETTE["ink"], lw=1)
        axes.text(x, baseline + 20, f"{cost:g}", ha="center", va="center", size=14)
    for prob in (0, data["path_probability"], data["probability"], probabilities[0]):
        y = baseline - prob * y_scale
        axes.plot([left - 4, left], [y, y], color=PALETTE["ink"], lw=1)
        axes.text(left - 12, y, f"{prob:g}", ha="right", va="center", size=14)
    axes.text((left + right) / 2, 268, "Travel cost", ha="center", va="center", weight="bold")
    axes.plot(left + costs * x_scale, baseline - probabilities * y_scale, color=PALETTE["ink"], lw=2.5)
    for name, cost, prob, marker in (
        ("dispersal distance", data["distance"], data["probability"], "o"),
        ("cost of the path", data["path_cost"], data["path_probability"], "s"),
    ):
        x, y = left + cost * x_scale, baseline - prob * y_scale
        axes.plot([left, x, x], [y, y, baseline], color=PALETTE["rule"], ls="--", lw=1, zorder=1)
        axes.plot(x, y, marker=marker, ms=9, color=PALETTE["ink"], mec=PALETTE["surface"], mew=1)
        axes.text(x + 12, y - 12, name, va="center", size=14)
    return finish_svg(figure, data["figure"])


def patch_network(score, evaluator, names):
    state = score.state
    cells = [tuple(cell) for cell in np.argwhere(state.layers["habitat"]).tolist()]
    links = []
    for a, b in combinations(cells, 2):
        # With two unit weights, N = 2 + 2P. Keep the resistance of the complete plan.
        capacity = np.zeros(state.shape)
        capacity[a] = capacity[b] = 1
        pair = connectivity(capacity, state.layers["resistance"], state.cell_size, evaluator.kernel)
        probability = (pair.numerator - 2) / 2
        if probability >= evaluator.min_probability:
            links.append({"patches": [names[a], names[b]], "probability": round(probability, 3)})
    return {
        "patches": [{"label": names[(row, col)], "column": col, "row": row} for row, col in cells],
        "links": links,
        "n": round(score.indicators.values["N"], 4),
    }


def data_pairs_add_up():
    with first_plan_problem() as problem:
        empty = problem.initial_score
        restored = problem.score(problem.apply(Plan(), ("restore", 3)))
        original_cells = np.argwhere(empty.state.layers["habitat"]).tolist()
        names = dict(zip(map(tuple, original_cells), ("A", "B"), strict=True))
        (new_cell,) = np.argwhere(restored.state.layers["habitat"] & ~empty.state.layers["habitat"]).tolist()
        names[tuple(new_cell)] = "3"
        before = patch_network(empty, problem.evaluator, names)
        after = patch_network(restored, problem.evaluator, names)
        cutoff = problem.evaluator.min_probability
    return {
        "figure": "pairs-add-up",
        "source": "package",
        "labels": [
            *names.values(),
            f"{before['n']:g}",
            f"{after['n']:g}",
            *(f"{link['probability']:g}" for panel in (before, after) for link in panel["links"]),
        ],
        "cutoff": cutoff,
        "before": before,
        "after": after,
    }


def patch_circle(axes, x, y, restored):
    axes.add_patch(Circle((x, y), 10, fc=PALETTE["habitat"], ec=PALETTE["ink"], lw=2.5, zorder=3))
    if restored:
        chosen_diamond(axes, x, y, 8)
    else:
        for offset in (-4, 1):
            axes.plot([x + offset - 1, x + offset + 3], [y + 3, y - 3], color=PALETTE["surface"], lw=1.5, zorder=4)


def draw_pairs_add_up(data):
    figure, axes = canvas(252)
    axes.plot([360, 360], [20, 192], color=PALETTE["rule"], lw=1)
    original_labels = {patch["label"] for patch in data["before"]["patches"]}
    patches = data["after"]["patches"]
    first_col = min(p["column"] for p in patches)
    first_row = min(p["row"] for p in patches)
    scale = 264 / (max(p["column"] for p in patches) - first_col)
    for left, title, panel in (
        (48, "Before", data["before"]),
        (408, "After restoring candidate 3", data["after"]),
    ):
        centre = left + 132
        axes.text(centre, 32, title, ha="center", va="center", weight="bold", size=18)
        positions = {
            p["label"]: (left + (p["column"] - first_col) * scale, 92 + (p["row"] - first_row) * scale)
            for p in panel["patches"]
        }
        for link in panel["links"]:
            a, b = (positions[label] for label in link["patches"])
            prob = link["probability"]
            axes.plot([a[0], b[0]], [a[1], b[1]], color=PALETTE["ink"], lw=8 * prob)
            mid_x, mid_y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            axes.plot([mid_x, mid_x - 12], [mid_y, mid_y + 12], color=PALETTE["muted"], lw=1, zorder=1)
            axes.text(mid_x - 20, mid_y + 16, f"{prob:g}", ha="right", va="center", size=14)
        for patch in panel["patches"]:
            label = patch["label"]
            x, y = positions[label]
            patch_circle(axes, x, y, label not in original_labels)
            offset = -24 if patch["row"] == first_row else 24
            axes.text(x, y + offset, label, ha="center", va="center", size=14, weight="bold")
        axes.text(centre - 32, 180, "N", ha="right", va="center", weight="bold")
        axes.text(centre - 16, 180, "=", ha="center", va="center")
        axes.text(centre, 180, f"{panel['n']:g}", va="center", size=18)
    axes.plot([20, 700], [204, 204], color=PALETTE["rule"], lw=1)
    for x, label, restored in ((240, "patch", False), (352, "restored patch", True)):
        patch_circle(axes, x, 228, restored)
        axes.text(x + 20, 228, label, va="center", size=14)
    return finish_svg(figure, data["figure"])


def designation_spending(sites, chosen, budget):
    spent = sum(site["cost"] for site in sites if site["id"] in chosen)
    return f"{len(chosen)} sites, {spent:g} of {budget:g} spent"


def data_designation_plans():
    example = runpy.run_path(str(BRIEFS.parents[1] / "examples" / "designation_landscape.py"))
    with closing(example["build_problem"]()) as problem:
        evaluator = problem.evaluator
        features = list(evaluator.features)
        targets = [problem.objective.targets[feature] for feature in features]
        budget = problem.budget.limits["money"]
        sites = [
            {
                "id": unit_id,
                "cost": problem.interventions["protect"].charges(problem.units, unit_id)["money"],
                "amounts": amounts.tolist(),
            }
            for unit_id, amounts in zip(problem.units.ids, evaluator.amounts, strict=True)
        ]
        labels = [*features, *(f"{site['cost']:g}" for site in sites)]
        plans = {}
        for name, result in (("greedy", greedy(problem)), ("exact", solve_designation(problem))):
            chosen = sorted(unit_id for _, unit_id in result.plan.choices)
            protected = [result.score.indicators.values[key] for key in evaluator.provides]
            shortfall = round(-result.score.objective, 6)
            plans[name] = {"sites": chosen, "protected": protected, "shortfall": shortfall}
            labels.extend(f"{amount:g} / {target:g}" for amount, target in zip(protected, targets, strict=True))
            labels.extend((designation_spending(sites, chosen, budget), f"{shortfall:.6f}"))
    return {
        "figure": "designation-plans",
        "source": "package",
        "labels": list(dict.fromkeys(labels)),
        "features": features,
        "sites": sites,
        "budget": budget,
        "targets": targets,
        **plans,
    }


def designation_cell(axes, x, y, cost, protected):
    axes.add_patch(Rectangle((x, y), 28, 28, fc=PALETTE["surface"], ec=PALETTE["rule"], lw=1))
    if protected:
        axes.add_patch(Rectangle((x + 2, y + 2), 24, 24, color=PALETTE["protected"], lw=2.5))
        axes.plot([x + 4, x + 7, x + 13], [y + 8, y + 11, y + 5], color=PALETTE["surface"], lw=2, zorder=3)
        axes.add_patch(Circle((x + 18, y + 17), 8, fc=PALETTE["surface"], ec="none"))
    dx, dy = (18, 17) if protected else (14, 14)
    axes.text(x + dx, y + dy, f"{cost:g}", ha="center", va="center", size=14)


def draw_designation_plans(data):
    figure, axes = canvas(320)
    sites, targets = data["sites"], data["targets"]
    left_bar, right_bar = 520, 700
    scale = (right_bar - left_bar - 8) / max(*targets, *data["greedy"]["protected"], *data["exact"]["protected"])
    for left, top, title, plan in (
        (20, 28, "Greedy plan", data["greedy"]),
        (264, 156, "Exact plan", data["exact"]),
    ):
        axes.text(left, 28, title, va="center", size=18, weight="bold")
        for site in sites:
            row, col = divmod(site["id"], 8)
            designation_cell(axes, left + 28 * col, 56 + 28 * row, site["cost"], site["id"] in plan["sites"])
        axes.text(left, 220, designation_spending(sites, plan["sites"], data["budget"]), va="center", size=14)

        axes.text(left_bar, top, title, va="center", weight="bold")
        for i, (feature, amount, target) in enumerate(zip(data["features"], plan["protected"], targets, strict=True)):
            y = top + 24 + 32 * i
            axes.text(left_bar, y, feature, va="center", size=14)
            axes.text(left_bar + 92, y, f"{amount:g} / {target:g}", va="center", size=14)
            target_x = left_bar + scale * target
            axes.plot([left_bar, target_x], [y + 14] * 2, color=PALETTE["rule"], lw=1, zorder=1)
            axes.add_patch(Rectangle((left_bar, y + 10), amount * scale, 8, color=PALETTE["protected"], lw=0, zorder=2))
            axes.plot([target_x] * 2, [y + 7, y + 21], color=PALETTE["ink"], lw=2)
        axes.text(left_bar, top + 92, "Shortfall", va="center", weight="bold")
        axes.text(right_bar, top + 92, f"{plan['shortfall']:.6f}", ha="right", va="center")
    axes.plot([504, 504], [20, 256], color=PALETTE["rule"], lw=1)
    axes.plot([left_bar, right_bar], [138, 138], color=PALETTE["rule"], lw=1)
    axes.text(20, 248, "Site numbers start at zero and run row by row.", va="center", size=14, color=PALETTE["muted"])
    axes.plot([20, 700], [264, 264], color=PALETTE["rule"], lw=1)
    for x, label, marked in ((20, "cost", False), (136, "protected", True)):
        designation_cell(axes, x, 272, sites[0]["cost"], marked)
        axes.text(x + 40, 286, label, va="center", size=14)
    axes.plot([left_bar + 4] * 2, [278, 294], color=PALETTE["ink"], lw=2)
    axes.text(left_bar + 16, 286, "Target", va="center", size=14)
    return finish_svg(figure, data["figure"])


def aim_ticks(low, high):
    return [*np.arange(low, high, 4), high]


def front_data(name, example, anchors):
    _, rows = example["list_front"]()
    aims = example["criteria"].names
    labels = [f"{v:g}" for lo, hi in zip(anchors.low, anchors.high, strict=True) for v in aim_ticks(lo, hi)]
    return {
        "figure": name,
        "source": "package",
        "labels": [*aims, *dict.fromkeys(labels)],
        "aims": aims,
        "front": [{"outcome": outcome, "supported": supported} for _, outcome, supported in rows],
        "low": anchors.low,
        "high": anchors.high,
    }


def data_front():
    example = runpy.run_path(str(BRIEFS.parents[1] / "examples" / "two_aims.py"))
    data = front_data("front", example, example["find_anchors"]())
    criteria = example["criteria"]
    with closing(example["build_problem"](criteria.objectives[0])) as problem:
        data["plans"] = [[round(v, 1) for v in criteria.of(score)] for score in iter_all_scores(problem)]
    return data


def outcome_label(outcome):
    return f"({outcome[0]:g}, {outcome[1]:g})"


def data_preferences_on_front():
    example = runpy.run_path(str(BRIEFS.parents[1] / "examples" / "two_aims.py"))
    anchors = example["find_anchors"]()
    data = front_data("preferences-on-front", example, anchors)
    weights, wish, floor = (example[key] for key in ("weights", "wish", "floor"))
    # Weights stores shares of the total. Express them relative to the second share.
    ratio = [weight / weights.weights[1] for weight in weights.weights]
    aim, level = data["aims"][1], floor.floors[1]
    pick = example["pick"]
    data["weights"] = {"values": ratio, "picked": pick(weights, anchors)}
    data["aspiration"] = {"levels": wish.levels, "picked": pick(wish, anchors)}
    data["floor"] = {"aim": aim, "level": level, "picked": pick(floor, anchors)}
    data["labels"].extend(
        [
            *(outcome_label(data[key]["picked"]) for key in ("weights", "aspiration", "floor")),
            f"{ratio[0]:g} : {ratio[1]:g}",
            outcome_label(wish.levels),
            f"{aim} ≥ {level:g}",
        ]
    )
    return data


def front_chart(data):
    """Use identical plot bounds and anchor scales for the two views of the front."""
    height = 456
    figure, surface = canvas(height)
    plot = figure.add_axes((72 / 720, (height - 320) / height, 604 / 720, 280 / height), facecolor="none")
    for axis, label, low, high in zip((plot.xaxis, plot.yaxis), data["aims"], data["low"], data["high"], strict=True):
        ticks = aim_ticks(low, high)
        axis.set_ticks(ticks, [f"{tick:g}" for tick in ticks])
        axis.set_view_interval(low, high, ignore=True)
        axis.set_label_text(label, weight="bold", color=PALETTE["ink"])
    plot.yaxis.label.set_rotation(0)
    plot.yaxis.labelpad = 12
    plot.tick_params(length=4, width=1, pad=8, labelsize=14, colors=PALETTE["muted"])
    for spine in plot.spines.values():
        spine.set_color(PALETTE["rule"])
        spine.set_linewidth(1)
        spine.set_zorder(0)
    plot.spines[["top", "right"]].set_visible(False)
    plot.set_autoscale_on(False)
    surface.plot([20, 700], [376, 376], color=PALETTE["rule"], lw=1)
    return figure, surface, plot


def front_steps(plot, data, picked=()):
    outcomes = [point["outcome"] for point in data["front"]]
    # Ascending A: drop to the next available B before moving right.
    plot.step(*np.asarray(outcomes).T, where="pre", color=PALETTE["ink"], lw=1.5)
    remaining = [outcome for outcome in outcomes if outcome not in picked]
    plot.plot(*np.asarray(remaining).T, "o", ms=10, mfc=PALETTE["surface"], mec=PALETTE["ink"], mew=2, clip_on=False)


def draw_front(data):
    figure, surface, plot = front_chart(data)
    for edge in ("top", "right"):
        plot.spines[edge].set_visible(True)
        plot.spines[edge].set_linestyle((0, (3, 3)))
    plot.plot(*np.asarray(data["plans"]).T, "o", ms=3.5, mew=0, color=PALETTE["muted"], clip_on=False, zorder=1)
    front_steps(plot, data)
    for point in data["front"]:
        if not point["supported"]:
            plot.plot(*point["outcome"], "x", ms=6, mew=1.5, color=PALETTE["ink"])
    for x, y, label in (
        (48, 400, "Every feasible plan"),
        (48, 432, "The front"),
        (316, 400, "on the front, yet picked by no weights"),
        (316, 432, "best for one aim alone"),
    ):
        surface.text(x + 24, y, label, va="center")
    surface.plot(48, 400, "o", ms=3.5, mew=0, color=PALETTE["muted"])
    surface.plot([36, 60], [432, 432], color=PALETTE["ink"], lw=1.5)
    surface.plot([48, 316], [432, 400], "o", ms=10, mfc=PALETTE["surface"], mec=PALETTE["ink"], mew=2)
    surface.plot(316, 400, "x", ms=6, mew=1.5, color=PALETTE["ink"])
    surface.plot([304, 328], [432, 432], color=PALETTE["rule"], ls=(0, (3, 3)), lw=1)
    return finish_svg(figure, data["figure"])


def draw_preferences_on_front(data):
    figure, surface, plot = front_chart(data)
    weights, aspiration, floor = (data[key] for key in ("weights", "aspiration", "floor"))
    plot.axhspan(data["low"][1], floor["level"], color=PALETTE["rule"], alpha=0.2, lw=0)
    plot.axhline(floor["level"], color=PALETTE["muted"], lw=1.5)
    ranges = np.subtract(data["high"], data["low"])
    wa, wb = weights["values"]
    slope = -(wa / ranges[0]) / (wb / ranges[1])
    plot.axline(weights["picked"], slope=slope, ls="--", color=PALETTE["muted"], lw=1.5)
    front_steps(plot, data, [pref["picked"] for pref in (weights, aspiration, floor)])
    plot.plot(*np.asarray([aspiration["picked"], aspiration["levels"]]).T, color=PALETTE["muted"], lw=1.5)
    plot.plot(*aspiration["levels"], "*", ms=16, mfc=PALETTE["surface"], mec=PALETTE["ink"], mew=1.5)
    badge = {"facecolor": PALETTE["surface"], "edgecolor": "none", "pad": 2}
    plot.annotate("wished for", aspiration["levels"], xytext=(12, 10), textcoords="offset points", size=14)
    plot.text(0.06, 0.20, "ruled out", transform=plot.transAxes, size=14, bbox=badge)
    # Label the equal-value line between the weighted pick and the right-hand boundary.
    a, b = weights["picked"]
    dx = (data["high"][0] - a) / 3
    plot.annotate(
        "equal value", (a + dx, b + dx * slope), xytext=(8, 8), textcoords="offset points", size=14, bbox=badge
    )
    for label, pref, marker, offset, align, x, value in (
        ("Weights", weights, "s", (12, 12), "left", 48, f"{wa:g} : {wb:g}"),
        ("Aspiration", aspiration, "D", (-12, -20), "right", 304, outcome_label(aspiration["levels"])),
        ("Floor", floor, "^", (-12, 4), "right", 544, f"{floor['aim']} ≥ {floor['level']:g}"),
    ):
        point = pref["picked"]
        plot.plot(*point, marker, ms=12, mfc=PALETTE["ink"], mec=PALETTE["surface"], mew=1, clip_on=False)
        plot.annotate(
            outcome_label(point),
            point,
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="center",
            size=14,
            weight="bold",
            bbox=badge,
        )
        surface.plot(x, 400, marker, ms=12, mfc=PALETTE["ink"], mec=PALETTE["surface"], mew=1)
        surface.text(x + 20, 400, label, va="center", weight="bold")
        surface.text(x + 20, 428, value, va="center", size=14)
    return finish_svg(figure, data["figure"])


def write_changed(path, text):
    content = text.encode("utf-8")
    if not path.exists() or path.read_bytes() != content:
        path.write_bytes(content)


def main():
    DRAWINGS.mkdir(exist_ok=True)
    for brief in sorted(BRIEFS.glob("*/brief.md")):
        name = brief.parent.name.replace("-", "_")
        make_data = globals().get(f"data_{name}")
        draw = globals().get(f"draw_{name}")
        data_file = brief.with_name("data.json")
        if make_data is not None:
            write_changed(data_file, json.dumps(make_data(), indent=2, allow_nan=False) + "\n")
        if draw is not None:
            data = json.loads(data_file.read_text(encoding="utf-8"))
            write_changed(DRAWINGS / f"{brief.parent.name}.svg", draw(data))


configure()
if __name__ == "__main__":
    main()
