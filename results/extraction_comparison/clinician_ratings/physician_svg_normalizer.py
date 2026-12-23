#!/usr/bin/env python3
"""Normalize and data-refresh the physician SVG masters.

The archived physician files are read-only layout masters. Figure 1 and
Supplementary Figure S2 change only semantic paint, font-family declarations,
and root accessibility or export metadata. Figures 2-4 and Supplementary
Figure S1 additionally receive the verified 2026-12-23 filtered analysis data,
while retaining the physician panel structure and spatial design.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import sys
import csv
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from xml.etree import ElementTree as ET


if sys.platform == "darwin":
    fallback = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    paths = [item for item in fallback.split(":") if item]
    for candidate in ("/opt/homebrew/lib", "/usr/local/lib"):
        if Path(candidate).is_dir() and candidate not in paths:
            paths.append(candidate)
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(paths)

import cairosvg  # noqa: E402
from PIL import Image  # noqa: E402


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MASTER_DIR = ROOT / "manuscript/physician_figures/2026-11-17"
OUTPUT_DIR = HERE / "draft_figures"
MIRROR_DIR = ROOT / "manuscript/figures_svg"
FILTERED_RESULTS_DIR = HERE / "filtered_metastasis_20261223"

SVG_NS = "http://www.w3.org/2000/svg"
INKSCAPE_NS = "http://www.inkscape.org/namespaces/inkscape"
FONT_FAMILY = "Arial, Helvetica, DejaVu Sans, sans-serif"
OUTPUT_WIDTH_PX = 2250
OUTPUT_DPI = 300

ET.register_namespace("", SVG_NS)
ET.register_namespace("inkscape", INKSCAPE_NS)


@dataclass(frozen=True)
class FigureAsset:
    master_name: str
    svg_name: str
    png_name: str
    mirror_name: str
    title: str
    description: str
    source_sha256: str


ASSETS = (
    FigureAsset(
        "Figure_1.svg",
        "figure1_development_pathway_rough.svg",
        "figure1_development_pathway_print.png",
        "Figure_1.svg",
        "Development and adaptation workflow",
        "Four panels show the study datasets, physician guided breast cancer harness development, LLM assisted PDAC adaptation, and the four cumulative configurations in the blinded technical ablation.",
        "4ba60f3ec1e1a75c907a4d4a2fe601abb3e160645d8f3cc937269659c801b811",
    ),
    FigureAsset(
        "Figure_2.svg",
        "figure2_evaluator_distribution_rough.svg",
        "figure2_evaluator_distribution_print.png",
        "Figure_2.svg",
        "Physician preferences across all judgments",
        "Panel A shows harness preferred, tied, and baseline preferred judgments overall and by cancer. Panel B shows pooled harness preference in blue text and individual physician values as circles among directional judgments.",
        "3f1db2d5fefbc8e70e219d6c884d13da8accfa5c2f21077039ea066cf44a0483",
    ),
    FigureAsset(
        "Figure_3.svg",
        "figure3_interrater_matrix_rough.svg",
        "figure3_interrater_matrix_print.png",
        "Figure_3.svg",
        "Agreement among physicians",
        "Two matrices report exact pairwise agreement and Cohen's kappa for four physicians in breast cancer and PDAC. A continuous blue scale encodes kappa.",
        "55d0e996a3d4622e44a6a4581c56983b8fbfe4828f4f081e4f079a7779806a54",
    ),
    FigureAsset(
        "Figure_4.svg",
        "figure4_effect_profile.svg",
        "figure4_effect_profile_print.png",
        "Figure_4.svg",
        "Physician preference by core oncology field",
        "Panel A reports raw counts. Panel B shows complete physician preference distributions. Panel C shows adjusted harness preference estimates and confidence intervals.",
        "35f58ffe38bf2500972a0d187ff09b7089813ea9cd4acc4102a8c6bd0813f91f",
    ),
    FigureAsset(
        "Supplementary_Figure_S1.svg",
        "supplementary_figure_s1_note_margins.svg",
        "supplementary_figure_s1_note_margins_print.png",
        "Supplementary_Figure_S1.svg",
        "Note level preference margin distribution",
        "The pooled note level margins are positive for 19 of 20 breast cancer notes, with one tie, and positive for 19 of 20 PDAC notes, with one negative margin.",
        "ac9998447b8fb77c9bf6a53cbfbc459542fe07a6f10d53e3041d40648dad84d0",
    ),
    FigureAsset(
        "Supplementary_Figure_S2.svg",
        "supplementary_figure_s2_staged_ablation.svg",
        "supplementary_figure_s2_staged_ablation_print.png",
        "Supplementary_Figure_S2.svg",
        "Stepwise ablation of the inference harness",
        "Panel A defines four cumulative harness configurations. Panel B reports the earlier, later, and tie counts and P values for three adjacent comparisons evaluated by an LLM judge.",
        "0a158b8c130567658b21a8704df065f59a8957c818b2794b830e8c6682c52eef",
    ),
)

FILTERED_DATA_ASSETS = {
    "Figure_2.svg",
    "Figure_3.svg",
    "Figure_4.svg",
    "Supplementary_Figure_S1.svg",
}


def mix_with_white(color: str, white_fraction: float) -> str:
    """Return a deterministic RGB mix of one semantic color and white."""

    if not 0 <= white_fraction <= 1:
        raise ValueError(f"Invalid white fraction: {white_fraction}")
    value = color.removeprefix("#")
    channels = [int(value[index : index + 2], 16) for index in (0, 2, 4)]
    mixed = [round(channel * (1 - white_fraction) + 255 * white_fraction) for channel in channels]
    return "#" + "".join(f"{channel:02X}" for channel in mixed)


def interpolate_color(start: str, end: str, position: float) -> str:
    """Interpolate two RGB colors at a fixed scale position."""

    if not 0 <= position <= 1:
        raise ValueError(f"Invalid interpolation position: {position}")
    start_value = start.removeprefix("#")
    end_value = end.removeprefix("#")
    start_channels = [int(start_value[index : index + 2], 16) for index in (0, 2, 4)]
    end_channels = [int(end_value[index : index + 2], 16) for index in (0, 2, 4)]
    mixed = [
        round(start_channel * (1 - position) + end_channel * position)
        for start_channel, end_channel in zip(start_channels, end_channels)
    ]
    return "#" + "".join(f"{channel:02X}" for channel in mixed)


HARNESS = "#2F6690"
BASELINE = "#B85C45"
TIE = "#C2C5C9"
PHYSICIAN = "#4C8872"
LLM_REVIEW = "#766A91"
NEUTRAL = "#788692"
INK = "#293741"
GRID = "#E7EAEC"
WHITE = "#FFFFFF"
TINT_WHITE_FRACTION = 0.90
PANEL_WHITE_FRACTION = 0.96
HARNESS_TINT = mix_with_white(HARNESS, TINT_WHITE_FRACTION)
BASELINE_TINT = mix_with_white(BASELINE, TINT_WHITE_FRACTION)
PHYSICIAN_TINT = mix_with_white(PHYSICIAN, TINT_WHITE_FRACTION)
LLM_TINT = mix_with_white(LLM_REVIEW, TINT_WHITE_FRACTION)
NEUTRAL_TINT = mix_with_white(NEUTRAL, TINT_WHITE_FRACTION)
PANEL_FILL = mix_with_white(NEUTRAL, PANEL_WHITE_FRACTION)
HEATMAP_LIGHT = HARNESS_TINT
HEATMAP_DARK = HARNESS

FIGURE3_SOURCE_GRADIENT = re.findall(
    r'<rect\s+x="[0-9.]+"\s+y="715"[^>]+fill="(#[0-9A-Fa-f]{6})"',
    (MASTER_DIR / "Figure_3.svg").read_text(encoding="utf-8"),
)
if len(FIGURE3_SOURCE_GRADIENT) != 100:
    raise AssertionError(
        f"Expected 100 physician heatmap colors, found {len(FIGURE3_SOURCE_GRADIENT)}"
    )
FIGURE3_GRADIENT_MAP = {
    source.lower(): interpolate_color(
        HEATMAP_LIGHT,
        HEATMAP_DARK,
        index / (len(FIGURE3_SOURCE_GRADIENT) - 1),
    )
    for index, source in enumerate(FIGURE3_SOURCE_GRADIENT)
}


def remap_figure3_gradient_color(value: str) -> str | None:
    """Project a physician heatmap color onto the replacement blue scale."""

    if value in FIGURE3_GRADIENT_MAP:
        return FIGURE3_GRADIENT_MAP[value]
    if not re.fullmatch(r"#[0-9a-f]{6}", value):
        return None
    source_start = (230, 245, 240)
    source_end = (0, 158, 115)
    color = tuple(int(value[index : index + 2], 16) for index in (1, 3, 5))
    direction = tuple(end - start for start, end in zip(source_start, source_end))
    denominator = sum(channel**2 for channel in direction)
    position = sum(
        (channel - start) * delta
        for channel, start, delta in zip(color, source_start, direction)
    ) / denominator
    if not 0 <= position <= 1:
        return None
    reconstructed = tuple(
        round(start * (1 - position) + end * position)
        for start, end in zip(source_start, source_end)
    )
    if max(abs(observed - expected) for observed, expected in zip(color, reconstructed)) > 1:
        return None
    return interpolate_color(HEATMAP_LIGHT, HEATMAP_DARK, position)


COMMON_COLORS = {
    "#fff": WHITE,
    "#ffffff": WHITE,
    "white": WHITE,
    "none": "none",
}

COLOR_MAPS = {
    "Figure_1.svg": {
        "#a69ac2": LLM_REVIEW,
        "#f2eef8": LLM_TINT,
        "#f1edf8": LLM_TINT,
        "#f1ecf8": LLM_TINT,
        "#7a5fa8": LLM_REVIEW,
        "#d55e00": BASELINE,
        "#fcf0e9": BASELINE_TINT,
        "#009e73": PHYSICIAN,
        "#e7f5ef": PHYSICIAN_TINT,
        "#e8f5f0": PHYSICIAN_TINT,
        "#0072b2": HARNESS,
        "#e8f3fb": HARNESS_TINT,
        "#e5f2fa": HARNESS_TINT,
        "#edf4f8": HARNESS_TINT,
        "#24313b": INK,
        "#243946": INK,
        "#4f626f": NEUTRAL,
        "#6c7c88": NEUTRAL,
        "#9daeb9": NEUTRAL,
        "#9eadb7": NEUTRAL,
        "#8ba9bc": NEUTRAL,
        "#f0f3f5": NEUTRAL_TINT,
        "#f3f5f6": NEUTRAL_TINT,
        "#fbfcfd": PANEL_FILL,
        "#d9e1e7": GRID,
    },
    "Figure_2.svg": {
        "#243342": INK,
        "#006da7": HARNESS,
        "#af480b": BASELINE,
        "#dce1e5": TIE,
        "#d8dfe3": TIE,
        "#50606c": NEUTRAL,
        "#28333b": INK,
        "#818f99": NEUTRAL,
        "#e4e8eb": GRID,
    },
    "Figure_3.svg": {
        "#222222": INK,
        "#263c4a": INK,
        "#5e6870": NEUTRAL,
        "#65737e": NEUTRAL,
        "#d7dee3": GRID,
        "#f0f2f3": NEUTRAL_TINT,
        "#fbfbfb": PANEL_FILL,
        "#fafbfc": PANEL_FILL,
        "#029f74": PHYSICIAN,
        "#0072b2": HARNESS,
        "#7a5fa8": LLM_REVIEW,
        "#009e73": PHYSICIAN,
        "#d55e00": BASELINE,
    },
    "Figure_4.svg": {
        "#203340": INK,
        "#0072b2": HARNESS,
        "#cdd3d7": TIE,
        "#ad4809": BASELINE,
        "#85939a": NEUTRAL,
        "#566774": NEUTRAL,
    },
    "Supplementary_Figure_S1.svg": {
        "#222222": INK,
        "#65737e": NEUTRAL,
        "#5e6870": NEUTRAL,
        "#59656d": NEUTRAL,
        "#aeb7bd": NEUTRAL,
        "#d7dee3": GRID,
        "#e6e6e6": GRID,
        "#fafbfc": PANEL_FILL,
        "#0072b2": HARNESS,
        "#7a5fa8": LLM_REVIEW,
        "#009e73": PHYSICIAN,
        "#d55e00": BASELINE,
    },
    "Supplementary_Figure_S2.svg": {
        "#183448": INK,
        "#142e3c": INK,
        "#205569": INK,
        "#506c86": NEUTRAL,
        "#638493": NEUTRAL,
        "#007d73": HARNESS,
        "#dce4e8": TIE,
    },
}


PAINT_DECLARATION_RE = re.compile(
    r"(?i)(\b(?:fill|stroke)\s*:\s*)(#[0-9a-f]{3,8}\b|white\b|none\b)"
)
FONT_DECLARATION_RE = re.compile(r"(?i)(\bfont-family\s*:\s*)[^;}]+")
REMOVABLE_DECLARATION_RE = re.compile(
    r"(?i)\b(?:fill|stroke|font-family)\s*:[^;}]*;?"
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return "#comment"
    return tag.rsplit("}", 1)[-1]


def normalized_color(asset: FigureAsset, value: str) -> str:
    key = value.strip().lower()
    if asset.master_name == "Figure_3.svg":
        gradient_color = remap_figure3_gradient_color(key)
        if gradient_color:
            return gradient_color
    return COLOR_MAPS[asset.master_name].get(key, COMMON_COLORS.get(key, value))


def normalize_css(asset: FigureAsset, css: str) -> str:
    css = FONT_DECLARATION_RE.sub(lambda match: match.group(1) + FONT_FAMILY, css)
    return PAINT_DECLARATION_RE.sub(
        lambda match: match.group(1) + normalized_color(asset, match.group(2)),
        css,
    )


def normalize_inline_style(asset: FigureAsset, style: str) -> str:
    return normalize_css(asset, style)


def load_filtered_csv(name: str) -> list[dict[str, str]]:
    path = FILTERED_RESULTS_DIR / name
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _local_elements(root: ET.Element, name: str) -> list[ET.Element]:
    return [element for element in root.iter() if local_name(element.tag) == name]


def _node_text(element: ET.Element) -> str:
    return "".join(element.itertext()).strip()


def _find_text_at(root: ET.Element, x: str, y: str) -> ET.Element:
    matches = [
        element
        for element in _local_elements(root, "text")
        if element.attrib.get("x") == x and element.attrib.get("y") == y
    ]
    if len(matches) != 1:
        raise AssertionError(f"Expected one text node at ({x}, {y}), found {len(matches)}")
    return matches[0]


def _set_text_at(root: ET.Element, x: str, y: str, value: str) -> None:
    element = _find_text_at(root, x, y)
    if list(element):
        raise AssertionError(f"Unexpected nested text node at ({x}, {y})")
    element.text = value


def _find_shape(root: ET.Element, name: str, **attributes: str) -> ET.Element:
    matches = [
        element
        for element in _local_elements(root, name)
        if all(element.attrib.get(key) == value for key, value in attributes.items())
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"Expected one {name} with {attributes}, found {len(matches)}"
        )
    return matches[0]


def _one_decimal(value: float) -> str:
    rounded = Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{rounded:.1f}"


def _patch_figure2(root: ET.Element) -> None:
    summaries = {
        row["scope"]: row for row in load_filtered_csv("descriptive_summary.csv")
    }
    rows = [
        ("Overall", summaries["Overall"], "98", "122", "133"),
        ("Breast cancer", summaries["Breast cancer"], "155", "179", "190"),
        ("PDAC", summaries["PDAC"], "212", "236", "247"),
    ]
    bar_left = 219.0
    bar_width = 670.0
    source_colors = ("#006da7", "#dce1e5", "#af480b")
    for label, row, bar_y, label_y, n_y in rows:
        counts = [
            int(row["harness_preferences"]),
            int(row["ties"]),
            int(row["baseline_preferences"]),
        ]
        total = int(row["total_judgments"])
        cursor = bar_left
        for count, color in zip(counts, source_colors):
            rectangle = _find_shape(root, "rect", y=bar_y, fill=color)
            width = bar_width * count / total
            rectangle.set("x", f"{cursor:.4f}".rstrip("0").rstrip("."))
            rectangle.set("width", f"{width:.4f}".rstrip("0").rstrip("."))
            cursor += width
        text_nodes = [
            element
            for element in _local_elements(root, "text")
            if element.attrib.get("y") == label_y and element.attrib.get("text-anchor") == "middle"
        ]
        if len(text_nodes) != 3:
            raise AssertionError(f"Figure 2 {label} percentage labels changed")
        cursor = bar_left
        for element, count in zip(text_nodes, counts):
            width = bar_width * count / total
            element.set("x", f"{cursor + width / 2:.2f}".rstrip("0").rstrip("."))
            element.text = f"{_one_decimal(100 * count / total)}%"
            cursor += width
        _set_text_at(root, "32", n_y, f"n = {total:,}")

    by_cancer = {
        (row["evaluator"], row["cancer"]): row
        for row in load_filtered_csv("physician_by_cancer_summary.csv")
    }
    for cancer, pooled_y, physician_ys, circle_ys in [
        ("Breast cancer", "402", ["435", "467", "499", "531"], ["430", "462", "494", "526"]),
        ("PDAC", "571", ["604", "636", "668", "700"], ["599", "631", "663", "695"]),
    ]:
        ordered = [by_cancer[(f"Physician 0{index}", cancer)] for index in range(1, 5)]
        harness = sum(int(row["harness_preferences"]) for row in ordered)
        directional = sum(int(row["directional_judgments"]) for row in ordered)
        pooled = 100 * harness / directional
        _set_text_at(
            root,
            "640",
            pooled_y,
            f"Pooled: {harness}/{directional} ({_one_decimal(pooled)}%)",
        )
        for row, text_y, circle_y in zip(ordered, physician_ys, circle_ys):
            numerator = int(row["harness_preferences"])
            denominator = int(row["directional_judgments"])
            percentage = 100 * numerator / denominator
            _set_text_at(
                root,
                "640",
                text_y,
                f"{numerator}/{denominator} ({_one_decimal(percentage)}%)",
            )
            circle = _find_shape(root, "circle", cy=circle_y)
            circle.set("cx", f"{222 + (percentage - 50) * 7.6:.4f}".rstrip("0").rstrip("."))


def _figure3_cell_color(kappa: float) -> str:
    position = min(1.0, max(0.0, (kappa + 0.10) / 0.80))
    return interpolate_color(HEATMAP_LIGHT, HEATMAP_DARK, position)


def _patch_figure3(root: ET.Element) -> None:
    rows = load_filtered_csv("interrater_agreement.csv")
    by_key = {
        (row["cancer"], row["physician_1"], row["physician_2"]): row
        for row in rows
    }
    panels = {
        "Breast cancer": {
            "n": ("385.0", "125.0"),
            "pairs": [
                ("Physician 01", "Physician 02", "338.0", "231.0", "282", "185"),
                ("Physician 01", "Physician 03", "450.0", "231.0", "394", "185"),
                ("Physician 01", "Physician 04", "562.0", "231.0", "506", "185"),
                ("Physician 02", "Physician 03", "450.0", "343.0", "394", "297"),
                ("Physician 02", "Physician 04", "562.0", "343.0", "506", "297"),
                ("Physician 03", "Physician 04", "562.0", "455.0", "506", "409"),
            ],
        },
        "PDAC": {
            "n": ("1125.0", "125.0"),
            "pairs": [
                ("Physician 01", "Physician 02", "1078.0", "231.0", "1022", "185"),
                ("Physician 01", "Physician 03", "1190.0", "231.0", "1134", "185"),
                ("Physician 01", "Physician 04", "1302.0", "231.0", "1246", "185"),
                ("Physician 02", "Physician 03", "1190.0", "343.0", "1134", "297"),
                ("Physician 02", "Physician 04", "1302.0", "343.0", "1246", "297"),
                ("Physician 03", "Physician 04", "1302.0", "455.0", "1246", "409"),
            ],
        },
    }
    for cancer, panel in panels.items():
        panel_rows = [row for row in rows if row["cancer"] == cancer]
        shared = {int(row["shared_judgments"]) for row in panel_rows}
        if len(shared) != 1:
            raise AssertionError(f"Figure 3 shared counts disagree for {cancer}")
        _set_text_at(root, *panel["n"], f"n={shared.pop()} shared field judgments per pair")
        for physician_1, physician_2, text_x, text_y, rect_x, rect_y in panel["pairs"]:
            row = by_key[(cancer, physician_1, physician_2)]
            agreement = float(row["exact_agreement"])
            kappa = float(row["cohen_kappa"])
            _set_text_at(root, text_x, text_y, f"{_one_decimal(100 * agreement)}%")
            _set_text_at(root, text_x, f"{float(text_y) + 26:.1f}", f"κ {kappa:.2f}")
            cell = _find_shape(root, "rect", x=rect_x, y=rect_y)
            cell.set("fill", _figure3_cell_color(kappa))


def _remove_elements(root: ET.Element, predicate) -> None:
    for parent in root.iter():
        for child in list(parent):
            if predicate(child):
                parent.remove(child)


def _patch_figure4(root: ET.Element) -> None:
    results = {
        row["field"]: row for row in load_filtered_csv("core_field_adjusted_gee.csv")
    }
    expected_fields = {
        "current_meds", "stage", "response", "distant_met", "genetic_results", "type_receptor"
    }
    if set(results) != expected_fields:
        raise AssertionError(f"Unexpected Figure 4 fields: {sorted(results)}")

    overall = Counter()
    for row in results.values():
        overall["A"] += int(row["harness_preferences"])
        overall["TIE"] += int(row["ties"])
        overall["B"] += int(row["baseline_preferences"])
    if overall != Counter({"TIE": 485, "A": 344, "B": 51}):
        raise AssertionError(f"Unexpected Figure 4 totals: {overall}")
    for x, value in [("300", overall["A"]), ("390", overall["TIE"]), ("474", overall["B"]), ("554", sum(overall.values()))]:
        _set_text_at(root, x, "157", f"{value:,}")
    bar_left = 636.0
    bar_width = 481.0
    cursor = bar_left
    for color, value in [("#0072B2", overall["A"]), ("#CDD3D7", overall["TIE"]), ("#AD4809", overall["B"])]:
        rectangle = _find_shape(root, "rect", y="139.0", fill=color)
        width = bar_width * value / sum(overall.values())
        rectangle.set("x", f"{cursor:.6f}".rstrip("0").rstrip("."))
        rectangle.set("width", f"{width:.6f}".rstrip("0").rstrip("."))
        cursor += width

    def is_regional_row(element: ET.Element) -> bool:
        name = local_name(element.tag)
        if name == "text" and element.attrib.get("y") == "439":
            return True
        if name == "rect" and element.attrib.get("y") == "421.0":
            return True
        if name == "circle" and element.attrib.get("cy") == "433":
            return True
        if name == "line":
            return (
                (element.attrib.get("y1"), element.attrib.get("y2"))
                in {("410", "457"), ("433", "433"), ("428", "438")}
            )
        return False

    _remove_elements(root, is_regional_row)

    for element in root.iter():
        name = local_name(element.tag)
        if name == "text" and element.attrib.get("y") in {"479", "499", "486"}:
            element.set("y", str(float(element.attrib["y"]) - 47).rstrip("0").rstrip("."))
        elif name == "rect" and element.attrib.get("y") == "468.0":
            element.set("y", "421.0")
        elif name == "circle" and element.attrib.get("cy") == "480":
            element.set("cy", "433")
        elif name == "line":
            y1, y2 = element.attrib.get("y1"), element.attrib.get("y2")
            if (y1, y2) == ("457", "504"):
                element.set("y1", "410")
                element.set("y2", "457")
            elif (y1, y2) == ("480", "480"):
                element.set("y1", "433")
                element.set("y2", "433")
            elif (y1, y2) == ("475", "485"):
                element.set("y1", "428")
                element.set("y2", "438")

    row_centers = {
        "current_meds": 198.0,
        "stage": 245.0,
        "response": 292.0,
        "distant_met": 339.0,
        "genetic_results": 386.0,
        "type_receptor": 433.0,
    }
    axis_left = 1179.0
    units_per_probability_point = 5.46
    xpos = lambda probability: axis_left + (100 * probability - 30) * units_per_probability_point
    for field, center in row_centers.items():
        row = results[field]
        estimate = float(row["adjusted_probability"])
        low = float(row["probability_ci_low"])
        high = float(row["probability_ci_high"])
        horizontal = _find_shape(root, "line", y1=f"{center:g}", y2=f"{center:g}")
        horizontal.set("x1", f"{xpos(low):.6f}".rstrip("0").rstrip("."))
        horizontal.set("x2", f"{xpos(high):.6f}".rstrip("0").rstrip("."))
        caps = [
            element
            for element in _local_elements(root, "line")
            if element.attrib.get("y1") == f"{center - 5:g}"
            and element.attrib.get("y2") == f"{center + 5:g}"
        ]
        if len(caps) != 2:
            raise AssertionError(f"Figure 4 CI caps changed for {field}: {len(caps)}")
        for cap, value in zip(caps, (low, high)):
            position = f"{xpos(value):.6f}".rstrip("0").rstrip(".")
            cap.set("x1", position)
            cap.set("x2", position)
        point = _find_shape(root, "circle", cy=f"{center:g}")
        point.set("cx", f"{xpos(estimate):.6f}".rstrip("0").rstrip("."))


def _patch_supplementary_figure_s1(root: ET.Element) -> None:
    rows = [
        row for row in load_filtered_csv("note_level_margins.csv")
        if row["level"] == "pooled_by_note"
    ]
    by_cancer = {
        cancer: sorted(
            [row for row in rows if row["cancer"] == cancer],
            key=lambda row: int(row["sample"][1:]),
        )
        for cancer in ("Breast cancer", "PDAC")
    }
    for cancer, cancer_rows in by_cancer.items():
        if len(cancer_rows) != 20:
            raise AssertionError(f"Expected 20 pooled notes for {cancer}")

    _remove_elements(
        root,
        lambda element: local_name(element.tag) == "circle"
        and element.attrib.get("cy") in {"122.0", "126.0", "130.0", "134.0", "138.0", "196.0", "200.0", "204.0"},
    )
    _set_text_at(root, "1390.0", "106.0", "19/20 positive; 1 tie")
    _set_text_at(root, "1390.0", "176.0", "19/20 positive; 1 negative")

    for cancer, base_y in [("Breast cancer", 130.0), ("PDAC", 200.0)]:
        values = [
            int(row["preference_margin"]) / int(row["judgments"])
            for row in by_cancer[cancer]
        ]
        frequency = Counter(values)
        used: Counter[float] = Counter()
        for value in sorted(values):
            rank = used[value]
            used[value] += 1
            y = base_y + (rank - (frequency[value] - 1) / 2) * 8
            x = 474 + value * 1145
            fill = HARNESS if value > 0 else BASELINE if value < 0 else TIE
            ET.SubElement(
                root,
                f"{{{SVG_NS}}}circle",
                {
                    "cx": f"{x:.1f}",
                    "cy": f"{y:.1f}",
                    "r": "5.5",
                    "fill": fill,
                    "stroke": WHITE,
                    "stroke-width": "1",
                },
            )


def apply_filtered_data(asset: FigureAsset, tree: ET.ElementTree) -> None:
    root = tree.getroot()
    patchers = {
        "Figure_2.svg": _patch_figure2,
        "Figure_3.svg": _patch_figure3,
        "Figure_4.svg": _patch_figure4,
        "Supplementary_Figure_S1.svg": _patch_supplementary_figure_s1,
    }
    patcher = patchers.get(asset.master_name)
    if patcher:
        patcher(root)


def apply_semantic_overrides(asset: FigureAsset, element: ET.Element) -> None:
    """Resolve source colors that represented two different concepts."""

    if asset.master_name != "Figure_1.svg":
        return
    class_name = element.attrib.get("class", "")
    if class_name == "st11":
        element.set("style", f"fill:{HARNESS_TINT};stroke:{HARNESS}")
    elif class_name == "st23":
        element.set("style", f"fill:{HARNESS}")


def parse_svg(data: bytes) -> ET.ElementTree:
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    return ET.ElementTree(ET.fromstring(data, parser=parser))


def _metadata_element(name: str, identifier: str, text: str) -> ET.Element:
    node = ET.Element(f"{{{SVG_NS}}}{name}", {"id": identifier})
    node.text = text
    return node


def _format_inches(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") + "in"


def normalize_svg(asset: FigureAsset) -> bytes:
    source_path = MASTER_DIR / asset.master_name
    source_data = source_path.read_bytes()
    actual_sha256 = hashlib.sha256(source_data).hexdigest()
    if actual_sha256 != asset.source_sha256:
        raise AssertionError(
            f"Physician master changed: {asset.master_name}: {actual_sha256}"
        )

    tree = parse_svg(source_data)
    apply_filtered_data(asset, tree)
    patched_geometry_dom_hash = geometry_dom_hash_from_tree(tree)
    root = tree.getroot()
    if local_name(root.tag) != "svg":
        raise AssertionError(f"Not an SVG root: {asset.master_name}")
    view_box = root.attrib.get("viewBox")
    if not view_box:
        raise AssertionError(f"Missing viewBox: {asset.master_name}")
    _, _, width, height = [float(item) for item in view_box.split()]
    root.set("width", "7.5in")
    root.set("height", _format_inches(7.5 * height / width))
    root.set("role", "img")
    root.set("aria-labelledby", "figure-title figure-description")

    for child in list(root):
        if local_name(child.tag) in {"title", "desc"}:
            root.remove(child)
    root.insert(
        0,
        _metadata_element("title", "figure-title", asset.title),
    )
    root.insert(
        1,
        _metadata_element(
            "desc", "figure-description", asset.description
        ),
    )

    for element in root.iter():
        name = local_name(element.tag)
        if name == "style" and element.text:
            element.text = normalize_css(asset, element.text)
        for attribute in ("fill", "stroke"):
            if attribute in element.attrib:
                element.set(attribute, normalized_color(asset, element.attrib[attribute]))
        if "font-family" in element.attrib:
            element.set("font-family", FONT_FAMILY)
        if "style" in element.attrib:
            element.set(
                "style", normalize_inline_style(asset, element.attrib["style"])
            )
        apply_semantic_overrides(asset, element)

    if patched_geometry_dom_hash != geometry_dom_hash_from_tree(tree):
        raise AssertionError(f"Normalization changed patched data or geometry: {asset.master_name}")

    ET.indent(tree, space="  ")
    buffer = io.BytesIO()
    tree.write(buffer, encoding="utf-8", xml_declaration=True)
    return buffer.getvalue()


def _sanitized_style(style: str) -> str:
    value = REMOVABLE_DECLARATION_RE.sub("", style)
    value = re.sub(r";+", ";", value)
    return re.sub(r"\s+", " ", value).strip(" ;")


def _invariant_node(element: ET.Element, *, is_root: bool = False) -> tuple:
    name = local_name(element.tag)
    if name in {"title", "desc"} and is_root:
        return ()
    attributes: list[tuple[str, str]] = []
    for key, value in element.attrib.items():
        key_name = local_name(key)
        if is_root and key_name in {"width", "height", "role", "aria-labelledby"}:
            continue
        if key_name in {"fill", "stroke", "font-family"}:
            continue
        if key_name == "style":
            sanitized = _sanitized_style(value)
            if sanitized:
                attributes.append((key, sanitized))
            continue
        attributes.append((key, value))
    if name == "style":
        text = _sanitized_style(element.text or "")
    elif name in {"text", "tspan"}:
        raw_text = element.text or ""
        text = raw_text if raw_text.strip() else ""
    else:
        raw_text = element.text or ""
        text = raw_text if raw_text.strip() else ""
    children = tuple(
        node
        for child in element
        if (node := _invariant_node(child, is_root=False))
    )
    return (name, tuple(attributes), text, children)


def geometry_dom_hash_from_tree(tree: ET.ElementTree) -> str:
    root = tree.getroot()
    children = tuple(
        node
        for child in root
        if local_name(child.tag) not in {"title", "desc"}
        if (node := _invariant_node(child, is_root=False))
    )
    root_tuple = (
        local_name(root.tag),
        tuple(
            (key, value)
            for key, value in root.attrib.items()
            if local_name(key) not in {"width", "height", "role", "aria-labelledby"}
        ),
        "",
        children,
    )
    return hashlib.sha256(repr(root_tuple).encode("utf-8")).hexdigest()


def geometry_dom_hash(data: bytes) -> str:
    return geometry_dom_hash_from_tree(parse_svg(data))


def render_png(svg_data: bytes, output_path: Path) -> tuple[int, int]:
    raw_png = cairosvg.svg2png(
        bytestring=svg_data,
        output_width=OUTPUT_WIDTH_PX,
        dpi=OUTPUT_DPI,
    )
    with Image.open(io.BytesIO(raw_png)) as image:
        image.load()
        output = io.BytesIO()
        image.save(
            output,
            format="PNG",
            dpi=(OUTPUT_DPI, OUTPUT_DPI),
            optimize=False,
            compress_level=6,
        )
        dimensions = image.size
    output_path.write_bytes(output.getvalue())
    if dimensions[0] != OUTPUT_WIDTH_PX:
        raise AssertionError(f"Unexpected PNG width: {output_path}: {dimensions}")
    if output_path.stat().st_size >= 5 * 1024 * 1024:
        raise AssertionError(f"PNG exceeds 5 MiB: {output_path}")
    return dimensions


def write_manifest(paths: list[Path]) -> None:
    lines = [f"{file_sha256(path)}  {path.name}" for path in paths]
    (OUTPUT_DIR / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MIRROR_DIR.mkdir(parents=True, exist_ok=True)
    svg_paths: list[Path] = []
    png_paths: list[Path] = []
    for asset in ASSETS:
        svg_data = normalize_svg(asset)
        svg_path = OUTPUT_DIR / asset.svg_name
        mirror_path = MIRROR_DIR / asset.mirror_name
        png_path = OUTPUT_DIR / asset.png_name
        svg_path.write_bytes(svg_data)
        mirror_path.write_bytes(svg_data)
        render_png(svg_data, png_path)
        svg_paths.append(svg_path)
        png_paths.append(png_path)
    write_manifest(svg_paths + png_paths)
    print(
        f"Normalized six physician SVG masters and rendered six {OUTPUT_DPI} DPI PNGs in {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
