#!/usr/bin/env python3
"""Build and validate the regional-metastasis-excluded manuscript."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import struct
import subprocess
import zipfile
from pathlib import Path

from lxml import etree


ROOT = Path(__file__).resolve().parent
SOURCE = Path("/Users/yizhoucc/Downloads/20261223_JAMA_manuscript(1).docx")
OUTPUT = ROOT / "20261223_JAMA_manuscript_regional_metastasis_removed.docx"
SOURCE_SHA256 = "0d9e682a9115e564055106a439349a9eb542c37a5051f68ce0f923cf563e4456"
DATA_COMMIT = "1497ac5e937e55cc71a6ffe422f82a0d925ef611"
FIGURE_COMMIT = "a57451ecd9502e8eaa9e6180d519e2ef75e219e6"
DATA_ROOT = "results/extraction_comparison/clinician_ratings/filtered_metastasis_20261223"
FIGURE_ROOT = "results/extraction_comparison/clinician_ratings/draft_figures"

SUPPLEMENTARY_TABLE_S1_NUMBER = 6
SUPPLEMENTARY_TABLE_S1_REGIONAL_ROW = [
    "Regional or overall metastasis",
    "Breast cancer and PDAC",
    "Cancer_Diagnosis.Metastasis",
    "Regional nodal and distant involvement, with the site and certainty of each supported finding.",
]
SUPPLEMENTARY_TABLE_S1_RETAINED_FIELDS = [
    "Active anticancer medications",
    "Stage",
    "Distant metastasis",
    "Treatment response",
    "Breast cancer type and receptors",
    "Completed molecular or genetic results",
]

SUPPLEMENTARY_TABLE_S2_NUMBERS = (7, 8)
SUPPLEMENTARY_TABLE_S2_REMOVED_LABEL = "Q4  Metastasis (incl. regional)"
SUPPLEMENTARY_TABLE_S2_LABEL_REPLACEMENTS = [
    ("Q5  Treatment response", "Q4  Treatment response"),
    ("Q6  Type / receptors (ER/PR/HER2)", "Q5  Type / receptors (ER/PR/HER2)"),
    ("Q7  Molecular / genetic results", "Q6  Molecular / genetic results"),
    ("Q8  Genetic testing plan", "Q7  Genetic testing plan"),
    ("Q9  Supportive medications", "Q8  Supportive medications"),
    ("Q10  Procedure plan", "Q9  Procedure plan"),
    ("Q11  Imaging plan", "Q10  Imaging plan"),
    ("Q12  Lab plan", "Q11  Lab plan"),
    ("Q13  Medication plan", "Q12  Medication plan"),
    ("Q14  Recent treatment changes", "Q13  Recent treatment changes"),
]
SUPPLEMENTARY_TABLE_S2_FINAL_LABELS = [
    "Q1  Current medications",
    "Q2  Cancer stage",
    "Q3  Distant metastasis",
    *(new for _old, new in SUPPLEMENTARY_TABLE_S2_LABEL_REPLACEMENTS),
]
SUPPLEMENTARY_TABLE_S2_NOTE_OLD = "All 14 required fields are shown in their original order"
SUPPLEMENTARY_TABLE_S2_NOTE_NEW = (
    "The 13 breast cancer fields included in the analysis are shown in their original order"
)

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
}

FIGURES = {
    "word/media/image2.png": (
        f"{FIGURE_ROOT}/figure2_evaluator_distribution_print.png",
        "fa6bc27472b490c67ac9dc1afe35bb420e98d4cc7dc39eaf639266141f3b6374",
    ),
    "word/media/image3.png": (
        f"{FIGURE_ROOT}/figure3_interrater_matrix_print.png",
        "c2961cdf8d1c5ba93c4c08b495b791d2d27794bf6f7ada2f63f59a8e45c0f18d",
    ),
    "word/media/image4.png": (
        f"{FIGURE_ROOT}/figure4_effect_profile_print.png",
        "a0edf106dffc1c40e85f33ab791f6d3a28c2203571bfe1e43b98d99898dbbad7",
    ),
    "word/media/image5.png": (
        f"{FIGURE_ROOT}/supplementary_figure_s1_note_margins_print.png",
        "1a0bb7c2ee3b36d92f0e3a52b530ead7e6304b7d8bd3295c6fccf6d21f87a10e",
    ),
}

UNCHANGED_IMAGE_SHA256 = {
    "word/media/image1.png": "5d8ec15eb17b48509bc5e47354c95f10da39b98cafe7862f9e99851d4fd89b29",
    "word/media/image6.png": "eff28a2eee8ffab41a78b278ba620f28af059d1a5c0845d091ed051521b17e61",
}

# Every replacement below changes only numbers, numeric expressions, or number words.
PARAGRAPH_PATCHES: list[tuple[str, list[tuple[str, str, int]]]] = [
    (
        "In this comparative study of 40 breast cancer and pancreatic cancer notes",
        [("32.4%", "31.3%", 1), ("79.98%", "80.69%", 1)],
    ),
    (
        "Results: Across 2160 physician judgments",
        [
            ("2160", "2000", 1),
            ("699 (32.4%)", "625 (31.3%)", 1),
            ("171 (7.9%)", "145 (7.3%)", 1),
            ("1290 (59.7%)", "1230 (61.5%)", 1),
            ("870 directional", "770 directional", 1),
            ("79.98%", "80.69%", 1),
            ("75.75%-83.63%", "76.07%-84.59%", 1),
            ("81.66%", "80.31%", 1),
            ("76.02%-86.21%", "73.70%-85.58%", 1),
            ("78.15%", "81.05%", 1),
            ("71.47%-83.62%", "74.18%-86.43%", 1),
        ],
    ),
    (
        "Before evaluating the holdout set, the authors designated seven core fields",
        [("seven core fields", "six core fields", 1)],
    ),
    (
        "Exploratory analysis of core fields used one joint population averaged logistic GEE",
        [("495 directional", "395 directional", 1)],
    ),
    (
        "All four physicians evaluated both cancer types",
        [
            ("2,160", "2,000", 1),
            ("699 times", "625 times", 1),
            ("1,290 comparisons", "1,230 comparisons", 1),
            ("171 times", "145 times", 1),
            ("32.36%", "31.25%", 1),
            ("59.72%", "61.50%", 1),
            ("7.92%", "7.25%", 1),
            ("870 directional", "770 directional", 1),
            ("80.34%", "81.17%", 1),
            ("76.14%", "76.75%", 1),
            ("83.96%", "84.91%", 1),
            ("65.5%", "71.7%", 1),
            ("90.8%", "89.2%", 1),
        ],
    ),
    (
        "For breast cancer notes, all four physicians independently favored the harness",
        [
            ("363 harness", "314 harness", 1),
            ("80 baseline", "75 baseline", 1),
            ("677 ties", "651 ties", 1),
            ("18 harness wins, one baseline win, and one tie", "18 harness wins, two baseline win, and zero tie", 1),
            ("all 20 notes", "all 19 notes", 2),
            ("16 harness wins, two baseline wins, and two ties", "13 harness wins, two baseline wins, and five ties", 1),
        ],
    ),
    (
        "For pancreatic cancer notes, the evaluations produced",
        [("336 harness", "311 harness", 1), ("91 baseline", "70 baseline", 1), ("613 ties", "579 ties", 1)],
    ),
    (
        "The adjusted probability of a harness preference among directional judgments",
        [
            ("79.98%", "80.69%", 1),
            ("75.75%", "76.07%", 1),
            ("83.63%", "84.59%", 1),
            ("81.66%", "80.31%", 1),
            ("76.02%", "73.70%", 1),
            ("86.21%", "85.58%", 1),
            ("78.15%", "81.05%", 1),
            ("71.47%", "74.18%", 1),
            ("83.62%", "86.43%", 1),
            ("3.995", "4.178", 1),
            ("3.12 to 5.11", "3.18 to 5.49", 1),
            ("4.45", "4.08", 1),
            ("3.17", "2.80", 1),
            ("6.25", "5.94", 1),
            ("3.576", "4.278", 1),
            ("2.51 to 5.11", "2.87 to 6.37", 1),
        ],
    ),
    (
        "Sensitivity analyses supported the primary findings",
        [
            ("+24.4", "+24.0", 1),
            ("+20.4", "+19.9", 1),
            ("+28.5", "+28.1", 1),
            ("39 of 40", "38 of 40", 1),
            ("97.5%", "95.0%", 1),
            ("77.08%", "78.49%", 1),
            ("83.53%", "83.73%", 1),
        ],
    ),
    (
        "Pairwise exact agreement ranged from",
        [("73.1%", "74.2%", 1), ("82.9%", "83.5%", 1), ("0.511", "0.509", 1), ("0.646", "0.686", 1)],
    ),
    (
        "Pairwise exact agreement and Cohen's kappa among four physicians",
        [("260 judgments", "240 judgments", 1), ("280 judgments", "260 judgments", 1)],
    ),
    (
        "We examined physician preferences across the seven prespecified clinical extraction fields",
        [
            ("seven prespecified", "six prespecified", 1),
            ("1,040", "880", 1),
            ("418 comparisons", "344 comparisons", 1),
            ("40.2%", "39.1%", 1),
            ("77 (7.4%)", "51 (5.8%)", 1),
            ("545 (52.4%)", "485 (55.1%)", 1),
            ("84.4%", "87.1%", 1),
            ("all 7 fields", "all 6 fields", 1),
            ("62.4%", "59.0%", 1),
            ("38.6%", "35.5%", 1),
            ("81.5%", "79.0%", 1),
        ],
    ),
    (
        "Panel A reports the raw harness, tie, and baseline counts overall and for seven fields",
        [("seven fields", "six fields", 1), ("495 directional", "395 directional", 1)],
    ),
    (
        "After combining physician ratings for each note",
        [("all 20 breast", "all 19 breast", 1)],
    ),
    (
        "Supplementary Figure S1. Note level preference margins",
        [("All 20 breast", "All 19 breast", 1)],
    ),
]

# These are the only authorized non-numeric wording updates after the locked
# numeric analysis patch and Supplementary Table S1 row removal.
WORDING_PATCHES: list[tuple[str, list[tuple[str, str, int]]]] = [
    (
        "In this comparative study of 40 breast cancer and pancreatic cancer notes",
        [("31.3% of notes", "31.3% of all judgments", 1)],
    ),
    (
        "For breast cancer notes, all four physicians independently favored the harness",
        [("all 19 notes", "19 of 20 notes", 2)],
    ),
    (
        "After combining physician ratings for each note",
        [("all 19 breast cancer notes", "19 of 20 breast cancer notes", 1)],
    ),
    (
        "Supplementary Figure S1. Note level preference margins",
        [("All 19 breast cancer notes", "19 of 20 breast cancer notes", 1)],
    ),
]

TABLE_REPLACEMENTS: dict[int, list[tuple[list[str], list[str]]]] = {
    3: [
        (["01", "280", "84", "22", "174", "79.2%"], ["01", "260", "75", "21", "164", "78.1%"]),
        (["02", "280", "79", "8", "193", "90.8%"], ["02", "260", "65", "8", "187", "89.0%"]),
        (["03", "280", "119", "24", "137", "83.2%"], ["03", "260", "103", "22", "135", "82.4%"]),
        (["04", "280", "81", "26", "173", "75.7%"], ["04", "260", "71", "24", "165", "74.7%"]),
        (["All", "1,120", "363", "80", "677", "81.9%"], ["All", "1,040", "314", "75", "651", "80.7%"]),
    ],
    4: [
        (["01", "260", "75", "14", "171", "84.3%"], ["01", "240", "66", "12", "162", "84.6%"]),
        (["02", "260", "86", "9", "165", "90.5%"], ["02", "240", "74", "9", "157", "89.2%"]),
        (["03", "260", "103", "30", "127", "77.4%"], ["03", "240", "100", "21", "119", "82.6%"]),
        (["04", "260", "72", "38", "150", "65.5%"], ["04", "240", "71", "28", "141", "71.7%"]),
        (["All", "1,040", "336", "91", "613", "78.7%"], ["All", "960", "311", "70", "579", "81.6%"]),
    ],
    5: [
        (["Overall", "870", "699", "171", "40", "79.98% (75.75%-83.63%)", "3.995 (3.124-5.110)", "2.67e-28"],
         ["Overall", "770", "625", "145", "40", "80.69% (76.07%-84.59%)", "4.178 (3.179-5.491)", "1.1e-24"]),
        (["Breast cancer", "443", "363", "80", "20", "81.66% (76.02%-86.21%)", "4.452 (3.169-6.253)", "7.04e-18"],
         ["Breast cancer", "389", "314", "75", "20", "80.31% (73.70%-85.58%)", "4.079 (2.803-5.935)", "2.09e-13"]),
        (["PDAC", "427", "336", "91", "20", "78.15% (71.47%-83.62%)", "3.576 (2.505-5.105)", "2.30e-12"],
         ["PDAC", "381", "311", "70", "20", "81.05% (74.18%-86.43%)", "4.278 (2.873-6.369)", "8.18e-13"]),
    ],
    9: [
        (["Breast cancer", "Physician 1 vs Physician 2", "280", "82.9%", "0.646"], ["Breast cancer", "Physician 1 vs Physician 2", "260", "83.5%", "0.649"]),
        (["Breast cancer", "Physician 1 vs Physician 3", "280", "80.0%", "0.644"], ["Breast cancer", "Physician 1 vs Physician 3", "260", "82.7%", "0.686"]),
        (["Breast cancer", "Physician 1 vs Physician 4", "280", "81.4%", "0.644"], ["Breast cancer", "Physician 1 vs Physician 4", "260", "81.5%", "0.640"]),
        (["Breast cancer", "Physician 2 vs Physician 3", "280", "73.6%", "0.511"], ["Breast cancer", "Physician 2 vs Physician 3", "260", "74.2%", "0.509"]),
        (["Breast cancer", "Physician 2 vs Physician 4", "280", "77.1%", "0.533"], ["Breast cancer", "Physician 2 vs Physician 4", "260", "77.3%", "0.520"]),
        (["Breast cancer", "Physician 3 vs Physician 4", "280", "73.2%", "0.527"], ["Breast cancer", "Physician 3 vs Physician 4", "260", "75.0%", "0.549"]),
        (["PDAC", "Physician 1 vs Physician 2", "260", "80.0%", "0.588"], ["PDAC", "Physician 1 vs Physician 2", "240", "79.6%", "0.567"]),
        (["PDAC", "Physician 1 vs Physician 3", "260", "73.8%", "0.532"], ["PDAC", "Physician 1 vs Physician 3", "240", "78.3%", "0.603"]),
        (["PDAC", "Physician 1 vs Physician 4", "260", "75.8%", "0.545"], ["PDAC", "Physician 1 vs Physician 4", "240", "77.1%", "0.556"]),
        (["PDAC", "Physician 2 vs Physician 3", "260", "73.8%", "0.529"], ["PDAC", "Physician 2 vs Physician 3", "240", "77.9%", "0.594"]),
        (["PDAC", "Physician 2 vs Physician 4", "260", "74.2%", "0.520"], ["PDAC", "Physician 2 vs Physician 4", "240", "76.7%", "0.551"]),
        (["PDAC", "Physician 3 vs Physician 4", "260", "73.1%", "0.545"], ["PDAC", "Physician 3 vs Physician 4", "240", "75.8%", "0.580"]),
    ],
    10: [
        (["Physician 01", "675", "40", "79.72% (75.62%-83.28%)", "3.930 (3.101-4.981)", "1.06e-29"],
         ["Physician 01", "596", "40", "80.86% (76.44%-84.61%)", "4.224 (3.244-5.500)", "1.06e-26"]),
        (["Physician 02", "688", "40", "77.08% (72.19%-81.33%)", "3.363 (2.596-4.357)", "4.12e-20"],
         ["Physician 02", "614", "40", "78.49% (73.30%-82.91%)", "3.650 (2.745-4.852)", "5.03e-19"]),
        (["Physician 03", "594", "40", "80.01% (75.72%-83.70%)", "4.002 (3.119-5.136)", "1.2e-27"],
         ["Physician 03", "524", "40", "80.10% (75.27%-84.19%)", "4.025 (3.044-5.324)", "1.6e-22"]),
        (["Physician 04", "653", "40", "83.53% (79.37%-87.00%)", "5.073 (3.847-6.690)", "1.22e-30"],
         ["Physician 04", "576", "40", "83.73% (79.18%-87.45%)", "5.147 (3.803-6.966)", "2.55e-26"]),
    ],
}

NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "hundred", "thousand", "million",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def git_bytes(commit: str, path: str) -> bytes:
    result = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
    )
    return result.stdout


def text(element: etree._Element) -> str:
    return "".join(element.xpath(".//w:t/text()", namespaces=NS))


def patch_visible_text(container: etree._Element, old: str, new: str, expected_count: int = 1) -> None:
    nodes = container.xpath(".//w:t", namespaces=NS)
    matches = [node for node in nodes if old in (node.text or "")]
    total = sum((node.text or "").count(old) for node in nodes)
    if total != expected_count:
        raise ValueError(f"Expected {expected_count} occurrence(s) of {old!r}; found {total}")
    for node in matches:
        node.text = (node.text or "").replace(old, new)


def find_paragraph(root: etree._Element, needle: str) -> etree._Element:
    matches = [p for p in root.xpath("./w:body/w:p", namespaces=NS) if needle in text(p)]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph containing {needle!r}; found {len(matches)}")
    return matches[0]


def cell_text(cell: etree._Element) -> str:
    return text(cell)


def table_rows(table: etree._Element) -> list[list[str]]:
    return [
        [cell_text(cell) for cell in row.xpath("./w:tc", namespaces=NS)]
        for row in table.xpath("./w:tr", namespaces=NS)
    ]


def remove_supplementary_table_s1_regional_row(root: etree._Element) -> str:
    tables = root.xpath(".//w:tbl", namespaces=NS)
    if len(tables) != 10:
        raise ValueError(f"Expected 10 tables; found {len(tables)}")
    table = tables[SUPPLEMENTARY_TABLE_S1_NUMBER - 1]
    matches = [
        row
        for row in table.xpath("./w:tr", namespaces=NS)
        if [cell_text(cell) for cell in row.xpath("./w:tc", namespaces=NS)]
        == SUPPLEMENTARY_TABLE_S1_REGIONAL_ROW
    ]
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one Supplementary Table S1 regional-metastasis row; "
            f"found {len(matches)}"
        )
    table.remove(matches[0])
    return "TABLE 6: removed " + " | ".join(SUPPLEMENTARY_TABLE_S1_REGIONAL_ROW)


def supplementary_table_s2_rows(root: etree._Element) -> list[etree._Element]:
    tables = root.xpath(".//w:tbl", namespaces=NS)
    if len(tables) != 10:
        raise ValueError(f"Expected 10 tables; found {len(tables)}")
    rows: list[etree._Element] = []
    for table_number in SUPPLEMENTARY_TABLE_S2_NUMBERS:
        table_rows_xml = tables[table_number - 1].xpath("./w:tr", namespaces=NS)
        if not table_rows_xml:
            raise ValueError(f"Supplementary Table S2 part {table_number} has no rows")
        header = [cell_text(cell) for cell in table_rows_xml[0].xpath("./w:tc", namespaces=NS)]
        if header != ["Extraction field", "System A", "System B"]:
            raise ValueError(f"Unexpected Supplementary Table S2 header in table {table_number}: {header!r}")
        rows.extend(table_rows_xml[1:])
    return rows


def update_supplementary_table_s2_breast_interface(root: etree._Element) -> list[str]:
    rows = supplementary_table_s2_rows(root)
    by_label = {
        cell_text(row.xpath("./w:tc", namespaces=NS)[0]): row
        for row in rows
    }
    if len(by_label) != len(rows):
        raise ValueError("Supplementary Table S2 contains duplicate extraction-field labels")

    removed = by_label.get(SUPPLEMENTARY_TABLE_S2_REMOVED_LABEL)
    if removed is None:
        raise ValueError("Supplementary Table S2 regional-metastasis row was not found")
    removed.getparent().remove(removed)

    changes = [f"S2: removed {SUPPLEMENTARY_TABLE_S2_REMOVED_LABEL}"]
    for old, new in SUPPLEMENTARY_TABLE_S2_LABEL_REPLACEMENTS:
        row = by_label.get(old)
        if row is None:
            raise ValueError(f"Supplementary Table S2 row was not found: {old}")
        field_cell = row.xpath("./w:tc", namespaces=NS)[0]
        patch_visible_text(field_cell, old, new, 1)
        changes.append(f"S2: {old} => {new}")

    note = find_paragraph(root, SUPPLEMENTARY_TABLE_S2_NOTE_OLD)
    patch_visible_text(note, SUPPLEMENTARY_TABLE_S2_NOTE_OLD, SUPPLEMENTARY_TABLE_S2_NOTE_NEW, 1)
    changes.append(
        f"S2 note: {SUPPLEMENTARY_TABLE_S2_NOTE_OLD} => {SUPPLEMENTARY_TABLE_S2_NOTE_NEW}"
    )
    return changes


def apply_authorized_wording_updates(root: etree._Element) -> list[str]:
    changes: list[str] = []
    for needle, replacements in WORDING_PATCHES:
        paragraph = find_paragraph(root, needle)
        before = text(paragraph)
        for old, new, count in replacements:
            patch_visible_text(paragraph, old, new, count)
        changes.append(f"WORDING: {before} => {text(paragraph)}")
    return changes


def patch_document_xml(
    data: bytes,
    *,
    remove_s1_regional_row: bool = True,
    apply_wording_updates: bool = True,
    update_s2_breast_interface: bool = True,
) -> tuple[bytes, list[str]]:
    root = etree.fromstring(data)
    changes: list[str] = []
    for needle, replacements in PARAGRAPH_PATCHES:
        paragraph = find_paragraph(root, needle)
        before = text(paragraph)
        for old, new, count in replacements:
            patch_visible_text(paragraph, old, new, count)
        changes.append(f"PARAGRAPH: {before} => {text(paragraph)}")

    tables = root.xpath(".//w:tbl", namespaces=NS)
    if len(tables) != 10:
        raise ValueError(f"Expected 10 tables; found {len(tables)}")
    for table_number, replacements in TABLE_REPLACEMENTS.items():
        table = tables[table_number - 1]
        rows = table.xpath("./w:tr", namespaces=NS)
        if len(rows) != len(replacements) + 1:
            raise ValueError(f"Unexpected row count for table {table_number}")
        for row_number, (old_row, new_row) in enumerate(replacements, start=1):
            cells = rows[row_number].xpath("./w:tc", namespaces=NS)
            actual = [cell_text(cell) for cell in cells]
            if actual != old_row:
                raise ValueError(f"Table {table_number} row {row_number} mismatch: {actual!r}")
            for column, (old, new) in enumerate(zip(old_row, new_row)):
                if old != new:
                    patch_visible_text(cells[column], old, new, 1)
                    changes.append(f"TABLE {table_number} R{row_number}C{column}: {old} => {new}")

    if remove_s1_regional_row:
        changes.append(remove_supplementary_table_s1_regional_row(root))

    if apply_wording_updates:
        changes.extend(apply_authorized_wording_updates(root))

    if update_s2_breast_interface:
        changes.extend(update_supplementary_table_s2_breast_interface(root))

    return (
        etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True),
        changes,
    )


def png_dimensions(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError("Expected PNG image")
    return struct.unpack(">II", data[16:24])


def build() -> list[str]:
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("The read-only source DOCX SHA-256 does not match")

    replacement_images: dict[str, bytes] = {}
    with zipfile.ZipFile(SOURCE) as source_zip:
        source_sizes = {
            name: png_dimensions(source_zip.read(name))
            for name in FIGURES
        }
        document_xml, changes = patch_document_xml(source_zip.read("word/document.xml"))
        for package_name, (repo_path, expected_sha) in FIGURES.items():
            payload = git_bytes(FIGURE_COMMIT, repo_path)
            if sha256_bytes(payload) != expected_sha:
                raise ValueError(f"Figure hash mismatch for {repo_path}")
            if png_dimensions(payload) != source_sizes[package_name]:
                raise ValueError(f"Figure dimensions changed for {repo_path}")
            replacement_images[package_name] = payload

        temp = OUTPUT.with_suffix(".tmp.docx")
        if temp.exists():
            temp.unlink()
        with zipfile.ZipFile(temp, "w") as output_zip:
            for info in source_zip.infolist():
                if info.filename == "word/document.xml":
                    payload = document_xml
                else:
                    payload = replacement_images.get(info.filename, source_zip.read(info))
                output_zip.writestr(info, payload)
        temp.replace(OUTPUT)
    return changes


def visible_units(root: etree._Element) -> list[tuple[str, str]]:
    units: list[tuple[str, str]] = []
    paragraph_number = 0
    table_number = 0
    for child in root.xpath("./w:body/*", namespaces=NS):
        if child.tag == f"{{{NS['w']}}}p":
            paragraph_number += 1
            units.append((f"P{paragraph_number}", text(child)))
        elif child.tag == f"{{{NS['w']}}}tbl":
            table_number += 1
            for row_number, row in enumerate(child.xpath("./w:tr", namespaces=NS)):
                for column_number, cell in enumerate(row.xpath("./w:tc", namespaces=NS)):
                    units.append((f"T{table_number}R{row_number}C{column_number}", cell_text(cell)))
    return units


def nonnumeric_words(value: str) -> list[str]:
    words = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", value)
    return [word for word in words if word.lower() not in NUMBER_WORDS]


def csv_rows(path: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(git_bytes(DATA_COMMIT, f"{DATA_ROOT}/{path}").decode("utf-8"))))


def validate_authoritative_data(output_root: etree._Element) -> None:
    descriptive = {row["scope"]: row for row in csv_rows("descriptive_summary.csv")}
    assert int(descriptive["Overall"]["total_judgments"]) == 2000
    assert int(descriptive["Overall"]["harness_preferences"]) == 625
    assert int(descriptive["Overall"]["baseline_preferences"]) == 145
    assert int(descriptive["Overall"]["ties"]) == 1230
    assert int(descriptive["Overall"]["directional_judgments"]) == 770

    physician_rows = csv_rows("physician_by_cancer_summary.csv")
    for cancer, table_number in (("Breast cancer", 3), ("PDAC", 4)):
        rows = [row for row in physician_rows if row["cancer"] == cancer]
        assert len(rows) == 4
        assert sum(int(row["total_judgments"]) for row in rows) == (1040 if cancer == "Breast cancer" else 960)
        assert sum(int(row["harness_preferences"]) for row in rows) == (314 if cancer == "Breast cancer" else 311)
        assert sum(int(row["baseline_preferences"]) for row in rows) == (75 if cancer == "Breast cancer" else 70)
        assert sum(int(row["ties"]) for row in rows) == (651 if cancer == "Breast cancer" else 579)
        expected = [new for _old, new in TABLE_REPLACEMENTS[table_number]]
        actual = table_rows(output_root.xpath(".//w:tbl", namespaces=NS)[table_number - 1])[1:]
        assert actual == expected

    tables = output_root.xpath(".//w:tbl", namespaces=NS)
    for table_number in (5, 9, 10):
        expected = [new for _old, new in TABLE_REPLACEMENTS[table_number]]
        actual = table_rows(tables[table_number - 1])[1:]
        assert actual == expected

    assert 625 + 145 + 1230 == 2000
    assert 625 + 145 == 770
    assert 314 + 75 + 651 == 1040
    assert 314 + 75 == 389
    assert 311 + 70 + 579 == 960
    assert 311 + 70 == 381
    assert 344 + 51 + 485 == 880
    assert 344 + 51 == 395


def validate() -> list[tuple[str, str, str]]:
    if sha256(SOURCE) != SOURCE_SHA256:
        raise AssertionError("Source DOCX changed")
    with zipfile.ZipFile(SOURCE) as source_zip, zipfile.ZipFile(OUTPUT) as output_zip:
        if source_zip.namelist() != output_zip.namelist():
            raise AssertionError("DOCX package member list changed")
        changed_parts = [
            name for name in source_zip.namelist()
            if source_zip.read(name) != output_zip.read(name)
        ]
        expected_parts = ["word/document.xml", *FIGURES]
        if changed_parts != expected_parts:
            raise AssertionError(f"Unexpected changed package parts: {changed_parts}")

        source_document_xml = source_zip.read("word/document.xml")
        source_root = etree.fromstring(source_document_xml)
        output_root = etree.fromstring(output_zip.read("word/document.xml"))

        numeric_document_xml, _ = patch_document_xml(
            source_document_xml,
            remove_s1_regional_row=False,
            apply_wording_updates=False,
            update_s2_breast_interface=False,
        )
        numeric_root = etree.fromstring(numeric_document_xml)
        pre_wording_root = etree.fromstring(numeric_document_xml)
        remove_supplementary_table_s1_regional_row(pre_wording_root)
        previous_root = etree.fromstring(etree.tostring(pre_wording_root))
        apply_authorized_wording_updates(previous_root)
        expected_output_root = etree.fromstring(etree.tostring(previous_root))
        update_supplementary_table_s2_breast_interface(expected_output_root)
        if etree.tostring(expected_output_root, method="c14n") != etree.tostring(output_root, method="c14n"):
            raise AssertionError(
                "Output differs from the previous manuscript by more than the authorized Supplementary Table S2 update"
            )

        source_units = visible_units(source_root)
        numeric_units = visible_units(numeric_root)
        if [name for name, _ in source_units] != [name for name, _ in numeric_units]:
            raise AssertionError("Numeric-only baseline visible structure changed")
        numeric_diffs = [
            (name, old, new)
            for (name, old), (_, new) in zip(source_units, numeric_units)
            if old != new
        ]
        if not numeric_diffs:
            raise AssertionError("No visible text changes found")
        for name, old, new in numeric_diffs:
            if nonnumeric_words(old) != nonnumeric_words(new):
                raise AssertionError(f"Non-numeric word sequence changed in {name}: {old!r} => {new!r}")

        pre_wording_units = visible_units(pre_wording_root)
        previous_units = visible_units(previous_root)
        if [name for name, _ in pre_wording_units] != [name for name, _ in previous_units]:
            raise AssertionError("Authorized wording update changed visible structure")
        wording_diffs = [
            (name, old, new)
            for (name, old), (_, new) in zip(pre_wording_units, previous_units)
            if old != new
        ]
        if len(wording_diffs) != 4:
            raise AssertionError(f"Expected four changed paragraphs; found {len(wording_diffs)}")

        previous_s2_rows = {
            cell_text(row.xpath("./w:tc", namespaces=NS)[0]): row
            for row in supplementary_table_s2_rows(previous_root)
        }
        output_s2_rows = supplementary_table_s2_rows(output_root)
        output_s2_labels = [
            cell_text(row.xpath("./w:tc", namespaces=NS)[0])
            for row in output_s2_rows
        ]
        if output_s2_labels != SUPPLEMENTARY_TABLE_S2_FINAL_LABELS:
            raise AssertionError(f"Unexpected Supplementary Table S2 labels: {output_s2_labels!r}")
        if SUPPLEMENTARY_TABLE_S2_REMOVED_LABEL in output_s2_labels:
            raise AssertionError("Supplementary Table S2 regional-metastasis row remains")

        retained_label_pairs = [
            ("Q1  Current medications", "Q1  Current medications"),
            ("Q2  Cancer stage", "Q2  Cancer stage"),
            ("Q3  Distant metastasis", "Q3  Distant metastasis"),
            *SUPPLEMENTARY_TABLE_S2_LABEL_REPLACEMENTS,
        ]
        output_s2_by_label = {
            cell_text(row.xpath("./w:tc", namespaces=NS)[0]): row
            for row in output_s2_rows
        }
        for old_label, new_label in retained_label_pairs:
            previous_row = previous_s2_rows.get(old_label)
            output_row = output_s2_by_label.get(new_label)
            if previous_row is None or output_row is None:
                raise AssertionError(f"Missing Supplementary Table S2 row mapping: {old_label} => {new_label}")
            previous_cells = previous_row.xpath("./w:tc", namespaces=NS)
            output_cells = output_row.xpath("./w:tc", namespaces=NS)
            if len(previous_cells) != 3 or len(output_cells) != 3:
                raise AssertionError(f"Unexpected S2 cell count for {old_label} => {new_label}")
            for column in (1, 2):
                if etree.tostring(previous_cells[column], method="c14n") != etree.tostring(
                    output_cells[column], method="c14n"
                ):
                    raise AssertionError(
                        f"System {'A' if column == 1 else 'B'} content changed for {old_label} => {new_label}"
                    )

        q3_previous = previous_s2_rows["Q3  Distant metastasis"]
        q3_output = output_s2_by_label["Q3  Distant metastasis"]
        if etree.tostring(q3_previous, method="c14n") != etree.tostring(q3_output, method="c14n"):
            raise AssertionError("Supplementary Table S2 Q3 Distant metastasis changed")

        source_drawings = source_root.xpath(".//w:drawing", namespaces=NS)
        output_drawings = output_root.xpath(".//w:drawing", namespaces=NS)
        if len(source_drawings) != 6 or len(output_drawings) != 6:
            raise AssertionError("Expected exactly six drawings")
        for source_drawing, output_drawing in zip(source_drawings, output_drawings):
            if etree.tostring(source_drawing, method="c14n") != etree.tostring(output_drawing, method="c14n"):
                raise AssertionError("Drawing anchor, extent, alt text, or relationship changed")

        for name, expected_sha in UNCHANGED_IMAGE_SHA256.items():
            if sha256_bytes(source_zip.read(name)) != expected_sha:
                raise AssertionError(f"Unexpected source hash for {name}")
            if sha256_bytes(output_zip.read(name)) != expected_sha:
                raise AssertionError(f"Unchanged figure changed: {name}")
        for name, (_repo_path, expected_sha) in FIGURES.items():
            if sha256_bytes(output_zip.read(name)) != expected_sha:
                raise AssertionError(f"Replacement figure hash mismatch: {name}")

        # S1 retains six analysis fields, and S2 is reduced to the same 13 analyzed breast fields.
        if text(source_root).count("Regional or overall metastasis") != text(output_root).count("Regional or overall metastasis") + 1:
            raise AssertionError("Supplementary Table S1 regional-metastasis row was not removed exactly once")
        if text(source_root).count("Cancer_Diagnosis.Metastasis") != text(output_root).count("Cancer_Diagnosis.Metastasis") + 1:
            raise AssertionError("Supplementary Table S1 regional-metastasis rating field was not removed exactly once")

        output_text = text(output_root)
        if output_text.count(SUPPLEMENTARY_TABLE_S2_REMOVED_LABEL) != 0:
            raise AssertionError("Removed Supplementary Table S2 question remains in visible text")
        if output_text.count(SUPPLEMENTARY_TABLE_S2_NOTE_OLD) != 0:
            raise AssertionError("Old Supplementary Table S2 note remains in visible text")
        if output_text.count(SUPPLEMENTARY_TABLE_S2_NOTE_NEW) != 1:
            raise AssertionError("Updated Supplementary Table S2 note is missing or duplicated")

        phrase_counts = {
            "31.3% of notes": 0,
            "31.3% of all judgments": 1,
            "all 19 notes": 0,
            "19 of 20 notes": 2,
            "all 19 breast cancer notes": 0,
            "All 19 breast cancer notes": 0,
            "19 of 20 breast cancer notes": 2,
        }
        for phrase, expected_count in phrase_counts.items():
            actual_count = output_text.count(phrase)
            if actual_count != expected_count:
                raise AssertionError(
                    f"Unexpected count for {phrase!r}: expected {expected_count}, found {actual_count}"
                )

        s1_rows = table_rows(output_root.xpath(".//w:tbl", namespaces=NS)[SUPPLEMENTARY_TABLE_S1_NUMBER - 1])
        if len(s1_rows) != 7:
            raise AssertionError(f"Supplementary Table S1 should contain one header plus six fields; found {len(s1_rows)} rows")
        retained_fields = [row[0] for row in s1_rows[1:]]
        if retained_fields != SUPPLEMENTARY_TABLE_S1_RETAINED_FIELDS:
            raise AssertionError(f"Unexpected Supplementary Table S1 fields: {retained_fields!r}")
        if "Distant metastasis" not in retained_fields:
            raise AssertionError("Distant metastasis was not retained in Supplementary Table S1")

        s2_diffs: list[tuple[str, str, str]] = [
            ("S2 removed row", SUPPLEMENTARY_TABLE_S2_REMOVED_LABEL, "<REMOVED>"),
            *(
                ("S2 question label", old, new)
                for old, new in SUPPLEMENTARY_TABLE_S2_LABEL_REPLACEMENTS
            ),
            (
                "S2 note",
                SUPPLEMENTARY_TABLE_S2_NOTE_OLD,
                SUPPLEMENTARY_TABLE_S2_NOTE_NEW,
            ),
        ]

        source_insertions = len(source_root.xpath(".//w:ins", namespaces=NS))
        output_insertions = len(output_root.xpath(".//w:ins", namespaces=NS))
        source_deletions = len(source_root.xpath(".//w:del", namespaces=NS))
        output_deletions = len(output_root.xpath(".//w:del", namespaces=NS))
        if (source_insertions, source_deletions) != (output_insertions, output_deletions):
            raise AssertionError("Tracked-change structure changed")

        validate_authoritative_data(output_root)
        return s2_diffs


def main() -> None:
    changes = build()
    diffs = validate()
    print(f"Built: {OUTPUT}")
    print(f"SHA256: {sha256(OUTPUT)}")
    print(f"Changed text units: {len(diffs)}")
    print(f"Recorded patch operations: {len(changes)}")
    for name, old, new in diffs:
        print(f"{name}: {old} => {new}")


if __name__ == "__main__":
    main()
