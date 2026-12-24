#!/usr/bin/env python3
"""Export the current LaTeX manuscript to an editable, static Word file.

The exporter reads only the current LaTeX, BibTeX, and figure sources. It uses
Tectonic to resolve numbering and bibliography order, then uses Pandoc to
create DOCX. The submitted Word source is never read or modified.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_DIR = Path(__file__).resolve().parents[1]
EXPECTED_TECTONIC = "0.17.0"
EXPECTED_PANDOC_PREFIX = "3.15"

REQUIRED_ROOT_FILES = (
    "main.tex",
    "jama-manuscript.sty",
    "jama-note.bst",
    "references.bib",
)
EXPECTED_SECTION_FILES = (
    "frontmatter.tex",
    "manuscript.tex",
    "references.tex",
    "supplement.tex",
)
EXPECTED_FIGURE_FILES = (
    "figure1.png",
    "figure2.png",
    "figure3.png",
    "figure4.png",
    "supplementary_figure_s1.png",
    "supplementary_figure_s2.png",
)

# These are the proportions used by the LaTeX source for the 10 physical
# tables. Word widths are normalized to the available page width.
TABLE_WIDTHS = (
    (0.19, 0.34, 0.41),
    (0.15, 0.79),
    (0.12, 0.15, 0.11, 0.11, 0.11, 0.32),
    (0.12, 0.15, 0.11, 0.11, 0.11, 0.32),
    (0.10, 0.10, 0.08, 0.08, 0.08, 0.17, 0.17, 0.10),
    (0.18, 0.13, 0.30, 0.33),
    (0.17, 0.385, 0.385),
    (0.17, 0.385, 0.385),
    (0.13, 0.21, 0.16, 0.18, 0.20),
    (0.15, 0.13, 0.09, 0.21, 0.21, 0.13),
)

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"
ET.register_namespace("w", W_NS)


class ExportError(RuntimeError):
    """Raised when a safe, complete export cannot be produced."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ExportError(message)


def executable_candidates(
    name: str,
    explicit: Path | None,
    environment_name: str,
    project_dir: Path,
) -> list[Path]:
    suffix = ".exe" if os.name == "nt" else ""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit.expanduser())
    if os.environ.get(environment_name):
        candidates.append(Path(os.environ[environment_name]).expanduser())

    tools_dir = project_dir / "tools"
    candidates.extend(
        [
            tools_dir / "bin" / f"{name}{suffix}",
            tools_dir / name / "bin" / f"{name}{suffix}",
        ]
    )
    for directory in sorted(tools_dir.glob(f"{name}-*")):
        candidates.append(directory / "bin" / f"{name}{suffix}")

    on_path = shutil.which(name)
    if on_path:
        candidates.append(Path(on_path))

    if name == "tectonic":
        candidates.append(
            Path.home()
            / ".cache"
            / "codex-runtimes"
            / "codex-primary-runtime"
            / "dependencies"
            / "bin"
            / "override"
            / f"tectonic{suffix}"
        )

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def resolve_executable(
    name: str,
    explicit: Path | None,
    environment_name: str,
    project_dir: Path,
) -> Path:
    candidates = executable_candidates(name, explicit, environment_name, project_dir)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    searched = "\n  - ".join(str(path) for path in candidates) or "PATH"
    raise ExportError(
        f"{name} was not found. Searched:\n  - {searched}\n"
        f"Place the official portable executable under tools/bin/{name}, "
        f"add it to PATH, or set {environment_name}. No system installation "
        "or online manuscript service is required."
    )


def run_version(executable: Path) -> str:
    process = subprocess.run(
        [str(executable), "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    return (process.stdout or process.stderr).splitlines()[0].strip()


def validate_tool_versions(tectonic: Path, pandoc: Path) -> tuple[str, str]:
    tectonic_line = run_version(tectonic)
    pandoc_line = run_version(pandoc)
    require(
        tectonic_line == f"Tectonic {EXPECTED_TECTONIC}",
        f"Expected Tectonic {EXPECTED_TECTONIC}, found: {tectonic_line}",
    )
    pandoc_match = re.fullmatch(r"pandoc\s+([0-9.]+)", pandoc_line)
    require(pandoc_match is not None, f"Could not parse Pandoc version: {pandoc_line}")
    pandoc_version = pandoc_match.group(1)
    require(
        pandoc_version == EXPECTED_PANDOC_PREFIX
        or pandoc_version.startswith(EXPECTED_PANDOC_PREFIX + "."),
        f"Expected Pandoc {EXPECTED_PANDOC_PREFIX}, found: {pandoc_version}",
    )
    return tectonic_line, pandoc_line


def run_checked(command: list[str], cwd: Path, label: str) -> None:
    process = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if process.returncode == 0:
        return
    details = "\n".join(part.strip() for part in (process.stdout, process.stderr) if part.strip())
    raise ExportError(f"{label} failed with exit code {process.returncode}.\n{details}")


def copy_current_project(project_dir: Path, destination: Path) -> None:
    for name in REQUIRED_ROOT_FILES:
        source = project_dir / name
        require(source.is_file(), f"Missing LaTeX source: {source}")
        shutil.copy2(source, destination / name)

    section_dir = destination / "sections"
    figure_dir = destination / "figures"
    section_dir.mkdir()
    figure_dir.mkdir()
    for name in EXPECTED_SECTION_FILES:
        source = project_dir / "sections" / name
        require(source.is_file(), f"Missing section source: {source}")
        shutil.copy2(source, section_dir / name)
    for name in EXPECTED_FIGURE_FILES:
        source = project_dir / "figures" / name
        require(source.is_file(), f"Missing figure source: {source}")
        shutil.copy2(source, figure_dir / name)


def parse_aux(aux_text: str) -> tuple[dict[str, str], dict[str, str]]:
    labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}", aux_text))
    citations = dict(re.findall(r"\\bibcite\{([^}]+)\}\{([^}]+)\}", aux_text))
    require(len(labels) >= 15, f"Expected at least 15 LaTeX labels, found {len(labels)}")
    require(
        citations == {f"ref{i}": str(i) for i in range(1, 15)},
        f"Unexpected bibliography numbering: {citations}",
    )
    return labels, citations


def prefix_captions(text: str, labels: dict[str, str]) -> str:
    out: list[str] = []
    cursor = 0
    while True:
        choices = [
            (text.find(r"\caption{", cursor), r"\caption{"),
            (text.find(r"\captionof{table}{", cursor), r"\captionof{table}{"),
        ]
        choices = [(position, marker) for position, marker in choices if position >= 0]
        if not choices:
            out.append(text[cursor:])
            break
        start, marker = min(choices)
        out.append(text[cursor:start])
        body_start = start + len(marker)
        depth = 1
        index = body_start
        while index < len(text) and depth:
            if text[index] == "{" and (index == 0 or text[index - 1] != "\\"):
                depth += 1
            elif text[index] == "}" and (index == 0 or text[index - 1] != "\\"):
                depth -= 1
            index += 1
        require(depth == 0, "Unbalanced LaTeX caption braces")
        caption = text[body_start : index - 1]
        label_match = re.match(r"(\s*)\\label\{([^}]+)\}", text[index:])
        if not label_match:
            out.append(text[start:index])
            cursor = index
            continue
        key = label_match.group(2)
        number = labels.get(key)
        if key.startswith("sfig:"):
            kind = "Supplementary Figure"
        elif key.startswith("stab:"):
            kind = "Supplementary Table"
        elif key.startswith("fig:"):
            kind = "Figure"
        elif key.startswith("tab:"):
            kind = "Table"
        else:
            kind = ""
        prefix = f"{kind} {number}. " if kind and number else ""
        out.append(marker + prefix + caption + "}" + label_match.group(0))
        cursor = index + label_match.end()
    return "".join(out)


def replace_citations(
    text: str,
    citation_numbers: dict[str, str],
) -> tuple[str, list[str]]:
    emitted: list[str] = []

    def replacement(match: re.Match[str]) -> str:
        keys = [key.strip() for key in match.group(1).split(",")]
        missing = [key for key in keys if key not in citation_numbers]
        require(not missing, f"Unknown citation keys: {missing}")
        value = ",".join(citation_numbers[key] for key in keys)
        emitted.append(value)
        return rf"\textsuperscript{{{value}}}"

    output = re.sub(r"\\cite\{([^}]+)\}", replacement, text)
    require(r"\cite" not in output, "Unsupported citation command remains after conversion")
    return output, emitted


def process_tex(
    path: Path,
    labels: dict[str, str],
    citation_numbers: dict[str, str],
) -> list[str]:
    text = path.read_text(encoding="utf-8")
    # Pandoc 3.15 can consume a numeric first cell that follows booktabs'
    # spacing-only row command (for example, ``\addlinespace[2pt]`` followed
    # by ``02 & ...``). Word tables do not need the extra spacing row, so omit
    # it only in the isolated conversion copy.
    text = re.sub(r"(?m)^\s*\\addlinespace(?:\[[^\]]+\])?\s*$", "", text)
    text = text.replace(r"\\*", r"\\")

    lines = text.splitlines()
    converted_lines: list[str] = []
    pending_table_note: str | None = None
    for line in lines:
        note_match = re.search(r"\{(Note:.*)\}\s*\\\\\s*$", line)
        if line.lstrip().startswith(r"\multicolumn") and note_match:
            require(pending_table_note is None, "Two table notes precede one table ending")
            pending_table_note = note_match.group(1)
            continue
        converted_lines.append(line)
        if line.strip() == r"\end{longtable}" and pending_table_note is not None:
            converted_lines.append(rf"\par\noindent \textit{{{pending_table_note}}}\par")
            pending_table_note = None
    require(pending_table_note is None, "A table note was not followed by an end of table")
    text = "\n".join(converted_lines) + ("\n" if text.endswith("\n") else "")
    text = re.sub(r"@\{\}", "", text)
    text = re.sub(r"[LC]\{[^{}]+\}", "l", text)
    text = re.sub(
        r"\\ref\{([^}]+)\}",
        lambda match: labels.get(match.group(1), f"[UNRESOLVED:{match.group(1)}]"),
        text,
    )
    text, emitted = replace_citations(text, citation_numbers)
    text = prefix_captions(text, labels)
    text = re.sub(
        r"\\captionof\{table\}\{([^{}]*)\}\\label\{[^}]+\}",
        r"\\textit{\1}\\par",
        text,
    )
    path.write_text(text, encoding="utf-8")
    return emitted


def make_static_bibliography(bbl_text: str, citation_numbers: dict[str, str]) -> str:
    matches = list(re.finditer(r"\\bibitem\{([^}]+)\}", bbl_text))
    require(len(matches) == 14, f"Expected 14 bibliography entries, found {len(matches)}")
    end_marker = bbl_text.find(r"\end{thebibliography}")
    require(end_marker >= 0, "Bibliography end marker is missing")
    entries: list[str] = []
    for index, match in enumerate(matches):
        key = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else end_marker
        body = bbl_text[start:end].strip()
        require(key in citation_numbers, f"Bibliography key is not numbered: {key}")
        entries.append(rf"\par\noindent {citation_numbers[key]}. {body}\par")
    return "\n\n".join(entries) + "\n"


def prepare_for_pandoc(work_dir: Path) -> list[str]:
    labels, citation_numbers = parse_aux((work_dir / "main.aux").read_text(encoding="utf-8"))

    main_path = work_dir / "main.tex"
    main_text = main_path.read_text(encoding="utf-8")
    main_text = main_text.replace(
        r"\usepackage{jama-manuscript}",
        "% jama-manuscript omitted only in the isolated Pandoc copy",
    )
    main_path.write_text(main_text, encoding="utf-8")

    citation_sequence: list[str] = []
    for name in EXPECTED_SECTION_FILES:
        citation_sequence.extend(
            process_tex(work_dir / "sections" / name, labels, citation_numbers)
        )

    references_path = work_dir / "sections" / "references.tex"
    references_text = references_path.read_text(encoding="utf-8")
    references_text = references_text.replace(
        r"\renewcommand{\refname}{REFERENCES}", r"\section*{REFERENCES}"
    )
    references_text = references_text.replace(
        r"\addcontentsline{toc}{section}{REFERENCES}", ""
    )
    references_text, count = re.subn(
        r"\\bibliographystyle\{jama-note\}\s*\\bibliography\{references\}",
        r"\\input{main.bbl}",
        references_text,
    )
    require(count == 1, f"Expected one bibliography command pair, found {count}")
    references_path.write_text(references_text, encoding="utf-8")

    static_bbl = make_static_bibliography(
        (work_dir / "main.bbl").read_text(encoding="utf-8"), citation_numbers
    )
    (work_dir / "main.bbl").write_text(static_bbl, encoding="utf-8")

    require(len(citation_sequence) == 17, f"Expected 17 citation placements, found {len(citation_sequence)}")
    require(
        sum(len(value.split(",")) for value in citation_sequence) == 22,
        "Expected 22 cited-reference links across the 17 citation placements",
    )
    return citation_sequence


def child(parent: ET.Element, tag: str) -> ET.Element:
    found = parent.find(W + tag)
    if found is None:
        found = ET.SubElement(parent, W + tag)
    return found


def set_attr(element: ET.Element, name: str, value: str) -> None:
    element.set(W + name, value)


def set_table_widths(table: ET.Element, fractions: tuple[float, ...]) -> None:
    total_twips = 9360
    total = sum(fractions)
    widths = [round(total_twips * value / total) for value in fractions]
    widths[-1] += total_twips - sum(widths)

    table_properties = child(table, "tblPr")
    table_width = child(table_properties, "tblW")
    set_attr(table_width, "type", "pct")
    set_attr(table_width, "w", "5000")
    layout = child(table_properties, "tblLayout")
    set_attr(layout, "type", "fixed")
    alignment = child(table_properties, "jc")
    set_attr(alignment, "val", "center")

    margins = child(table_properties, "tblCellMar")
    for side in ("top", "left", "bottom", "right"):
        item = child(margins, side)
        set_attr(item, "w", "60")
        set_attr(item, "type", "dxa")

    grid = child(table, "tblGrid")
    grid_columns = grid.findall(W + "gridCol")
    while len(grid_columns) < len(widths):
        grid_columns.append(ET.SubElement(grid, W + "gridCol"))
    require(
        len(grid_columns) == len(widths),
        f"Table grid has {len(grid_columns)} columns; expected {len(widths)}",
    )
    for column, width in zip(grid_columns, widths):
        set_attr(column, "w", str(width))

    rows = table.findall(W + "tr")
    require(rows, "DOCX table has no rows")
    header_properties = child(rows[0], "trPr")
    header = child(header_properties, "tblHeader")
    set_attr(header, "val", "true")

    for row in rows:
        cells = row.findall(W + "tc")
        require(
            len(cells) == len(widths),
            f"Table row has {len(cells)} cells; expected {len(widths)}",
        )
        for index, cell in enumerate(cells):
            cell_properties = child(cell, "tcPr")
            cell_width = child(cell_properties, "tcW")
            set_attr(cell_width, "type", "dxa")
            set_attr(cell_width, "w", str(widths[index]))
            for paragraph in cell.findall(".//" + W + "p"):
                paragraph_properties = child(paragraph, "pPr")
                spacing = child(paragraph_properties, "spacing")
                set_attr(spacing, "after", "0")
                set_attr(spacing, "line", "240")
                set_attr(spacing, "lineRule", "auto")
            for run in cell.findall(".//" + W + "r"):
                run_properties = child(run, "rPr")
                fonts = child(run_properties, "rFonts")
                for attribute in ("ascii", "hAnsi", "eastAsia", "cs"):
                    set_attr(fonts, attribute, "Times New Roman")
                size = child(run_properties, "sz")
                size_cs = child(run_properties, "szCs")
                set_attr(size, "val", "18")
                set_attr(size_cs, "val", "18")


def patch_styles(styles_xml: bytes) -> bytes:
    root = ET.fromstring(styles_xml)
    for style in root.findall(W + "style"):
        if style.get(W + "styleId") != "Normal":
            continue
        run_properties = child(style, "rPr")
        fonts = child(run_properties, "rFonts")
        for attribute in ("ascii", "hAnsi", "eastAsia", "cs"):
            set_attr(fonts, attribute, "Times New Roman")
        size = child(run_properties, "sz")
        size_cs = child(run_properties, "szCs")
        set_attr(size, "val", "24")
        set_attr(size_cs, "val", "24")
        paragraph_properties = child(style, "pPr")
        spacing = child(paragraph_properties, "spacing")
        set_attr(spacing, "line", "480")
        set_attr(spacing, "lineRule", "auto")
        set_attr(spacing, "after", "0")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def patch_document(document_xml: bytes) -> bytes:
    root = ET.fromstring(document_xml)
    tables = root.findall(".//" + W + "tbl")
    require(len(tables) == 10, f"Expected 10 DOCX tables, found {len(tables)}")
    for table, fractions in zip(tables, TABLE_WIDTHS):
        set_table_widths(table, fractions)

    for paragraph in root.iter(W + "p"):
        if paragraph_text(paragraph).startswith("Note:"):
            paragraph_properties = child(paragraph, "pPr")
            spacing = child(paragraph_properties, "spacing")
            set_attr(spacing, "line", "240")
            set_attr(spacing, "lineRule", "auto")

    section_properties = root.findall(".//" + W + "sectPr")
    require(section_properties, "DOCX section properties are missing")
    for properties in section_properties:
        page_size = child(properties, "pgSz")
        set_attr(page_size, "w", "12240")
        set_attr(page_size, "h", "15840")
        page_margins = child(properties, "pgMar")
        for side in ("top", "right", "bottom", "left"):
            set_attr(page_margins, side, "1440")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def patch_docx(source: Path, destination: Path) -> None:
    with ZipFile(source) as archive:
        members = archive.infolist()
        payloads = {member.filename: archive.read(member.filename) for member in members}
    require("word/document.xml" in payloads, "Pandoc DOCX is missing word/document.xml")
    require("word/styles.xml" in payloads, "Pandoc DOCX is missing word/styles.xml")
    payloads["word/document.xml"] = patch_document(payloads["word/document.xml"])
    payloads["word/styles.xml"] = patch_styles(payloads["word/styles.xml"])
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for member in members:
            archive.writestr(member, payloads[member.filename])


def paragraph_text(paragraph: ET.Element) -> str:
    return "".join(node.text or "" for node in paragraph.iter(W + "t"))


def superscript_values(root: ET.Element, after_heading: str) -> list[str]:
    values: list[str] = []
    active = False
    for paragraph in root.iter(W + "p"):
        text = paragraph_text(paragraph)
        if text == after_heading:
            active = True
            continue
        if not active:
            continue
        for run in paragraph.iter(W + "r"):
            vertical = run.find(".//" + W + "vertAlign")
            if vertical is None or vertical.get(W + "val") != "superscript":
                continue
            value = "".join(node.text or "" for node in run.iter(W + "t"))
            if re.fullmatch(r"\d+(?:,\d+)*", value):
                values.append(value)
    return values


def validate_docx(path: Path, expected_citations: list[str]) -> dict[str, int]:
    require(path.is_file() and path.stat().st_size > 500_000, "DOCX output is missing or too small")
    with ZipFile(path) as archive:
        names = archive.namelist()
        require("word/document.xml" in names, "DOCX is missing word/document.xml")
        root = ET.fromstring(archive.read("word/document.xml"))
        media = [name for name in names if re.fullmatch(r"word/media/[^/]+\.png", name)]

    tables = root.findall(".//" + W + "tbl")
    drawings = root.findall(".//" + W + "drawing")
    require(len(tables) == 10, f"Expected 10 native Word tables, found {len(tables)}")
    require(len(drawings) == 6, f"Expected 6 Word drawings, found {len(drawings)}")
    require(len(media) == 6, f"Expected 6 embedded PNG files, found {len(media)}")

    for table_index in (2, 3):
        first_column = []
        for row in tables[table_index].findall("./" + W + "tr"):
            cells = row.findall("./" + W + "tc")
            require(cells, f"Table {table_index + 1} contains a row without cells")
            first_column.append(
                "".join(node.text or "" for node in cells[0].iter(W + "t"))
            )
        require(
            first_column == ["Physician", "01", "02", "03", "04", "All"],
            f"Table {table_index + 1} physician identifiers are incomplete: {first_column}",
        )

    paragraphs = [paragraph_text(paragraph) for paragraph in root.iter(W + "p")]
    text = "\n".join(paragraphs)
    for required in [
        "Figure 1.",
        "Figure 2.",
        "Figure 3.",
        "Figure 4.",
        "Table 1.",
        "Table 2.",
        "Table 3.",
        "Table 4.",
        "Table 5.",
        "Supplementary Figure S1.",
        "Supplementary Figure S2.",
        "Supplementary Table S1.",
        "Supplementary Table S2.",
        "Supplementary Table S3.",
        "Supplementary Table S4.",
    ]:
        require(required in text, f"DOCX is missing resolved label: {required}")
    for forbidden in [
        "[UNRESOLVED:",
        "ZZLATEXTOKEN",
        "jama-manuscript omitted",
        "JAMA uses unbracketed",
        "\\RequirePackage",
        "\\newcolumntype",
    ]:
        require(forbidden not in text, f"DOCX contains unresolved or leaked style text: {forbidden}")
    require(
        "Note: The 13 breast cancer fields included in the analysis are shown in their original order."
        in text,
        "Supplementary Table S2 note is missing",
    )

    actual_citations = superscript_values(root, "INTRODUCTION")
    require(
        actual_citations == expected_citations,
        "Citation placements differ from the current TeX. "
        f"Expected {expected_citations}; found {actual_citations}",
    )
    require(
        sum(len(value.split(",")) for value in actual_citations) == 22,
        "DOCX does not contain all 22 cited-reference links",
    )

    numbered_references = []
    references_started = False
    for text_value in paragraphs:
        if text_value == "REFERENCES":
            references_started = True
            continue
        if references_started and text_value == "SUPPLEMENTARY MATERIAL":
            break
        if references_started:
            match = re.match(r"^(\d+)\.\s", text_value)
            if match:
                numbered_references.append(int(match.group(1)))
    require(
        numbered_references == list(range(1, 15)),
        f"Expected numbered references 1-14, found {numbered_references}",
    )

    for table in tables:
        table_width = table.find("./" + W + "tblPr/" + W + "tblW")
        require(
            table_width is not None
            and table_width.get(W + "type") == "pct"
            and table_width.get(W + "w") == "5000",
            "A Word table is not constrained to the page width",
        )
    for section in root.findall(".//" + W + "sectPr"):
        page_size = section.find(W + "pgSz")
        require(
            page_size is not None
            and page_size.get(W + "w") == "12240"
            and page_size.get(W + "h") == "15840",
            "DOCX is not US Letter portrait",
        )

    dynamic_fields = sum(text.count(token) for token in ("SEQ ", "REF ", "CITATION "))
    require(dynamic_fields == 0, "Static export unexpectedly contains Word field-code text")
    return {
        "tables": len(tables),
        "figures": len(drawings),
        "references": len(numbered_references),
        "citation_placements": len(actual_citations),
        "citation_links": sum(len(value.split(",")) for value in actual_citations),
    }


def export_word(
    project_dir: Path,
    output: Path,
    tectonic_path: Path | None = None,
    pandoc_path: Path | None = None,
) -> tuple[dict[str, int], str, str]:
    project_dir = project_dir.resolve()
    output = output.expanduser().resolve()
    require(output.suffix.lower() == ".docx", "--output must end in .docx")
    require(not output.exists(), f"Refusing to overwrite existing output: {output}")
    require(output.parent.is_dir(), f"Output directory does not exist: {output.parent}")

    tectonic = resolve_executable("tectonic", tectonic_path, "TECTONIC", project_dir)
    pandoc = resolve_executable("pandoc", pandoc_path, "PANDOC", project_dir)
    tectonic_version, pandoc_version = validate_tool_versions(tectonic, pandoc)

    with tempfile.TemporaryDirectory(prefix="jama-word-export-") as temporary:
        work_dir = Path(temporary)
        copy_current_project(project_dir, work_dir)
        run_checked([str(tectonic), "-k", "main.tex"], work_dir, "Tectonic first pass")
        run_checked(
            [str(tectonic), "-k", "-C", "main.tex"],
            work_dir,
            "Tectonic cache-only verification pass",
        )
        require((work_dir / "main.aux").is_file(), "Tectonic did not create main.aux")
        require((work_dir / "main.bbl").is_file(), "Tectonic did not create main.bbl")

        expected_citations = prepare_for_pandoc(work_dir)
        raw_docx = work_dir / "pandoc_raw.docx"
        run_checked(
            [
                str(pandoc),
                "--from=latex",
                "--to=docx",
                "--standalone",
                f"--resource-path={work_dir}",
                "main.tex",
                "--output",
                str(raw_docx),
            ],
            work_dir,
            "Pandoc Word export",
        )
        patched_docx = work_dir / "validated_static_word.docx"
        patch_docx(raw_docx, patched_docx)
        summary = validate_docx(patched_docx, expected_citations)
        shutil.copy2(patched_docx, output)
        validate_docx(output, expected_citations)

    return summary, tectonic_version, pandoc_version


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export the current JAMA LaTeX project directly to an editable static DOCX. "
            "The command never reads the prior Word manuscript and refuses to overwrite output."
        )
    )
    parser.add_argument("--output", required=True, type=Path, help="new .docx output path")
    parser.add_argument(
        "--tectonic",
        type=Path,
        help="optional Tectonic 0.17.0 executable; otherwise use TECTONIC, tools/bin, PATH, or Codex runtime",
    )
    parser.add_argument(
        "--pandoc",
        type=Path,
        help="optional Pandoc 3.15 executable; otherwise use PANDOC, tools/bin, or PATH",
    )
    parser.add_argument("--project-dir", type=Path, default=PROJECT_DIR, help=argparse.SUPPRESS)
    return parser


def main() -> int:
    arguments = build_parser().parse_args()
    try:
        summary, tectonic_version, pandoc_version = export_word(
            arguments.project_dir,
            arguments.output,
            tectonic_path=arguments.tectonic,
            pandoc_path=arguments.pandoc,
        )
    except (ExportError, OSError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"Created: {arguments.output.expanduser().resolve()}")
    print(f"Tools: {tectonic_version}; {pandoc_version}")
    print(
        "Verified: "
        f"{summary['tables']} native tables, {summary['figures']} figures, "
        f"{summary['references']} numbered references, "
        f"{summary['citation_placements']} citation placements containing "
        f"{summary['citation_links']} cited-reference links."
    )
    print(
        "The Word file is editable, but numbering and citations are static text rather than Word fields."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
