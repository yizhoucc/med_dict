#!/usr/bin/env python3
"""Reproducibly extract the approved Word manuscript into editable LaTeX.

The script is intentionally tied to the SHA-256 of the approved source DOCX.
It never edits the DOCX.  It emits section files, a BibTeX database, figures,
and a structural manifest used by the validator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

from lxml import etree


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parents[1]
SOURCE = REPO_DIR / "20261223_JAMA_manuscript_regional_metastasis_removed.docx"
SOURCE_SHA256 = "a7669590f1b3414b306859514fcc61da28bcc2076a488758b12f38b7d6fc38ee"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
P_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
NS = {"w": W_NS, "r": R_NS, "a": A_NS, "pr": P_NS}
W = f"{{{W_NS}}}"
R = f"{{{R_NS}}}"

IMAGE_NAMES = {
    "rId8": "figure1.png",
    "rId9": "figure2.png",
    "rId10": "figure3.png",
    "rId11": "figure4.png",
    "rId27": "supplementary_figure_s1.png",
    "rId28": "supplementary_figure_s2.png",
}

GENERATED_RELATIVE_PATHS = [
    "sections/frontmatter.tex",
    "sections/manuscript.tex",
    "sections/references.tex",
    "sections/supplement.tex",
    "references.bib",
    *[f"figures/{name}" for name in IMAGE_NAMES.values()],
]

TABLE_WIDTHS = {
    1: [0.19, 0.34, 0.41],
    2: [0.15, 0.79],
    3: [0.12, 0.15, 0.11, 0.11, 0.11, 0.32],
    4: [0.12, 0.15, 0.11, 0.11, 0.11, 0.32],
    5: [0.10, 0.10, 0.08, 0.08, 0.08, 0.17, 0.17, 0.10],
    6: [0.18, 0.13, 0.30, 0.33],
    7: [0.17, 0.385, 0.385],
    8: [0.17, 0.385, 0.385],
    9: [0.13, 0.21, 0.16, 0.18, 0.20],
    10: [0.15, 0.13, 0.09, 0.21, 0.21, 0.13],
}

NUMERIC_COLS = {
    3: {1, 2, 3, 4, 5},
    4: {1, 2, 3, 4, 5},
    5: {1, 2, 3, 4, 5, 6, 7},
    9: {2, 3, 4},
    10: {1, 2, 3, 4, 5},
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ordered_text(node: etree._Element) -> str:
    parts: list[str] = []
    for descendant in node.iter():
        local = etree.QName(descendant).localname
        if local in {"t", "instrText"} and descendant.text:
            parts.append(descendant.text)
        elif local == "tab":
            parts.append("\t")
        elif local in {"br", "cr"}:
            parts.append("\n")
    return "".join(parts)


def paragraph_text(paragraph: etree._Element) -> str:
    return ordered_text(paragraph)


def paragraph_style(paragraph: etree._Element) -> str:
    values = paragraph.xpath("./w:pPr/w:pStyle/@w:val", namespaces=NS)
    return values[0] if values else ""


def table_cells(table: etree._Element) -> list[list[str]]:
    matrix: list[list[str]] = []
    for row in table.findall("w:tr", NS):
        values: list[str] = []
        for cell in row.findall("w:tc", NS):
            paragraphs = [paragraph_text(p) for p in cell.findall("w:p", NS)]
            values.append("\n\n".join(value for value in paragraphs if value != ""))
        matrix.append(values)
    return matrix


def tex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    superscript_map = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻˒", "0123456789-,")
    pieces: list[str] = []
    cursor = 0
    for match in re.finditer(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻˒]+", text):
        pieces.append("".join(replacements.get(char, char) for char in text[cursor : match.start()]))
        pieces.append(r"\textsuperscript{" + match.group(0).translate(superscript_map) + "}")
        cursor = match.end()
    pieces.append("".join(replacements.get(char, char) for char in text[cursor:]))
    escaped = "".join(pieces)
    return escaped.replace("\t", r"\quad ").replace("\n", r"\newline{}")


def prose_tex(text: str) -> str:
    """Escape prose while replacing citations and cross-references dynamically."""
    patterns = [
        # Consume the source space before a numeric citation. For periods and
        # commas, move the punctuation before the superscript as required by
        # JAMA style while keeping the citation key dynamic.
        re.compile(r"\s*\[(\d+(?:,\d+)*)\]([.,])?"),
        re.compile(r"Supplementary Figure S(\d+)([A-Z](?:-[A-Z])?)?"),
        re.compile(r"Supplementary Table S(\d+)"),
        re.compile(r"Figure (\d+)([A-Z](?:-[A-Z])?)?"),
        re.compile(r"Table (\d+)"),
    ]
    placeholders: dict[str, str] = {}
    serial = 0

    def reserve(value: str) -> str:
        nonlocal serial
        key = f"ZZLATEXTOKEN{serial}ZZ"
        serial += 1
        placeholders[key] = value
        return key

    def citation(match: re.Match[str]) -> str:
        keys = ",".join(f"ref{number}" for number in match.group(1).split(","))
        punctuation = match.group(2) or ""
        return punctuation + reserve(rf"\cite{{{keys}}}")

    text = patterns[0].sub(citation, text)
    text = patterns[1].sub(
        lambda m: reserve(
            rf"Supplementary Figure~\ref{{sfig:{m.group(1)}}}{m.group(2) or ''}"
        ),
        text,
    )
    text = patterns[2].sub(
        lambda m: reserve(rf"Supplementary Table~\ref{{stab:{m.group(1)}}}"), text
    )
    text = patterns[3].sub(
        lambda m: reserve(rf"Figure~\ref{{fig:{m.group(1)}}}{m.group(2) or ''}"), text
    )
    text = patterns[4].sub(
        lambda m: reserve(rf"Table~\ref{{tab:{m.group(1)}}}"), text
    )
    escaped = tex_escape(text)
    for key, value in placeholders.items():
        escaped = escaped.replace(key, value)
    return escaped


def labelled_paragraph(text: str, labels: list[str]) -> str:
    for label in labels:
        if text.startswith(label):
            remainder = text[len(label) :].lstrip("\u2002\u2003 ")
            return rf"\textbf{{{tex_escape(label)}}} {prose_tex(remainder)}"
    return prose_tex(text)


def reference_tex(paragraph: etree._Element, relationships: dict[str, str]) -> str:
    pieces: list[str] = []
    for child in paragraph:
        local = etree.QName(child).localname
        if local == "r":
            pieces.append(tex_escape(ordered_text(child)))
        elif local == "hyperlink":
            visible = ordered_text(child)
            target = relationships.get(child.get(f"{R}id", ""), "")
            target = re.sub(r"\?utm_source=chatgpt\.com$", "", target)
            pieces.append(rf"\href{{{target}}}{{{tex_escape(visible)}}}")
    text = "".join(pieces)
    return re.sub(r"^\d+\.\s*", "", text)


def caption_parts(text: str, prefix: str) -> tuple[int, str]:
    match = re.fullmatch(rf"{re.escape(prefix)}\s+(?:S)?(\d+)\.\s*(.*)", text, flags=re.S)
    if not match:
        raise ValueError(f"Cannot parse caption: {text}")
    return int(match.group(1)), match.group(2)


def column_spec(table_number: int, column_count: int) -> str:
    widths = TABLE_WIDTHS[table_number]
    if len(widths) != column_count:
        raise ValueError(f"Table {table_number}: expected {len(widths)} columns, found {column_count}")
    specs = []
    numeric = NUMERIC_COLS.get(table_number, set())
    for index, width in enumerate(widths):
        kind = "C" if index in numeric else "L"
        specs.append(f"{kind}{{{width:.3f}\\linewidth}}")
    return "@{}" + " ".join(specs) + "@{}"


def row_tex(row: list[str], header: bool = False) -> str:
    cells = []
    for cell in row:
        rendered = tex_escape(cell).replace(r"\newline{}\newline{}", r"\par ")
        rendered = rendered.replace(r"\_", r"\_\allowbreak{}")
        if header:
            rendered = rf"\textbf{{{rendered}}}"
        cells.append(rendered)
    return " & ".join(cells) + r" \\"


def render_longtable(
    matrix: list[list[str]],
    physical_table_number: int,
    caption: str | None = None,
    label: str | None = None,
    continued_caption: str | None = None,
    footer_note: str | None = None,
) -> str:
    if not matrix:
        raise ValueError("Empty table")
    spec = column_spec(physical_table_number, len(matrix[0]))
    header = row_tex(matrix[0], header=True)
    lines = [r"\begin{singlespace}", r"\footnotesize", rf"\begin{{longtable}}{{{spec}}}"]
    if caption is not None:
        lines.append(rf"\caption{{{prose_tex(caption)}}}\label{{{label}}} \\")
    lines.extend(
        [
            r"\toprule",
            r"\rowcolor{TableHeader}" + header,
            r"\midrule",
            r"\endfirsthead",
        ]
    )
    if caption is not None:
        continuation = continued_caption or caption + " (continued)"
        lines.append(
            rf"\multicolumn{{{len(matrix[0])}}}{{l}}{{\textbf{{\tablename~\thetable.}} {prose_tex(continuation)}}} \\"
        )
    lines.extend(
        [
            r"\toprule",
            r"\rowcolor{TableHeader}" + header,
            r"\midrule",
            r"\endhead",
            r"\midrule",
            rf"\multicolumn{{{len(matrix[0])}}}{{r}}{{\footnotesize Continued on next page}} \\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
        ]
    )
    body_rows = matrix[1:]
    for row_index, row in enumerate(body_rows):
        rendered_row = row_tex(row)
        if footer_note is not None and row_index == len(body_rows) - 1:
            rendered_row += "*"
        lines.append(rendered_row)
        if row_index < len(body_rows) - 1 and physical_table_number not in {7, 8}:
            lines.append(r"\addlinespace[2pt]")
    if footer_note is not None:
        lines.extend(
            [
                r"\addlinespace[2pt]",
                rf"\multicolumn{{{len(matrix[0])}}}{{@{{}}L{{0.940\linewidth}}@{{}}}}{{{prose_tex(footer_note)}}}"
                + " \\\\",
            ]
        )
    lines.extend([r"\end{longtable}", r"\end{singlespace}"])
    return "\n".join(lines)


def render_figure(image_name: str, caption_text: str, supplementary: bool) -> str:
    prefix = "Supplementary Figure" if supplementary else "Figure"
    number, description = caption_parts(caption_text, prefix)
    label = f"sfig:{number}" if supplementary else f"fig:{number}"
    return "\n".join(
        [
            r"\clearpage",
            r"\begin{figure}[p]",
            r"\centering",
            rf"\includegraphics[width=\textwidth,height=0.73\textheight,keepaspectratio]{{figures/{image_name}}}",
            rf"\caption{{{prose_tex(description)}}}",
            rf"\label{{{label}}}",
            r"\end{figure}",
            r"\clearpage",
        ]
    )


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")


def protect_manual_edits(force: bool) -> None:
    manifest_path = PROJECT_DIR / "source_manifest.json"
    if not manifest_path.exists():
        return
    try:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise SystemExit(f"Cannot read existing source manifest: {exc}") from exc
    modified = []
    for record in previous.get("generated_files", []):
        path = PROJECT_DIR / record["path"]
        if path.exists() and sha256_file(path) != record["sha256"]:
            modified.append(record["path"])
    if modified and not force:
        names = "\n  - ".join(modified)
        raise SystemExit(
            "Refusing to overwrite manually edited generated files:\n"
            f"  - {names}\n"
            "Review those edits, then rerun with --force only if replacement is intentional."
        )


def build(force: bool = False) -> None:
    protect_manual_edits(force)
    actual_sha = sha256_file(SOURCE)
    if actual_sha != SOURCE_SHA256:
        raise SystemExit(f"Source SHA-256 mismatch: {actual_sha}")

    with ZipFile(SOURCE) as archive:
        document = etree.fromstring(archive.read("word/document.xml"))
        relationship_root = etree.fromstring(archive.read("word/_rels/document.xml.rels"))
        relationships = {
            element.get("Id", ""): element.get("Target", "")
            for element in relationship_root.findall("pr:Relationship", NS)
        }
        body = document.find("w:body", NS)
        if body is None:
            raise ValueError("Missing Word document body")
        blocks = list(body)

        image_manifest = []
        for relationship_id, output_name in IMAGE_NAMES.items():
            target = relationships[relationship_id]
            payload = archive.read("word/" + target)
            destination = PROJECT_DIR / "figures" / output_name
            destination.write_bytes(payload)
            image_manifest.append(
                {
                    "relationship_id": relationship_id,
                    "source_target": target,
                    "output": f"figures/{output_name}",
                    "sha256": sha256_bytes(payload),
                    "bytes": len(payload),
                }
            )

    paragraphs: dict[int, str] = {}
    styles: dict[int, str] = {}
    tables: dict[int, list[list[str]]] = {}
    physical_table = 0
    for index, block in enumerate(blocks):
        local = etree.QName(block).localname
        if local == "p":
            paragraphs[index] = paragraph_text(block)
            styles[index] = paragraph_style(block)
        elif local == "tbl":
            physical_table += 1
            tables[index] = table_cells(block)

    # Front matter
    title = paragraphs[0]
    authors = paragraphs[2]
    affiliations = [paragraphs[index] for index in range(3, 13)]
    front = [
        r"\begingroup",
        r"\thispagestyle{plain}",
        r"\begin{singlespace}",
        r"\begin{center}",
        rf"{{\Large\bfseries {tex_escape(title)}\par}}",
        r"\vspace{2\baselineskip}",
        rf"{{\large {tex_escape(authors)}\par}}",
        r"\end{center}",
        r"\vspace{2\baselineskip}",
    ]
    front.extend(tex_escape(item) + r"\par" for item in affiliations)
    front.extend([r"\par\vfill", r"\end{singlespace}", r"\endgroup", r"\clearpage", r"\section*{Key Points}", r"\addcontentsline{toc}{section}{Key Points}"])
    key_labels = ["Question", "Findings", "Meaning"]
    for index in range(14, 17):
        front.append(labelled_paragraph(paragraphs[index], key_labels) + r"\par")
    front.extend([r"\clearpage", r"\section*{Abstract}", r"\addcontentsline{toc}{section}{Abstract}"])
    abstract_labels = [
        "Importance",
        "Objective",
        "Design, Setting, and Participants",
        "Main Outcomes and Measures",
        "Results:",
        "Conclusions:",
    ]
    for index in range(18, 24):
        front.append(labelled_paragraph(paragraphs[index], abstract_labels) + r"\par")
    write_text(PROJECT_DIR / "sections" / "frontmatter.tex", "\n\n".join(front))

    # Main manuscript body
    manuscript: list[str] = []
    index = 25
    table_number_by_block = {45: 1, 59: 2, 71: 3, 74: 4, 82: 5}
    image_number_by_block = {47: 1, 78: 2, 87: 3, 91: 4}
    while index <= 102:
        block = blocks[index]
        local = etree.QName(block).localname
        if local != "p":
            index += 1
            continue
        text = paragraphs.get(index, "")
        style = styles.get(index, "")
        if not text.strip() and not block.xpath(".//a:blip", namespaces=NS):
            index += 1
            continue
        if style == "Heading1":
            manuscript.extend([r"\clearpage", rf"\section*{{{tex_escape(text)}}}", rf"\addcontentsline{{toc}}{{section}}{{{tex_escape(text)}}}"])
            index += 1
            continue
        if style == "Heading2":
            manuscript.extend([rf"\subsection*{{{tex_escape(text)}}}", rf"\addcontentsline{{toc}}{{subsection}}{{{tex_escape(text)}}}"])
            index += 1
            continue
        drawings = block.xpath(".//a:blip/@r:embed", namespaces=NS)
        if drawings:
            number = image_number_by_block[index]
            caption = paragraphs[index + 1]
            manuscript.append(render_figure(IMAGE_NAMES[drawings[0]], caption, supplementary=False))
            index += 2
            continue
        if style == "Caption" and index + 1 in tables:
            number, description = caption_parts(text, "Table")
            physical = table_number_by_block[index + 1]
            if number != physical:
                raise ValueError(f"Table caption/position mismatch at body block {index}")
            landscape = number in {3, 4, 5}
            manuscript.append(r"\clearpage")
            if landscape:
                manuscript.append(r"\begin{landscape}")
            manuscript.append(
                render_longtable(
                    tables[index + 1],
                    physical,
                    caption=description,
                    label=f"tab:{number}",
                )
            )
            if landscape:
                manuscript.append(r"\end{landscape}")
            manuscript.append(r"\clearpage")
            index += 2
            continue
        manuscript.append(prose_tex(text) + r"\par")
        index += 1
    write_text(PROJECT_DIR / "sections" / "manuscript.tex", "\n\n".join(manuscript))

    # References: the note-only style prints the approved reference string verbatim.
    bib_entries = []
    reference_manifest = []
    for index in range(104, 118):
        number_match = re.match(r"(\d+)\.\s*", paragraphs[index])
        if not number_match:
            raise ValueError(f"Reference without number at body block {index}")
        number = int(number_match.group(1))
        latex_note = reference_tex(blocks[index], relationships)
        bib_entries.append("\n".join([f"@misc{{ref{number},", f"  note = {{{{{latex_note}}}}}", "}"]))
        reference_manifest.append({"key": f"ref{number}", "word_number": number, "text": paragraphs[index]})
    write_text(PROJECT_DIR / "references.bib", "\n\n".join(bib_entries))
    write_text(
        PROJECT_DIR / "sections" / "references.tex",
        "\n".join(
            [
                r"\clearpage",
                r"\renewcommand{\refname}{REFERENCES}",
                r"\addcontentsline{toc}{section}{REFERENCES}",
                r"\begin{singlespace}",
                r"\bibliographystyle{jama-note}",
                r"\bibliography{references}",
                r"\end{singlespace}",
            ]
        ),
    )

    # Supplementary material
    supplement: list[str] = [
        r"\clearpage",
        r"\supplementnumbering",
        r"\section*{SUPPLEMENTARY MATERIAL}",
        r"\addcontentsline{toc}{section}{SUPPLEMENTARY MATERIAL}",
    ]
    table_number_by_block.update({143: 6, 159: 7, 162: 8, 167: 9, 170: 10})
    index = 120
    in_s2_landscape = False
    while index <= 176:
        block = blocks[index]
        local = etree.QName(block).localname
        if local != "p":
            index += 1
            continue
        text = paragraphs.get(index, "")
        style = styles.get(index, "")
        has_section_break = bool(block.xpath("./w:pPr/w:sectPr", namespaces=NS))
        if has_section_break and not text:
            if index == 164 and in_s2_landscape:
                supplement.extend([r"\end{landscape}", r"\clearpage"])
                in_s2_landscape = False
            index += 1
            continue
        if not text.strip() and not block.xpath(".//a:blip", namespaces=NS):
            index += 1
            continue
        if style == "Heading2":
            supplement.extend([rf"\subsection*{{{tex_escape(text)}}}", rf"\addcontentsline{{toc}}{{subsection}}{{{tex_escape(text)}}}"])
            index += 1
            continue
        drawings = block.xpath(".//a:blip/@r:embed", namespaces=NS)
        if drawings:
            supplement.append(render_figure(IMAGE_NAMES[drawings[0]], paragraphs[index + 1], supplementary=True))
            index += 2
            continue
        if text.startswith("Supplementary Table S2. Example"):
            if not in_s2_landscape:
                supplement.extend([r"\clearpage", r"\begin{landscape}"])
                in_s2_landscape = True
            _, description = caption_parts(text, "Supplementary Table")
            supplement.extend(
                [
                    r"\begin{singlespace}",
                    rf"\captionof{{table}}{{{prose_tex(description)}}}\label{{stab:2}}",
                    r"\end{singlespace}",
                ]
            )
            index += 1
            continue
        if text == "Supplementary Table S2. (continued)":
            supplement.extend(
                [
                    r"\clearpage",
                    r"\begin{center}\footnotesize\textbf{Supplementary Table~\ref{stab:2}.} (continued)\end{center}",
                    r"\begingroup",
                    r"\renewcommand{\theHtable}{supp.s2part2}",
                    render_longtable(
                        tables[index + 1],
                        table_number_by_block[index + 1],
                        footer_note=paragraphs[index + 2],
                    ),
                    r"\endgroup",
                    r"\addtocounter{table}{-1}",
                ]
            )
            index += 3
            continue
        if style == "Caption" and index + 1 in tables:
            number, description = caption_parts(text, "Supplementary Table")
            physical = table_number_by_block[index + 1]
            landscape = number == 4
            supplement.append(r"\clearpage")
            if landscape:
                supplement.append(r"\begin{landscape}")
            supplement.append(
                render_longtable(
                    tables[index + 1],
                    physical,
                    caption=description,
                    label=f"stab:{number}",
                )
            )
            if landscape:
                supplement.append(r"\end{landscape}")
            supplement.append(r"\clearpage")
            index += 2
            continue
        if index in tables:
            # Reached only by malformed input because tables are consumed from captions.
            raise ValueError(f"Unexpected table at body block {index}")
        if index + 1 in tables and index in {158, 161}:
            # The first S2 physical table follows its explanatory paragraph; the second
            # follows the explicit continued caption handled above.
            supplement.append(prose_tex(text) + r"\par")
            physical = table_number_by_block[index + 1]
            supplement.extend([r"\begingroup", r"\renewcommand{\theHtable}{supp.s2part1}"])
            supplement.append(render_longtable(tables[index + 1], physical))
            supplement.append(r"\endgroup")
            supplement.append(r"\addtocounter{table}{-1}")
            index += 2
            continue
        supplement.append(prose_tex(text) + r"\par")
        index += 1
    if in_s2_landscape:
        supplement.append(r"\end{landscape}")
    write_text(PROJECT_DIR / "sections" / "supplement.tex", "\n\n".join(supplement))

    manifest = {
        "source": str(SOURCE.relative_to(REPO_DIR)),
        "source_sha256": actual_sha,
        "paragraph_count": len(paragraphs),
        "physical_table_count": len(tables),
        "logical_table_count": 9,
        "image_count": len(image_manifest),
        "images": image_manifest,
        "references": reference_manifest,
        "paragraphs": [{"body_index": i, "style": styles[i], "text": paragraphs[i]} for i in sorted(paragraphs)],
        "tables": [
            {"body_index": i, "physical_table_number": n + 1, "cells": tables[i]}
            for n, i in enumerate(sorted(tables))
        ],
        "generated_files": [
            {
                "path": relative,
                "sha256": sha256_file(PROJECT_DIR / relative),
                "bytes": (PROJECT_DIR / relative).stat().st_size,
            }
            for relative in GENERATED_RELATIVE_PATHS
        ],
    }
    write_text(PROJECT_DIR / "source_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite generated files even when the previous manifest detects manual edits",
    )
    build(force=parser.parse_args().force)
