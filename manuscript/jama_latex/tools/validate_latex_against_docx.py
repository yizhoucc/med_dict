#!/usr/bin/env python3
"""Validate the editable LaTeX project against the pinned Word manuscript."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

import convert_docx_to_latex as conv


PROJECT_DIR = conv.PROJECT_DIR
SOURCE = conv.SOURCE
MANIFEST_PATH = PROJECT_DIR / "source_manifest.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def parse_word() -> tuple[list[etree._Element], dict[str, str], dict[int, str], dict[int, list[list[str]]]]:
    with ZipFile(SOURCE) as archive:
        document = etree.fromstring(archive.read("word/document.xml"))
        relationship_root = etree.fromstring(archive.read("word/_rels/document.xml.rels"))
    body = document.find("w:body", conv.NS)
    require(body is not None, "Word body is missing")
    blocks = list(body)
    relationships = {
        element.get("Id", ""): element.get("Target", "")
        for element in relationship_root.findall("pr:Relationship", conv.NS)
    }
    paragraphs: dict[int, str] = {}
    tables: dict[int, list[list[str]]] = {}
    for index, block in enumerate(blocks):
        local = etree.QName(block).localname
        if local == "p":
            paragraphs[index] = conv.paragraph_text(block)
        elif local == "tbl":
            tables[index] = conv.table_cells(block)
    return blocks, relationships, paragraphs, tables


def validate_source_and_manifest() -> tuple[list[etree._Element], dict[str, str], dict[int, str], dict[int, list[list[str]]]]:
    require(conv.sha256_file(SOURCE) == conv.SOURCE_SHA256, "Pinned Word SHA-256 changed")
    manifest = json.loads(read(MANIFEST_PATH))
    require(manifest["source_sha256"] == conv.SOURCE_SHA256, "Manifest Word SHA-256 mismatch")
    require(manifest["physical_table_count"] == 10, "Expected 10 physical Word tables")
    require(manifest["logical_table_count"] == 9, "Expected 9 logical tables")
    require(manifest["image_count"] == 6, "Expected 6 figures")
    require(len(manifest["references"]) == 14, "Expected 14 references")
    blocks, relationships, paragraphs, tables = parse_word()
    manifest_paragraphs = {
        record["body_index"]: record["text"] for record in manifest["paragraphs"]
    }
    require(manifest_paragraphs == paragraphs, "Manifest paragraph snapshot differs from Word")
    manifest_tables = {
        record["body_index"]: record["cells"] for record in manifest["tables"]
    }
    require(manifest_tables == tables, "Manifest table snapshot differs from Word")
    generated = {record["path"]: record for record in manifest["generated_files"]}
    require(set(generated) == set(conv.GENERATED_RELATIVE_PATHS), "Generated-file manifest is incomplete")
    for relative, record in generated.items():
        path = PROJECT_DIR / relative
        require(path.exists(), f"Missing generated file: {relative}")
        require(conv.sha256_file(path) == record["sha256"], f"Generated file edited after extraction: {relative}")
    return blocks, relationships, paragraphs, tables


def validate_images(relationships: dict[str, str]) -> None:
    with ZipFile(SOURCE) as archive:
        for relationship_id, output_name in conv.IMAGE_NAMES.items():
            source_payload = archive.read("word/" + relationships[relationship_id])
            output_payload = (PROJECT_DIR / "figures" / output_name).read_bytes()
            require(source_payload == output_payload, f"Figure bytes differ from Word: {output_name}")


def validate_generated_text(
    blocks: list[etree._Element],
    relationships: dict[str, str],
    paragraphs: dict[int, str],
    tables: dict[int, list[list[str]]],
) -> None:
    front = read(PROJECT_DIR / "sections" / "frontmatter.tex")
    main = read(PROJECT_DIR / "sections" / "manuscript.tex")
    supplement = read(PROJECT_DIR / "sections" / "supplement.tex")
    bib = read(PROJECT_DIR / "references.bib")

    # Every Word paragraph is either emitted verbatim through the appropriate
    # escaping/cross-reference transform or is an empty structural paragraph.
    for index, text in paragraphs.items():
        if not text.strip() or index in {1, 24, 118, 119, 153, 164}:
            continue
        if 0 <= index <= 23:
            if index in {13, 17}:
                require(conv.tex_escape(text) in front, f"Missing front heading at Word block {index}")
            elif index in range(14, 17):
                expected = conv.labelled_paragraph(text, ["Question", "Findings", "Meaning"])
                require(expected in front, f"Missing Key Points paragraph at Word block {index}")
            elif index in range(18, 24):
                expected = conv.labelled_paragraph(
                    text,
                    [
                        "Importance",
                        "Objective",
                        "Design, Setting, and Participants",
                        "Main Outcomes and Measures",
                        "Results:",
                        "Conclusions:",
                    ],
                )
                require(expected in front, f"Missing abstract paragraph at Word block {index}")
            else:
                require(conv.tex_escape(text) in front, f"Missing title-page text at Word block {index}")
        elif 25 <= index <= 102:
            if paragraphs[index].startswith(("Table ", "Figure ")):
                _, description = conv.caption_parts(
                    text, "Table" if text.startswith("Table ") else "Figure"
                )
                require(conv.prose_tex(description) in main, f"Missing main caption at Word block {index}")
            elif conv.paragraph_style(blocks[index]) in {"Heading1", "Heading2"}:
                require(conv.tex_escape(text) in main, f"Missing main heading at Word block {index}")
            else:
                require(conv.prose_tex(text) in main, f"Missing main prose at Word block {index}")
        elif 104 <= index <= 117:
            expected = conv.reference_tex(blocks[index], relationships)
            require(expected in bib, f"Missing reference text at Word block {index}")
        elif 120 <= index <= 176:
            if index in {142, 166, 169, 174, 176}:
                prefix = "Supplementary Table" if "Table" in text else "Supplementary Figure"
                _, description = conv.caption_parts(text, prefix)
                require(conv.prose_tex(description) in supplement, f"Missing supplement caption at Word block {index}")
            elif index == 154:
                _, description = conv.caption_parts(text, "Supplementary Table")
                require(conv.prose_tex(description) in supplement, "Missing S2 caption")
            elif index == 161:
                require(
                    r"Supplementary Table~\ref{stab:2}.} (continued)" in supplement,
                    "Missing dynamic S2 continuation caption",
                )
            elif conv.paragraph_style(blocks[index]) == "Heading2":
                require(conv.tex_escape(text) in supplement, f"Missing supplement heading at Word block {index}")
            else:
                require(conv.prose_tex(text) in supplement, f"Missing supplement prose at Word block {index}")

    all_table_tex = main + supplement
    require(
        r"\addlinespace[2pt]" + "\n" + r"\end{longtable}" not in all_table_tex,
        "A trailing longtable spacer can create an orphan continuation header in a clean build",
    )
    s2_note = conv.prose_tex(paragraphs[163])
    note_position = supplement.find(s2_note)
    require(note_position >= 0, "Missing S2 note")
    s2_table_start = supplement.rfind(r"\begin{longtable}", 0, note_position)
    s2_table_end = supplement.find(r"\end{longtable}", note_position)
    require(
        s2_table_start >= 0 and s2_table_end > note_position,
        "S2 note must remain inside its continued table",
    )
    require(
        conv.row_tex(tables[162][-1]) + "*" in supplement[s2_table_start:s2_table_end],
        "S2 final field must be kept with its note",
    )
    for body_index, matrix in tables.items():
        for row in matrix:
            for cell in row:
                rendered = conv.tex_escape(cell).replace(
                    r"\newline{}\newline{}", r"\par "
                ).replace(r"\_", r"\_\allowbreak{}")
                require(rendered in all_table_tex, f"Missing table cell from Word block {body_index}: {cell[:80]}")


def validate_numbering_and_citations(paragraphs: dict[int, str]) -> None:
    sections = "\n".join(read(path) for path in sorted((PROJECT_DIR / "sections").glob("*.tex")))
    bib = read(PROJECT_DIR / "references.bib")
    aux = read(PROJECT_DIR / "main.aux")
    bbl = read(PROJECT_DIR / "main.bbl")

    bib_keys = re.findall(r"@misc\{(ref\d+),", bib)
    require(bib_keys == [f"ref{i}" for i in range(1, 15)], "BibTeX keys are not ref1-ref14")
    cited = []
    for group in re.findall(r"\\cite\{([^}]+)\}", sections):
        cited.extend(group.split(","))
    require(set(cited) == set(bib_keys), "Every and only the 14 Word references must be cited")
    first_citation_order = list(dict.fromkeys(cited))
    source_cited = set()
    for index, text in paragraphs.items():
        if index >= 104:
            continue
        for group in re.findall(r"\[(\d+(?:,\d+)*)\]", text):
            source_cited.update(f"ref{number}" for number in group.split(","))
    require(set(cited) == source_cited, "LaTeX citation keys differ from Word citations")
    require(
        re.findall(r"\\bibitem\{(ref\d+)\}", bbl) == first_citation_order,
        "BibTeX output is not ordered by first citation",
    )

    style = read(PROJECT_DIR / "jama-manuscript.sty")
    require(
        r"\renewcommand{\@cite}[2]{\textsuperscript{" in style,
        "Citation formatter is not JAMA-style superscript",
    )
    require(not re.search(r"\\cite\{[^}]+\}[.,]", sections), "Citation precedes a period or comma")
    require(not re.search(r"\s+\\cite\{[^}]+\}", sections), "Whitespace remains before a superscript citation")

    expected_labels = {
        **{f"fig:{i}": str(i) for i in range(1, 5)},
        **{f"tab:{i}": str(i) for i in range(1, 6)},
        **{f"sfig:{i}": f"S{i}" for i in range(1, 3)},
        **{f"stab:{i}": f"S{i}" for i in range(1, 5)},
    }
    for label, value in expected_labels.items():
        match = re.search(rf"\\newlabel\{{{re.escape(label)}\}}\{{\{{([^}}]+)\}}", aux)
        require(match is not None, f"Missing LaTeX label: {label}")
        require(match.group(1) == value, f"Incorrect automatic number for {label}: {match.group(1)}")
    references = set(re.findall(r"\\ref\{([^}]+)\}", sections))
    require(references <= set(expected_labels), f"Unknown cross-reference labels: {references - set(expected_labels)}")
    require(sections.count(r"\addtocounter{table}{-1}") == 2, "S2 physical tables must not advance numbering")
    require(r"\captionof{table}" in sections, "S2 must use an automatic table counter")


def validate_pdf_and_log() -> None:
    pdf = PROJECT_DIR / "main.pdf"
    log = read(PROJECT_DIR / "main.log")
    require(pdf.exists() and pdf.stat().st_size > 500_000, "Compiled PDF is missing or unexpectedly small")
    forbidden_log_terms = ["undefined", "Missing character", "Overfull", "Underfull", "LaTeX Error", "multiply defined"]
    for term in forbidden_log_terms:
        require(term not in log, f"TeX log contains: {term}")
    info = subprocess.run(
        ["/opt/homebrew/bin/pdfinfo", str(pdf)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    require("Page size:       612 x 792 pts (letter)" in info, "PDF is not US Letter")
    page_match = re.search(r"^Pages:\s+(\d+)$", info, flags=re.M)
    require(page_match is not None and 40 <= int(page_match.group(1)) <= 50, "Unexpected PDF page count")
    pdf_text = subprocess.run(
        ["/opt/homebrew/bin/pdftotext", str(pdf), "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    for required in [
        "REFERENCES",
        "Supplementary Table S1.",
        "Supplementary Table S2.",
        "Supplementary Table S3.",
        "Supplementary Table S4.",
        "Supplementary Figure S1.",
        "Supplementary Figure S2.",
        "Figure 1.",
        "Figure 2.",
        "Figure 3.",
        "Figure 4.",
        "Table 1.",
        "Table 2.",
        "Table 3.",
        "Table 4.",
        "Table 5.",
    ]:
        require(required in pdf_text, f"PDF is missing expected visible label: {required}")
    require("Supplementary Table S5." not in pdf_text, "Supplementary table counter advanced past S4")
    require("Supplementary Table S6." not in pdf_text, "Supplementary table counter advanced past S4")
    require("??" not in pdf_text, "PDF contains an unresolved cross-reference")
    main_body_text = pdf_text.split("REFERENCES", 1)[0]
    require(
        not re.search(r"\[\d+(?:,\s*\d+)*\]", main_body_text),
        "Main-text PDF still contains bracketed numeric citations",
    )
    publication_text = "\n".join(
        read(path)
        for path in [
            PROJECT_DIR / "main.tex",
            PROJECT_DIR / "jama-manuscript.sty",
            PROJECT_DIR / "references.bib",
            *sorted((PROJECT_DIR / "sections").glob("*.tex")),
        ]
    )
    for forbidden in ["/Users/", "yizhoucc", "Library/Containers", "[TODO]", "PLACEHOLDER"]:
        require(forbidden not in publication_text, f"Publication source contains forbidden machine/private marker: {forbidden}")
        require(forbidden not in pdf_text, f"PDF contains forbidden machine/private marker: {forbidden}")


def main() -> None:
    blocks, relationships, paragraphs, tables = validate_source_and_manifest()
    validate_images(relationships)
    validate_generated_text(blocks, relationships, paragraphs, tables)
    validate_numbering_and_citations(paragraphs)
    validate_pdf_and_log()
    print("PASS: pinned source, prose, 10 physical tables, 9 logical tables, 6 figures, 14 references, automatic numbering/citations, PDF, and TeX log validated")


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, subprocess.CalledProcessError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
