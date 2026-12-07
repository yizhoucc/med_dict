#!/usr/bin/env python3
"""Create the minimally revised 2026-11-23 manuscript DOCX."""

from __future__ import annotations

import copy
import hashlib
import zipfile
from pathlib import Path

from lxml import etree


SOURCE = Path(
    "/Users/yizhoucc/Library/Containers/com.tencent.xinWeChat/Data/Documents/"
    "xwechat_files/wxid_ehtkmoy150qz11_4240/msg/file/2026-11/"
    "20261123_ manuscript.docx"
)
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "WORKSHOP_PAPER_20261123_REVISED_1207_yc.docx"
SOURCE_SHA256 = "67ecac45a104af0d418f24f678ccffffb796d8bd74b7c5600fe684d98d310dce"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
}
W = f"{{{NS['w']}}}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"

OLD_BACKGROUND = (
    "Background: Large language models (LLMs) can extract structured information from "
    "oncology notes, but their outputs may contain inaccurate information.We evaluated "
    "whether an inference harness improves physician-assessed extraction quality compared "
    "with a single-prompt baseline using the same frozen LLM."
)
NEW_BACKGROUND = (
    "Background: Large language models (LLMs) can extract structured information from "
    "oncology notes, but their outputs may contain inaccurate information. We evaluated "
    "whether an inference harness, a workflow that organizes model calls, checks, and "
    "clinical rules without changing the model weights, improves physician-assessed "
    "extraction quality. We compared it with a single prompt baseline that placed the "
    "complete note and all extraction questions in one request to the same frozen LLM."
)

OLD_METHODS = (
    "Methods: Using locally deployed Qwen2.5-32B-Instruct, we developed a breast cancer "
    "inference harness incorporating field-specific extraction, verification, clinical "
    "rules, deterministic processing, and source attribution with physician assistant. "
    "The harness was adapted to pancreatic ductal adenocarcinoma (PDAC) through LLM review "
    "and regression testing without physician review of PDAC development outputs. Four "
    "physicians performed blinded comparisons on 40 held-out CORAL notes (20 per cancer "
    "type). The primary outcome was the adjusted probability of harness preference among "
    "directional judgments, estimated using logistic generalized estimating equations "
    "adjusted for physician and cancer type, clustered by note, and excluding ties. "
    "Exploratory staged ablation was evaluated by a blinded nonphysician LLM."
)
NEW_METHODS = (
    "Methods: With physician input, we used locally deployed Qwen2.5-32B-Instruct to develop "
    "a breast cancer inference harness incorporating field-specific extraction, verification, "
    "clinical rules, deterministic processing, and source attribution to supporting text in "
    "the note. The harness was adapted to pancreatic ductal adenocarcinoma (PDAC) through LLM "
    "review and regression testing without physician review of PDAC development outputs. "
    "Regression testing repeated earlier checks after each change. Four physicians performed "
    "blinded comparisons on 40 held-out CORAL notes (20 per cancer type). The primary outcome "
    "was the adjusted probability of harness preference among directional judgments, estimated "
    "using logistic generalized estimating equations adjusted for physician and cancer type, "
    "clustered by note, and excluding ties. Exploratory staged ablation was evaluated by a "
    "blinded nonphysician LLM."
)

OLD_ABLATION = (
    "We separately conducted an ablation study of four cumulative harness configurations "
    "using an OpenAI LLM judge (Figure 1D; Table 2)."
)
NEW_ABLATION = (
    "We separately conducted an ablation study of four cumulative harness configurations "
    "using an OpenAI LLM judge, a model that compared each pair of outputs against the source "
    "note (Figure 1D; Table 2)."
)

EDITORIAL_NOTE = (
    '(Reference recommendation: References 13 and 14 are not cited in the current text and '
    'could be removed. Reference 15 could be retained if VALID is cited after "expert '
    'reference standards.")'
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paragraph_text(paragraph: etree._Element) -> str:
    return "".join(paragraph.xpath(".//w:t/text()", namespaces=NS))


def body_paragraphs(root: etree._Element) -> list[etree._Element]:
    return root.xpath("./w:body/w:p", namespaces=NS)


def find_unique_paragraph(root: etree._Element, exact_text: str) -> etree._Element:
    matches = [p for p in body_paragraphs(root) if paragraph_text(p) == exact_text]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph for {exact_text[:60]!r}; found {len(matches)}")
    return matches[0]


def replace_structured_paragraph(
    root: etree._Element,
    old_text: str,
    new_text: str,
    label: str,
) -> None:
    paragraph = find_unique_paragraph(root, old_text)
    runs = paragraph.xpath("./w:r", namespaces=NS)
    if len(runs) < 2 or paragraph_text(runs[0]) != label:
        raise ValueError(f"Structured label {label!r} is not an independent first run")

    label_run = runs[0]
    body_template = copy.deepcopy(runs[1])
    for child in list(body_template):
        if child.tag != f"{W}rPr":
            body_template.remove(child)
    text_node = etree.SubElement(body_template, f"{W}t")
    text_node.set(XML_SPACE, "preserve")
    text_node.text = " " + new_text[len(label) :].lstrip()

    seen_label = False
    for child in list(paragraph):
        if child is label_run:
            seen_label = True
            continue
        if seen_label:
            paragraph.remove(child)
    paragraph.append(body_template)


def replace_plain_paragraph(root: etree._Element, old_text: str, new_text: str) -> None:
    paragraph = find_unique_paragraph(root, old_text)
    runs = paragraph.xpath("./w:r", namespaces=NS)
    if not runs:
        raise ValueError("Target paragraph has no text run")
    replacement_run = copy.deepcopy(runs[0])
    for child in list(replacement_run):
        if child.tag != f"{W}rPr":
            replacement_run.remove(child)
    text_node = etree.SubElement(replacement_run, f"{W}t")
    text_node.text = new_text

    for child in list(paragraph):
        if child.tag != f"{W}pPr":
            paragraph.remove(child)
    paragraph.append(replacement_run)


def remove_paragraph(root: etree._Element, exact_text: str) -> None:
    paragraph = find_unique_paragraph(root, exact_text)
    paragraph.getparent().remove(paragraph)


def patched_document_xml(source_xml: bytes) -> bytes:
    root = etree.fromstring(source_xml)
    replace_structured_paragraph(root, OLD_BACKGROUND, NEW_BACKGROUND, "Background:")
    replace_structured_paragraph(root, OLD_METHODS, NEW_METHODS, "Methods:")
    replace_plain_paragraph(root, OLD_ABLATION, NEW_ABLATION)
    remove_paragraph(root, EDITORIAL_NOTE)
    return etree.tostring(
        root,
        xml_declaration=True,
        encoding="UTF-8",
        standalone=True,
    )


def build() -> None:
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("The read-only source DOCX does not match the approved SHA256")

    temp_output = OUTPUT.with_suffix(".tmp.docx")
    if temp_output.exists():
        temp_output.unlink()

    with zipfile.ZipFile(SOURCE, "r") as source_zip:
        source_xml = source_zip.read("word/document.xml")
        revised_xml = patched_document_xml(source_xml)
        with zipfile.ZipFile(temp_output, "w") as output_zip:
            for info in source_zip.infolist():
                payload = revised_xml if info.filename == "word/document.xml" else source_zip.read(info)
                output_zip.writestr(info, payload)
    temp_output.replace(OUTPUT)


def canonical(node: etree._Element) -> bytes:
    return etree.tostring(node, method="c14n")


def validate() -> None:
    if sha256(SOURCE) != SOURCE_SHA256:
        raise AssertionError("Source SHA256 changed")

    with zipfile.ZipFile(SOURCE, "r") as source_zip, zipfile.ZipFile(OUTPUT, "r") as output_zip:
        source_names = source_zip.namelist()
        output_names = output_zip.namelist()
        if source_names != output_names:
            raise AssertionError("DOCX package members changed")
        changed_parts = [
            name for name in source_names if source_zip.read(name) != output_zip.read(name)
        ]
        if changed_parts != ["word/document.xml"]:
            raise AssertionError(f"Unexpected changed package parts: {changed_parts}")

        source_root = etree.fromstring(source_zip.read("word/document.xml"))
        output_root = etree.fromstring(output_zip.read("word/document.xml"))

    source_paragraphs = body_paragraphs(source_root)
    output_paragraphs = body_paragraphs(output_root)
    expected_text = [paragraph_text(p) for p in source_paragraphs]
    replacements = {
        OLD_BACKGROUND: NEW_BACKGROUND,
        OLD_METHODS: NEW_METHODS,
        OLD_ABLATION: NEW_ABLATION,
    }
    for index, text in enumerate(expected_text):
        if text in replacements:
            expected_text[index] = replacements[text]
    expected_text.remove(EDITORIAL_NOTE)
    actual_text = [paragraph_text(p) for p in output_paragraphs]
    if actual_text != expected_text:
        raise AssertionError("Visible top-level paragraph text changed outside the approved edits")

    source_index = 0
    output_index = 0
    while source_index < len(source_paragraphs):
        source_paragraph = source_paragraphs[source_index]
        source_text = paragraph_text(source_paragraph)
        if source_text == EDITORIAL_NOTE:
            source_index += 1
            continue
        output_paragraph = output_paragraphs[output_index]
        if source_text not in replacements:
            if canonical(source_paragraph) != canonical(output_paragraph):
                raise AssertionError(f"Unapproved paragraph XML change near {source_text[:60]!r}")
        else:
            source_ppr = source_paragraph.find(f"{W}pPr")
            output_ppr = output_paragraph.find(f"{W}pPr")
            if (source_ppr is None) != (output_ppr is None):
                raise AssertionError("Target paragraph properties changed")
            if source_ppr is not None and canonical(source_ppr) != canonical(output_ppr):
                raise AssertionError("Target paragraph formatting changed")
            if source_text in (OLD_BACKGROUND, OLD_METHODS):
                source_label = source_paragraph.xpath("./w:r[1]", namespaces=NS)[0]
                output_label = output_paragraph.xpath("./w:r[1]", namespaces=NS)[0]
                if canonical(source_label) != canonical(output_label):
                    raise AssertionError("Structured abstract label formatting changed")
        source_index += 1
        output_index += 1

    source_tables = source_root.xpath(".//w:tbl", namespaces=NS)
    output_tables = output_root.xpath(".//w:tbl", namespaces=NS)
    if len(source_tables) != 8 or len(output_tables) != 8:
        raise AssertionError("Expected exactly 8 unchanged tables")
    if [canonical(t) for t in source_tables] != [canonical(t) for t in output_tables]:
        raise AssertionError("Table XML changed")

    source_images = source_root.xpath(".//wp:inline", namespaces=NS)
    output_images = output_root.xpath(".//wp:inline", namespaces=NS)
    if len(source_images) != 6 or len(output_images) != 6:
        raise AssertionError("Expected exactly 6 unchanged images")
    if [canonical(i) for i in source_images] != [canonical(i) for i in output_images]:
        raise AssertionError("Image XML changed")

    for feature in ("hyperlink", "tbl", "drawing", "sectPr"):
        source_nodes = source_root.xpath(f".//w:{feature}", namespaces=NS)
        output_nodes = output_root.xpath(f".//w:{feature}", namespaces=NS)
        if [canonical(n) for n in source_nodes] != [canonical(n) for n in output_nodes]:
            raise AssertionError(f"Unexpected {feature} change")

    for root, label in ((source_root, "source"), (output_root, "output")):
        tracked = sum(
            len(root.xpath(f".//w:{tag}", namespaces=NS))
            for tag in ("ins", "del", "moveFrom", "moveTo")
        )
        comments = len(root.xpath(".//w:commentRangeStart | .//w:commentReference", namespaces=NS))
        if tracked or comments:
            raise AssertionError(f"{label} contains tracked changes or comment anchors")

    if EDITORIAL_NOTE in "\n".join(actual_text):
        raise AssertionError("Editorial note remains in the revised DOCX")
    for text in (NEW_BACKGROUND, NEW_METHODS, NEW_ABLATION):
        if actual_text.count(text) != 1:
            raise AssertionError(f"Approved replacement missing or duplicated: {text[:50]!r}")

    print(
        "REVISED_DOCX_OK "
        f"output={OUTPUT} changed_parts=word/document.xml "
        f"paragraph_edits=4 tables={len(output_tables)} images={len(output_images)}"
    )


if __name__ == "__main__":
    build()
    validate()
