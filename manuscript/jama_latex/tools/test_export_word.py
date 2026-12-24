from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile


TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import export_word as exporter  # noqa: E402


class ExportWordUnitTests(unittest.TestCase):
    def test_parse_aux_keeps_dynamic_numbers(self) -> None:
        label_lines = [
            f"\\newlabel{{label:{i}}}{{{{{i}}}{{1}}}}" for i in range(1, 16)
        ]
        aux = "\n".join(label_lines) + "\n" + "\n".join(
            f"\\bibcite{{ref{i}}}{{{i}}}" for i in range(1, 15)
        )
        labels, citations = exporter.parse_aux(aux)
        self.assertEqual(labels["label:15"], "15")
        self.assertEqual(citations["ref14"], "14")

    def test_replace_citations_preserves_placements_and_links(self) -> None:
        mapping = {f"ref{i}": str(i) for i in range(1, 15)}
        rendered, placements = exporter.replace_citations(
            r"First.\cite{ref1} Combined.\cite{ref4,ref5}", mapping
        )
        self.assertEqual(placements, ["1", "4,5"])
        self.assertEqual(
            rendered,
            r"First.\textsuperscript{1} Combined.\textsuperscript{4,5}",
        )

    def test_export_refuses_to_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "already.docx"
            output.write_bytes(b"existing")
            with self.assertRaisesRegex(exporter.ExportError, "Refusing to overwrite"):
                exporter.export_word(PROJECT_DIR, output)


class ExportWordIntegrationTests(unittest.TestCase):
    def test_current_tex_exports_without_using_old_word(self) -> None:
        tectonic = self._resolve_for_test("TECTONIC", "tectonic")
        pandoc = self._resolve_for_test("PANDOC", "pandoc")
        if tectonic is None or pandoc is None:
            self.skipTest("Tectonic 0.17.0 and Pandoc 3.15 are required for integration test")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project_copy = root / "jama_latex"
            shutil.copytree(PROJECT_DIR, project_copy)
            frontmatter = project_copy / "sections" / "frontmatter.tex"
            sentinel = "CURRENT TEX EXPORT SENTINEL"
            frontmatter.write_text(
                frontmatter.read_text(encoding="utf-8").replace(
                    "Physician Evaluation", sentinel + " Physician Evaluation", 1
                ),
                encoding="utf-8",
            )
            output = root / "from_current_tex.docx"
            summary, _, _ = exporter.export_word(
                project_copy,
                output,
                tectonic_path=tectonic,
                pandoc_path=pandoc,
            )
            self.assertEqual(summary["tables"], 10)
            self.assertEqual(summary["figures"], 6)
            self.assertEqual(summary["references"], 14)
            self.assertEqual(summary["citation_placements"], 17)
            self.assertEqual(summary["citation_links"], 22)
            with ZipFile(output) as archive:
                document = ET.fromstring(archive.read("word/document.xml"))
            text = "".join(node.text or "" for node in document.iter(exporter.W + "t"))
            self.assertIn(sentinel, text)
            for table in document.findall(".//" + exporter.W + "tbl")[2:4]:
                first_column = []
                for row in table.findall("./" + exporter.W + "tr"):
                    cell = row.findall("./" + exporter.W + "tc")[0]
                    first_column.append(
                        "".join(
                            node.text or "" for node in cell.iter(exporter.W + "t")
                        )
                    )
                self.assertEqual(
                    first_column,
                    ["Physician", "01", "02", "03", "04", "All"],
                )

    @staticmethod
    def _resolve_for_test(environment_name: str, executable_name: str) -> Path | None:
        configured = os.environ.get(environment_name)
        if configured and Path(configured).is_file():
            return Path(configured)
        on_path = shutil.which(executable_name)
        if on_path:
            return Path(on_path)
        if executable_name == "tectonic":
            candidate = (
                Path.home()
                / ".cache"
                / "codex-runtimes"
                / "codex-primary-runtime"
                / "dependencies"
                / "bin"
                / "override"
                / "tectonic"
            )
            if candidate.is_file():
                return candidate
        return None


if __name__ == "__main__":
    unittest.main()
