from __future__ import annotations

import re
import sys
import unittest
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCORING_DIR = ROOT / "results" / "extraction_comparison"
sys.path.insert(0, str(SCORING_DIR))

import build_scoring_blind as blind  # noqa: E402


BREAST_REQUIRED = [
    ("current_meds", "Current medications"),
    ("stage", "Cancer stage"),
    ("distant_met", "Distant metastasis"),
    ("response", "Treatment response"),
    ("type_receptor", "Type / receptors (ER/PR/HER2)"),
    ("genetic_results", "Molecular / genetic results"),
    ("genetic_plan", "Genetic testing plan"),
    ("supportive_meds", "Supportive medications"),
    ("procedure_plan", "Procedure plan"),
    ("imaging_plan", "Imaging plan"),
    ("lab_plan", "Lab plan"),
    ("medication_plan", "Medication plan"),
    ("recent_changes", "Recent treatment changes"),
]
PDAC_REQUIRED = [item for item in BREAST_REQUIRED if item[0] != "type_receptor"]
OPTIONAL = [
    ("lab_summary", "Lab summary"),
    ("findings", "Clinical findings"),
]


QUESTION_PATTERN = re.compile(
    r'<div class="q(?P<optional> opt-q)?" data-q="(?P<sample>[bp]\d+)__(?P<field>[^"]+)">'
    r'\s*<div class="qhead">\s*<span class="qnum">Q(?P<number>\d+)</span>.*?'
    r'<span class="qlabel">(?P<label>[^<]+)</span>',
    re.DOTALL,
)


class BlindScoringSchemaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html_path = SCORING_DIR / "scoring_blind_AB.html"
        cls.html = cls.html_path.read_text()
        cls.questions: dict[str, list[tuple[int, str, str, bool]]] = defaultdict(list)
        for match in QUESTION_PATTERN.finditer(cls.html):
            cls.questions[match.group("sample")].append(
                (
                    int(match.group("number")),
                    match.group("field"),
                    match.group("label"),
                    bool(match.group("optional")),
                )
            )

    def test_generator_schema_removes_only_regional_metastasis_rating(self) -> None:
        breast = blind.scoring_qset_for("b")
        pdac = blind.scoring_qset_for("p")

        def displayed_required(questions, cancer):
            displayed = []
            for field, label, tier, *_rest in questions:
                if tier == "basic":
                    continue
                if field in blind.PER_CANCER and cancer in blind.PER_CANCER[field]:
                    label = blind.PER_CANCER[field][cancer][0]
                displayed.append((field, label))
            return displayed

        self.assertEqual(
            displayed_required(breast, "b"),
            BREAST_REQUIRED,
        )
        self.assertEqual(
            displayed_required(pdac, "p"),
            PDAC_REQUIRED,
        )
        self.assertNotIn("metastasis", {question[0] for question in breast + pdac})
        self.assertIn("distant_met", {question[0] for question in breast + pdac})

    def test_all_40_samples_have_continuous_required_and_optional_numbering(self) -> None:
        self.assertEqual(
            sorted(self.questions, key=lambda sample: (sample[0], int(sample[1:]))),
            [*(f"b{i}" for i in range(1, 21)), *(f"p{i}" for i in range(1, 21))],
        )
        for sample, questions in self.questions.items():
            required = BREAST_REQUIRED if sample.startswith("b") else PDAC_REQUIRED
            expected = [
                (number, field, label, False)
                for number, (field, label) in enumerate(required, 1)
            ]
            expected.extend(
                (number, field, label, True)
                for number, (field, label) in enumerate(
                    OPTIONAL, start=len(required) + 1
                )
            )
            self.assertEqual(questions, expected, sample)

    def test_progress_and_copy_use_current_required_denominators(self) -> None:
        self.assertIn("13 for breast, 12 for PDAC", self.html)
        self.assertNotIn("14 for breast, 13 for PDAC", self.html)
        self.assertRegex(self.html, r'const KEY="blind_scoring_v2", TOTAL=500;')
        self.assertEqual(len(re.findall(r'data-nq="13"', self.html)), 20)
        self.assertEqual(len(re.findall(r'data-nq="12"', self.html)), 20)

    def test_existing_answer_keys_bind_by_field_name_without_shift(self) -> None:
        current_breast = {f"b1__{field}" for field, _label in BREAST_REQUIRED}
        current_pdac = {f"p1__{field}" for field, _label in PDAC_REQUIRED}
        historical_breast = current_breast | {"b1__metastasis"}
        historical_pdac = current_pdac | {"p1__metastasis"}
        self.assertEqual(historical_breast & current_breast, current_breast)
        self.assertEqual(historical_pdac & current_pdac, current_pdac)
        self.assertNotIn("b1__metastasis", current_breast)
        self.assertNotIn("p1__metastasis", current_pdac)
        for key in current_breast | current_pdac:
            self.assertIn(f'name="{key}"', self.html)

    def test_progress_and_exports_ignore_obsolete_local_storage_keys(self) -> None:
        self.assertIn("function activeQuestionKeys()", self.html)
        self.assertIn("function currentSchemaData()", self.html)
        self.assertIn("for(const k of activeQuestionKeys())", self.html)
        self.assertIn("for(const base of activeQuestionKeys())", self.html)
        self.assertIn("JSON.stringify(currentSchemaData(),null,2)", self.html)
        self.assertNotIn('data-q="b1__metastasis"', self.html)
        self.assertNotIn('data-q="p1__metastasis"', self.html)

    def test_rating_controls_have_stable_names_and_explicit_labels(self) -> None:
        ids = re.findall(r'\sid="([^"]+)"', self.html)
        self.assertEqual(len(ids), len(set(ids)), "HTML contains duplicate element IDs")
        for sample, questions in self.questions.items():
            for _number, field, _label, _optional in questions:
                base = f"{sample}__{field}"
                for value in ("A", "TIE", "B"):
                    option_class = {"A": "a", "TIE": "tie", "B": "b"}[value]
                    self.assertIn(
                        f'<label class="opt o-{option_class}" for="{base}__{value}">'
                        f'<input id="{base}__{value}" type="radio" name="{base}" '
                        f'value="{value}">',
                        self.html,
                    )
                self.assertIn(f'for="{base}__c"', self.html)
                self.assertIn(f'id="{base}__c" type="text" name="{base}__c"', self.html)


if __name__ == "__main__":
    unittest.main()
