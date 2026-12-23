from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RATINGS_DIR = ROOT / "results/extraction_comparison/clinician_ratings"
sys.path.insert(0, str(RATINGS_DIR))

import analyze_clinician_ratings as base  # noqa: E402
import analyze_filtered_clinician_ratings as filtered_analysis  # noqa: E402


class FilteredClinicianAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.original = base.read_ratings()
        cls.filtered = cls.original[
            cls.original["field"] != filtered_analysis.EXCLUDED_FIELD
        ].copy()

    def test_excludes_only_regional_or_overall_metastasis(self) -> None:
        audit = filtered_analysis.validate_source_and_exclusion(
            self.original,
            self.filtered,
            filtered_analysis.EXCLUDED_FIELD,
        )
        self.assertEqual(audit["original_judgments"], 2160)
        self.assertEqual(audit["excluded_judgments"], 160)
        self.assertEqual(audit["filtered_judgments"], 2000)
        self.assertEqual(audit["retained_distant_metastasis_judgments"], 160)
        self.assertNotIn(
            filtered_analysis.EXCLUDED_FIELD, set(self.filtered["field"])
        )
        self.assertEqual(
            len(
                self.filtered[
                    self.filtered["field"]
                    == filtered_analysis.RETAINED_DISTANT_FIELD
                ]
            ),
            160,
        )

    def test_primary_counts_and_adjusted_estimate(self) -> None:
        descriptive = filtered_analysis.descriptive_by_scope(self.filtered)
        overall = next(row for row in descriptive if row["scope"] == "Overall")
        self.assertEqual(
            (
                overall["total_judgments"],
                overall["harness_preferences"],
                overall["baseline_preferences"],
                overall["ties"],
                overall["directional_judgments"],
            ),
            (2000, 625, 145, 1230, 770),
        )
        self.assertTrue(
            math.isclose(
                overall["crude_directional_probability"], 625 / 770, rel_tol=1e-12
            )
        )
        adjusted = filtered_analysis.adjusted_results(self.filtered)
        self.assertEqual([row.directional_judgments for row in adjusted], [770, 389, 381])
        self.assertTrue(
            math.isclose(
                adjusted[0].adjusted_probability,
                0.8068849268118926,
                rel_tol=0,
                abs_tol=1e-12,
            )
        )

    def test_core_and_agreement_units_reconcile(self) -> None:
        core_labels = {
            field: label
            for field, label in base.CORE_FIELD_LABELS.items()
            if field != filtered_analysis.EXCLUDED_FIELD
        }
        core = filtered_analysis.core_field_gee_results(self.filtered, core_labels)
        self.assertEqual(len(core), 6)
        self.assertEqual(sum(row["applicable_judgments"] for row in core), 880)
        self.assertEqual(sum(row["directional_judgments"] for row in core), 395)
        self.assertEqual(
            sum(row["harness_preferences"] for row in core), 344
        )
        self.assertEqual(
            sum(row["baseline_preferences"] for row in core), 51
        )
        self.assertEqual(sum(row["ties"] for row in core), 485)

        agreement = filtered_analysis.pairwise_agreement_rows(self.filtered)
        self.assertEqual(len(agreement), 12)
        self.assertEqual(
            {
                row["shared_judgments"]
                for row in agreement
                if row["cancer"] == "Breast cancer"
            },
            {260},
        )
        self.assertEqual(
            {
                row["shared_judgments"]
                for row in agreement
                if row["cancer"] == "PDAC"
            },
            {240},
        )

    def test_raw_files_match_recorded_hashes(self) -> None:
        provenance = filtered_analysis.raw_file_provenance()
        self.assertEqual(len(provenance), 5)
        self.assertTrue(all(row["matches_manifest"] for row in provenance))


if __name__ == "__main__":
    unittest.main()
