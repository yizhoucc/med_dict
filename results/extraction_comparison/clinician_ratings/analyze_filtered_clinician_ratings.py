#!/usr/bin/env python3
"""Recompute physician-rating analyses after an explicit field exclusion.

This script reads the four preserved physician exports through
``analyze_clinician_ratings.read_ratings``. It never modifies those source files
or the historical analysis outputs. All derived files are written to a separate,
versioned directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import asdict
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from scipy.special import expit
from statsmodels.genmod.cov_struct import Exchangeable

import analyze_clinician_ratings as base


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ANALYSIS_VERSION = "20261223_exclude_metastasis_v1"
DEFAULT_OUTPUT_DIR = HERE / "filtered_metastasis_20261223"
DEFAULT_WORD_BASELINE = Path("/Users/yizhoucc/Downloads/20261223_JAMA_manuscript(1).docx")
EXCLUDED_FIELD = "metastasis"
EXCLUDED_FIELD_LABEL = "Regional or overall metastasis"
RETAINED_DISTANT_FIELD = "distant_met"
RETAINED_DISTANT_FIELD_LABEL = "Distant metastasis"
VALID_SCORES = ("A", "B", "TIE")
RAW_FILE_SHA256 = {
    "simo_breast_pdac_blind_scores_20260921.csv": "9c5bf126accdb45f8ef55da3ebaa873cc75a8998efac965f1af39abe0f9ee684",
    "kevin_breast_pdac_blind_scores_20261005.csv": "58d2fa1144e35a831af399a1db9cbe3bd00bd869ff0376591be8385a3c3f84d8",
    "bolun_breast_blind_scores_20260921.xlsx": "e68344183a63ec43044c2f9546c08d67425b95bf3b4f3a941eaa40c17925bc0e",
    "bolun_pdac_blind_scores_and_letter_selection_20261006.xlsx": "6173f85fdbb4737102b735474d02b7d74294eeb463ac668f45b9ff0ef7ee635d",
    "zhengrui_breast_pdac_blind_scores_20261005.csv": "33bad2e5594cb932aeff8c253dd137269cd8d232c5dbf7e75e0b551d8191db74",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def format_number(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.12g}"
    return str(value)


def raw_file_provenance() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for evaluator, paths in base.RATER_FILES.items():
        for path in paths:
            digest = sha256_file(path)
            expected = RAW_FILE_SHA256[path.name]
            if digest != expected:
                raise AssertionError(
                    f"Raw physician file hash changed for {path.name}: {digest} != {expected}."
                )
            rows.append(
                {
                    "evaluator": evaluator,
                    "file": path.name,
                    "sha256": digest,
                    "matches_manifest": True,
                }
            )
    return rows


def validate_source_and_exclusion(
    original: pd.DataFrame, filtered: pd.DataFrame, exclude_field: str
) -> dict[str, Any]:
    if exclude_field != EXCLUDED_FIELD:
        raise ValueError(
            f"This versioned analysis is defined only for --exclude-field {EXCLUDED_FIELD}."
        )
    if len(original) != 2160:
        raise AssertionError(f"Expected 2,160 original judgments, found {len(original)}.")
    if set(original["score"].dropna().unique()) != set(VALID_SCORES):
        raise AssertionError("Unexpected score categories in physician ratings.")
    excluded = original[original["field"] == exclude_field]
    retained_distant = original[original["field"] == RETAINED_DISTANT_FIELD]
    if len(excluded) != 160:
        raise AssertionError(f"Expected 160 excluded judgments, found {len(excluded)}.")
    if len(retained_distant) != 160:
        raise AssertionError(
            f"Expected 160 retained distant-metastasis judgments, found {len(retained_distant)}."
        )
    coverage = excluded.groupby(["evaluator", "cancer"]).size()
    if len(coverage) != 8 or not (coverage == 20).all():
        raise AssertionError(
            "The excluded regional/overall-metastasis field must have 20 judgments "
            "for every physician and cancer type."
        )
    if exclude_field in set(filtered["field"]):
        raise AssertionError("Excluded field remains in filtered ratings.")
    if len(filtered) != 2000:
        raise AssertionError(f"Expected 2,000 filtered judgments, found {len(filtered)}.")
    if len(original) - len(excluded) != len(filtered):
        raise AssertionError("Original, excluded, and retained totals do not reconcile.")
    if len(filtered[filtered["field"] == RETAINED_DISTANT_FIELD]) != 160:
        raise AssertionError("Distant-metastasis judgments were not fully retained.")

    expected_per_group = {
        (evaluator, cancer): 260 if cancer == "Breast cancer" else 240
        for evaluator in sorted(original["evaluator"].unique())
        for cancer in ("Breast cancer", "PDAC")
    }
    actual_per_group = filtered.groupby(["evaluator", "cancer"]).size().to_dict()
    if actual_per_group != expected_per_group:
        raise AssertionError(
            f"Unexpected physician-by-cancer coverage after filtering: {actual_per_group}."
        )
    return {
        "original_judgments": len(original),
        "excluded_judgments": len(excluded),
        "filtered_judgments": len(filtered),
        "excluded_field": exclude_field,
        "excluded_field_label": EXCLUDED_FIELD_LABEL,
        "excluded_breast_judgments": int((excluded["cancer"] == "Breast cancer").sum()),
        "excluded_pdac_judgments": int((excluded["cancer"] == "PDAC").sum()),
        "retained_distant_metastasis_judgments": len(retained_distant),
    }


def descriptive_row(scope: str, ratings: pd.DataFrame) -> dict[str, Any]:
    result = base.descriptive_results(ratings)
    return {"scope": scope, **asdict(result)}


def descriptive_by_scope(ratings: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        descriptive_row("Overall", ratings),
        descriptive_row(
            "Breast cancer", ratings[ratings["cancer"] == "Breast cancer"].copy()
        ),
        descriptive_row("PDAC", ratings[ratings["cancer"] == "PDAC"].copy()),
    ]


def adjusted_results(ratings: pd.DataFrame) -> list[base.GeeResult]:
    directional = ratings[ratings["score"].isin(["A", "B"])].copy()
    return [
        base.fit_gee("Overall", directional),
        base.fit_gee(
            "Breast cancer", directional[directional["cancer"] == "Breast cancer"].copy()
        ),
        base.fit_gee("PDAC", directional[directional["cancer"] == "PDAC"].copy()),
    ]


def group_descriptive_rows(
    ratings: pd.DataFrame, grouping: list[str]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    group_arg: str | list[str] = grouping[0] if len(grouping) == 1 else grouping
    for keys, group in ratings.groupby(group_arg, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(grouping, keys))
        result = base.descriptive_results(group.copy())
        row.update(asdict(result))
        row["note_clusters"] = int(group["cluster"].nunique())
        rows.append(row)
    return rows


def core_field_gee_results(
    ratings: pd.DataFrame, core_labels: dict[str, str]
) -> list[dict[str, Any]]:
    field_order = list(core_labels)
    core = ratings[ratings["field"].isin(field_order)].copy()
    directional = core[core["score"].isin(["A", "B"])].copy()
    directional["harness_preferred"] = (directional["score"] == "A").astype(int)
    directional["field"] = pd.Categorical(
        directional["field"], categories=field_order, ordered=True
    )
    if not field_order:
        raise AssertionError("At least one core field is required.")
    if set(directional["field"].dropna().astype(str).unique()) != set(field_order):
        raise AssertionError("A retained core field has no directional judgments.")

    formula = "harness_preferred ~ C(field, Sum) + C(evaluator, Sum) + C(cancer, Sum)"
    model = smf.gee(
        formula,
        groups="cluster",
        data=directional,
        family=sm.families.Binomial(),
        cov_struct=Exchangeable(),
    )
    fitted = model.fit(maxiter=200)
    if not fitted.converged:
        raise RuntimeError("Joint exploratory core-field GEE did not converge.")
    if np.linalg.matrix_rank(model.exog) != model.exog.shape[1]:
        raise AssertionError("Joint exploratory core-field GEE design is rank deficient.")

    coefficients = fitted.params.to_numpy()
    covariance = fitted.cov_params().to_numpy()
    design_info = model.data.orig_exog.design_info
    results: list[dict[str, Any]] = []
    for field in field_order:
        observed = directional[directional["field"] == field].copy()
        design = np.asarray(
            build_design_matrices([design_info], observed, return_type="dataframe")[0]
        )
        probabilities = expit(design @ coefficients)
        probability = float(probabilities.mean())
        gradient = (
            (probabilities * (1 - probabilities))[:, None] * design
        ).mean(axis=0)
        logit_gradient = gradient / (probability * (1 - probability))
        logit_se = float(np.sqrt(logit_gradient @ covariance @ logit_gradient))
        logit = math.log(probability / (1 - probability))
        applicable = core[core["field"] == field]
        counts = Counter(applicable["score"])
        results.append(
            {
                "field": field,
                "field_label": core_labels[field],
                "applicable_judgments": len(applicable),
                "directional_judgments": len(observed),
                "harness_preferences": counts["A"],
                "baseline_preferences": counts["B"],
                "ties": counts["TIE"],
                "adjusted_probability": probability,
                "probability_ci_low": float(expit(logit - 1.96 * logit_se)),
                "probability_ci_high": float(expit(logit + 1.96 * logit_se)),
                "converged": bool(fitted.converged),
            }
        )

    if sum(row["applicable_judgments"] for row in results) != len(core):
        raise AssertionError("Core-field applicable counts do not reconcile.")
    if sum(row["directional_judgments"] for row in results) != len(directional):
        raise AssertionError("Core-field directional counts do not reconcile.")
    return results


def field_summary(ratings: pd.DataFrame) -> list[dict[str, Any]]:
    scopes = [("Overall", ratings)] + [
        (cancer, ratings[ratings["cancer"] == cancer].copy())
        for cancer in ("Breast cancer", "PDAC")
    ]
    rows: list[dict[str, Any]] = []
    for scope, scoped in scopes:
        for field, group in scoped.groupby("field", sort=True):
            counts = Counter(group["score"])
            directional = counts["A"] + counts["B"]
            rows.append(
                {
                    "scope": scope,
                    "field": field,
                    "applicable_judgments": len(group),
                    "harness_preferences": counts["A"],
                    "baseline_preferences": counts["B"],
                    "ties": counts["TIE"],
                    "directional_judgments": directional,
                    "crude_harness_share_directional": (
                        counts["A"] / directional if directional else float("nan")
                    ),
                    "net_preference_margin": (counts["A"] - counts["B"]) / len(group),
                }
            )
    return rows


def pairwise_agreement_rows(ratings: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    physicians = sorted(ratings["evaluator"].unique())
    for cancer in ("Breast cancer", "PDAC"):
        subset = ratings[ratings["cancer"] == cancer]
        indexed = {
            physician: subset[subset["evaluator"] == physician]
            .set_index(["sample", "field"])["score"]
            .to_dict()
            for physician in physicians
        }
        for physician_1, physician_2 in combinations(physicians, 2):
            keys = sorted(set(indexed[physician_1]) & set(indexed[physician_2]))
            if not keys:
                raise AssertionError("Physician pair has no overlapping judgments.")
            counts_1 = Counter(indexed[physician_1][key] for key in keys)
            counts_2 = Counter(indexed[physician_2][key] for key in keys)
            agreement_count = sum(
                indexed[physician_1][key] == indexed[physician_2][key] for key in keys
            )
            total = len(keys)
            exact_agreement = agreement_count / total
            expected_agreement = sum(
                counts_1[value] * counts_2[value] for value in VALID_SCORES
            ) / total**2
            kappa = (exact_agreement - expected_agreement) / (1 - expected_agreement)
            rows.append(
                {
                    "cancer": cancer,
                    "physician_1": physician_1,
                    "physician_2": physician_2,
                    "shared_judgments": total,
                    "exact_agreement_count": agreement_count,
                    "exact_agreement": exact_agreement,
                    "expected_agreement": expected_agreement,
                    "cohen_kappa": kappa,
                }
            )
    return rows


def note_sign_rows(ratings: pd.DataFrame) -> list[dict[str, Any]]:
    return base.note_sign_summaries(ratings)


def note_margin_rows(ratings: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (evaluator, cancer, sample), group in ratings.groupby(
        ["evaluator", "cancer", "sample"], sort=True
    ):
        counts = Counter(group["score"])
        rows.append(
            {
                "level": "physician_by_note",
                "evaluator": evaluator,
                "cancer": cancer,
                "sample": sample,
                "judgments": len(group),
                "harness_preferences": counts["A"],
                "baseline_preferences": counts["B"],
                "ties": counts["TIE"],
                "preference_margin": counts["A"] - counts["B"],
            }
        )
    for (cancer, sample), group in ratings.groupby(["cancer", "sample"], sort=True):
        counts = Counter(group["score"])
        rows.append(
            {
                "level": "pooled_by_note",
                "evaluator": "All physicians",
                "cancer": cancer,
                "sample": sample,
                "judgments": len(group),
                "harness_preferences": counts["A"],
                "baseline_preferences": counts["B"],
                "ties": counts["TIE"],
                "preference_margin": counts["A"] - counts["B"],
            }
        )
    return rows


def note_margin_impact_rows(
    original: pd.DataFrame, filtered: pd.DataFrame
) -> list[dict[str, Any]]:
    key_columns = ["level", "evaluator", "cancer", "sample"]
    metric_columns = [
        "judgments",
        "harness_preferences",
        "baseline_preferences",
        "ties",
        "preference_margin",
    ]
    old = {
        tuple(row[column] for column in key_columns): row
        for row in note_margin_rows(original)
    }
    new = {
        tuple(row[column] for column in key_columns): row
        for row in note_margin_rows(filtered)
    }
    rows: list[dict[str, Any]] = []
    if set(old) != set(new):
        raise AssertionError("Note-margin analysis units changed after field exclusion.")
    for key in sorted(old):
        if all(old[key][metric] == new[key][metric] for metric in metric_columns):
            continue
        row = dict(zip(key_columns, key))
        for metric in metric_columns:
            row[f"old_{metric}"] = old[key][metric]
            row[f"new_{metric}"] = new[key][metric]
        rows.append(row)
    return rows


def write_filtered_ratings(path: Path, ratings: pd.DataFrame) -> None:
    columns = [
        "evaluator",
        "cancer",
        "sample",
        "field",
        "score",
        "source_file",
        "cluster",
        "preference_value",
    ]
    output = ratings[columns].sort_values(
        ["evaluator", "cancer", "sample", "field"], kind="stable"
    )
    output.to_csv(path, index=False, lineterminator="\n")


def docx_paragraphs_and_tables(path: Path) -> tuple[list[str], list[list[list[str]]]]:
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    body = root.find("w:body", namespace)
    if body is None:
        raise ValueError(f"Word document has no body: {path}")
    paragraphs: list[str] = []
    tables: list[list[list[str]]] = []
    for child in body:
        local_name = child.tag.rsplit("}", 1)[-1]
        if local_name == "p":
            paragraphs.append(
                "".join(node.text or "" for node in child.findall(".//w:t", namespace))
            )
        elif local_name == "tbl":
            table_rows: list[list[str]] = []
            for row in child.findall("./w:tr", namespace):
                table_rows.append(
                    [
                        "".join(
                            node.text or ""
                            for node in cell.findall(".//w:t", namespace)
                        )
                        for cell in row.findall("./w:tc", namespace)
                    ]
                )
            tables.append(table_rows)
    return paragraphs, tables


def word_locator_checks(word_path: Path) -> dict[str, Any]:
    paragraphs, tables = docx_paragraphs_and_tables(word_path)
    required_paragraph_text = {
        14: "adjusted probability of 79.98%",
        21: "Across 2160 physician judgments",
        63: "495 directional judgments",
        65: "Across 2,160 required judgments",
        74: "adjusted probability of a harness preference",
        78: "net preference margin",
        79: "Pairwise exact agreement ranged",
        83: "seven prespecified clinical extraction fields",
        85: "seven fields",
        88: "A separate technical ablation",
    }
    for index, required in required_paragraph_text.items():
        if index >= len(paragraphs) or required not in paragraphs[index]:
            raise AssertionError(
                f"Baseline Word locator P{index} does not contain expected text: {required}"
            )
    if len(tables) != 10:
        raise AssertionError(f"Expected 10 Word tables, found {len(tables)}.")
    if tables[5][4][0] != EXCLUDED_FIELD_LABEL:
        raise AssertionError("Word core-field table locator for excluded field changed.")
    if not tables[6][4][0].startswith("Q4  Metastasis"):
        raise AssertionError("Word example-table locator for excluded field changed.")
    return {
        "path": str(word_path),
        "sha256": sha256_file(word_path),
        "paragraph_count": len(paragraphs),
        "table_count": len(tables),
        "verified_paragraph_locators": sorted(required_paragraph_text),
        "verified_core_field_table_row": "T5R4",
        "verified_example_table_row": "T6R4",
    }


def metric_map(
    ratings: pd.DataFrame, core_labels: dict[str, str]
) -> dict[tuple[str, str, str], Any]:
    metrics: dict[tuple[str, str, str], Any] = {}
    for row in descriptive_by_scope(ratings):
        scope = row["scope"]
        for key, value in row.items():
            if key != "scope":
                metrics[("descriptive", scope, key)] = value
    for result in adjusted_results(ratings):
        for key, value in asdict(result).items():
            if key != "scope":
                metrics[("adjusted_gee", result.scope, key)] = value
    for row in group_descriptive_rows(ratings, ["evaluator"]):
        label = row["evaluator"]
        for key, value in row.items():
            if key != "evaluator":
                metrics[("physician", label, key)] = value
    for row in group_descriptive_rows(ratings, ["evaluator", "cancer"]):
        label = f"{row['evaluator']} | {row['cancer']}"
        for key, value in row.items():
            if key not in {"evaluator", "cancer"}:
                metrics[("physician_by_cancer", label, key)] = value
    for result in base.leave_one_physician_out_results(ratings):
        for key, value in asdict(result).items():
            if key != "excluded_physician":
                metrics[("leave_one_physician_out", result.excluded_physician, key)] = value
    for row in core_field_gee_results(ratings, core_labels):
        label = row["field"]
        for key, value in row.items():
            if key not in {"field", "field_label"}:
                metrics[("core_field_gee", label, key)] = value
    core = ratings[ratings["field"].isin(core_labels)]
    core_counts = Counter(core["score"])
    core_directional = core_counts["A"] + core_counts["B"]
    core_summary = {
        "core_fields": len(core_labels),
        "applicable_judgments": len(core),
        "harness_preferences": core_counts["A"],
        "baseline_preferences": core_counts["B"],
        "ties": core_counts["TIE"],
        "directional_judgments": core_directional,
        "crude_harness_share_directional": core_counts["A"] / core_directional,
    }
    for key, value in core_summary.items():
        metrics[("core_summary", "All retained core fields", key)] = value
    for row in pairwise_agreement_rows(ratings):
        label = f"{row['cancer']} | {row['physician_1']} vs {row['physician_2']}"
        for key, value in row.items():
            if key not in {"cancer", "physician_1", "physician_2"}:
                metrics[("agreement", label, key)] = value
    for row in note_sign_rows(ratings):
        label = str(row["evaluation"])
        for key, value in row.items():
            if key != "evaluation":
                metrics[("note_sign", label, key)] = value
    for row in note_margin_rows(ratings):
        label = f"{row['level']} | {row['evaluator']} | {row['cancer']} | {row['sample']}"
        for key, value in row.items():
            if key not in {"level", "evaluator", "cancer", "sample"}:
                metrics[("note_margin", label, key)] = value
    return metrics


def impact_rows(
    original: pd.DataFrame,
    filtered: pd.DataFrame,
    old_core_labels: dict[str, str],
    new_core_labels: dict[str, str],
) -> list[dict[str, Any]]:
    old = metric_map(original, old_core_labels)
    new = metric_map(filtered, new_core_labels)
    rows: list[dict[str, Any]] = []
    for key in sorted(set(old) | set(new)):
        old_value = old.get(key)
        new_value = new.get(key)
        if format_number(old_value) == format_number(new_value):
            continue
        category, analysis_unit, metric = key
        rows.append(
            {
                "category": category,
                "analysis_unit": analysis_unit,
                "metric": metric,
                "old_value": format_number(old_value),
                "new_value": format_number(new_value),
                "status": "removed" if key not in new else "changed",
            }
        )
    return rows


def word_inventory_rows(
    original: pd.DataFrame,
    filtered: pd.DataFrame,
    old_adjusted: list[base.GeeResult],
    new_adjusted: list[base.GeeResult],
    old_loo: list[base.LeaveOnePhysicianOutResult],
    new_loo: list[base.LeaveOnePhysicianOutResult],
    old_agreement: list[dict[str, Any]],
    new_agreement: list[dict[str, Any]],
    old_sign: list[dict[str, Any]],
    new_sign: list[dict[str, Any]],
    old_core: list[dict[str, Any]],
    new_core: list[dict[str, Any]],
) -> list[dict[str, str]]:
    old_desc = {row["scope"]: row for row in descriptive_by_scope(original)}
    new_desc = {row["scope"]: row for row in descriptive_by_scope(filtered)}
    old_adjusted_map = {row.scope: row for row in old_adjusted}
    new_adjusted_map = {row.scope: row for row in new_adjusted}
    old_loo_range = (
        min(row.adjusted_probability for row in old_loo),
        max(row.adjusted_probability for row in old_loo),
    )
    new_loo_range = (
        min(row.adjusted_probability for row in new_loo),
        max(row.adjusted_probability for row in new_loo),
    )
    old_agreement_range = (
        min(row["exact_agreement"] for row in old_agreement),
        max(row["exact_agreement"] for row in old_agreement),
        min(row["cohen_kappa"] for row in old_agreement),
        max(row["cohen_kappa"] for row in old_agreement),
    )
    new_agreement_range = (
        min(row["exact_agreement"] for row in new_agreement),
        max(row["exact_agreement"] for row in new_agreement),
        min(row["cohen_kappa"] for row in new_agreement),
        max(row["cohen_kappa"] for row in new_agreement),
    )
    old_core_counts = Counter(
        original[original["field"].isin(base.CORE_FIELD_LABELS)]["score"]
    )
    new_core_labels = {
        field: label
        for field, label in base.CORE_FIELD_LABELS.items()
        if field != EXCLUDED_FIELD
    }
    new_core_counts = Counter(filtered[filtered["field"].isin(new_core_labels)]["score"])
    old_core_directional = old_core_counts["A"] + old_core_counts["B"]
    new_core_directional = new_core_counts["A"] + new_core_counts["B"]

    def pct(value: float, digits: int = 2) -> str:
        quantum = Decimal(1).scaleb(-digits)
        percentage = Decimal(str(value * 100)).quantize(
            quantum, rounding=ROUND_HALF_UP
        )
        return f"{percentage:.{digits}f}%"

    def counts_text(row: dict[str, Any]) -> str:
        return (
            f"n={row['total_judgments']}; harness={row['harness_preferences']}; "
            f"baseline={row['baseline_preferences']}; tie={row['ties']}; "
            f"directional={row['directional_judgments']}"
        )

    rows = [
        {
            "word_location": "Key Points, paragraph P14",
            "item": "Overall raw harness percentage and adjusted probability",
            "old_value": f"32.4%; {pct(old_adjusted_map['Overall'].adjusted_probability)}",
            "new_value": f"{old_desc['Overall']['harness_preferences'] - 74}/{new_desc['Overall']['total_judgments']} = {pct(new_desc['Overall']['harness_preferences'] / new_desc['Overall']['total_judgments'], 1)}; {pct(new_adjusted_map['Overall'].adjusted_probability)}",
            "action": "Replace numerical values; keep the preference estimand wording.",
        },
        {
            "word_location": "Abstract Results, paragraph P21",
            "item": "Overall counts, percentages, directional n, and adjusted GEE estimates",
            "old_value": counts_text(old_desc["Overall"]),
            "new_value": counts_text(new_desc["Overall"]),
            "action": "Replace all affected overall and cancer-specific GEE numbers from adjusted_gee_results.csv.",
        },
        {
            "word_location": "Statistical Analysis, paragraph P63",
            "item": "Core-field model size",
            "old_value": f"7 fields; {old_core_directional} directional judgments",
            "new_value": f"6 fields; {new_core_directional} directional judgments",
            "action": "Replace the model sample size and field count.",
        },
        {
            "word_location": "Results, paragraph P65",
            "item": "Overall distribution, crude directional share, CI, and physician-by-cancer range",
            "old_value": counts_text(old_desc["Overall"]),
            "new_value": counts_text(new_desc["Overall"]),
            "action": "Replace paragraph using descriptive_summary.csv and physician_by_cancer_summary.csv.",
        },
        {
            "word_location": "Tables 3 and 4",
            "item": "All physician and pooled cancer-specific raw counts and directional shares",
            "old_value": "14 breast and 13 PDAC fields per physician",
            "new_value": "13 breast and 12 PDAC fields per physician",
            "action": "Replace every data row from physician_by_cancer_summary.csv.",
        },
        {
            "word_location": "Results, paragraphs P70-P71 and Figure 2",
            "item": "Cancer-specific pooled counts and note-level margins",
            "old_value": f"Breast: {counts_text(old_desc['Breast cancer'])}; PDAC: {counts_text(old_desc['PDAC'])}",
            "new_value": f"Breast: {counts_text(new_desc['Breast cancer'])}; PDAC: {counts_text(new_desc['PDAC'])}",
            "action": "Replace pooled counts and any changed note-level win/tie statements; regenerate Figure 2 later.",
        },
        {
            "word_location": "Results paragraph P74 and Table 5",
            "item": "Overall, breast, and PDAC adjusted probability, CI, OR, and P value",
            "old_value": "; ".join(
                f"{row.scope}: {pct(row.adjusted_probability)}" for row in old_adjusted
            ),
            "new_value": "; ".join(
                f"{row.scope}: {pct(row.adjusted_probability)}" for row in new_adjusted
            ),
            "action": "Replace all three rows from adjusted_gee_results.csv.",
        },
        {
            "word_location": "Sensitivity paragraph P78 and Supplementary Table S4",
            "item": "Tie-inclusive net margin, note-level sensitivity, and LOO range",
            "old_value": f"LOO {pct(old_loo_range[0])}-{pct(old_loo_range[1])}",
            "new_value": f"LOO {pct(new_loo_range[0])}-{pct(new_loo_range[1])}",
            "action": "Replace from descriptive_summary.csv, note_level_sign_tests.csv, and leave_one_physician_out_gee.csv.",
        },
        {
            "word_location": "Agreement paragraph P79, Figure 3, paragraph P81, Supplementary Table S3",
            "item": "Agreement range, kappa range, and shared judgments",
            "old_value": f"agreement {pct(old_agreement_range[0],1)}-{pct(old_agreement_range[1],1)}; kappa {old_agreement_range[2]:.3f}-{old_agreement_range[3]:.3f}; breast n=280; PDAC n=260",
            "new_value": f"agreement {pct(new_agreement_range[0],1)}-{pct(new_agreement_range[1],1)}; kappa {new_agreement_range[2]:.3f}-{new_agreement_range[3]:.3f}; breast n=260; PDAC n=240",
            "action": "Replace all pairwise cells from interrater_agreement.csv; regenerate Figure 3 later.",
        },
        {
            "word_location": "Core-field Results paragraph P83 and Figure 4",
            "item": "Core-field count, totals, directional share, and adjusted field estimates",
            "old_value": f"7 fields; n={sum(old_core_counts.values())}; A/B/TIE={old_core_counts['A']}/{old_core_counts['B']}/{old_core_counts['TIE']}; directional share={pct(old_core_counts['A']/old_core_directional,1)}",
            "new_value": f"6 fields; n={sum(new_core_counts.values())}; A/B/TIE={new_core_counts['A']}/{new_core_counts['B']}/{new_core_counts['TIE']}; directional share={pct(new_core_counts['A']/new_core_directional,1)}",
            "action": "Remove the regional/overall-metastasis row and replace all retained field estimates from core_field_adjusted_gee.csv; regenerate Figure 4 later.",
        },
        {
            "word_location": "Figure 4 caption, paragraph P85",
            "item": "Core-field count and GEE directional n",
            "old_value": f"7 fields; n={old_core_directional}",
            "new_value": f"6 fields; n={new_core_directional}",
            "action": "Replace caption values after Figure 4 is regenerated.",
        },
        {
            "word_location": "Note-level Results paragraph P86 and Supplementary Figure S1",
            "item": "Pooled note-level positive, negative, and tied margins",
            "old_value": "; ".join(
                f"{row['evaluation']}: {row['positive']}/{row['negative']}/{row['tied']}"
                for row in old_sign
                if str(row["evaluation"]).startswith("All physicians pooled")
            ),
            "new_value": "; ".join(
                f"{row['evaluation']}: {row['positive']}/{row['negative']}/{row['tied']}"
                for row in new_sign
                if str(row["evaluation"]).startswith("All physicians pooled")
            ),
            "action": "Replace changed note statements and regenerate Supplementary Figure S1 later.",
        },
        {
            "word_location": "Supplementary Table S1, row 'Regional or overall metastasis'",
            "item": "Excluded evaluation field definition",
            "old_value": EXCLUDED_FIELD_LABEL,
            "new_value": "Remove row",
            "action": f"Keep the separate '{RETAINED_DISTANT_FIELD_LABEL}' row.",
        },
        {
            "word_location": "Supplementary example table, row Q4 'Metastasis (incl. regional)'",
            "item": "Excluded evaluation question",
            "old_value": "Q4 Metastasis (incl. regional)",
            "new_value": "No statistical value; editorial handling required",
            "action": f"This row may remain as a pipeline-output example, but it must not be described as an analyzed evaluation field. If removed for consistency, do not remove Q3 '{RETAINED_DISTANT_FIELD_LABEL}'.",
        },
        {
            "word_location": "Technical ablation paragraph P88 and Supplementary Figure S2",
            "item": "Ablation results",
            "old_value": "120 comparisons; unchanged",
            "new_value": "120 comparisons; unchanged",
            "action": "No replacement. The ablation uses separate generated-output judgments.",
        },
    ]

    old_physician_by_cancer = {
        (row["evaluator"], row["cancer"]): row
        for row in group_descriptive_rows(original, ["evaluator", "cancer"])
    }
    new_physician_by_cancer = {
        (row["evaluator"], row["cancer"]): row
        for row in group_descriptive_rows(filtered, ["evaluator", "cancer"])
    }
    for cancer, table_label in (("Breast cancer", "Table 3"), ("PDAC", "Table 4")):
        for physician_index, evaluator in enumerate(
            sorted(original["evaluator"].unique()), start=1
        ):
            old_row = old_physician_by_cancer[(evaluator, cancer)]
            new_row = new_physician_by_cancer[(evaluator, cancer)]
            rows.append(
                {
                    "word_location": f"{table_label}, Physician {physician_index:02d} row",
                    "item": "Required judgments, harness, baseline, tie, and directional harness share",
                    "old_value": f"{old_row['total_judgments']}; {old_row['harness_preferences']}; {old_row['baseline_preferences']}; {old_row['ties']}; {pct(old_row['crude_directional_probability'],1)}",
                    "new_value": f"{new_row['total_judgments']}; {new_row['harness_preferences']}; {new_row['baseline_preferences']}; {new_row['ties']}; {pct(new_row['crude_directional_probability'],1)}",
                    "action": "Replace the complete data row.",
                }
            )
        old_row = old_desc[cancer]
        new_row = new_desc[cancer]
        rows.append(
            {
                "word_location": f"{table_label}, All row",
                "item": "Pooled required judgments, harness, baseline, tie, and directional harness share",
                "old_value": f"{old_row['total_judgments']}; {old_row['harness_preferences']}; {old_row['baseline_preferences']}; {old_row['ties']}; {pct(old_row['crude_directional_probability'],1)}",
                "new_value": f"{new_row['total_judgments']}; {new_row['harness_preferences']}; {new_row['baseline_preferences']}; {new_row['ties']}; {pct(new_row['crude_directional_probability'],1)}",
                "action": "Replace the complete pooled row.",
            }
        )

    for old_row, new_row in zip(old_adjusted, new_adjusted):
        if old_row.scope != new_row.scope:
            raise AssertionError("Adjusted-result order changed unexpectedly.")
        rows.append(
            {
                "word_location": f"Table 5, {old_row.scope} row",
                "item": "Directional judgments, harness, baseline, adjusted probability, CI, OR, and P value",
                "old_value": f"n={old_row.directional_judgments}; A/B={old_row.harness_preferences}/{old_row.baseline_preferences}; {pct(old_row.adjusted_probability)} ({pct(old_row.probability_ci_low)}-{pct(old_row.probability_ci_high)}); OR {old_row.odds_ratio:.3f} ({old_row.ci_low:.3f}-{old_row.ci_high:.3f}); P={old_row.p_value:.3g}",
                "new_value": f"n={new_row.directional_judgments}; A/B={new_row.harness_preferences}/{new_row.baseline_preferences}; {pct(new_row.adjusted_probability)} ({pct(new_row.probability_ci_low)}-{pct(new_row.probability_ci_high)}); OR {new_row.odds_ratio:.3f} ({new_row.ci_low:.3f}-{new_row.ci_high:.3f}); P={new_row.p_value:.3g}",
                "action": "Replace the complete data row.",
            }
        )

    old_agreement_map = {
        (row["cancer"], row["physician_1"], row["physician_2"]): row
        for row in old_agreement
    }
    new_agreement_map = {
        (row["cancer"], row["physician_1"], row["physician_2"]): row
        for row in new_agreement
    }
    for key in sorted(old_agreement_map):
        old_row = old_agreement_map[key]
        new_row = new_agreement_map[key]
        rows.append(
            {
                "word_location": f"Supplementary Table S3, {key[0]}, {key[1]} vs {key[2]}",
                "item": "Shared judgments, exact agreement, and Cohen kappa",
                "old_value": f"n={old_row['shared_judgments']}; {pct(old_row['exact_agreement'],1)}; {old_row['cohen_kappa']:.3f}",
                "new_value": f"n={new_row['shared_judgments']}; {pct(new_row['exact_agreement'],1)}; {new_row['cohen_kappa']:.3f}",
                "action": "Replace the complete data row.",
            }
        )

    for old_row, new_row in zip(old_loo, new_loo):
        if old_row.excluded_physician != new_row.excluded_physician:
            raise AssertionError("LOO result order changed unexpectedly.")
        rows.append(
            {
                "word_location": f"Supplementary Table S4, exclude {old_row.excluded_physician}",
                "item": "Directional n, adjusted probability, CI, OR, and P value",
                "old_value": f"n={old_row.directional_judgments}; {pct(old_row.adjusted_probability)} ({pct(old_row.probability_ci_low)}-{pct(old_row.probability_ci_high)}); OR {old_row.odds_ratio:.3f} ({old_row.ci_low:.3f}-{old_row.ci_high:.3f}); P={old_row.p_value:.3g}",
                "new_value": f"n={new_row.directional_judgments}; {pct(new_row.adjusted_probability)} ({pct(new_row.probability_ci_low)}-{pct(new_row.probability_ci_high)}); OR {new_row.odds_ratio:.3f} ({new_row.ci_low:.3f}-{new_row.ci_high:.3f}); P={new_row.p_value:.3g}",
                "action": "Replace the complete data row.",
            }
        )

    old_core_map = {row["field"]: row for row in old_core}
    new_core_map = {row["field"]: row for row in new_core}
    for field in base.CORE_FIELD_LABELS:
        if field == EXCLUDED_FIELD:
            rows.append(
                {
                    "word_location": "Figure 4 panels A-C, regional/overall metastasis row",
                    "item": "Excluded core-field result",
                    "old_value": f"A/B/TIE={old_core_map[field]['harness_preferences']}/{old_core_map[field]['baseline_preferences']}/{old_core_map[field]['ties']}; adjusted {pct(old_core_map[field]['adjusted_probability'],1)} ({pct(old_core_map[field]['probability_ci_low'],1)}-{pct(old_core_map[field]['probability_ci_high'],1)})",
                    "new_value": "Remove row",
                    "action": f"Retain the separate '{RETAINED_DISTANT_FIELD_LABEL}' row.",
                }
            )
            continue
        old_row = old_core_map[field]
        new_row = new_core_map[field]
        rows.append(
            {
                "word_location": f"Figure 4C, {old_row['field_label']}",
                "item": "Adjusted probability and 95% CI from the joint core-field GEE",
                "old_value": f"{pct(old_row['adjusted_probability'],1)} ({pct(old_row['probability_ci_low'],1)}-{pct(old_row['probability_ci_high'],1)})",
                "new_value": f"{pct(new_row['adjusted_probability'],1)} ({pct(new_row['probability_ci_low'],1)}-{pct(new_row['probability_ci_high'],1)})",
                "action": "Replace the estimate when Figure 4 is regenerated.",
            }
        )

    old_sign_map = {str(row["evaluation"]): row for row in old_sign}
    new_sign_map = {str(row["evaluation"]): row for row in new_sign}
    for evaluation in sorted(old_sign_map):
        old_row = old_sign_map[evaluation]
        new_row = new_sign_map[evaluation]
        if old_row == new_row:
            continue
        rows.append(
            {
                "word_location": f"Note-level sensitivity analysis, {evaluation}",
                "item": "Positive, negative, tied notes, and exact P value",
                "old_value": f"{old_row['positive']}; {old_row['negative']}; {old_row['tied']}; P={old_row['p_value']:.3g}",
                "new_value": f"{new_row['positive']}; {new_row['negative']}; {new_row['tied']}; P={new_row['p_value']:.3g}",
                "action": "Replace any matching prose or supplementary value.",
            }
        )

    if {row["field"] for row in new_core} != (
        {row["field"] for row in old_core} - {EXCLUDED_FIELD}
    ):
        raise AssertionError("Retained core-field set does not match the intended exclusion.")
    return rows


def write_analysis_summary(
    path: Path,
    validation: dict[str, Any],
    adjusted: list[base.GeeResult],
    descriptive: list[dict[str, Any]],
    loo: list[base.LeaveOnePhysicianOutResult],
    core: list[dict[str, Any]],
    agreement: list[dict[str, Any]],
    note_sign: list[dict[str, Any]],
) -> None:
    overall = next(row for row in descriptive if row["scope"] == "Overall")
    core_counts = Counter()
    for row in core:
        core_counts["A"] += row["harness_preferences"]
        core_counts["B"] += row["baseline_preferences"]
        core_counts["TIE"] += row["ties"]
    core_directional = core_counts["A"] + core_counts["B"]
    lines = [
        "# Physician-preference analysis after excluding regional/overall metastasis",
        "",
        f"Analysis version: `{ANALYSIS_VERSION}`",
        "",
        f"Excluded field: `{EXCLUDED_FIELD}` ({EXCLUDED_FIELD_LABEL}).",
        f"Retained field: `{RETAINED_DISTANT_FIELD}` ({RETAINED_DISTANT_FIELD_LABEL}).",
        "",
        "## Audit scope",
        "",
        f"The analysis started from {validation['original_judgments']:,} judgments in the preserved four-physician exports. It removed {validation['excluded_judgments']} judgments for the regional/overall-metastasis question, including 80 breast cancer and 80 PDAC judgments. The filtered dataset contains {validation['filtered_judgments']:,} judgments. The separate distant-metastasis question retains all {validation['retained_distant_metastasis_judgments']} judgments.",
        "",
        "## Primary results",
        "",
        f"The filtered distribution is {overall['harness_preferences']} harness preferences, {overall['baseline_preferences']} baseline preferences, and {overall['ties']} ties across {overall['total_judgments']:,} judgments. There are {overall['directional_judgments']} directional judgments, of which {overall['crude_directional_probability']:.2%} favor the harness (note-cluster robust 95% CI {overall['crude_directional_ci_low']:.2%}-{overall['crude_directional_ci_high']:.2%}). The tie-inclusive net preference margin is {overall['net_preference_margin'] * 100:+.2f} percentage points (95% CI {overall['net_margin_ci_low'] * 100:+.2f} to {overall['net_margin_ci_high'] * 100:+.2f}).",
        "",
        "| Scope | Directional n | Harness | Baseline | Adjusted probability (95% CI) | Adjusted OR (95% CI) | P value |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in adjusted:
        lines.append(
            f"| {row.scope} | {row.directional_judgments} | {row.harness_preferences} | {row.baseline_preferences} | {row.adjusted_probability:.2%} ({row.probability_ci_low:.2%}-{row.probability_ci_high:.2%}) | {row.odds_ratio:.3f} ({row.ci_low:.3f}-{row.ci_high:.3f}) | {row.p_value:.3g} |"
        )
    lines.extend(
        [
            "",
            "## Sensitivity results",
            "",
            f"All four leave-one-physician-out models converged. Adjusted probabilities range from {min(row.adjusted_probability for row in loo):.2%} to {max(row.adjusted_probability for row in loo):.2%}.",
            "",
            f"The six retained core fields contain {sum(core_counts.values())} judgments and {core_directional} directional judgments. The harness accounts for {core_counts['A'] / core_directional:.1%} of directional core-field judgments.",
            "",
            f"Pairwise exact agreement ranges from {min(row['exact_agreement'] for row in agreement):.1%} to {max(row['exact_agreement'] for row in agreement):.1%}. Cohen's kappa ranges from {min(row['cohen_kappa'] for row in agreement):.3f} to {max(row['cohen_kappa'] for row in agreement):.3f}.",
            "",
            "Complete physician, cancer, field, agreement, note-level, and impact results are stored in the CSV files in this directory.",
            "",
            "## Boundary",
            "",
            "These are physician-preference estimates after the specified field exclusion. They are not estimates of absolute extraction accuracy. The separate staged technical ablation does not use the physician-rating field rows and is unchanged.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_word_inventory_markdown(path: Path, rows: list[dict[str, str]]) -> None:
    lines = [
        "# Word replacement inventory",
        "",
        "Baseline Word: `/Users/yizhoucc/Downloads/20261223_JAMA_manuscript(1).docx`",
        "",
        "This inventory identifies affected locations only. The Word file and figures were not modified.",
        "",
        "| Word location | Item | Old value | New value | Required action |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        escaped = {
            key: value.replace("|", "\\|").replace("\n", " ")
            for key, value in row.items()
        }
        lines.append(
            f"| {escaped['word_location']} | {escaped['item']} | {escaped['old_value']} | {escaped['new_value']} | {escaped['action']} |"
        )
    lines.extend(
        [
            "",
            "The Introduction and technical ablation values do not require numerical changes from this exclusion. Any narrative mention of a regional-node rule may remain if it describes harness development rather than the excluded evaluation endpoint.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def assert_output_invariants(
    filtered: pd.DataFrame,
    descriptive: list[dict[str, Any]],
    adjusted: list[base.GeeResult],
    physician: list[dict[str, Any]],
    physician_by_cancer: list[dict[str, Any]],
    loo: list[base.LeaveOnePhysicianOutResult],
    core: list[dict[str, Any]],
    agreement: list[dict[str, Any]],
    note_sign: list[dict[str, Any]],
) -> None:
    overall = next(row for row in descriptive if row["scope"] == "Overall")
    if overall["total_judgments"] != 2000:
        raise AssertionError("Filtered overall total is not 2,000.")
    if overall["harness_preferences"] + overall["baseline_preferences"] + overall["ties"] != 2000:
        raise AssertionError("Overall score categories do not sum to 2,000.")
    if overall["directional_judgments"] != overall["harness_preferences"] + overall["baseline_preferences"]:
        raise AssertionError("Overall directional count does not reconcile.")
    if sum(row["total_judgments"] for row in physician) != 2000:
        raise AssertionError("Physician totals do not sum to 2,000.")
    if sum(row["total_judgments"] for row in physician_by_cancer) != 2000:
        raise AssertionError("Physician-by-cancer totals do not sum to 2,000.")
    if len(adjusted) != 3 or any(row.clusters not in {20, 40} for row in adjusted):
        raise AssertionError("Primary adjusted models are incomplete.")
    if len(loo) != 4 or not all(row.converged for row in loo):
        raise AssertionError("LOO analysis is incomplete or failed to converge.")
    if len(core) != 6 or any(row["field"] == EXCLUDED_FIELD for row in core):
        raise AssertionError("Filtered core-field model does not contain six retained fields.")
    if len(agreement) != 12:
        raise AssertionError("Pairwise agreement analysis is incomplete.")
    if {row["shared_judgments"] for row in agreement if row["cancer"] == "Breast cancer"} != {260}:
        raise AssertionError("Breast agreement overlap should be 260 judgments per pair.")
    if {row["shared_judgments"] for row in agreement if row["cancer"] == "PDAC"} != {240}:
        raise AssertionError("PDAC agreement overlap should be 240 judgments per pair.")
    if len(note_sign) != 11:
        raise AssertionError("Note-level sign-test analysis is incomplete.")
    if filtered["cluster"].nunique() != 40:
        raise AssertionError("Expected 40 note clusters after filtering.")


def run_analysis(
    output_dir: Path,
    word_baseline: Path,
    exclude_field: str = EXCLUDED_FIELD,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance_rows = raw_file_provenance()
    original = base.read_ratings()
    filtered = original[original["field"] != exclude_field].copy()
    validation = validate_source_and_exclusion(original, filtered, exclude_field)
    word_provenance = word_locator_checks(word_baseline)

    descriptive = descriptive_by_scope(filtered)
    adjusted = adjusted_results(filtered)
    physician = group_descriptive_rows(filtered, ["evaluator"])
    physician_by_cancer = group_descriptive_rows(filtered, ["evaluator", "cancer"])
    loo = base.leave_one_physician_out_results(filtered)
    new_core_labels = {
        field: label
        for field, label in base.CORE_FIELD_LABELS.items()
        if field != exclude_field
    }
    old_core = core_field_gee_results(original, dict(base.CORE_FIELD_LABELS))
    core = core_field_gee_results(filtered, new_core_labels)
    fields = field_summary(filtered)
    old_agreement = pairwise_agreement_rows(original)
    agreement = pairwise_agreement_rows(filtered)
    old_sign = note_sign_rows(original)
    note_sign = note_sign_rows(filtered)
    note_margins = note_margin_rows(filtered)
    note_margin_impacts = note_margin_impact_rows(original, filtered)
    old_adjusted = adjusted_results(original)
    old_loo = base.leave_one_physician_out_results(original)
    impacts = impact_rows(
        original, filtered, dict(base.CORE_FIELD_LABELS), new_core_labels
    )
    word_inventory = word_inventory_rows(
        original,
        filtered,
        old_adjusted,
        adjusted,
        old_loo,
        loo,
        old_agreement,
        agreement,
        old_sign,
        note_sign,
        old_core,
        core,
    )

    assert_output_invariants(
        filtered,
        descriptive,
        adjusted,
        physician,
        physician_by_cancer,
        loo,
        core,
        agreement,
        note_sign,
    )
    write_filtered_ratings(output_dir / "filtered_ratings.csv", filtered)
    write_csv(
        output_dir / "raw_file_provenance.csv",
        provenance_rows,
        ["evaluator", "file", "sha256", "matches_manifest"],
    )
    write_csv(
        output_dir / "descriptive_summary.csv",
        descriptive,
        list(descriptive[0]),
    )
    write_csv(
        output_dir / "adjusted_gee_results.csv",
        [asdict(row) for row in adjusted],
        list(base.GeeResult.__annotations__),
    )
    write_csv(
        output_dir / "physician_summary.csv", physician, list(physician[0])
    )
    write_csv(
        output_dir / "physician_by_cancer_summary.csv",
        physician_by_cancer,
        list(physician_by_cancer[0]),
    )
    write_csv(
        output_dir / "leave_one_physician_out_gee.csv",
        [asdict(row) for row in loo],
        list(base.LeaveOnePhysicianOutResult.__annotations__),
    )
    write_csv(
        output_dir / "core_field_adjusted_gee.csv", core, list(core[0])
    )
    write_csv(output_dir / "field_summary.csv", fields, list(fields[0]))
    write_csv(
        output_dir / "interrater_agreement.csv", agreement, list(agreement[0])
    )
    write_csv(
        output_dir / "note_level_sign_tests.csv", note_sign, list(note_sign[0])
    )
    write_csv(
        output_dir / "note_level_margins.csv", note_margins, list(note_margins[0])
    )
    write_csv(
        output_dir / "note_level_margin_impact.csv",
        note_margin_impacts,
        list(note_margin_impacts[0]),
    )
    write_csv(
        output_dir / "impact_inventory.csv",
        impacts,
        ["category", "analysis_unit", "metric", "old_value", "new_value", "status"],
    )
    write_csv(
        output_dir / "word_replacement_inventory.csv",
        word_inventory,
        ["word_location", "item", "old_value", "new_value", "action"],
    )
    write_analysis_summary(
        output_dir / "ANALYSIS.md",
        validation,
        adjusted,
        descriptive,
        loo,
        core,
        agreement,
        note_sign,
    )
    write_word_inventory_markdown(
        output_dir / "WORD_REPLACEMENT_INVENTORY.md", word_inventory
    )

    ablation_source = (
        ROOT
        / "results/staged_ablation_annotated_20261001_093433/JUDGE_CODEX_DECODED_ANALYSIS.md"
    )
    provenance = {
        "analysis_version": ANALYSIS_VERSION,
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "exclude_field": exclude_field,
        "exclude_field_label": EXCLUDED_FIELD_LABEL,
        "retained_field": RETAINED_DISTANT_FIELD,
        "retained_field_label": RETAINED_DISTANT_FIELD_LABEL,
        "validation": validation,
        "raw_files": provenance_rows,
        "word_baseline": word_provenance,
        "ablation": {
            "affected": False,
            "reason": "The staged technical ablation uses separate generated-output judgments and does not read physician field ratings.",
            "source": str(ablation_source.relative_to(ROOT)),
            "source_sha256": sha256_file(ablation_source),
        },
        "generated_files": sorted(
            path.name
            for path in output_dir.iterdir()
            if path.is_file() and path.name != "analysis_provenance.json"
        ),
    }
    (output_dir / "analysis_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return provenance


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exclude-field",
        required=True,
        choices=[EXCLUDED_FIELD],
        help="Canonical rating field to exclude. This analysis version permits only 'metastasis'.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Versioned output directory."
    )
    parser.add_argument(
        "--word-baseline",
        type=Path,
        default=DEFAULT_WORD_BASELINE,
        help="Read-only Word baseline used to verify replacement locators.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    provenance = run_analysis(
        args.output_dir.resolve(),
        args.word_baseline.resolve(),
        args.exclude_field,
    )
    print(
        f"Wrote {len(provenance['generated_files']) + 1} versioned analysis files to "
        f"{args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
