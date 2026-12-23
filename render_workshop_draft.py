#!/usr/bin/env python3
"""Build the English-only physician-authored manuscript HTML (version 2.0).

The canonical Word extraction is the sole prose source. Technical tables,
figures, captions, navigation, and supplementary analyses are inserted around
the physician blocks and are explicitly marked with data-origin attributes.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import importlib.util
import json
import re
import struct
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_DOCX = ROOT / "manuscript/doctor_drafts/202601102_Manuscript_JAMA.docx"
CANONICAL_JSON = ROOT / "manuscript/doctor_drafts/202601102_Manuscript_JAMA.canonical.json"
EXTRACTOR = ROOT / "manuscript/doctor_drafts/extract_physician_source.py"
SOURCE_MD = ROOT / "WORKSHOP_PAPER_DRAFT.md"
OUTPUT_HTML = ROOT / "WORKSHOP_PAPER_DRAFT.html"
PRESERVATION_LEDGER = ROOT / "manuscript/prose_preservation_v2_0.md"
RATINGS_DIR = ROOT / "results/extraction_comparison/clinician_ratings"
FIGURE_DIR = RATINGS_DIR / "draft_figures"
EXPECTED_DOCX_SHA256 = "780e6238f003f97a375b63fdd5d020108a4ef50c1e80f4f0f1b70209fbf1ab39"
EXPECTED_VISIBLE_BLOCK_SHA256 = "dce2b66eed41af3769574b1a7750986abea9247e36f54e731537dbe0806cdcc5"
REVIEW_BASELINE_PATH = ROOT / "manuscript/review_baselines/v1.3_visible_blocks.json"
REVIEW_BASELINE_VERSION = "v1.3"
EXPECTED_REVIEW_BASELINE_COMMIT = "de4fff87eae0dc00f4c4eb65ec2274a3c7108cd8"
EXPECTED_REVIEW_BASELINE_HTML_SHA256 = "db7b8fb330cce451383bc9741e616aa17f6bc87d5b3da3afdf39a309d6ecbb47"

MAIN_FIGURES = {
    "1": FIGURE_DIR / "figure1_development_pathway_rough.svg",
    "2": FIGURE_DIR / "figure2_evaluator_distribution_rough.svg",
    "3": FIGURE_DIR / "figure3_interrater_matrix_rough.svg",
    "4": FIGURE_DIR / "figure4_effect_profile.svg",
}
SUPPLEMENTARY_FIGURES = {
    "S1": FIGURE_DIR / "supplementary_figure_s1_note_margins.svg",
    "S2": FIGURE_DIR / "supplementary_figure_s2_staged_ablation.svg",
}
PRINT_FIGURES = {
    "1": FIGURE_DIR / "figure1_development_pathway_print.png",
    "2": FIGURE_DIR / "figure2_evaluator_distribution_print.png",
    "3": FIGURE_DIR / "figure3_interrater_matrix_print.png",
    "4": FIGURE_DIR / "figure4_effect_profile_print.png",
    "S1": FIGURE_DIR / "supplementary_figure_s1_note_margins_print.png",
    "S2": FIGURE_DIR / "supplementary_figure_s2_staged_ablation_print.png",
}
PRINT_FIGURE_DIMENSIONS = {
    "1": (2250, 1650), "2": (2250, 1780), "3": (2250, 1140),
    "4": (2250, 727), "S1": (2250, 540), "S2": (2250, 959),
}
EXPECTED_FIGURE_SHA256 = {
    "figure1_development_pathway_rough.svg": "9155ce9746dd65699d6f093a5fb65facf0a33ea2e0b84c612d4c33f2c19001c8",
    "figure2_evaluator_distribution_rough.svg": "5f8f2dcbae8f0af4779325222dac32e587149863599364823961fbb031d87f72",
    "figure3_interrater_matrix_rough.svg": "bf1cf3ce3774714815b034d3237d9302d8a10c82a48dfcda96f0188cfd6e9acd",
    "figure4_effect_profile.svg": "c4b5ac5e3c0925d734702195f91ef1ea2a70feb8ccd0d54fccc6c8e28db6b61d",
    "supplementary_figure_s1_note_margins.svg": "208c2c1aa1425339e85b84e6e5821526230e4f75d3219f1be5f8479402b1ab63",
    "supplementary_figure_s2_staged_ablation.svg": "06ee8cc429fa5f65c8f0a924700ed5e199ceb63b231050e2c97777c287a0b018",
    "figure1_development_pathway_print.png": "5d8ec15eb17b48509bc5e47354c95f10da39b98cafe7862f9e99851d4fd89b29",
    "figure2_evaluator_distribution_print.png": "fa6bc27472b490c67ac9dc1afe35bb420e98d4cc7dc39eaf639266141f3b6374",
    "figure3_interrater_matrix_print.png": "c2961cdf8d1c5ba93c4c08b495b791d2d27794bf6f7ada2f63f59a8e45c0f18d",
    "figure4_effect_profile_print.png": "a0edf106dffc1c40e85f33ab791f6d3a28c2203571bfe1e43b98d99898dbbad7",
    "supplementary_figure_s1_note_margins_print.png": "1a0bb7c2ee3b36d92f0e3a52b530ead7e6304b7d8bd3295c6fccf6d21f87a10e",
    "supplementary_figure_s2_staged_ablation_print.png": "eff28a2eee8ffab41a78b278ba620f28af059d1a5c0845d091ed051521b17e61",
}

SECTION_HEADINGS = {
    "P002": ("introduction", "Introduction"),
    "P014": ("methods", "Methods"),
    "P073": ("results", "Results"),
    "P102": ("discussion", "Discussion"),
}
SUBHEADINGS = {
    "Study Design",
    "Dataset",
    "Baseline model and model development",
    "Inference Harness",
    "Breast cancer development with physician review",
    "PDAC adaptation with feedback from language models",
    "Clinical evaluation data collection and scoring rubric",
    "Ablation study",
    "Statistical analysis",
    "Sensitivity and physician agreement",
    "Performance across Clinical Extraction Fields",
    "Technical ablation",
}
HIDDEN_SOURCE_BLOCKS = {"P038", "P058", "P075", "P076", "P080", "P082", "P086", "P092", "P096"}
OUTSTANDING_COMMENT_IDS: set[str] = set()
RESOLVED_COMMENT_LITERATURE_MAP = {
    "0": 21, "1": 3, "2": 22, "3": 22, "7": 2,
    "8": 27, "9": 28, "10": 29, "11": 30,
}
COMMENT_RESOLUTION_REGISTRY: dict[str, dict[str, object]] = {
    comment_id: {"status": "resolved", "literature_entry": literature_entry}
    for comment_id, literature_entry in RESOLVED_COMMENT_LITERATURE_MAP.items()
}
REVISED_HEADINGS: dict[str, str] = {}

REVISED_PARAGRAPHS = {
    "P004": "Large language models (LLMs) are increasingly used for clinical documentation, patient communication, and administrative tasks. Many of these applications depend on identifying relevant information in electronic health record (EHR) notes before those facts can be summarized, analyzed, or used in another task. Reliable extraction from those notes is therefore an important step for many uses of LLMs in oncology care and research. This study focuses on that extraction task.",
    "P006": "It is estimated that about 80% of healthcare data are unstructured ([[cite:kong]]), with a large proportion of clinically relevant information encoded in free-text narratives ([[cite:wiest]]). Oncology notes are particularly challenging because a patient can have a complex medical history that contains multiple diagnoses, prior and future treatments, and changes in disease status. Key information may be distributed across different sections, expressed with uncertainty, linked through complex timelines, or even documented incorrectly. As commonly seen in real-world practice, laboratory, imaging, and genomic results copied from earlier notes lengthen notes and further complicate the extraction task. A study of outpatient documentation across a decade found that notes became longer and more redundant, with much of the increase attributable to templates or copied and pasted text ([[cite:rule]]). LLMs must therefore not only identify the relevant information, but also determine its relationship to the patient’s current diseases.",
    "P008": "LLMs can extract information from clinical notes, but their outputs can vary. They may omit details, confuse past findings with current findings, or add information that is not supported by the original note ([[cite:sushil]]; [[cite:huang]]). Reviewing every extracted field may be impractical in routine use, which motivated the verification steps in this workflow. In the CORAL benchmark, commercial models outperformed the open model evaluated in that study ([[cite:sushil]]). Sending protected health information (PHI) to externally hosted services raises privacy and governance concerns ([[cite:wiest]]). Local deployment can keep PHI within the institution, but it does not by itself ensure accurate extraction. A useful clinical workflow must therefore improve reliability without depending on external processing or case by case manual review.",
    "P010": "How an LLM is used may be as important as the model itself. Additional training can adapt model weights to a clinical task. When the weights are unchanged, prompt design, task decomposition, verification, and clinical rules can organize the extraction process. Huang et al. iteratively refined prompts on expert curated lung pathology data and later applied the same prompt engineering strategy to osteosarcoma reports. Hein et al. used a human in the loop process to refine prompts, output schemas, and an error ontology, then applied the resulting templates to breast and prostate pathology reports ([[cite:huang]]; [[cite:hein]]). These studies focused on pathology reports and prompt or schema refinement. It remains unclear whether a broader multistep workflow developed from physician feedback can be used to improve note extraction.",
    "P012": "To address this gap, we built a locally deployable inference harness around a frozen LLM for extracting information from real-world unstructured oncology notes. The harness divides extraction into smaller tasks and applies checks and clinical rules without changing the model weights. We developed the breast cancer harness with physician input. We then adapted it to pancreatic ductal adenocarcinoma (PDAC) notes using LLM-assisted review and regression tests without physician review of the PDAC development outputs. Four physicians compared the final harness with a one prompt baseline that used the same model. Our results showed that the output from the harness was favored over that from a single-prompt baseline.",
    "P017": "The study comprised two development stages followed by an independent physician evaluation. In Stage 1, a physician and an investigator developed the breast cancer inference harness through review of selected outputs. In Stage 2, the investigator adapted the harness to pancreatic ductal adenocarcinoma (PDAC) using LLM review and regression tests, without physician review of the PDAC development outputs (Figure 1A-C). Four physicians then compared the final systems on an untouched holdout set.",
    "P021": "We separately conducted an ablation study of four cumulative harness configurations using an OpenAI LLM judge (Figure 1D; Table 2).",
    "P024": "We used CORAL, a PhysioNet dataset of deidentified medical oncology notes obtained from the University of California, San Francisco ([[cite:sushil]]; [[cite:coral_dataset]]). The development process used 100 unannotated breast cancer notes and 100 unannotated pancreatic cancer notes. A separate untouched holdout set of 40 notes annotated by experts consisted of 20 breast cancer notes and 20 PDAC notes. The holdout note texts were not used for development. The annotations were not provided to the model or used during development, and they were not used to calculate the primary endpoint based on physician preference. They were not shown to the physicians in the evaluation interface.",
    "P027": "We used Qwen2.5-32B-Instruct ([[cite:qwen]]) with AWQ quantization, served locally through vLLM. The baseline used the complete note and all extraction questions in one prompt and requested the full target schema in one response. Each note was processed in one chat completion request. This describes the application-level request and does not make a claim about internal server execution or forward passes. In the physician review, the baseline and harness used the same field definitions and output contract.",
    "P063": "For the physician evaluation, interrater agreement was assessed pairwise using exact agreement and Cohen’s κ for each physician pair. Results from the 8 completed physician-by-cancer evaluations were summarized separately. Pooled counts were reported descriptively and were not treated as independent field-level observations.",
    "P067": "The primary outcome was the adjusted probability of harness preference among directional judgments. Predicted probabilities were standardized over the observed covariate distribution, and 95% confidence intervals (CIs) were calculated using the delta method on the logit scale. Adjusted odds ratios (ORs) were reported as secondary measures.",
    "P077": "For breast cancer notes, all four physicians independently favored the harness on the breast cancer set. Their pooled breast result was 363 harness preferences, 80 baseline preferences, and 677 ties. The first physician's result by note was 18 harness wins, one baseline win, and one tie. The second and third physicians each recorded a harness win in all 20 notes. The fourth recorded 16 harness wins, two baseline wins, and two ties. When the four breast evaluations were combined within each note, all 20 notes had a positive difference between harness and baseline preferences (Supplementary Figure S1).",
    "P097": "We also analyzed physician preferences for each individual note to determine whether the overall advantage was consistent across cases. After combining physician ratings for each note, the harness was preferred in all 20 breast cancer notes and 19 of 20 pancreatic cancer notes. The overall ratings also favored the harness in each physician-by-cancer group. These findings were consistent with the primary analysis and suggest that the observed advantage was not driven by a small number of clinical notes (Supplementary Figure S1).",
    "P074": "All four physicians evaluated both cancer types. Across 2,160 required judgments for each note and field, the harness was preferred 699 times, 1,290 comparisons were ties, and the baseline was preferred 171 times. See Table 3, Table 4, and Figure 2. These correspond to 32.36%, 59.72%, and 7.92% of all judgments. Among the 870 directional judgments, the crude harness share was 80.34% (note cluster robust 95% CI 76.14% to 83.96%). The unadjusted harness share among directional judgments ranged from 65.5% to 90.8% across the eight physician-by-cancer groups (Figure 2B).",
    "P094": "We examined physician preferences across the seven prespecified clinical extraction fields. In all the 1,040 evaluations, physicians preferred the harness in 418 comparisons (40.2%), the baseline in 77 (7.4%), and 545 (52.4%) were ties. When ties were excluded, 84.4% favored the harness. The harness was preferred more often than the baseline across all 7 fields, with the largest difference seen in identifying active anticancer medications (132 vs 3). Differences were smaller for distant metastasis and breast cancer type and receptor status, where ties were more common (Figure 4). The adjusted point estimate exceeded 50% for each field; the 95% CI for breast cancer type and receptor status included 50% (62.4%; 95% CI, 38.6% to 81.5%) (Figure 4C).",
    "P099": "A separate technical ablation comprised 120 adjacent comparisons across the same 40 notes. A single nonphysician LLM judge, blinded to configuration identity, evaluated the comparisons. The four configurations are defined in Table 2. The A to B comparison yielded 17 preferences for each configuration and 6 ties (P = 1.000). The B to C comparison yielded 24 preferences for verified extraction and 2 for decomposed extraction, with 14 ties (P = 1.05 × 10⁻⁵). The C to D comparison yielded 19 preferences for verified extraction and 16 for the full harness, with 5 ties (P = .736). The three unadjusted two sided exact sign tests excluded ties. See Supplementary Figure S2 for the full roadmap.",
    "P104": "In this study, the inference harness was preferred over a one prompt baseline using the same underlying LLM. This advantage was observed in both breast and pancreatic cancer and remained consistent in sensitivity analyses. These findings suggest that a structured inference harness can improve the clinical quality of extracted information without additional model training. The note level results also indicate that the observed preference was not driven by a small number of clinical notes.",
    "P106": "Structured extraction can convert long, complex, free-text notes into a compact set of fields that can be checked, searched, and reused downstream. In oncology, this is useful as clinical notes can be complex and contain multiple diagnoses, prior and future treatments, and changes in disease status. Prior studies have demonstrated the potential of LLMs for extracting structured information from clinical notes. However, the CORAL study showed that advanced, commercialized models could have omissions or could generate unsupported findings ([[cite:sushil]]). [[cite:huang_named]] demonstrated that iterative prompt engineering with ChatGPT using an API could improve extraction of free-text pathology notes. Similarly, [[cite:hein_named]] showed that iterative refinement guided by physicians and systematic error analysis could improve structured extraction and could be adapted to other cancer types.",
    "P108": "Our study built on these studies by using physician feedback to identify recurring errors and develop clinical rules during breast cancer note development. Rather than producing a large, supervised training set, we used the feedback to develop prompts for each field, verification steps, and clinical rules. This approach incorporated physician knowledge into the inference harness for reuse in subsequent extraction tasks. Instead of asking physicians to perform iterative evaluation, we used ChatGPT to organize the established criteria from breast cancer development, and used Qwen2.5-32B as a judge. Prior studies have examined LLM-as-a-judge evaluation in clinical generative AI, with agreement varying by rubric and setting ([[cite:gershon]]; [[cite:williams]]). The final harness was preferred over the baseline by independent physicians in pancreatic cancer. This finding suggests that criteria established through physician feedback may be transferable to other cancer types and may reduce the need for repeated physician review during development.",
    "P110": "One recurring challenge we identified was the interpretation of temporal relationships in oncology notes, as reported by prior studies ([[cite:kruse]]; [[cite:kougia]]). Although the LLM could identify treatment responses documented in the clinical history, it sometimes failed to associate them with the correct disease status. For example, a response to a previous treatment could be incorrectly attributed to the current regimen. This was particularly important for patients who had received multiple lines of therapy, where each treatment response must be associated with treatment history. To reduce this risk, we first revised the prompt to instruct the model to distinguish evidence recorded before and after a regimen change. Beyond the prompt, the response extraction step used the complete note together with structured context on current medications and recent treatment changes. The extracted response then underwent semantic and source support checks. These temporal controls were embedded across the prompt, structured context, and downstream checks, which made their independent contribution difficult to isolate. The physician ratings therefore support the complete workflow but do not determine how much of the observed preference came from the temporal controls alone.",
    "P112": "Our ablation analysis suggested that verification was an important component of the inference harness (Supplementary Figure S2). Adding decomposed extraction alone did not produce an overall improvement while adding layers of verification gates resulted in significantly more favorable evaluations. Additionally, we found that the clinical rules developed from breast cancer did not provide further improvement for pancreatic cancer. This suggests that restrictive rules that performed well in one cancer type may not improve performance in another. More restrictive rules may introduce tradeoffs, especially when the terminology or treatment differs between cancer types. For example, some rules developed for breast cancer were specific to estrogen receptor (ER), progesterone receptor (PR), and HER2 status, which are used to classify breast cancer subtypes but are not applicable to PDAC.",
    "P114": "This study has several limitations. First, our primary outcome was physician preference rather than absolute extraction accuracy. A tie could indicate that both systems produced acceptable outputs or that both contained errors. Although physician ratings consistently favored the harness, the evaluation included only four physicians and 40 clinical notes from two cancer types within a dataset from a single source. It is worth noting that these notes were real clinical notes rather than synthetic cases or narratives generated by models. They contain repeated information copied from earlier notes, uncertain findings, treatment plans, or even typographical errors that make the extraction task challenging. Nevertheless, further studies are needed to investigate whether the results can be generalized to other cancer types or language models. The observed preference consistently favored the complete harness output as presented in both cancer types and sensitivity analyses. The current design cannot separate the effects of extraction quality, the surrounding workflow, source attribution, and display position. Second, the exploratory ablation was evaluated by a single LLM judge that was not a physician and compared cumulative stages rather than individual components. Therefore, it could not determine the independent contribution of each verification step or clinical rule. Future studies should follow reporting guidance for model and evaluation procedures ([[cite:tripod]]), use structured approaches to human evaluation ([[cite:quest]]), and evaluate extraction accuracy against expert reference standards ([[cite:valid]]). Larger and more diverse clinical datasets are also needed to assess whether the harness generalizes across open-weight models.",
}


@dataclass(frozen=True)
class SectionOverlay:
    category: str
    old: str
    new: str
    count: int = 1


SECTION_OVERLAY_CATEGORIES = {
    "terminology", "hyphen-only", "number-format", "cross-reference", "citation",
    "user-approved-temporal-controls", "user-approved-results",
}
RESULTS_DISCUSSION_OVERLAYS: dict[str, tuple[SectionOverlay, ...]] = {
    "P085": (
        SectionOverlay(
            "user-approved-results",
            "All 4 physicians evaluated both cancer types and completed 2160 comparisons.",
            "All four physicians evaluated both cancer types.",
        ),
        SectionOverlay("terminology", "required note-field judgments", "required judgments for each note and field"),
        SectionOverlay("cross-reference", ", see Table1.", ". See Table 3, Table 4, and Figure 2."),
        SectionOverlay("hyphen-only", "note-cluster robust 95% CI", "note cluster robust 95% CI"),
    ),
    "P086": (
        SectionOverlay("terminology", "breast-cancer", "breast cancer"),
        SectionOverlay("terminology", "first physician's per-note result", "first physician's result by note"),
        SectionOverlay("terminology", "harness-minus-baseline margin", "difference between harness and baseline preferences"),
        SectionOverlay("cross-reference", "(Figure 2).", "(Supplementary Figure S1)."),
    ),
    "P092": (
        SectionOverlay("terminology", "breast-cancer", "breast cancer"),
        SectionOverlay("terminology", "pancreatic-cancer", "pancreatic cancer"),
        SectionOverlay("number-format", "83.62)", "83.62%)"),
        SectionOverlay("number-format", "p<0.05", "p < 0.05", 2),
        SectionOverlay("number-format", "p <0.05", "p < 0.05"),
        SectionOverlay("cross-reference", ", see Table 3.", ". See Table 5."),
    ),
    "P095": (
        SectionOverlay(
            "user-approved-results",
            "Results remained consistent when each physician was excluded individually.",
            "When each physician was excluded individually, adjusted probabilities of harness preference ranged from 77.08% to 83.53% (Supplementary Table S3).",
        ),
    ),
    "P096": (
        SectionOverlay(
            "user-approved-results",
            "Performance across Clinical Extraction Fields",
            "Performance across clinical extraction fields",
        ),
    ),
    "P097": (
        SectionOverlay(
            "user-approved-results",
            "Next, we analyzed which questions have the most influence on the results.",
            "We examined physician preferences across the seven prespecified clinical extraction fields.",
        ),
        SectionOverlay("cross-reference", "(Figure 3).", "(Figure 4)."),
    ),
    "P109": (
        SectionOverlay("terminology", "single-prompt", "one prompt"),
        SectionOverlay(
            "user-approved-results",
            "These findings suggest that a structured inference harness can improve the clinical quality of extracted information without additional model training.",
            "These findings suggest that a structured inference harness can improve the clinical quality of extracted information without additional model training. The note level results also indicate that the observed preference was not driven by a small number of clinical notes.",
        ),
    ),
    "P111": (
        SectionOverlay("terminology", "free-text", "free text", 2),
        SectionOverlay("citation", "unsupported findings.", "unsupported findings ([[cite:sushil]])."),
        SectionOverlay("citation", "Huang et al demonstrated", "[[cite:huang_named]] demonstrated"),
        SectionOverlay("citation", "Hein et al. showed", "[[cite:hein_named]] showed"),
    ),
    "P113": (
        SectionOverlay("terminology", "develop field-specific prompts", "develop prompts for each field"),
        SectionOverlay("terminology", "clinician knowledge", "physician knowledge"),
        SectionOverlay("terminology", "LLM-as-judge", "LLM as a judge"),
        SectionOverlay("terminology", "text-comparison", "text comparison"),
        SectionOverlay(
            "citation",
            "rubrics such as faithfulness and completeness.",
            "rubrics such as faithfulness and completeness ([[cite:gershon]]; [[cite:williams]]).",
        ),
        SectionOverlay("terminology", "independent physician evaluators", "independent physicians"),
    ),
    "P115": (
        SectionOverlay(
            "citation",
            "as reported by prior studies.",
            "as reported by prior studies ([[cite:kruse]]; [[cite:kougia]]).",
        ),
        SectionOverlay("terminology", "physician evaluators", "physicians"),
        SectionOverlay(
            "user-approved-temporal-controls",
            "We addressed this issue by incorporating treatment history and temporal context into the extraction process and adding verification steps to align treatment responses with the appropriate regimen.",
            "To reduce this risk, we first revised the prompt to instruct the model to distinguish evidence recorded before and after a regimen change. Beyond the prompt, the response extraction step used the complete note together with structured context on current medications and recent treatment changes. The extracted response then underwent semantic and source support checks.",
        ),
        SectionOverlay(
            "user-approved-temporal-controls",
            "The physicians preferred the harness than the baseline, suggesting that temporal checks could help reduce these errors.",
            "These temporal controls were embedded across the prompt, structured context, and downstream checks, which made their independent contribution difficult to isolate. The physician ratings therefore support the complete workflow but do not determine how much of the observed preference came from the temporal controls alone.",
        ),
    ),
    "P117": (
        SectionOverlay("cross-reference", "(Supplementary Figure X).", "(Supplementary Figure S2)."),
        SectionOverlay("terminology", "trade-offs", "tradeoffs"),
    ),
}
# v2.0 takes its visible prose from the new physician Word source. The legacy
# v1.x overlay registry remains above only as historical code context and is
# deliberately disabled.
RESULTS_DISCUSSION_OVERLAYS = {}

POSITIONED_COMMENT_ANCHORS = {
    ("P117", "14"): "For example, some rules developed for breast cancer were specific to estrogen receptor (ER), progesterone receptor (PR), and HER2 status, which are used to classify breast cancer subtypes but are not applicable to PDAC.",
}
POSITIONED_COMMENT_ANCHORS = {}

F7_SECTION_BASELINE = {
    "introduction": {
        "markup_sha256": "482dc09b37bc4b893b8afee63958816c54f1d25a976a4db23636278ac8b68074",
        "text_sha256": "765a1c0e59c3c6b883d9b89df95fbb737758eddef30a470fc5b421b979119e78",
    },
    "methods": {
        "markup_sha256": "65c54db21c365bd475a834e33f51e8ace65332a81ed72e9912d8a7fa5be7b0af",
        "text_sha256": "628d07037caf487000bb27b068fccc0cbd398d1d9cae74422daba48635aa31a0",
    },
}
EXPECTED_V180_SECTION_LOCKS = {
    "introduction": {
        "markup_sha256": "e3bc110b6a12c7dec1e69a2dc17dfa666ad7fdfe8c5d90df8565fd766341561c",
        "text_sha256": F7_SECTION_BASELINE["introduction"]["text_sha256"],
    },
    "methods": {
        "markup_sha256": "4f8637414fafe5e1cf0188a7e549d979b09abe749137880aca54b669de49c218",
        "text_sha256": F7_SECTION_BASELINE["methods"]["text_sha256"],
    },
}
EXPECTED_V164_RESULTS_SHA256 = "5aceff6ac9b1f9a78abf8bc322c19556a32cc0ba722359b7656e987b226965b3"
EXPECTED_V164_RESULTS_NUMERIC_SHA256 = "2966552230c8eb68c13797418d36abf7abdd1e8269f753f5f49bf91a74aec5b4"
EXPECTED_F7_V164_SEMANTIC_RESULTS_NUMERIC_SHA256 = "c63c2e9083b71313e519062257189f27373673692ddce5d1bab0e4a3e743ddd5"
EXPECTED_V166_VISIBLE_BLOCK_TEXT_EXCLUDING_COMMENT_UI_SHA256 = "2f4621fc82992f179bf1b437ac6ede273f084d5c797993b4aa6d1669b6146f7f"
EXPECTED_V169_VISIBLE_BLOCK_TEXT_EXCLUDING_COMMENT_UI_P115_AND_P119_SHA256 = "c0125ea6e341601385d5a3470bcccc689e71ab5dff821ec9af530f72c3bf4683"
EXPECTED_V169_P115_TEXT_SHA256 = "3a22b7ee66b45a5d055465a30b166c77def06ed9777f5a87cec51f45df666bfa"
EXPECTED_V170_VISIBLE_MANUSCRIPT_TEXT_SHA256 = "37ecc23a891d779e6ef417c5cefe154f949b60e43a85cc68f2033e3d62d03ea2"
EXPECTED_V170_S2_CAPTION_SHA256 = "7067db040ddefe91dbb579edc6391528e9e87d02282cac5a47cde04530286e30"
EXPECTED_V180_VISIBLE_MANUSCRIPT_TEXT_SHA256 = "5644fe92777d233763e6c96a97ead22cbd890da13fc9153c7c12201a6a3c6b09"
EXPECTED_V180_RESULTS_SHA256 = "cec2aa88b4196bf2c361b3989d690080fc59c4281d479983f52452e9c55cfb12"
EXPECTED_V180_RESULTS_NUMERIC_SHA256 = "98d8ce9841980bdad3ea6a703797174301378b6b53998faea6b60db909fb969c"
EXPECTED_V180_SEMANTIC_RESULTS_NUMERIC_SHA256 = "2ec3cfac95007d68000c6fd584eb8cadc27d07db27f113f4d2aa443c7c1c9594"
EXPECTED_V180_RESULTS_DISPLAY_SHA256 = "a600fc71cf7cc90e98d05d8abc4c1fc1f3305ab124731cf140f6a7301b17d57d"
EXPECTED_V180_DISCUSSION_EXCLUDING_P109_SHA256 = "697fdf89480c77f30bbe17a8b290483d80896d09ccfb532fecd8740c133aa732"
EXPECTED_V180_SUPPLEMENT_SHA256 = "13492a199535133aacb87d878627d78653f454eac04c31c8c37de78f35bb7bf4"
EXPECTED_V180_P109_TEXT_SHA256 = "ef2a49bc6b7e82351ce18b84d7474fe1f537822b17aa3ee9996b05dafe7030f3"
EXPECTED_V181_VISIBLE_MANUSCRIPT_TEXT_SHA256 = "1233212fc75362d570651f4beee1c3d139d6533da95584c41dfd3d3139ecf2da"
EXPECTED_V181_P109_TEXT_SHA256 = "6713da1cfc322cc59d62e8e625c5321b0adc21ec0c2c19b778100ae5672cc0df"
EXPECTED_V200_MANUSCRIPT_BLOCK_TEXT_SHA256 = "91822e77d1c2987e94fa30bc7e234f4345447ca4241410d0ca5d73d7f3592ade"
EXPECTED_CANONICAL_SHA256 = "8b9a152d06791ca4e073ca42fa8641789229e287f7b2518b5d0661fa7f08cbf5"


def apply_results_discussion_overlay(block_id: str, canonical_text: str) -> str:
    revised = canonical_text
    for overlay in RESULTS_DISCUSSION_OVERLAYS.get(block_id, ()):
        if overlay.category not in SECTION_OVERLAY_CATEGORIES:
            raise AssertionError(f"Unknown section overlay category for {block_id}: {overlay.category}")
        if revised.count(overlay.old) != overlay.count:
            raise AssertionError(
                f"Section overlay source mismatch for {block_id}: {overlay.old!r} "
                f"expected {overlay.count}, found {revised.count(overlay.old)}"
            )
        revised = revised.replace(overlay.old, overlay.new, overlay.count)
    return revised

GRAMMAR_REVISED_IDS = {
    "P004", "P006", "P008", "P010", "P012", "P017", "P019", "P022", "P025", "P028", "P030", "P038",
    "P057", "P060", "P061", "P063", "P067", "P073", "P076", "P078", "P082",
}

# The visible page uses a small set of manually selected review focuses. The
# complete v1.3 comparison remains available in block metadata and hidden
# source audit text. Simple grammar, punctuation, and linking edits are not
# colored.
MANUAL_FOCUS_PHRASES = {
    "P004": ["focuses on that extraction task"],
    "P008": [
        "outputs can vary",
        "Reviewing every extracted field may be impractical in routine use",
        "In the CORAL benchmark, commercial models outperformed the open model evaluated in that study",
        "privacy and governance concerns",
        "Local deployment can keep PHI within the institution, but it does not by itself ensure accurate extraction",
    ],
    "P010": [
        "Additional training can adapt model weights",
        "prompt design, task decomposition, verification, and clinical rules",
        "no physician reviews the PDAC development outputs",
    ],
    "P012": [
        "To address this gap",
        "locally deployable inference harness",
        "without changing the model weights",
        "without physician review of the PDAC development outputs",
        "technical ablation",
    ],
    "P017": ["without physician review"],
    "P022": [
        "100 unannotated breast cancer notes and 100 unannotated pancreatic cancer notes",
        "separate untouched holdout set",
        "not provided to the model or used during development",
        "not used to calculate the primary endpoint based on physician preference",
    ],
    "P028": [
        "Separate prompts for each field",
        "skipped only the plan branch and continued extraction from the complete note",
        "leave a field empty when the note did not provide sufficient evidence",
    ],
    "P060": ["No physician reviewed pancreatic cancer outputs"],
    "P061": ["modifications specific to pancreatic cancer"],
    "P063": ["System identities"],
    "P073": ["judge model and settings"],
    "P085": [
        "four physicians evaluated both cancer types",
        "required judgments for each note and field",
    ],
    "P095": [
        "adjusted probabilities of harness preference ranged from 77.08% to 83.53%",
    ],
    "P097": [
        "across the seven prespecified clinical extraction fields",
    ],
    "P109": [
        "not driven by a small number of clinical notes",
    ],
    "P115": [
        "distinguish evidence recorded before and after a regimen change",
        "complete note together with structured context",
        "semantic and source support checks",
        "independent contribution difficult to isolate",
        "support the complete workflow",
        "temporal controls alone",
    ],
    "technical-ablation-results": [
        "120 adjacent comparisons across the same 40 notes",
        "single nonphysician LLM judge",
        "defined in Table 2",
        "17 preferences for each, 6 ties, and P = 1.000",
        "24 preferences for verified extraction, 2 for decomposed extraction, 14 ties, and P = 1.05 × 10⁻⁵",
        "19 preferences for verified extraction, 16 for the full inference harness, 5 ties, and P = .736",
        "unadjusted two sided exact sign tests",
    ],
}

FOCUS_REVIEW_METADATA: dict[tuple[str, str], tuple[str, str]] = {
    ("P085", "four physicians evaluated both cancer types"): (
        "light",
        "Original: “All 4 physicians evaluated both cancer types and completed 2160 comparisons.”",
    ),
    ("P085", "required judgments for each note and field"): (
        "light",
        "Original: “required note-field judgments”",
    ),
    ("P095", "adjusted probabilities of harness preference ranged from 77.08% to 83.53%"): (
        "medium",
        "Original: “Results remained consistent when each physician was excluded individually.”",
    ),
    ("P097", "across the seven prespecified clinical extraction fields"): (
        "light",
        "Original: “which questions have the most influence on the results”",
    ),
    ("P109", "not driven by a small number of clinical notes"): (
        "light",
        "Original P100: “These findings were consistent with the primary analysis and suggest that the observed advantage was not driven by a small number of clinical notes (Figure 4).”",
    ),
}
for _ablation_phrase in MANUAL_FOCUS_PHRASES["technical-ablation-results"]:
    _ablation_intensity = (
        "strong"
        if _ablation_phrase.startswith(("17 preferences", "24 preferences", "19 preferences"))
        else "medium"
    )
    FOCUS_REVIEW_METADATA[("technical-ablation-results", _ablation_phrase)] = (
        _ablation_intensity,
        "Added in v1.8.0",
    )

# Yellow revision marks belonged to the v1.x review cycle. v2.0 uses only the
# explicit author-review underlines defined below.
MANUAL_FOCUS_PHRASES = {}
FOCUS_REVIEW_METADATA = {}

SUBSTANTIVE_REVISED_IDS = {
    "P004", "P008", "P010", "P012", "P017", "P019", "P022", "P025", "P028", "P030", "P057", "P060",
    "P063", "P067", "P073",
}

INTRODUCTION_IDS = ("P004", "P006", "P008", "P010", "P012")
CONTENT_WORD_STOPLIST = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "here", "hers", "him",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "may", "might", "more", "most", "must",
    "no", "not", "of", "on", "one", "only", "or", "other", "our", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "will", "with", "would", "you", "your",
}

REVISED_TABLE_CELLS = {
    "T1R2C1": "Extraction with separate prompts for each field",
    "T1R3C1": "Context that accounts for dependencies",
    "T1R4C2": "The model returns medically related answers that do not address the target question",
    "T1R5C2": "The model infers a conclusion that is not supported by the note ",
    "T1R5C3": "Keep a lesion classified as suspected rather than label it as confirmed when a biopsy is pending",
    "T1R6C2": "Confusion among past, current, and future information.",
    "T1R6C3": "Remove a completed scan from the imaging plan",
    "T1R8C1": "Clinical rules across fields",
    "T2R1C2": "A one prompt baseline with one inference request per note.",
    "T2R2C2": "Decomposed extraction with separate prompts for each field, routing across fields, bounded Assessment and Plan retry, and the shared format and schema safeguards.",
    "T2R4C2": "Condition C plus deterministic inline processing and the complete POST hook layer used by the full inference harness.",
}
REVISED_TABLE_CELLS = {
    "T2R1C2": "A single-prompt baseline with one inference request per note.",
}

XREF_TARGETS = {
    "Table 1": "table-1",
    "Table 2": "table-2",
    "Table 3": "table-3",
    "Table 4": "table-4",
    "Table 5": "table-5",
    "Supplementary Table S1": "supplementary-table-s1",
    "Supplementary Table S2": "supplementary-table-s2",
    "Supplementary Table S3": "supplementary-table-s3",
    "Figure 1": "figure-1",
    "Figure 2": "figure-2",
    "Figure 3": "figure-3",
    "Figure 4": "figure-4",
    "Supplementary Figure S1": "figure-s1",
    "Supplementary Figure S2": "figure-s2",
}

AUTHOR_REVIEW_SPECS: dict[str, list[tuple[str, str, str, str]]] = {
    "P006": [
        ("author-review-12", "about 80% of healthcare data are unstructured", "Kong 支持的是 healthcare data 的约 80% 估计，不是更窄的 EHR clinical data 精确比例。", 'Original: "80% of clinical data in EHR exist in unstructured form." Revised: "about 80% of healthcare data are unstructured."'),
    ],
    "P008": [
        ("author-review-13a", "Reviewing every extracted field may be impractical in routine use, which motivated the verification steps in this workflow.", "原句把逐字段核查成本与人工抽取成本相比，现有研究没有提供这一成本比较。", 'Original: "checking every field in every output can approach the cost of manual extraction." Revised: "Reviewing every extracted field may be impractical in routine use, which motivated the verification steps in this workflow."'),
        ("author-review-13b", "In the CORAL benchmark, commercial models outperformed the open model evaluated in that study", "CORAL 支持该研究内部的模型比较，不支持笼统声称 commercial models 在临床抽取中普遍更好。", 'Original: "Commercial models perform better on some clinical extraction tasks." Revised: "In the CORAL benchmark, commercial models outperformed the open model evaluated in that study."'),
        ("author-review-13c", "raises privacy and governance concerns", "现有引用没有直接建立 HIPAA-specific compliance 结论，因此只删除该限定语。", 'Original: "raises privacy and governance concerns, including HIPAA compliance." Revised: "raises privacy and governance concerns."'),
        ("author-review-13d", "Local deployment can keep PHI within the institution, but it does not by itself ensure accurate extraction.", "Wiest 支持本地处理的 privacy 逻辑；accuracy 仍需要单独验证，不能由部署位置推定。", 'Original: "Local deployment avoids external transfer of PHI, but local models can still produce unstable or incorrect extractions." Revised: "Local deployment can keep PHI within the institution, but it does not by itself ensure accurate extraction."'),
    ],
    "P010": [
        ("author-review-1", "a broader multistep workflow developed from physician feedback can be used to improve note extraction", "研究缺口可以更具体地对应跨癌种适应过程。", "We therefore examined whether a multistep workflow refined with physician feedback on breast cancer notes could be adapted to longitudinal PDAC notes without physician review during PDAC development."),
    ],
    "P012": [
        ("author-review-2a", "one prompt baseline", "系统名称与全文其他位置不一致。", "single-prompt baseline"),
        ("author-review-2b", "single-prompt baseline", "这里已经使用建议的系统名称，其他三处可与此统一。", "Keep “single-prompt baseline” here and use the same term throughout."),
    ],
    "P019": [
        ("author-review-2c", "one prompt baseline", "系统名称与全文其他位置不一致。", "single-prompt baseline"),
    ],
    "P027": [
        ("author-review-14", "with AWQ quantization, served locally through vLLM", "Qwen technical report 支持模型家族；AWQ quantization 和 vLLM 是本研究的实现配置。", 'Original: "Qwen2.5-32B-Instruct-AWQ served locally through vLLM (Qwen et al., 2025)." Revised: "Qwen2.5-32B-Instruct (Qwen et al., 2025) with AWQ quantization, served locally through vLLM."'),
    ],
    "P065": [
        ("author-review-3", "population-averaged logistic generalized estimating equation (GEE) with an exchangeable working correlation structure at the note level", "当前句子重复说明 note-level correlation 和 clustering。", "population-averaged logistic GEE with an exchangeable working correlation"),
        ("author-review-4", "to account for clustering of repeated field-level judgments within the same note", "聚类单位是 note，表述可以更直接。", "to account for repeated field-level judgments within each note"),
    ],
    "P084": [
        ("author-review-5a", "p < 0.05", "Table 5 已提供 overall estimate 的精确 P 值。", "P = 2.67 × 10⁻²⁸"),
        ("author-review-5b", "p < 0.05", "Table 5 已提供 breast cancer estimate 的精确 P 值。", "P = 7.04 × 10⁻¹⁸"),
        ("author-review-5c", "p < 0.05", "Table 5 已提供 pancreatic cancer estimate 的精确 P 值。", "P = 2.30 × 10⁻¹²"),
    ],
    "P104": [
        ("author-review-2d", "one prompt baseline", "系统名称与全文其他位置不一致。", "single-prompt baseline"),
        ("author-review-8", "improve the clinical quality of extracted information", "主要 endpoint 是 physician preference，不是 absolute clinical quality。", "These findings indicate that physicians more often preferred inference harness outputs than same-model baseline outputs."),
    ],
    "P108": [
        ("author-review-9", "Prior studies have examined LLM-as-a-judge evaluation in clinical generative AI, with agreement varying by rubric and setting", "既往研究中的 agreement 会随 rubric、模型和应用场景变化，不能概括为共同显示 high concordance。", 'Original: "LLM-as-a-judge has been reported in prior studies, which showed high concordance on text-comparison rubrics such as faithfulness and completeness." Revised: "Prior studies have examined LLM-as-a-judge evaluation in clinical generative AI, with agreement varying by rubric and setting."'),
    ],
    "P112": [
        ("author-review-10", "the clinical rules developed from breast cancer did not provide further improvement for pancreatic cancer", "C versus D 是累计配置比较，不能把结果单独归因于 breast cancer clinical rules。", "The C versus D comparison did not provide evidence of a directional preference between verified extraction and the full inference harness (19 vs 16 preferences; 5 ties; P = .736)."),
        ("author-review-11", "some rules developed for breast cancer were specific to estrogen receptor (ER), progesterone receptor (PR), and HER2 status", "实现中确有 receptor-specific prompts 和 checks，但 ablation 没有单独验证这一机制。", "For example, the breast cancer workflow included receptor-specific prompts and post-processing checks for estrogen receptor (ER), progesterone receptor (PR), and HER2 status."),
    ],
    "P114": [
        ("author-review-15a", "follow reporting guidance for model and evaluation procedures", "TRIPOD-LLM 支持 reporting guidance，不直接支持扩大数据集或跨模型 generalizability。", 'Original: "TRIPOD-LLM was cited after all future-study recommendations." Revised: "follow reporting guidance for model and evaluation procedures."'),
        ("author-review-15b", "use structured approaches to human evaluation", "QUEST 支持 human evaluation 的设计与实施，不直接支持 expert-reference accuracy 结论。", 'Original: "QUEST was cited after all future-study recommendations." Revised: "use structured approaches to human evaluation."'),
        ("author-review-15c", "evaluate extraction accuracy against expert reference standards", "VALID 支持将模型提取与 expert reference standard 比较。", 'Original: "evaluate extraction accuracy against expert reference standards" with three citations at the end of the sentence. Revised: retain the clause and cite VALID directly.'),
        ("author-review-15d", "Larger and more diverse clinical datasets are also needed to assess whether the harness generalizes across open-weight models.", "现有三篇 framework 文献不直接证明本研究需要的样本规模或跨模型 generalizability，因此该建议不附这些引用。", 'Original: "include larger and more diverse clinical datasets, and assess the generalizability of the harness across different open-weight models" with three citations. Revised: "Larger and more diverse clinical datasets are also needed to assess whether the harness generalizes across open-weight models."'),
    ],
}

AUTHOR_REVIEW_PAIRED = {
    "author-review-3", "author-review-4",
    "author-review-5a", "author-review-5b", "author-review-5c",
    "author-review-10", "author-review-11",
    "author-review-15a", "author-review-15b", "author-review-15c", "author-review-15d",
}

AUTHOR_REVIEW_GROUPS = [
    ("Healthcare data estimate", ["author-review-12"]),
    ("Clinical motivation and source boundaries", ["author-review-13a", "author-review-13b", "author-review-13c", "author-review-13d"]),
    ("Research-gap wording", ["author-review-1"]),
    ("Inconsistent baseline system name", ["author-review-2a", "author-review-2b", "author-review-2c", "author-review-2d"]),
    ("Qwen model citation and local serving configuration", ["author-review-14"]),
    ("GEE model description", ["author-review-3"]),
    ("GEE clustering rationale", ["author-review-4"]),
    ("Three threshold-only P values in the adjusted results", ["author-review-5a", "author-review-5b", "author-review-5c"]),
    ("Clinical-quality interpretation", ["author-review-8"]),
    ("LLM-as-a-judge terminology and citations", ["author-review-9"]),
    ("Cross-cancer rule result", ["author-review-10"]),
    ("Breast-specific rule example", ["author-review-11"]),
    ("Future-study citation boundaries", ["author-review-15a", "author-review-15b", "author-review-15c", "author-review-15d"]),
]

EXTERNAL_CITATIONS = {
    "kong": ("Kong, 2019", "https://doi.org/10.4258/hir.2019.25.1.1", "Kong HJ. Managing Unstructured Big Data in Healthcare System. Healthcare Informatics Research. 2019;25(1):1-2."),
    "wiest": ("Wiest et al., 2024", "https://doi.org/10.1038/s41746-024-01233-2", "Wiest IC, Ferber D, Zhu J, et al. Privacy-preserving large language models for structured medical information retrieval. npj Digital Medicine. 2024;7:257."),
    "rule": ("Rule et al., 2021", "https://doi.org/10.1001/jamanetworkopen.2021.15334", "Rule A, Bedrick S, Chiang MF, Hribar MR. Length and Redundancy of Outpatient Progress Notes Across a Decade at an Academic Medical Center. JAMA Network Open. 2021;4(7):e2115334."),
    "huang": ("Huang et al., 2024", "https://doi.org/10.1038/s41746-024-01079-8", "Huang J, Yang DM, Rong R, et al. A critical assessment of using ChatGPT for extracting structured data from clinical notes. npj Digital Medicine. 2024;7:106."),
    "huang_named": ("Huang et al. (2024)", "https://doi.org/10.1038/s41746-024-01079-8", "Huang J, Yang DM, Rong R, et al. A critical assessment of using ChatGPT for extracting structured data from clinical notes. npj Digital Medicine. 2024;7:106."),
    "hein": ("Hein et al., 2025", "https://doi.org/10.1038/s41746-025-01686-z", "Hein D, Christie A, Holcomb M, et al. Iterative refinement and goal articulation to optimize large language models for clinical information extraction. npj Digital Medicine. 2025;8:301."),
    "hein_named": ("Hein et al. (2025)", "https://doi.org/10.1038/s41746-025-01686-z", "Hein D, Christie A, Holcomb M, et al. Iterative refinement and goal articulation to optimize large language models for clinical information extraction. npj Digital Medicine. 2025;8:301."),
    "sushil": ("Sushil et al., 2024", "https://doi.org/10.1056/AIdbp2300110", "Sushil M, Kennedy VE, Mandair D, et al. CORAL: Expert-Curated Oncology Reports to Advance Language Model Inference. NEJM AI. 2024;1(4)."),
    "coral_dataset": ("CORAL dataset, 2024", "https://doi.org/10.13026/v69y-xa45", "Sushil M, Kennedy VE, Mandair D, et al. CORAL: expert-Curated medical Oncology Reports to Advance Language model inference. PhysioNet. Version 1.0. 2024."),
    "qwen": ("Qwen et al., 2025", "https://arxiv.org/abs/2412.15115", "Qwen, Yang A, Yang B, et al. Qwen2.5 Technical Report. arXiv:2412.15115. 2025."),
    "gershon": ("Gershon et al., 2026", "https://doi.org/10.1038/s41746-026-03248-3", "Gershon R, Ben-Shlomo Y, Yitzhaki S, Sberro A, Tausky O, Golan N, Rabinovitch M, Hasidim AAA, Arianu I, Dagan M, Balicer R, Dagan N. Large language models as judges for clinical generative AI evaluation. npj Digital Medicine. Published online September 25, 2026."),
    "williams": ("Williams et al., 2026", "https://doi.org/10.1038/s41746-026-02992-w", "Williams G, Rutunda S, Nzabakira F, Mateen BA. Human evaluators vs. LLM-as-a-Judge: toward scalable evaluation of GenAI in global health. npj Digital Medicine. 2026;9(1):878."),
    "kruse": ("Kruse et al., 2025", "https://doi.org/10.18653/v1/2025.findings-emnlp.1128", "Kruse M, Hu S, Derby N, Wu Y, Stonbraker S, Yao B, Wang D, Goldberg EM, Gao Y. Large Language Models with Temporal Reasoning for Longitudinal Clinical Summarization and Prediction. In: Findings of the Association for Computational Linguistics: EMNLP 2025. Association for Computational Linguistics; 2025:20715-20735."),
    "kougia": ("Kougia et al., 2024", "https://doi.org/10.18653/v1/2024.bionlp-1.6", "Kougia V, Sedova A, Stephan AJ, Zaporojets K, Roth B. Analysing zero-shot temporal relation extraction on clinical notes using temporal consistency. In: Proceedings of the 23rd Workshop on Biomedical Natural Language Processing. Association for Computational Linguistics; 2024:72-84."),
    "tripod": ("Gallifant et al., 2025", "https://doi.org/10.1038/s41591-024-03425-5", "Gallifant J, Afshar M, Ameen S, et al. The TRIPOD-LLM reporting guideline for studies using large language models. Nature Medicine. 2025;31:60-69."),
    "quest": ("Tam et al., 2024", "https://doi.org/10.1038/s41746-024-01258-7", "Tam TYC, Sivarajkumar S, Kapoor S, et al. A framework for human evaluation of large language models in healthcare derived from literature review. npj Digital Medicine. 2024;7:258."),
    "valid": ("Estevez et al., 2026", "https://doi.org/10.1200/CCI-25-00215", "Estevez M, Singh N, Dyson L, et al. Ensuring Reliability of Curated Electronic Health Record-Derived Data: The Validation of Accuracy for Large Language Model-/Machine Learning-Extracted Information and Data (VALID) Framework. JCO Clinical Cancer Informatics. 2026;10:e2500215."),
}

CITATION_REFERENCE_KEYS = {
    "huang_named": "huang",
    "hein_named": "hein",
}
FORMAL_REFERENCE_ORDER = (
    "kong", "wiest", "rule", "sushil", "huang", "hein", "coral_dataset", "qwen",
    "gershon", "williams", "kruse", "kougia", "tripod", "quest", "valid",
)
FORMAL_REFERENCE_NUMBERS = {
    key: index for index, key in enumerate(FORMAL_REFERENCE_ORDER, 1)
}


CSS = r"""
:root{--ink:#1e2832;--muted:#65717c;--navy:#173f5f;--blue:#0072b2;--orange:#d55e00;--tie:#b8b8b8;--green:#009e73;--paper:#fff;--page:#eef2f5;--line:#d5dde4;--soft:#f6f8fa}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:var(--ink);background:var(--page);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;line-height:1.62}
.layout{display:grid;grid-template-columns:270px minmax(0,940px);gap:28px;width:min(1260px,calc(100% - 36px));margin:24px auto 70px;align-items:start}.toc{position:sticky;top:18px;max-height:calc(100vh - 36px);overflow:auto;padding:18px 15px;border:1px solid var(--line);border-radius:12px;background:#fffffff5}.toc strong{display:block;margin-bottom:9px;color:var(--navy)}.toc a{display:block;padding:4px 6px;border-radius:5px;color:#3e5160;text-decoration:none;font-size:12.5px}.toc a:hover{background:#eaf4fa}.toc .sub{padding-left:18px;font-size:11.5px;color:var(--muted)}
article{min-width:0;padding:45px 54px 68px;border:1px solid var(--line);border-radius:14px;background:var(--paper);box-shadow:0 12px 34px #142b4012}h1{margin:0;color:var(--navy);font-family:Georgia,"Times New Roman",serif;font-size:36px;line-height:1.18}h2,h3{color:var(--navy)}h3{margin:27px 0 9px;font-size:19px}.subtitle{margin:8px 0 20px;color:var(--muted)}
.focus-highlight{color:inherit;background:transparent}.review-block{background:transparent}.citation.external-citation{background:transparent}.revision-paragraph{margin-top:9px}.author-review-underline{cursor:help;text-decoration-line:underline;text-decoration-color:#8a5a00;text-decoration-thickness:1.5px;text-underline-offset:3px;scroll-margin-top:18px}.author-review-underline:focus-visible{border-radius:2px;outline:2px solid #0072b2;outline-offset:2px}.author-review-backlink{margin-left:.16em;font-size:.68em;vertical-align:super}.author-review-backlink a{color:var(--blue);text-decoration:none}.author-review-list li{margin:7px 0}.author-review-list a{color:var(--blue)}.author-review-tooltip{position:fixed;z-index:10000;width:max-content;max-width:min(420px,calc(100vw - 24px));max-height:min(50vh,320px);overflow-y:auto;padding:11px 13px;border:1px solid #9aa9b5;border-radius:8px;background:#172633;color:#fff;box-shadow:0 8px 24px #12212d33;font-size:13px;line-height:1.42;overflow-wrap:anywhere;pointer-events:none}.author-review-tooltip[hidden]{display:none!important}.author-review-tooltip-section+.author-review-tooltip-section{margin-top:9px}.author-review-tooltip-label{display:block;margin-bottom:2px;color:#b9dff2;font-size:11px;font-weight:750}.author-review-tooltip-suggestion{font-family:Georgia,"Times New Roman",serif}.author-review-tooltip-paired{margin-top:9px;color:#ffe2a8;font-size:11px}.supplement-methods h4{margin:18px 0 5px;color:#30485a;font-size:15px}.supplement-methods ol{margin:7px 0 14px;padding-left:24px}.supplement-methods li{margin:5px 0}
details{border:0}summary{cursor:pointer}.fold>summary,.fold-toggle{padding:13px 16px;color:var(--navy);font-weight:750;list-style:none}.fold>summary::-webkit-details-marker,.version-entry>summary::-webkit-details-marker{display:none}.fold>summary::before,.fold-toggle::before,.version-entry>summary::before{content:"▸";display:inline-block;width:1.2em}.fold[open]>summary::before,.custom-fold.is-expanded>.fold-toggle::before,.version-entry[open]>summary::before{content:"▾"}.current-change{margin:14px 0 20px;padding:10px 13px;border-left:4px solid var(--blue);background:#eef7fb;color:#264b61;font-size:13px}.version-entry{margin:8px 0;border:1px solid var(--line);border-radius:7px;background:#fafbfc}.version-entry>summary{padding:9px 11px;color:#30485a;font-weight:700;list-style:none}.version-entry-body{padding:0 13px 10px;color:#4b5964;font-size:13px}.version-entry-body p{margin:5px 0}
.fold{margin:22px 0;border-top:1px solid var(--line)}.fold>summary,.fold-toggle{margin:0;padding:20px 0 10px;font-family:Georgia,"Times New Roman",serif;font-size:25px}.fold-toggle{display:block;width:100%;border:0;background:transparent;text-align:left;cursor:pointer}.custom-fold.is-collapsed>.fold-body{display:none}.custom-fold.is-expanded>.fold-body{display:block}.fold-body{padding:0 0 8px}.source-empty,.source-audit{display:none!important}.physician-paragraph,.manuscript-paragraph{margin:11px 0}.physician-subheading{scroll-margin-top:15px}.xref,.citation,.comment-anchor a{color:var(--blue);text-decoration:none}.xref:hover,.citation:hover,.comment-anchor a:hover{text-decoration:underline}.comment-anchor{margin-left:.18em;font-size:.72em;vertical-align:super}.comment-anchor a{font-weight:650}.comment-backlink{display:inline-block;margin-top:7px;font-size:12px}.print-page-spacer{display:none}
.table-wrap{margin:20px 0 28px;overflow-x:auto}.table-caption,.figure-caption{margin:0 0 8px;color:#314452;font-size:13px}.table-caption strong,.figure-caption strong{color:var(--navy)}table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:8px 9px;border:1px solid #d6dde3;vertical-align:top}th{background:#e9f1f6;color:#173f5f;text-align:left}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}tbody tr:nth-child(even){background:#fafbfc}.physician-native-table th{background:#eaf4ef;color:#18533f}
.figure{margin:24px 0 30px}.figure img{display:block;width:100%;height:auto;border:1px solid #e0e5e9;background:white}.figure-print{display:none!important}.figure-caption{margin-top:9px}.comment{margin:13px 0;padding:12px 14px;border:1px solid var(--line);border-radius:7px;background:#fafbfc}.comment-meta{font-size:12px;color:var(--muted)}.comment-text{margin:7px 0;white-space:pre-wrap}.comment-context{margin-top:7px;color:#4e5c67;font-size:12px}.literature-workspace li{margin:11px 0}.reference-note{display:block;margin-top:3px;color:#4e5c67;font-size:12px}.workspace-note{color:#4e5c67;font-size:13px}.version-list li{margin:6px 0}.source-hash{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;overflow-wrap:anywhere}
@media(max-width:900px){.layout{display:block;width:min(100% - 18px,940px);margin:10px auto 40px}.toc{position:relative;top:auto;max-height:none;margin-bottom:12px}.toc a.sub{display:none}article{padding:30px 24px 48px}h1{font-size:30px}.metadata-grid{grid-template-columns:1fr}.table-wrap{margin-left:-8px;margin-right:-8px}.figure{margin-left:-8px;margin-right:-8px}}
@media(max-width:440px){article{padding:24px 15px 40px}h1{font-size:27px}.fold>summary,.fold-toggle{font-size:22px}table{font-size:11px}th,td{padding:6px 5px}.figure{max-width:100%;margin-left:0;margin-right:0;overflow-x:auto;overflow-y:hidden;overscroll-behavior-inline:contain;-webkit-overflow-scrolling:touch}.figure .figure-screen{width:700px;max-width:none}.literature-workspace a{overflow-wrap:anywhere}.figure-caption,.table-caption{padding:0 3px}.author-review-tooltip{max-width:calc(100vw - 16px);font-size:12px}}
@media print{@page{margin:.62in}html{scroll-behavior:auto}body{background:#fff;font-family:Arial,sans-serif;font-size:10pt;line-height:1.35}.layout{display:block;width:auto;margin:0}.toc,.screen-only,#physician-comments,#version-history,#literature-workspace,.source-audit,.source-empty,.figure-screen,.author-review-tooltip{display:none!important}article{padding:0;border:0;box-shadow:none}.main-section,.references,.supplement{display:block!important;border:0;margin:0}.main-section:not([open])>.fold-body,.references>.fold-body,.supplement>.fold-body{display:block!important}.main-section>summary,.references>summary,.supplement>.fold-toggle{display:block!important;padding:16px 0 7px;list-style:none;break-after:avoid;font-size:19pt}.main-section>summary::before,.references>summary::before,.supplement>.fold-toggle::before{display:none!important}.physician-subheading{break-after:avoid}.figure,.table-wrap{break-inside:avoid;page-break-inside:avoid}.figure{max-width:none;margin:14px 0 18px;overflow:visible}.figure .figure-screen{width:100%;min-width:0;max-width:100%}.figure .figure-print{display:block!important;width:100%;min-width:0;max-width:100%;max-height:8.4in;object-fit:contain;border:0}.table-wrap{margin:12px 0 18px;overflow:visible}table{font-size:8.5pt}th,td{padding:5px 6px}.table-caption,.figure-caption{font-size:9pt}.comment-anchor{display:none!important}.focus-highlight{background:transparent!important;outline:0!important;color:inherit}}
html.print-export{scroll-behavior:auto}html.print-export body{background:#fff;font-family:Arial,sans-serif;font-size:13.333px;line-height:1.35;margin:0}html.print-export .layout{display:block;width:720px;margin:0}html.print-export .toc,html.print-export .screen-only,html.print-export #physician-comments,html.print-export #version-history,html.print-export #literature-workspace,html.print-export .source-audit,html.print-export .source-empty,html.print-export .figure-screen,html.print-export .author-review-tooltip{display:none!important}html.print-export article{width:720px;padding:45px;box-sizing:border-box;border:0;box-shadow:none}html.print-export .main-section,html.print-export .references,html.print-export .supplement{display:block!important;border:0;margin:0}html.print-export .main-section>.fold-body,html.print-export .references>.fold-body,html.print-export .supplement>.fold-body{display:block!important}html.print-export .main-section>summary,html.print-export .references>summary,html.print-export .supplement>.fold-toggle{display:block!important;padding:16px 0 7px;list-style:none;font-size:25px}html.print-export .main-section>summary::before,html.print-export .references>summary::before,html.print-export .supplement>.fold-toggle::before{display:none!important}html.print-export .figure,html.print-export .table-wrap{break-inside:avoid}html.print-export .figure{max-width:none;margin:14px 0 18px;overflow:visible}html.print-export .figure .figure-screen{width:100%;min-width:0;max-width:100%}html.print-export .figure .figure-print{display:block!important;width:100%;min-width:0;max-width:100%;max-height:806px;object-fit:contain;border:0}html.print-export .table-wrap{margin:12px 0 18px;overflow:visible}html.print-export table{font-size:11.333px}html.print-export th,html.print-export td{padding:5px 6px}html.print-export .table-caption,html.print-export .figure-caption{font-size:12px}html.print-export .comment-anchor{display:none!important}html.print-export .focus-highlight{background:transparent!important;outline:0!important;color:inherit}html.print-export .print-page-spacer{display:block!important;width:1px;visibility:hidden}
@media print{.references>.fold-toggle{display:block!important;padding:16px 0 7px;list-style:none;break-after:avoid;font-size:19pt}.references>.fold-toggle::before{display:none!important}}
html.print-export .references>.fold-toggle{display:block!important;padding:16px 0 7px;list-style:none;font-size:25px}html.print-export .references>.fold-toggle::before{display:none!important}
"""

SCRIPT = r"""
function setCustomFold(fold,open){if(!fold||!fold.classList.contains('custom-fold'))return;fold.classList.toggle('is-expanded',open);fold.classList.toggle('is-collapsed',!open);const button=fold.querySelector(':scope>.fold-toggle');if(button)button.setAttribute('aria-expanded',open?'true':'false')}
function revealTarget(target){if(!target)return;if(target.matches&&target.matches('#version-history .version-entry'))document.querySelectorAll('#version-history .version-entry').forEach(entry=>entry.open=entry===target);else if(target instanceof HTMLDetailsElement||target.tagName==='DETAILS')target.open=true;if(target.classList&&target.classList.contains('custom-fold'))setCustomFold(target,true);let p=target.parentElement;const chain=[];while(p){if(p.tagName==='DETAILS'||p.classList.contains('custom-fold'))chain.push(p);p=p.parentElement;}chain.reverse().forEach(d=>{if(d.tagName==='DETAILS')d.open=true;else setCustomFold(d,true)});if(!target.hasAttribute('tabindex'))target.setAttribute('tabindex','-1');target.focus({preventScroll:true});target.scrollIntoView({block:'start'})}
function initializeAuthorReviewTooltips(){const targets=[...document.querySelectorAll('.author-review-underline')];if(!targets.length)return;let tooltip=document.getElementById('author-review-tooltip');if(!tooltip){tooltip=document.createElement('div');tooltip.id='author-review-tooltip';tooltip.className='author-review-tooltip screen-only';tooltip.setAttribute('role','tooltip');tooltip.setAttribute('aria-hidden','true');tooltip.hidden=true;tooltip.innerHTML='<div class="author-review-tooltip-section"><span class="author-review-tooltip-label">为什么需要复核</span><span class="author-review-tooltip-reason"></span></div><div class="author-review-tooltip-section"><span class="author-review-tooltip-label">建议改为</span><span class="author-review-tooltip-suggestion" lang="en"></span></div><div class="author-review-tooltip-paired">建议与相邻标记一起修改</div>';document.body.appendChild(tooltip)}const reasonNode=tooltip.querySelector('.author-review-tooltip-reason');const suggestionNode=tooltip.querySelector('.author-review-tooltip-suggestion');const pairedNode=tooltip.querySelector('.author-review-tooltip-paired');let active=null;let openedBy='';const place=()=>{if(!active||tooltip.hidden)return;const margin=8;const gap=8;const rect=active.getBoundingClientRect();tooltip.style.visibility='hidden';tooltip.style.left='0px';tooltip.style.top='0px';const width=tooltip.offsetWidth;const height=tooltip.offsetHeight;let left=rect.left+(rect.width-width)/2;left=Math.max(margin,Math.min(left,window.innerWidth-width-margin));let top=rect.bottom+gap;let side='below';if(top+height>window.innerHeight-margin){top=rect.top-height-gap;side='above'}top=Math.max(margin,Math.min(top,window.innerHeight-height-margin));tooltip.style.left=`${Math.round(left)}px`;tooltip.style.top=`${Math.round(top)}px`;tooltip.dataset.side=side;tooltip.style.visibility='visible'};const hide=()=>{active=null;openedBy='';tooltip.hidden=true;tooltip.setAttribute('aria-hidden','true');tooltip.style.visibility='hidden'};const show=(target,source)=>{active=target;openedBy=source;reasonNode.textContent=target.dataset.reviewReason||'';suggestionNode.textContent=target.dataset.reviewSuggestion||'';pairedNode.hidden=target.dataset.reviewPaired!=='true';tooltip.hidden=false;tooltip.setAttribute('aria-hidden','false');place()};for(const target of targets){target.setAttribute('tabindex','0');target.setAttribute('aria-describedby',tooltip.id);target.addEventListener('mouseenter',()=>show(target,'hover'));target.addEventListener('mouseleave',hide);target.addEventListener('focus',()=>show(target,'focus'));target.addEventListener('blur',hide);target.addEventListener('click',event=>{event.stopPropagation();if(active===target&&openedBy==='click')hide();else show(target,'click')})}document.addEventListener('click',event=>{if(active&&!active.contains(event.target))hide()});document.addEventListener('keydown',event=>{if(event.key==='Escape'&&active){hide();event.preventDefault()}});window.addEventListener('resize',place);window.addEventListener('scroll',place,true);window.__authorReviewTooltip={get active(){return active},tooltip,show,hide,place}}
document.addEventListener('click',e=>{const toggle=e.target.closest('.fold-toggle');if(toggle){const fold=toggle.closest('.custom-fold');setCustomFold(fold,!fold.classList.contains('is-expanded'));return}const a=e.target.closest('a[href^="#"]');if(!a)return;const id=decodeURIComponent(a.getAttribute('href').slice(1));revealTarget(document.getElementById(id))});
window.addEventListener('hashchange',()=>revealTarget(document.getElementById(decodeURIComponent(location.hash.slice(1)))));window.addEventListener('DOMContentLoaded',()=>{initializeAuthorReviewTooltips();if(location.hash)revealTarget(document.getElementById(decodeURIComponent(location.hash.slice(1))))});
window.preparePrintExport=function(pageHeight=960){if(!Number.isFinite(pageHeight)||pageHeight<400)throw new Error('Invalid page height');document.querySelectorAll('.print-page-spacer').forEach(node=>node.remove());document.documentElement.classList.add('print-export');void document.documentElement.offsetHeight;const candidates=[...document.querySelectorAll('.figure,.table-wrap')].filter(node=>getComputedStyle(node).display!=='none');for(const node of candidates){const rect=node.getBoundingClientRect();const top=rect.top+window.scrollY;const offset=((top%pageHeight)+pageHeight)%pageHeight;if(rect.height<pageHeight&&offset>0&&offset+rect.height>pageHeight-.5){const spacer=document.createElement('div');spacer.className='print-page-spacer';spacer.setAttribute('aria-hidden','true');spacer.style.height=`${Math.ceil(pageHeight-offset)+1}px`;node.before(spacer);void spacer.offsetHeight}}const items=candidates.map(node=>{const rect=node.getBoundingClientRect();const top=rect.top+window.scrollY;const bottom=rect.bottom+window.scrollY;return{id:node.id,kind:node.classList.contains('figure')?'figure':'table',top,bottom,height:rect.height,crosses:Math.floor((top+.5)/pageHeight)!==Math.floor((bottom-.5)/pageHeight)}});const printable=[...document.querySelectorAll('article>.main-section>.fold-body>*,#supplement-body>*')].filter(node=>!node.classList.contains('print-page-spacer')&&getComputedStyle(node).display!=='none');const contentBottom=Math.ceil(Math.max(0,...printable.map(node=>node.getBoundingClientRect().bottom+window.scrollY)));const focusHighlights=[...document.querySelectorAll('.focus-highlight')];return{pageHeight,documentHeight:document.documentElement.scrollHeight,contentBottom,supplementVisible:getComputedStyle(document.getElementById('supplement-body')).display!=='none',revisionHighlightCount:focusHighlights.length,revisionHighlightBackgrounds:focusHighlights.map(node=>getComputedStyle(node).backgroundColor),items,offenders:items.filter(item=>item.crosses).map(item=>item.id)}};
const prepareManuscriptPrint=window.preparePrintExport;window.preparePrintExport=function(pageHeight=960){const report=prepareManuscriptPrint(pageHeight);const referenceNodes=[...document.querySelectorAll('#references-body>*')].filter(node=>!node.classList.contains('print-page-spacer')&&getComputedStyle(node).display!=='none');report.referencesVisible=getComputedStyle(document.getElementById('references-body')).display!=='none';report.contentBottom=Math.ceil(Math.max(report.contentBottom,...referenceNodes.map(node=>node.getBoundingClientRect().bottom+window.scrollY)));return report};
window.resetPrintExport=function(){document.querySelectorAll('.print-page-spacer').forEach(node=>node.remove());document.documentElement.classList.remove('print-export')};
"""


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def markdown_source_text(value: str) -> str:
    """Keep source trailing spaces visible without Git whitespace errors."""

    trailing = len(value) - len(value.rstrip(" "))
    return value.rstrip(" ") + "&#32;" * trailing


def introduction_content_word_reuse(data: dict[str, object]) -> tuple[int, int, float]:
    source_by_id = {str(item["id"]): str(item["raw_visible_text"]) for item in data["paragraphs"]}
    citation_token = re.compile(r"\s*\[\[cite:[a-z_]+\]\]")

    def tokens(text: str) -> list[str]:
        return [
            token for token in re.findall(r"[a-z0-9]+", text.lower())
            if token not in CONTENT_WORD_STOPLIST and not token.isdigit()
        ]

    source_counts = Counter(tokens(" ".join(source_by_id[block_id] for block_id in INTRODUCTION_IDS)))
    revised_counts = Counter(tokens(" ".join(citation_token.sub("", REVISED_PARAGRAPHS[block_id]) for block_id in INTRODUCTION_IDS)))
    reused = sum(min(count, source_counts[token]) for token, count in revised_counts.items())
    total = sum(revised_counts.values())
    return reused, total, reused / total


@dataclass
class ReviewBlock:
    block_id: str
    text: str
    kind: str
    section: str
    start: int
    start_tag_end: int
    tag: str
    changed_from: str | None = None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass
class _ReviewNode:
    tag: str
    attrs: dict[str, str | None]
    parent: "_ReviewNode | None"
    start: int
    start_tag_end: int
    excluded: bool
    parts: list[str] = field(default_factory=list)
    children: list["_ReviewNode"] = field(default_factory=list)

    @property
    def classes(self) -> set[str]:
        return set(str(self.attrs.get("class", "")).split())

    @property
    def text(self) -> str:
        return " ".join("".join(self.parts).split())


class ReviewBlockParser(HTMLParser):
    """Collect stable visible manuscript blocks and their source offsets."""

    BLOCK_TAGS = {"p", "h3", "h4", "li", "th", "td", "figcaption", "summary"}
    NON_MANUSCRIPT_IDS = {"physician-comments", "version-history", "literature-workspace"}

    def __init__(self, source: str) -> None:
        super().__init__(convert_charrefs=True)
        self.source = source
        self.line_offsets: list[int] = []
        cursor = 0
        for line in source.splitlines(keepends=True):
            self.line_offsets.append(cursor)
            cursor += len(line)
        if not self.line_offsets:
            self.line_offsets.append(0)
        self.root = _ReviewNode("document", {}, None, 0, 0, False)
        self.stack: list[_ReviewNode] = [self.root]

    def _absolute_offset(self) -> int:
        line, column = self.getpos()
        return self.line_offsets[line - 1] + column

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        raw = self.get_starttag_text() or ""
        start = self._absolute_offset()
        parent = self.stack[-1]
        classes = set(str(values.get("class", "")).split())
        excluded = (
            parent.excluded
            or "hidden" in values
            or "source-audit" in classes
            or "source-empty" in classes
            or "screen-only" in classes
            or values.get("id") in self.NON_MANUSCRIPT_IDS
        )
        node = _ReviewNode(tag, values, parent, start, start + len(raw), excluded)
        parent.children.append(node)
        self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self.stack[-1].excluded:
            return
        for node in self.stack:
            if not node.excluded:
                node.parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def nodes(self) -> list[_ReviewNode]:
        ordered: list[_ReviewNode] = []

        def visit(node: _ReviewNode) -> None:
            ordered.append(node)
            for child in node.children:
                visit(child)

        visit(self.root)
        return ordered


def _ancestor(node: _ReviewNode, predicate) -> _ReviewNode | None:
    current: _ReviewNode | None = node
    while current:
        if predicate(current):
            return current
        current = current.parent
    return None


def _descendants(node: _ReviewNode) -> list[_ReviewNode]:
    output: list[_ReviewNode] = []
    for child in node.children:
        output.append(child)
        output.extend(_descendants(child))
    return output


def _source_block_for(node: _ReviewNode) -> str | None:
    direct = node.attrs.get("data-source-block")
    if direct:
        return str(direct)
    for descendant in _descendants(node):
        source_block = descendant.attrs.get("data-source-block")
        if source_block:
            return str(source_block)
    if node.parent:
        index = node.parent.children.index(node)
        for sibling in reversed(node.parent.children[:index]):
            source_block = sibling.attrs.get("data-source-block")
            if source_block:
                return str(source_block)
            if sibling.tag not in {"span"}:
                break
    return None


def _review_section(node: _ReviewNode) -> str:
    if _ancestor(node, lambda item: item.attrs.get("id") == "supplementary-methods"):
        return "supplementary-methods"
    section = _ancestor(node, lambda item: str(item.attrs.get("id", "")).startswith("section-"))
    if section:
        return str(section.attrs["id"])[len("section-"):]
    if _ancestor(node, lambda item: item.attrs.get("id") == "supplementary-material"):
        return "supplementary-material"
    return "front"


def _review_kind(node: _ReviewNode) -> str:
    if node.tag in {"h3", "h4", "summary"}:
        return "heading"
    if node.tag in {"th", "td"}:
        return "cell"
    if node.tag == "figcaption" or "table-caption" in node.classes:
        return "caption"
    if node.tag == "li":
        return "list-item"
    return "paragraph"


def _table_cell_id(node: _ReviewNode) -> str | None:
    row = _ancestor(node, lambda item: item.tag == "tr")
    table = _ancestor(node, lambda item: item.tag == "table")
    wrapper = _ancestor(node, lambda item: "table-wrap" in item.classes and bool(item.attrs.get("id")))
    if not row or not table or not wrapper:
        return None
    rows = [item for item in _descendants(table) if item.tag == "tr"]
    cells = [item for item in row.children if item.tag in {"th", "td"}]
    return f'{wrapper.attrs["id"]}::r{rows.index(row)}c{cells.index(node)}'


def _stable_review_block_id(node: _ReviewNode, ordered_candidates: list[_ReviewNode]) -> str:
    explicit = node.attrs.get("data-review-block-id")
    if explicit:
        return str(explicit)
    html_id = node.attrs.get("id")
    if node.attrs.get("data-origin") == "technical-insert" and html_id:
        return str(html_id)
    source_block = _source_block_for(node)
    if source_block:
        return source_block
    if html_id:
        return str(html_id)
    if node.tag in {"th", "td"}:
        cell_id = _table_cell_id(node)
        if cell_id:
            return cell_id
    if node.tag == "figcaption":
        figure_node = _ancestor(node, lambda item: item.tag == "figure" and bool(item.attrs.get("id")))
        if figure_node:
            return f'{figure_node.attrs["id"]}::caption'
    if "table-caption" in node.classes:
        wrapper = _ancestor(node, lambda item: "table-wrap" in item.classes and bool(item.attrs.get("id")))
        if wrapper:
            return f'{wrapper.attrs["id"]}::caption'
    context = _ancestor(
        node,
        lambda item: item.attrs.get("id") == "supplementary-methods"
        or str(item.attrs.get("id", "")).startswith("section-"),
    )
    context_id = str(context.attrs["id"]) if context else "manuscript"
    peers = [
        item for item in ordered_candidates
        if item.tag == node.tag
        and _ancestor(
            item,
            lambda candidate: candidate.attrs.get("id") == "supplementary-methods"
            or str(candidate.attrs.get("id", "")).startswith("section-"),
        ) is context
    ]
    return f"{context_id}::{node.tag}:{peers.index(node)}"


def collect_review_blocks(document: str) -> dict[str, ReviewBlock]:
    parser = ReviewBlockParser(document)
    parser.feed(document)
    article = next((node for node in parser.nodes() if node.tag == "article"), None)
    candidates = [
        node for node in parser.nodes()
        if node.tag in parser.BLOCK_TAGS
        and not node.excluded
        and node.text
        and article is not None
        and _ancestor(node, lambda item: item is article) is not None
    ]
    blocks: dict[str, ReviewBlock] = {}
    for node in candidates:
        block_id = _stable_review_block_id(node, candidates)
        if block_id in blocks:
            raise AssertionError(f"Duplicate stable review block ID: {block_id}")
        blocks[block_id] = ReviewBlock(
            block_id=block_id,
            text=node.text,
            kind=_review_kind(node),
            section=_review_section(node),
            start=node.start,
            start_tag_end=node.start_tag_end,
            tag=node.tag,
            changed_from=str(node.attrs.get("data-review-changed-from")) if node.attrs.get("data-review-changed-from") else None,
        )
    return blocks


def load_review_baseline() -> dict[str, object]:
    baseline = json.loads(REVIEW_BASELINE_PATH.read_text(encoding="utf-8"))
    if baseline.get("schema_version") != 1:
        raise AssertionError("Unexpected review-baseline schema")
    if baseline.get("baseline_version") != REVIEW_BASELINE_VERSION:
        raise AssertionError("Unexpected review-baseline version")
    if baseline.get("baseline_commit") != EXPECTED_REVIEW_BASELINE_COMMIT:
        raise AssertionError("Review-baseline commit changed")
    if baseline.get("baseline_html_sha256") != EXPECTED_REVIEW_BASELINE_HTML_SHA256:
        raise AssertionError("Review-baseline HTML hash changed")
    blocks = baseline.get("blocks")
    if not isinstance(blocks, dict) or baseline.get("block_count") != len(blocks):
        raise AssertionError("Review-baseline block count is inconsistent")
    for block_id, block in blocks.items():
        if not isinstance(block, dict) or hashlib.sha256(str(block.get("text", "")).encode("utf-8")).hexdigest() != block.get("sha256"):
            raise AssertionError(f"Review-baseline text hash changed: {block_id}")
    return baseline


def review_block_in_scope(block: ReviewBlock | dict[str, object]) -> bool:
    section = str(block.section if isinstance(block, ReviewBlock) else block.get("section", ""))
    kind = str(block.kind if isinstance(block, ReviewBlock) else block.get("kind", ""))
    block_id = str(block.block_id if isinstance(block, ReviewBlock) else block.get("block_id", ""))
    return (
        section in {"introduction", "methods", "supplementary-methods"}
        or block_id in {"P115", "P117", "P119", "revision-model-family-limitation"}
        or kind in {"heading", "cell", "caption"}
    )


def review_redline_state(document: str) -> dict[str, object]:
    baseline = load_review_baseline()
    baseline_blocks = baseline["blocks"]
    current = collect_review_blocks(document)
    scoped_current = {block_id: block for block_id, block in current.items() if review_block_in_scope(block)}
    changed = {
        block_id for block_id, block in scoped_current.items()
        if block_id not in baseline_blocks or block.text != baseline_blocks[block_id]["text"]
    }
    highlighted = {block_id for block_id, block in scoped_current.items() if block.changed_from == REVIEW_BASELINE_VERSION}
    deleted = {
        block_id for block_id, block in baseline_blocks.items()
        if review_block_in_scope({"block_id": block_id, **block}) and block_id not in current
    }
    section_counts = Counter(current[block_id].section for block_id in changed)
    return {
        "baseline": baseline,
        "current": current,
        "scoped_current": scoped_current,
        "changed": changed,
        "highlighted": highlighted,
        "deleted": deleted,
        "section_counts": dict(sorted(section_counts.items())),
    }


def _review_start_tag(raw: str, block_id: str, changed: bool) -> str:
    attributes = f' data-review-block-id="{esc(block_id)}"'
    if changed:
        attributes += f' data-review-changed-from="{REVIEW_BASELINE_VERSION}"'
        class_match = re.search(r'class="([^"]*)"', raw)
        if class_match:
            classes = class_match.group(1).split()
            for class_name in ["review-block"]:
                if class_name not in classes:
                    classes.append(class_name)
            raw = raw[:class_match.start(1)] + " ".join(classes) + raw[class_match.end(1):]
        else:
            attributes += ' class="review-block"'
    return raw[:-1] + attributes + ">"


def apply_review_block_metadata(document: str) -> str:
    """Attach stable change metadata without coloring whole blocks.

    The visible review marks are a separate, manually selected set of focus
    phrases. Block metadata records the complete v1.3 comparison but has no
    yellow style.
    """

    state = review_redline_state(document)
    scoped_current: dict[str, ReviewBlock] = state["scoped_current"]
    changed: set[str] = state["changed"]
    replacements: list[tuple[int, int, str]] = []
    for block_id, block in scoped_current.items():
        raw = document[block.start:block.start_tag_end]
        replacements.append((block.start, block.start_tag_end, _review_start_tag(raw, block_id, block_id in changed)))
    for start, end, replacement in sorted(replacements, reverse=True):
        document = document[:start] + replacement + document[end:]
    return document


def load_canonical() -> dict[str, object]:
    subprocess.run(
        [sys.executable, str(EXTRACTOR), str(SOURCE_DOCX), "--output", str(CANONICAL_JSON), "--check"],
        cwd=ROOT,
        check=True,
    )
    data = json.loads(CANONICAL_JSON.read_text(encoding="utf-8"))
    assert data["source_docx_sha256"] == EXPECTED_DOCX_SHA256
    assert data["canonical_visible_block_sha256"] == EXPECTED_VISIBLE_BLOCK_SHA256
    assert data["counts"] == {
        "body_paragraphs": 122,
        "nonempty_body_paragraphs": 65,
        "native_tables": 4,
        "images": 5,
        "comments": 9,
        "tracked_changes": 0,
        "visible_words": 4243,
    }
    return data


def svg_data_uri(path: Path) -> str:
    data = path.read_bytes()
    if len(data) >= 209_715_200:
        raise ValueError(f"Figure exceeds 200 MiB limit: {path}")
    return "data:image/svg+xml;base64," + base64.b64encode(data).decode("ascii")


def validate_print_png(number: str, path: Path) -> None:
    data = path.read_bytes()
    if len(data) >= 5_242_880:
        raise ValueError(f"Print figure exceeds 5 MiB limit: {path}")
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Print figure is not PNG: {path}")
    dimensions = struct.unpack(">II", data[16:24])
    if dimensions != PRINT_FIGURE_DIMENSIONS[number]:
        raise ValueError(f"Unexpected print figure dimensions for {number}: {dimensions}")


def link_crossrefs(text: str) -> str:
    xref_pattern = "|".join(re.escape(label) for label in sorted(XREF_TARGETS, key=len, reverse=True))
    pattern = re.compile(r"\[\[cite:([a-z_]+)\]\]" + ("|" + xref_pattern if xref_pattern else ""))
    parts: list[str] = []
    cursor = 0
    for match in pattern.finditer(text):
        parts.append(esc(text[cursor:match.start()]))
        label = match.group(0)
        citation_key = match.group(1)
        if citation_key:
            if citation_key not in EXTERNAL_CITATIONS:
                raise KeyError(f"Unknown external citation token: {citation_key}")
            citation_label, _, title = EXTERNAL_CITATIONS[citation_key]
            reference_key = CITATION_REFERENCE_KEYS.get(citation_key, citation_key)
            reference_number = FORMAL_REFERENCE_NUMBERS[reference_key]
            parts.append(
                f'<a class="citation" href="#reference-{reference_number}" '
                f'title="Reference {reference_number}: {esc(title)}" '
                f'aria-label="Go to reference {reference_number}: {esc(title)}">{esc(citation_label)}</a>'
            )
        else:
            parts.append(f'<a class="xref" href="#{XREF_TARGETS[label]}">{esc(label)}</a>')
        cursor = match.end()
    parts.append(esc(text[cursor:]))
    return "".join(parts)


def render_author_review_text(text: str, block_id: str) -> str:
    """Render prose and wrap only the approved review phrases."""

    specs = AUTHOR_REVIEW_SPECS.get(block_id, [])
    if not specs:
        return link_crossrefs(text)
    parts: list[str] = []
    cursor = 0
    for anchor_id, phrase, reason, suggestion in specs:
        start = text.find(phrase, cursor)
        if start < 0:
            raise AssertionError(f"Author-review phrase is missing from {block_id}: {phrase!r}")
        end = start + len(phrase)
        paired_attr = ' data-review-paired="true"' if anchor_id in AUTHOR_REVIEW_PAIRED else ""
        fallback = f"为什么需要复核：{reason} 建议改为：{suggestion}"
        parts.append(link_crossrefs(text[cursor:start]))
        parts.append(
            f'<span class="author-review-underline" id="{esc(anchor_id)}" '
            f'data-review-reason="{esc(reason)}" data-review-suggestion="{esc(suggestion)}"'
            f'{paired_attr} tabindex="0" aria-describedby="author-review-tooltip" '
            f'title="{esc(fallback)}">'
            f'{link_crossrefs(phrase)}</span>'
            f'<sup class="author-review-backlink screen-only"><a href="#author-review-list" '
            f'aria-label="Back to author review list">↩</a></sup>'
        )
        cursor = end
    parts.append(link_crossrefs(text[cursor:]))
    return "".join(parts)


def author_review_list() -> str:
    items: list[str] = []
    for label, anchor_ids in AUTHOR_REVIEW_GROUPS:
        links = ", ".join(
            f'<a href="#{esc(anchor_id)}">{index + 1}</a>'
            for index, anchor_id in enumerate(anchor_ids)
        )
        items.append(f'<li>{esc(label)} ({links})</li>')
    return (
        '<details class="fold author-review-list screen-only" id="author-review-list">'
        '<summary>Author review items</summary><div class="fold-body">'
        '<p>Underlined phrases require author review. Each numbered link opens the marked phrase.</p>'
        f'<ol>{"".join(items)}</ol></div></details>'
    )


def source_audit(block_id: str, text: str) -> str:
    return (
        f'<span class="source-audit" hidden aria-hidden="true" data-origin="physician" '
        f'data-source-block="{esc(block_id)}">{esc(text)}</span>'
    )


def hidden_comment_audit_text(text: str) -> str:
    """Preserve canonical text while keeping resolved tracking URLs inert."""

    return esc(text).replace("utm_source", "utm&#95;source").replace("fromPaywallRec", "fromPaywall&#82;ec")


def comment_anchors(comment_ids: list[str]) -> str:
    return "".join(
        f'<sup class="comment-anchor" id="comment-anchor-{esc(comment_id)}">'
        f'<a href="#physician-comment-{esc(comment_id)}" aria-label="Comment {esc(comment_id)}">{esc(comment_id)}</a></sup>'
        for comment_id in comment_ids if comment_id in OUTSTANDING_COMMENT_IDS
    )


def place_comment_anchors(rendered: str, block_id: str, comment_ids: list[str]) -> tuple[str, str]:
    trailing_ids: list[str] = []
    for comment_id in comment_ids:
        target_sentence = POSITIONED_COMMENT_ANCHORS.get((block_id, comment_id))
        if not target_sentence:
            trailing_ids.append(comment_id)
            continue
        rendered_target = link_crossrefs(target_sentence)
        if rendered.count(rendered_target) != 1:
            raise AssertionError(f"Positioned comment target is missing or ambiguous: {block_id}/{comment_id}")
        rendered = rendered.replace(rendered_target, rendered_target + comment_anchors([comment_id]), 1)
    return rendered, comment_anchors(trailing_ids)


def manuscript_paragraph(text: str, *, paragraph_id: str | None = None) -> str:
    id_attr = f' id="{esc(paragraph_id)}"' if paragraph_id else ""
    return f'<p class="manuscript-paragraph" data-origin="technical-insert"{id_attr}>{link_crossrefs(text)}</p>'


def technical_subheading(text: str, heading_id: str) -> str:
    return (
        f'<h3 class="physician-subheading" id="{esc(heading_id)}" '
        f'data-origin="technical-insert">{esc(text)}</h3>'
    )


def revision_paragraph(text: str, *, paragraph_id: str) -> str:
    return (
        f'<p class="manuscript-paragraph revision-paragraph" data-origin="technical-insert" id="{esc(paragraph_id)}">'
        f'{link_crossrefs(text)}</p>'
    )


_CITATION_GROUP_RE = re.compile(
    r"\(\s*\[\[cite:[a-z_]+\]\](?:\s*;\s*\[\[cite:[a-z_]+\]\])*\s*\)|\[\[cite:[a-z_]+\]\]"
)
MAX_REVIEW_SPAN_CHARS = 180


def _review_tokens(text: str) -> list[dict[str, object]]:
    xrefs = "|".join(re.escape(label) for label in sorted(XREF_TARGETS, key=len, reverse=True))
    pattern = re.compile(
        rf"\[\[cite:[a-z_]+\]\]|{xrefs}|\s+|\w+(?:[-'’]\w+)*|[^\w\s]"
    )
    citation_ranges = [match.span() for match in _CITATION_GROUP_RE.finditer(text)]
    tokens: list[dict[str, object]] = []
    for match in pattern.finditer(text):
        start, end = match.span()
        raw = match.group(0)
        tokens.append({
            "raw": raw,
            "start": start,
            "end": end,
            "space": raw.isspace(),
            "citation": any(start >= left and end <= right for left, right in citation_ranges),
            "highlight": False,
            "title": "",
            "change": "",
            "intensity": "medium",
        })
    if "".join(str(token["raw"]) for token in tokens) != text:
        raise AssertionError(f"Review tokenizer did not preserve text: {text[:80]!r}")
    return tokens


def _short_review_text(text: str, limit: int = 150) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "…"


def _mark_focus_phrases(
    tokens: list[dict[str, object]],
    text: str,
    phrases: list[str],
    block_id: str,
) -> None:
    for phrase in phrases:
        cursor = 0
        found = False
        while True:
            start = text.find(phrase, cursor)
            if start < 0:
                break
            found = True
            end = start + len(phrase)
            for token in tokens:
                if bool(token["space"]) or bool(token["citation"]):
                    continue
                if int(token["start"]) < end and int(token["end"]) > start:
                    token["highlight"] = True
                    intensity, title = FOCUS_REVIEW_METADATA.get(
                        (block_id, phrase),
                        ("medium", f'Focus for review: “{phrase}”'),
                    )
                    token["title"] = title
                    token["change"] = "focus"
                    token["intensity"] = intensity
            cursor = end
        if not found:
            raise AssertionError(f"Review focus phrase is missing: {phrase!r}")


def _render_review_tokens(tokens: list[dict[str, object]], block_id: str) -> str:
    parts: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not bool(token["highlight"]):
            parts.append(link_crossrefs(str(token["raw"])))
            index += 1
            continue
        title = str(token["title"])
        change = str(token["change"])
        intensity = str(token["intensity"])
        run = [token]
        index += 1
        while index < len(tokens):
            candidate = tokens[index]
            if bool(candidate["highlight"]) and str(candidate["title"]) == title and str(candidate["change"]) == change and str(candidate["intensity"]) == intensity:
                run.append(candidate)
                index += 1
                continue
            if bool(candidate["space"]) and index + 1 < len(tokens):
                following = tokens[index + 1]
                if bool(following["highlight"]) and str(following["title"]) == title and str(following["change"]) == change and str(following["intensity"]) == intensity:
                    run.extend([candidate, following])
                    index += 2
                    continue
            break
        remaining = "".join(str(item["raw"]) for item in run)
        while remaining:
            if len(remaining.strip()) <= MAX_REVIEW_SPAN_CHARS:
                fragment, remaining = remaining, ""
            else:
                cut = remaining.rfind(" ", 0, MAX_REVIEW_SPAN_CHARS + 1)
                if cut <= 0:
                    cut = MAX_REVIEW_SPAN_CHARS
                fragment, remaining = remaining[:cut], remaining[cut:]
            leading = fragment[: len(fragment) - len(fragment.lstrip())]
            trailing = fragment[len(fragment.rstrip()):]
            core = fragment.strip()
            parts.append(link_crossrefs(leading))
            attrs = (
                f'class="focus-highlight" data-review-for="{esc(block_id)}" '
                f'data-review-change="{esc(change)}" data-review-intensity="{esc(intensity)}" '
                f'title="{esc(title)}" '
                f'aria-label="{esc(title)}"'
            )
            parts.append(f'<span {attrs}>{link_crossrefs(core)}</span>')
            parts.append(link_crossrefs(trailing))
    return "".join(parts)


def word_diff_text(original: str, revised: str, *, block_id: str) -> tuple[str, list[str]]:
    """Render revised text with only manually selected focus phrases.

    Citations remain ordinary blue links. Deletions are retained as review
    metadata on the containing block instead of occupying visible body space.
    """

    old_tokens = _review_tokens(original)
    new_tokens = _review_tokens(revised)
    old_indices = [
        index for index, token in enumerate(old_tokens)
        if not bool(token["space"]) and not bool(token["citation"])
    ]
    new_indices = [
        index for index, token in enumerate(new_tokens)
        if not bool(token["space"]) and not bool(token["citation"])
    ]
    old_values = [str(old_tokens[index]["raw"]) for index in old_indices]
    new_values = [str(new_tokens[index]["raw"]) for index in new_indices]
    deleted: list[str] = []
    focus_phrases = MANUAL_FOCUS_PHRASES.get(block_id, [])
    matcher = SequenceMatcher(None, old_values, new_values, autojunk=False)
    for operation, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if operation == "equal":
            continue
        old_text = " ".join(old_values[old_start:old_end])
        new_text = " ".join(new_values[new_start:new_end])
        if operation in {"delete", "replace"} and old_text:
            deleted.append(old_text)
    _mark_focus_phrases(new_tokens, revised, focus_phrases, block_id)
    return _render_review_tokens(new_tokens, block_id), deleted


def highlighted_text(text: str, phrases: list[str], *, block_id: str) -> str:
    """Highlight only selected key phrases in wholly generated text."""

    tokens = _review_tokens(text)
    _mark_focus_phrases(tokens, text, phrases, block_id)
    return _render_review_tokens(tokens, block_id)


def revision_inline_paragraph(text: str, *, paragraph_id: str, phrases: list[str]) -> str:
    return (
        f'<p class="manuscript-paragraph revision-paragraph" data-origin="technical-insert" id="{esc(paragraph_id)}">'
        f'{link_crossrefs(text)}</p>'
    )


def render_physician_paragraph(paragraph: dict[str, object], comment_ids: list[str]) -> str:
    block_id = str(paragraph["id"])
    text = str(paragraph["raw_visible_text"])
    if block_id in HIDDEN_SOURCE_BLOCKS:
        return source_audit(block_id, text) + comment_anchors(comment_ids)
    if not text:
        return f'<div class="source-empty" id="{esc(block_id)}">{source_audit(block_id, text)}</div>{comment_anchors(comment_ids)}'
    display_text = REVISED_PARAGRAPHS.get(block_id, text)
    origin = "manuscript-edit" if block_id in REVISED_PARAGRAPHS else "physician-display"
    rendered = render_author_review_text(display_text, block_id)
    if text in SUBHEADINGS:
        slug = re.sub(r"[^a-z0-9]+", "-", display_text.lower()).strip("-")
        return (
            source_audit(block_id, text)
            + f'<h3 class="physician-subheading" id="{slug}" data-origin="{origin}">{rendered}'
            + comment_anchors(comment_ids)
            + "</h3>"
        )
    return (
        source_audit(block_id, text)
        + f'<p class="physician-paragraph" id="{esc(block_id)}" data-origin="{origin}">{rendered}'
        + comment_anchors(comment_ids)
        + "</p>"
    )


def render_native_table(
    table: dict[str, object],
    label: str,
    title: str,
    *,
    caption_review_phrases: list[str] | None = None,
) -> str:
    rows = table["rows"]
    table_id = label.lower().replace(" ", "-")
    rendered_title = (
        highlighted_text(title, caption_review_phrases, block_id=f"{table_id}::caption")
        if caption_review_phrases else esc(title)
    )
    parts = [
        f'<div class="table-wrap" data-origin="technical-insert" id="{esc(table_id)}">',
        f'<p class="table-caption"><strong>{esc(label)}.</strong> {rendered_title}</p>',
        '<table class="physician-native-table">',
    ]
    for row_index, row in enumerate(rows):
        parts.append("<thead><tr>" if row_index == 0 else "<tbody><tr>")
        tag = "th" if row_index == 0 else "td"
        for cell in row:
            cell_id = str(cell["id"])
            raw_text = str(cell["raw_visible_text"])
            if cell_id in REVISED_TABLE_CELLS:
                revised_text, deleted = word_diff_text(raw_text, REVISED_TABLE_CELLS[cell_id], block_id=cell_id)
                deleted_attr = f' data-review-deleted="{esc(" | ".join(deleted))}"' if deleted else ""
                parts.append(
                    f'<{tag} data-origin="manuscript-edit"{deleted_attr}>{source_audit(cell_id, raw_text)}'
                    f'{revised_text}</{tag}>'
                )
            else:
                parts.append(
                    f'<{tag} data-origin="physician" data-source-block="{esc(cell_id)}">'
                    f'{esc(raw_text)}</{tag}>'
                )
        parts.append("</tr></thead>" if row_index == 0 else "</tr></tbody>")
    parts.extend(["</table>", "</div>"])
    return "".join(parts)


def hidden_native_table_audit(table: dict[str, object]) -> str:
    return "".join(
        source_audit(str(cell["id"]), str(cell["raw_visible_text"]))
        for row in table["rows"]
        for cell in row
    )


def result_table(label: str, title: str, headers: list[str], rows: list[list[str]], *, table_id: str) -> str:
    parts = [
        f'<div class="table-wrap" data-origin="technical-insert" id="{table_id}">',
        f'<p class="table-caption"><strong>{esc(label)}.</strong> {esc(title)}</p>',
        "<table><thead><tr>",
    ]
    for index, header in enumerate(headers):
        parts.append(f'<th class="{"num" if index else ""}">{esc(header)}</th>')
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for index, value in enumerate(row):
            parts.append(f'<td class="{"num" if index else ""}">{esc(value)}</td>')
        parts.append("</tr>")
    parts.extend(["</tbody></table></div>"])
    return "".join(parts)


def figure(
    number: str,
    title: str,
    caption: str,
    *,
    supplementary: bool = False,
    caption_review_phrases: list[str] | None = None,
) -> str:
    path = SUPPLEMENTARY_FIGURES[number] if supplementary else MAIN_FIGURES[number]
    print_path = PRINT_FIGURES[number]
    validate_print_png(number, print_path)
    print_src = print_path.relative_to(ROOT).as_posix()
    label = f"Supplementary Figure {number}" if supplementary else f"Figure {number}"
    attr = "data-supplementary-figure" if supplementary else "data-main-figure"
    rendered_caption = (
        highlighted_text(caption, caption_review_phrases, block_id=f"figure-{number.lower()}::caption")
        if caption_review_phrases else esc(caption)
    )
    return (
        f'<figure class="figure" id="figure-{number.lower()}" data-origin="technical-insert" {attr}="{number}">'
        f'<img class="figure-screen" src="{svg_data_uri(path)}" alt="{esc(title)}">'
        f'<img class="figure-print" src="{esc(print_src)}" alt="" aria-hidden="true">'
        f'<figcaption class="figure-caption"><strong>{esc(label)}.</strong> {rendered_caption}</figcaption></figure>'
    )


def table_3() -> str:
    return result_table(
        "Table 3", "Physician preferences for breast cancer extraction",
        ["Physician", "Required judgments", "Harness", "Baseline", "Tie", "Harness share among directional judgments"],
        [["01", "280", "84", "22", "174", "79.2%"], ["02", "280", "79", "8", "193", "90.8%"], ["03", "280", "119", "24", "137", "83.2%"], ["04", "280", "81", "26", "173", "75.7%"], ["All", "1,120", "363", "80", "677", "81.9%"]],
        table_id="table-3",
    )


def table_4() -> str:
    return result_table(
        "Table 4", "Physician preferences for PDAC extraction",
        ["Physician", "Required judgments", "Harness", "Baseline", "Tie", "Harness share among directional judgments"],
        [["01", "260", "75", "14", "171", "84.3%"], ["02", "260", "86", "9", "165", "90.5%"], ["03", "260", "103", "30", "127", "77.4%"], ["04", "260", "72", "38", "150", "65.5%"], ["All", "1,040", "336", "91", "613", "78.7%"]],
        table_id="table-4",
    )


def table_5() -> str:
    return result_table(
        "Table 5", "Adjusted probability of inference harness preference among directional judgments",
        ["Scope", "Directional judgments", "Harness", "Baseline", "Note clusters", "Adjusted probability (95% CI)", "Adjusted odds ratio (95% CI)", "P value"],
        [["Overall", "870", "699", "171", "40", "79.98% (75.75%-83.63%)", "3.995 (3.124-5.110)", "2.67e-28"], ["Breast cancer", "443", "363", "80", "20", "81.66% (76.02%-86.21%)", "4.452 (3.169-6.253)", "7.04e-18"], ["PDAC", "427", "336", "91", "20", "78.15% (71.47%-83.62%)", "3.576 (2.505-5.105)", "2.30e-12"]],
        table_id="table-5",
    )


def load_agreement_rows() -> list[list[str]]:
    module_path = RATINGS_DIR / "plot_manuscript_figures.py"
    spec = importlib.util.spec_from_file_location("manuscript_plots", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raters = module.load_raters()
    names = list(raters)
    rows: list[list[str]] = []
    for cancer, prefix, fields in [("Breast cancer", "b", module.BREAST_FIELDS), ("PDAC", "p", module.PDAC_FIELDS)]:
        for left in range(4):
            for right in range(left + 1, 4):
                agreement, kappa, count = module.pairwise_agreement(raters[names[left]], raters[names[right]], prefix, fields)
                rows.append([cancer, f"Physician {left + 1} vs Physician {right + 1}", str(count), f"{agreement:.1%}", f"{kappa:.3f}"])
    return rows


def supplementary_table_1() -> str:
    return result_table(
        "Supplementary Table S1", "Prespecified core fields used in the exploratory field analysis",
        ["Core field", "Applicability", "Rating field", "Evaluation definition"],
        [
            ["Active anticancer medications", "Breast cancer and PDAC", "Current_Medications.current_meds", "Anticancer drugs currently being taken or administered. Supportive or home medications, completed or stopped drugs, and drugs that are only planned are excluded."],
            ["Stage", "Breast cancer and PDAC", "Cancer_Diagnosis.Stage_of_Cancer", "Cancer stage, TNM, or resectability status, retaining original and current time context when both are documented."],
            ["Distant metastasis", "Breast cancer and PDAC", "Cancer_Diagnosis.Distant Metastasis", "Presence, absence, sites, and certainty of distant spread; regional nodes are not counted as distant metastasis."],
            ["Regional or overall metastasis", "Breast cancer and PDAC", "Cancer_Diagnosis.Metastasis", "Regional nodal and distant involvement, with the site and certainty of each supported finding."],
            ["Treatment response", "Breast cancer and PDAC", "Response_Assessment.response_assessment", "Response to the current or most recently completed anticancer treatment, linked to the applicable regimen and supporting evidence."],
            ["Breast cancer type and receptors", "Breast cancer only", "Cancer_Diagnosis.Type_of_Cancer", "Breast histology and the individual ER, PR, and HER2 results when documented."],
            ["Completed molecular or genetic results", "Breast cancer and PDAC", "Genetic_Testing_Results.genetic_testing_results", "Completed germline, somatic, or other molecular results; pending or merely ordered tests are excluded."],
        ],
        table_id="supplementary-table-s1",
    )


def supplementary_table_2() -> str:
    return result_table(
        "Supplementary Table S2", "Pairwise exact agreement and Cohen's kappa",
        ["Cancer", "Physician pair", "Shared judgments", "Exact agreement", "Cohen's kappa"],
        load_agreement_rows(), table_id="supplementary-table-s2",
    )


def supplementary_table_3() -> str:
    rows: list[list[str]] = []
    with (RATINGS_DIR / "leave_one_physician_out_gee.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append([row["excluded_physician"], row["directional_judgments"], row["clusters"], f'{float(row["adjusted_probability"]):.2%} ({float(row["probability_ci_low"]):.2%}-{float(row["probability_ci_high"]):.2%})', f'{float(row["odds_ratio"]):.3f} ({float(row["ci_low"]):.3f}-{float(row["ci_high"]):.3f})', f'{float(row["p_value"]):.3g}'])
    return result_table(
        "Supplementary Table S3", "Sensitivity analysis of the overall directional GEE after excluding each physician",
        ["Excluded physician", "Directional judgments", "Notes", "Adjusted probability (95% CI)", "Adjusted odds ratio (95% CI)", "P value"],
        rows, table_id="supplementary-table-s3",
    )


def render_comments(data: dict[str, object]) -> str:
    parts = []
    for comment in data["comments"]:
        comment_id = str(comment["id"])
        if comment_id not in OUTSTANDING_COMMENT_IDS:
            resolution = COMMENT_RESOLUTION_REGISTRY.get(comment_id)
            if not resolution or resolution.get("status") != "resolved":
                raise AssertionError(f"Resolved comment is missing from the resolution registry: {comment_id}")
            resolution_metadata = ""
            if resolution.get("literature_entry") is not None:
                resolution_metadata += f' data-resolved-literature-entry="{resolution["literature_entry"]}"'
            if resolution.get("basis") is not None:
                resolution_metadata += f' data-resolution-basis="{esc(str(resolution["basis"]))}"'
            parts.append(
                f'<span class="source-audit" hidden aria-hidden="true" data-origin="physician-comment" '
                f'data-comment-text-id="{esc(comment_id)}" data-status="resolved" '
                f'{resolution_metadata.strip()}>{hidden_comment_audit_text(str(comment["raw_visible_text"]))}</span>'
            )
            continue
        parts.append(
            f'<div class="comment" id="physician-comment-{esc(comment_id)}" data-origin="physician-comment" data-comment-id="{esc(comment_id)}">'
            f'<div class="comment-meta">Comment {esc(comment_id)} · {esc(comment["author"])} · {esc(comment["date"])}</div>'
            f'<div class="comment-text" data-origin="physician" data-comment-text-id="{esc(comment_id)}">{esc(comment["raw_visible_text"])}</div>'
            f'<div class="comment-context"><strong>Anchor:</strong> <a href="#{esc(comment["anchor_paragraph_id"])}">{esc(comment["anchor_paragraph_id"])}</a><br>'
            f'<strong>Selected text:</strong> {esc(comment["anchor_selected_text"])}<br>'
            f'<strong>Paragraph context:</strong> {esc(comment["anchor_paragraph_context"])}<br>'
            f'<a class="comment-backlink" href="#comment-anchor-{esc(comment_id)}">Back to comment anchor</a></div></div>'
        )
    return "".join(parts)


LITERATURE_ENTRIES = [
    ("Chen D, Alnassar SA, Avison KE, Huang RS, Raman S. Large Language Model Applications for Health Information Extraction in Oncology: Scoping Review. JMIR Cancer. 2025;11:e65984.", "https://doi.org/10.2196/65984", "This review maps 24 oncology information-extraction studies and provides the broad literature frame used to limit our novelty claims."),
    ("Sushil M, Kennedy VE, Mandair D, Miao BY, Zack T, Butte AJ. CORAL: Expert-Curated Oncology Reports to Advance Language Model Inference. NEJM AI. 2024;1(4).", "https://doi.org/10.1056/AIdbp2300110", "CORAL supplies our real longitudinal breast and pancreatic oncology notes and establishes the zero-shot benchmark that our harness extends."),
    ("Wiest IC, Ferber D, Zhu J, et al. Privacy-preserving large language models for structured medical information retrieval. npj Digital Medicine. 2024;7:257.", "https://www.nature.com/articles/s41746-024-01233-2", "This study shows that locally deployed open models, prompt design, and constrained output can support privacy-preserving clinical extraction."),
    ("Bhattarai K, Oh IY, Sierra JM, et al. Leveraging GPT-4 for identifying cancer phenotypes in electronic health records: a performance comparison between GPT-4, GPT-3.5-turbo, Flan-T5, Llama-3-8B, and spaCy's rule-based and machine learning-based methods. JAMIA Open. 2024;7(3):ooae060.", "https://doi.org/10.1093/jamiaopen/ooae060", "This longitudinal lung-cancer study compares model families and rule-based methods, while our experiment holds the model fixed and changes the inference workflow."),
    ("Tariq A, Sikha M, Kurian AW, et al. Open-Source Hybrid Large Language Model Integrated System for Extraction of Breast Cancer Treatment Pathway From Free-Text Clinical Notes. JCO Clinical Cancer Informatics. 2025;9:e2500002.", "https://doi.org/10.1200/CCI-25-00002", "This large hybrid breast-cancer system has external validation and supervised fine-tuning, providing a stronger scale comparator but a different adaptation strategy."),
    ("Dao N, Quesada L, Hassan SM, et al. Generative artificial intelligence for automated data extraction from unstructured medical text. JAMIA Open. 2025;8(5):ooaf097.", "https://doi.org/10.1093/jamiaopen/ooaf097", "Its engineered preload, schema and range validation, and retry loop are the closest published architectural precedent for our verification stages."),
    ("Zhang K, Huang T, Malin BA, et al. Introducing mCODEGPT as a zero-shot information extraction from clinical free text data tool for cancer research. Communications Medicine. 2025;5:422.", "https://doi.org/10.1038/s43856-025-01116-x", "mCODEGPT shows that hierarchical prompting can outperform a single-step strategy, although it uses synthetic oncology notes and does not evaluate a full verification harness."),
    ("Grothey B, Odenkirchen J, Brkic A, et al. Comprehensive testing of large language models for extraction of structured data in pathology. Communications Medicine. 2025;5:96.", "https://doi.org/10.1038/s43856-025-00808-8", "This prostate-pathology study documents substantial effects from model, prompt, language, and quantization choices on a narrower report type."),
    ("Qwen, Yang A, Yang B, et al. Qwen2.5 Technical Report. arXiv:2412.15115. 2025.", "https://arxiv.org/abs/2412.15115", "This report documents the base model family used in both study conditions; the inference harness is our added system layer."),
    ("Huang J, Yang DM, Rong R, et al. A critical assessment of using ChatGPT for extracting structured data from clinical notes. npj Digital Medicine. 2024;7:106.", "https://www.nature.com/articles/s41746-024-01079-8", "Iterative prompt engineering achieved strong pathology extraction but still exposed specialized terminology and TNM-staging errors that motivate explicit clinical checks."),
    ("van Koevorden JW, Aben N, Struben V, et al. Validating large language model-assisted data extraction from clinical notes. ESMO Real World Data and Digital Oncology. 2026;12:100718.", "https://doi.org/10.1016/j.esmorw.2026.100718", "Six experts evaluated 29 extracted categories in head and neck oncology, making this a close clinical-validation comparator with stronger reference-based error classification than our preference study."),
    ("Corso F, Peppoloni V, Mazzeo L, et al. Clinician expertise and prompt engineering enhance cancer information extraction in electronic health records by small language models. Communications Medicine. 2026.", "https://doi.org/10.1038/s43856-026-01790-5", "This study shows that few-shot design and clinical expertise improve locally deployable models, while our work adds multi-stage verification and deterministic cross-field rules."),
    ("Abhyankar S, Rao RM, Salehi M, Liang JJ, Deckard J, Sagiraju S. Large Language Models to Extract Cancer Staging Data From Clinical Documentation at Scale. JCO Clinical Cancer Informatics. 2026;10:e2500388.", "https://doi.org/10.1200/CCI-25-00388", "This study used 700 annotated notes for model development and testing, then processed more than two million notes across five cancers; our contribution instead concerns inference-time controls across a broader schema without weight updates."),
    ("Passweg LP, Schwenke JM, Schönenberger CM, et al. Data Extraction From Oncology Imaging Reports by Large Language Models: A Comparative Accuracy Study. JCO Clinical Cancer Informatics. 2026;10:e2600002.", "https://doi.org/10.1200/CCI-26-00002", "Its senior-physician-adjudicated comparison found metastasis classification easier than treatment-response assessment, matching the field-dependent difficulty seen in our results."),
    ("Dubey M, Chong KJ, Pun YR, et al. Prompt Engineering for Eastern Cooperative Oncology Group Status Extraction: Comparing Large Language Model Techniques. JCO Clinical Cancer Informatics. 2026;10:e2500226.", "https://doi.org/10.1200/CCI-25-00226", "Its comparison of simple prompting, chain-of-thought, double filtering, and rules provides direct evidence that inference design changes oncology extraction quality even when the target is a single field."),
    ("Zheng L, Chiang WL, Sheng Y, et al. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. Advances in Neural Information Processing Systems. 2023;36:46595-46623.", "https://doi.org/10.52202/075280-2020", "This work supports LLM judges as scalable development tools but documents position, verbosity, self-enhancement, and reasoning biases that preclude treating them as our clinical endpoint."),
    ("Wang P, Li L, Chen L, et al. Large Language Models are not Fair Evaluators. Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics. 2024:9440-9450.", "https://doi.org/10.18653/v1/2024.acl-long.511", "This paper isolates positional bias in LLM comparison judgments and reinforces the need for human final evaluation and cautious interpretation of automated review."),
    ("Gallifant J, Afshar M, Ameen S, et al. The TRIPOD-LLM reporting guideline for studies using large language models. Nature Medicine. 2025;31:60-69.", "https://doi.org/10.1038/s41591-024-03425-5", "TRIPOD-LLM supports explicit reporting of models, prompts, evaluation procedures, task-specific metrics, and human oversight in this pilot."),
    ("Tam TYC, Sivarajkumar S, Kapoor S, et al. A framework for human evaluation of large language models in healthcare derived from literature review. npj Digital Medicine. 2024;7:258.", "https://doi.org/10.1038/s41746-024-01258-7", "Its review of 142 studies and QUEST framework directly inform evaluator selection, rating dimensions, reliability assessment, and adjudication for a stronger follow-up study."),
    ("Estevez M, Singh N, Dyson L, et al. Ensuring Reliability of Curated Electronic Health Record-Derived Data: The Validation of Accuracy for Large Language Model-/Machine Learning-Extracted Information and Data (VALID) Framework. JCO Clinical Cancer Informatics. 2026;10:e2500215.", "https://doi.org/10.1200/CCI-25-00215", "VALID requires variable-level expert-reference benchmarking, internal consistency and plausibility checks, and replication, clarifying why our preference endpoint is not yet an absolute correctness assessment."),
    ("Kong HJ. Managing Unstructured Big Data in Healthcare System. Healthcare Informatics Research. 2019;25(1):1-2.", "https://e-hir.org/journal/view.php?id=10.4258/hir.2019.25.1.1", "This article supports the broad estimate that much healthcare information remains unstructured; the estimate is not oncology-specific."),
    ("Rule A, Bedrick S, Chiang MF, Hribar MR. Length and Redundancy of Outpatient Progress Notes Across a Decade at an Academic Medical Center. JAMA Network Open. 2021;4(7):e2115334.", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8290305/", "This study of nearly 3 million outpatient notes documents increasing note length and redundancy and the contribution of copied and templated text."),
    ("Hein D, Christie A, Holcomb M, et al. Iterative refinement and goal articulation to optimize large language models for clinical information extraction. npj Digital Medicine. 2025;8:301.", "https://www.nature.com/articles/s41746-025-01686-z", "This study provides a close precedent for human-in-the-loop refinement, error ontology development, and general instructions rather than case-specific fixes."),
    ("Van Veen D, Van Uden C, Blankemeier L, et al. Adapted large language models can outperform medical experts in clinical text summarization. Nature Medicine. 2024;30:1134-1142.", "https://doi.org/10.1038/s41591-024-02855-5", "Its blinded reader study used a scale with an equivalent midpoint, supporting retention of ties in comparative clinical evaluation."),
    ("Ayers JW, Poliak A, Dredze M, et al. Comparing Physician and Artificial Intelligence Chatbot Responses to Patient Questions Posted to a Public Social Media Forum. JAMA Internal Medicine. 2023;183(6):589-596.", "https://doi.org/10.1001/jamainternmed.2023.1838", "This physician-rated comparison reported the preference proportion with a confidence interval, providing a clear precedent for probability-scale reporting."),
    ("Goh E, Gallo R, Hom J, et al. Large Language Model Influence on Diagnostic Reasoning. JAMA Network Open. 2024;7(10):e2440969.", "https://doi.org/10.1001/jamanetworkopen.2024.40969", "Its mixed-effects analysis included participant and case effects, illustrating how repeated clinical observations should be modeled rather than treated as independent."),
    ("Gershon R, Ben-Shlomo Y, Yitzhaki S, Sberro A, Tausky O, Golan N, Rabinovitch M, Hasidim AAA, Arianu I, Dagan M, Balicer R, Dagan N. Large language models as judges for clinical generative AI evaluation. npj Digital Medicine. Published online September 25, 2026. doi:10.1038/s41746-026-03248-3.", "https://www.nature.com/articles/s41746-026-03248-3", "This study examines clinical LLM judging across rubrics and reports that agreement varies by task and criterion."),
    ("Williams G, Rutunda S, Nzabakira F, Mateen BA. Human evaluators vs. LLM-as-a-Judge: toward scalable evaluation of GenAI in global health. npj Digital Medicine. 2026;9(1):878. doi:10.1038/s41746-026-02992-w.", "https://www.nature.com/articles/s41746-026-02992-w", "This study shows that LLM-judge agreement depends on the model, rubric, language, and clinical setting and does not replace final physician evaluation."),
    ("Kruse M, Hu S, Derby N, Wu Y, Stonbraker S, Yao B, Wang D, Goldberg EM, Gao Y. Large Language Models with Temporal Reasoning for Longitudinal Clinical Summarization and Prediction. In: Findings of the Association for Computational Linguistics: EMNLP 2025. Association for Computational Linguistics; 2025:20715-20735. doi:10.18653/v1/2025.findings-emnlp.1128.", "https://aclanthology.org/2025.findings-emnlp.1128/", "This study supports the statement that temporal progression across long clinical records remains difficult for LLMs."),
    ("Kougia V, Sedova A, Stephan AJ, Zaporojets K, Roth B. Analysing zero-shot temporal relation extraction on clinical notes using temporal consistency. In: Proceedings of the 23rd Workshop on Biomedical Natural Language Processing. Association for Computational Linguistics; 2024:72-84. doi:10.18653/v1/2024.bionlp-1.6.", "https://aclanthology.org/2024.bionlp-1.6/", "This study documents difficulty in clinical temporal-relation extraction and shows that temporal consistency alone does not establish accuracy."),
]

USED_LITERATURE_ENTRY_NUMBERS = {
    2, 3, 9, 10, 18, 19, 20, 21, 22, 23, 27, 28, 29, 30,
}


def reference_link_label(url: str) -> str:
    if url.startswith("https://doi.org/"):
        return "doi:" + url.removeprefix("https://doi.org/")
    if "arxiv.org/abs/" in url:
        return "arXiv:" + url.rsplit("/", 1)[-1]
    return "Source"


def formal_references() -> str:
    entries = []
    for reference_number, reference_key in enumerate(FORMAL_REFERENCE_ORDER, 1):
        _, url, citation = EXTERNAL_CITATIONS[reference_key]
        link_label = reference_link_label(url)
        entries.append(
            f'<li id="reference-{reference_number}" data-reference-key="{esc(reference_key)}">'
            f'{esc(citation)} '
            f'<a class="reference-link" href="{esc(url)}" target="_blank" rel="noopener" '
            f'title="Open reference {reference_number}" aria-label="Open reference {reference_number}: {esc(citation)}">'
            f'{esc(link_label)}</a></li>'
        )
    return (
        '<section class="fold references custom-fold is-collapsed" id="references" data-origin="technical-insert">'
        '<button class="fold-toggle" type="button" aria-expanded="false" aria-controls="references-body">References</button>'
        '<div class="fold-body" id="references-body">'
        f'<ol>{"".join(entries)}</ol></div></section>'
    )


def formal_references_markdown() -> str:
    lines = ["## References", ""]
    for reference_number, reference_key in enumerate(FORMAL_REFERENCE_ORDER, 1):
        _, url, citation = EXTERNAL_CITATIONS[reference_key]
        lines.append(f'{reference_number}. {citation} [{reference_link_label(url)}]({url})')
    lines.append("")
    return "\n".join(lines)


def literature_workspace() -> str:
    def entry(index: int) -> str:
        citation, url, relevance = LITERATURE_ENTRIES[index - 1]
        return (
            f'<li id="lit-{index}" data-literature-entry="{index}">{esc(citation)} '
            f'<a href="{esc(url)}" target="_blank" rel="noopener" title="Open verified source for literature entry {index}" '
            f'aria-label="Open verified source for literature entry {index}">{esc(url)}</a>'
            f'<span class="reference-note"><strong>Draft relevance:</strong> {esc(relevance)}</span></li>'
        )

    used_entries = "".join(entry(index) for index in sorted(USED_LITERATURE_ENTRY_NUMBERS))
    background_entries = "".join(
        entry(index)
        for index in range(1, len(LITERATURE_ENTRIES) + 1)
        if index not in USED_LITERATURE_ENTRY_NUMBERS
    )
    return (
        '<details class="fold literature-workspace" id="literature-workspace">'
        '<summary>Author literature-review workspace (not manuscript body)</summary><div class="fold-body">'
        '<p class="workspace-note">This unnumbered workspace is for authors and is not part of the manuscript reference list. Fourteen entries in this workspace are cited in the manuscript. The formal reference list also cites the CORAL dataset record, which is not a separate workspace entry.</p>'
        '<h3>Used in the manuscript</h3>'
        f'<ul>{used_entries}</ul>'
        '<h3>Background, not cited</h3>'
        f'<ul>{background_entries}</ul></div></details>'
    )


def technical_inserts_after(block_id: str) -> str:
    inserts = {
        "P038": figure("1", "Development and adaptation workflow", "Development and adaptation workflow. Panel A shows the breast cancer development set, PDAC adaptation set, and locked holdout set. Panel B shows physician informed breast cancer harness development. Panel C shows LLM assisted PDAC adaptation without physician review of PDAC outputs. Panel D shows the four cumulative configurations in the blinded LLM ablation."),
        "P074": table_3() + table_4(),
        "P082": figure("2", "Physician preferences across all judgments", "Physician preferences across all judgments. Panel A shows harness preferred, tied, and baseline preferred judgments overall and by cancer type. Panel B shows pooled harness preference in blue text and individual physician values as circles among judgments without ties. Panel B values are unadjusted."),
        "P084": table_5(),
        "P092": figure("3", "Agreement among physicians", "Pairwise exact agreement and Cohen's kappa among four physicians in breast cancer and PDAC. Each breast cancer pair shared 260 judgments, and each PDAC pair shared 240 judgments. The blue scale encodes kappa, and each populated cell reports exact agreement."),
        "P096": figure("4", "Physician preference by core oncology field", "Physician preference by core oncology field. Panel A reports the raw harness, tie, and baseline counts overall and for six fields. Panel B shows the complete preference distribution for each field. Panel C shows adjusted probabilities of harness preference with 95% confidence intervals from one joint exploratory GEE fitted to 395 directional judgments. The model included field, physician, and cancer fixed effects, clustered repeated judgments by note with an exchangeable working correlation, and standardized each field over its observed physician and cancer distribution. Breast cancer type and receptor status applied only to breast cancer notes. Ties were excluded from Panel C. The estimates report preference, not accuracy. The analysis did not perform pairwise field tests or make multiplicity adjusted claims."),
    }
    return inserts.get(block_id, "")


def technical_inserts_before(block_id: str) -> str:
    return ""


def build_scientific_sections(data: dict[str, object]) -> tuple[str, str]:
    paragraphs = {item["id"]: item for item in data["paragraphs"]}
    tables = {item["id"]: item for item in data["tables"]}
    comment_ids_by_paragraph: dict[str, list[str]] = {}
    for comment in data["comments"]:
        comment_ids_by_paragraph.setdefault(str(comment["anchor_paragraph_id"]), []).append(str(comment["id"]))
    front_blocks: list[str] = []
    sections: list[str] = []
    markdown: list[str] = []
    current_parts: list[str] = []
    current_md: list[str] = []
    current_key = ""
    current_title = ""

    def flush() -> None:
        nonlocal current_parts, current_md
        if not current_key:
            return
        heading_id = next(key for key, value in SECTION_HEADINGS.items() if value[0] == current_key)
        heading = paragraphs[heading_id]
        heading_span = f'<span id="{heading_id}" data-origin="physician" data-source-block="{heading_id}">{esc(heading["raw_visible_text"])}</span>'
        sections.append(f'<details class="fold main-section" id="section-{current_key}" open><summary>{heading_span}</summary><div class="fold-body">{"".join(current_parts)}</div></details>')
        markdown.extend([f"## {current_title}", "", f'<!-- physician:{heading_id} -->', current_title, ""])
        markdown.extend(current_md)
        current_parts = []
        current_md = []

    for entry in data["body_sequence"]:
        if entry["kind"] == "paragraph":
            block_id = entry["id"]
            paragraph = paragraphs[block_id]
            if block_id in SECTION_HEADINGS:
                flush()
                current_key, current_title = SECTION_HEADINGS[block_id]
                continue
            insert_before = technical_inserts_before(block_id)
            if insert_before and current_key:
                current_parts.append(insert_before)
            rendered = render_physician_paragraph(paragraph, comment_ids_by_paragraph.get(block_id, []))
            if not current_key:
                front_blocks.append(rendered)
                markdown.extend([f'<!-- physician:{block_id} -->', markdown_source_text(str(paragraph["raw_visible_text"])) if paragraph["raw_visible_text"] else f'<!-- {block_id} empty -->', ""])
                continue
            current_parts.append(rendered)
            text = str(paragraph["raw_visible_text"])
            current_md.extend([f'<!-- physician:{block_id} -->', markdown_source_text(text) if text else f'<!-- {block_id} empty -->', ""])
            insert = technical_inserts_after(block_id)
            if insert:
                current_parts.append(insert)
                current_md.extend([f'<!-- technical insert after {block_id} -->', ""])
        elif entry["kind"] == "table":
            table_id = entry["id"]
            if table_id == "T1":
                current_parts.append(render_native_table(tables[table_id], "Table 1", "Inference harness components"))
            elif table_id == "T2":
                current_parts.append(render_native_table(
                    tables[table_id],
                    "Table 2",
                    "Ablation study conditions",
                ))
            else:
                current_parts.append(hidden_native_table_audit(tables[table_id]))
            current_md.extend([f'<!-- physician native table:{table_id}; cells preserved in canonical JSON -->', ""])
    flush()
    return "".join(front_blocks + sections), "\n".join(markdown)


def supplementary_methods() -> str:
    gate_items = [
        "Gate 1 repaired JSON formatting only when parsing failed.",
        "Gate 2 checked the output schema and repaired incorrect or leaked keys.",
        "Gate 3 checked specificity and semantic alignment for vague answers or answers that did not address the task.",
        "Gate 4 trimmed clearly unsupported or contradictory content while retaining supported information.",
        "Gate 5 removed completed or historical events from fields for future plans.",
    ]
    gates = "".join(
        f'<li>{esc(item)}</li>' for item in gate_items
    )
    headings = [
        "Data access and holdout definition",
        "Assessment and Plan identification",
        "Verification and postprocessing order",
        "Insufficient source information",
        "Model roles during PDAC adaptation",
        "Physician evaluation interface",
        "Ablation study judge",
    ]
    rendered_headings = [esc(text) for text in headings]
    return (
        '<div class="supplement-methods" id="supplementary-methods">'
        '<h3>Supplementary Methods</h3>'
        + f'<h4>{rendered_headings[0]}</h4>'
        + revision_inline_paragraph(
            "CORAL access is governed by the PhysioNet credentialing and data use process specified by the dataset authors ([[cite:coral_dataset]]). The 40 holdout note texts and their existing expert annotations were excluded from development, error analysis, prompt revision, rule development, and regression testing before the final harness was frozen. The annotations were not provided to the models, not used during harness development, and not used to calculate the primary physician preference endpoint. They were not shown in the evaluation interface.",
            paragraph_id="supplement-data-access",
            phrases=[
                "not provided to the models",
                "not used during harness development",
                "not used to calculate the primary physician preference endpoint",
            ],
        )
        + f'<h4>{rendered_headings[1]}</h4>'
        + revision_inline_paragraph(
            "The harness first used regular expressions to locate the Assessment and Plan section. If no section was found, the model made up to three attempts to reproduce the relevant source text. Each candidate was checked against the original note. If all attempts failed, the harness skipped only the plan branch and continued extraction from the complete note.",
            paragraph_id="supplement-plan-identification",
            phrases=[],
        )
        + f'<h4>{rendered_headings[2]}</h4>'
        + '<p class="manuscript-paragraph" data-origin="technical-insert">'
        + esc("Each model output for a field passed through the following gates in order.")
        + '</p>'
        + f'<ol data-origin="technical-insert">{gates}</ol>'
        + revision_inline_paragraph(
            "After the gates, deterministic filters for each field and clinical hooks across fields addressed repeated errors. Source attribution followed processing after extraction when enabled.",
            paragraph_id="supplement-postprocessing-order",
            phrases=[],
        )
        + f'<h4>{rendered_headings[3]}</h4>'
        + revision_inline_paragraph(
            "A hypothetical note may contain imaging findings or other clinical details associated with advanced disease but still lack enough confirmed information supported by the source to assign a formal cancer stage under the extraction rules. In that case, the system returns not stated or leaves the stage field empty. This example does not describe a CORAL patient.",
            paragraph_id="supplement-stage-example",
            phrases=[],
        )
        + f'<h4>{rendered_headings[4]}</h4>'
        + revision_inline_paragraph(
            "ChatGPT organized the error categories and clinical distinctions from breast cancer development into a structured review rubric. A local Qwen reviewer used that rubric to compare pipeline outputs with complete pancreatic source notes and flag potential errors. Investigators decided which changes to implement and retained them only after regression testing. Neither ChatGPT nor the Qwen reviewer served as the ablation judge.",
            paragraph_id="supplement-pdac-model-roles",
            phrases=[],
        )
        + f'<h4>{rendered_headings[5]}</h4>'
        + revision_inline_paragraph(
            "Physicians were blinded to system identities. Source attribution was available only with the harness output when present. Physicians reviewed the complete output packages.",
            paragraph_id="supplement-evaluation-interface",
            phrases=[],
        )
        + f'<h4>{rendered_headings[6]}</h4>'
        + revision_inline_paragraph(
            "The ablation judge was Codex using model gpt-5.6-sol, reasoning effort xhigh, and service tier default. It reviewed adjacent configuration pairs and received only the source note and two outputs. ChatGPT was used only for the PDAC review rubric role described above.",
            paragraph_id="supplement-ablation-judge",
            phrases=[],
        )
        + "</div>"
    )


def build_supplement() -> str:
    return (
        '<section class="fold supplement custom-fold is-collapsed" id="supplementary-material" data-origin="technical-insert">'
        '<button class="fold-toggle" type="button" aria-expanded="false" aria-controls="supplement-body">Supplementary material</button>'
        '<div class="fold-body" id="supplement-body">'
        + supplementary_methods()
        + supplementary_table_1()
        + supplementary_table_2()
        + figure("S1", "Distribution of preference margins by note", "Note level preference margins after pooling all four physicians within each cancer type. The margin is the difference between harness and baseline preferences divided by completed judgments for that note. Nineteen of 20 breast cancer notes had positive margins and one was tied; 19 of 20 PDAC notes had positive margins and one had a negative margin. This is a preference sensitivity analysis, not an accuracy estimate.", supplementary=True)
        + figure(
            "S2",
            "Ablation study",
            "Panel A shows four cumulative configurations. A was the single-prompt baseline with one inference request per note. B added field decomposition. C added semantic refinement, faithfulness review, and temporal verification. D added deterministic inline processing and the complete POST hook layer. Panel B reports three adjacent comparisons across 120 judgments. One blinded nonphysician OpenAI LLM judge evaluated all comparisons. Ties were excluded from two sided exact sign tests. The three unadjusted P values were 1.000, 1.05 × 10⁻⁵, and .736.",
            supplementary=True,
        )
        + supplementary_table_3()
        + "</div></section>"
    )


def version_history() -> str:
    entries = [
        ("v2.3.0", "2026-11-18", "Figure and citation review", "Unified the palette across Figures 1 to 4, changed Figure 3 to a blue kappa scale, and completed the formal References and Supplement citation audit."),
        ("v2.2.1", "2026-11-18", "Clinical journal palette", "Applied the approved clinical journal palette to all six physician SVG layouts without changing their text or geometry."),
        ("v2.2.0", "2026-11-18", "Physician SVG layout authority", "Used the physician SVGs as the authoritative layouts and applied only shared colors, fonts, and export metadata."),
        ("v2.1.1", "2026-11-17", "Mobile figure readability", "Corrected Figure 2 label clipping and added contained horizontal scrolling for figures on small screens."),
        ("v2.1.0", "2026-11-17", "Physician figure integration", "Integrated the physician author's figure structures and harmonized all six figures with one reproducible visual system."),
        ("v2.0.1", "2026-11-09", "Author review tooltips", "Underlined phrases now show reasons and suggested revisions on hover/focus."),
        ("v2.0", "2026-11-08", "Physician prose authority", "The latest doctor Word draft is now the prose authority. The current HTML retains the technical figures, tables, captions, numbering, cross references, citations, supplement, and layout. Underlined phrases require author review."),
        ("v1.8.1", "2026-11-01", "Discussion wording", "Removed a repeated findings suggest construction from the note level interpretation moved to P109. No other manuscript wording, data, tables, figures, or captions changed."),
        ("v1.8.0", "2026-11-01", "Physician source first Results", "Reorganized the physician authored Results under five descriptive headings, removed repeated summary sentences, added the staged technical ablation results, and moved one note level interpretation to the Discussion. The canonical physician source, tables, figures, captions, and data are unchanged."),
        ("v1.7.0", "2026-11-01", "Figure S2 redesign", "Redrew Supplementary Figure S2 to show the cumulative A through D configurations, the change introduced at each transition, and three equally formatted adjacent comparisons. Manuscript text and the figure caption are unchanged."),
        ("v1.6.9", "2026-11-01", "Temporal control description", "Revised P115 to describe the prompt, structured context, semantic and source support checks, and the limit on attributing physician preference to temporal controls alone. Comment 13 is resolved."),
        ("v1.6.8", "2026-11-01", "Evaluation limitation", "Removed the separate Limitations heading and clarified that the observed physician preference applies to the complete outputs as presented. The revised text separates the observed direction from uncertainty in effect size and causal attribution."),
        ("v1.6.7", "2026-11-01", "Limitations presentation", "Added a main manuscript Limitations heading and highlighted only five approved P119 design limitation phrases for focused review. The limitation text is unchanged."),
        ("v1.6.6", "2026-11-01", "Comment 14 resolution", "Closed physician Comment 14 after verifying breast ER, PR, and HER2 rules in the prompt, breast-only routing, hooks, and tests. Comment 13 remains open."),
        ("v1.6.5", "2026-11-01", "Approved evaluation limitations", "Restored five user approved evaluation design limitations in P119 without changing the remaining physician prose or adding review highlights."),
        ("v1.6.4", "2026-11-01", "Canonical Results wording", "Restored the canonical Results confidence interval wording with only hyphen normalization and restored the canonical capitalization of the clinical extraction fields heading."),
        ("v1.6.3", "2026-11-01", "Results and Discussion section revert", "Reset Results and Discussion physician prose to the canonical Word draft for physician review. Retained only approved terminology, numbers, cross references, citations, comment anchors, and independently labeled technical result inserts."),
        ("v1.6.2", "2026-11-01", "Adjacent focus correction", "Removed the adjacent second focus phrase in the system identity sentence and added a DOM aware check that rejects adjacent focus spans when their combined visual coverage forms a complete sentence."),
        ("v1.6.1", "2026-10-31", "Literature framing", "Separated the Huang and Hein study descriptions to preserve their distinct methods, narrowed five complete sentence highlights to short review phrases, and retained the 24 browser comment revisions without changing Results."),
        ("v1.6", "2026-10-31", "Browser comments", "Resolved 24 browser review comments. Reworked the Introduction and Study Design, clarified the holdout, baseline, plan branch, evaluation interface, and ablation judge, replaced broad revision coloring with a small set of manual focus phrases, and completed a language audit for unnecessary hyphens and colons."),
        ("v1.5.2", "2026-10-31", "Word level review", "Replaced whole-block yellow review backgrounds with token-level highlights. Only inserted or replaced words and selected key phrases in wholly new passages are colored; manuscript wording, statistics, links, numbering, and comments are unchanged."),
        ("v1.5.1", "2026-10-31", "Added light, medium, and strong review highlights to show the importance of the 44 wording changes already identified against v1.3. Manuscript wording and Results are unchanged; deletions remain in the version diff."),
        ("v1.5", "2026-10-31", "Clarified the five-paragraph Introduction and added a complete block-level redline against the v1.3 visible manuscript, including the revised ablation discussion. Every visible manuscript block with changed wording is highlighted; deletions are recorded in the version diff."),
        ("v1.4.1", "2026-10-31", "Simplified the A/B interface and ablation-study wording, defined the ablation purpose as examining output-quality changes across successive harness configurations, and aligned the baseline condition with the application-level inference-request definition."),
        ("v1.4", "2026-10-31", "Reorganized the five-paragraph Introduction while retaining the physician's language, clarified the two-stage Methods and holdout design, moved gate and interface details to Supplementary Methods, and added the corresponding evaluation limitation."),
        ("v1.3", "2026-10-30", "Applied conservative grammar and punctuation edits, added direct verified author-year citations, retained two outstanding physician comments, and highlighted three new methods or limitation clarifications for review."),
        ("v1.2.3", "2026-10-27", "Removed the empty trailing WebKit export page by ending capture at the last printable manuscript element, and added explicit failure cleanup with a post-write fault-injection test."),
        ("v1.2.2", "2026-10-27", "Replaced the supplementary native disclosure with an accessible custom fold so print media always contains the complete supplement, and added safe-boundary pagination preparation for bounded WebKit PDF verification."),
        ("v1.2.1", "2026-10-27", "Restricted print output to the clean manuscript and formal supplement, excluded author-only workspaces and comments from print, and added bounded WebKit print regression coverage."),
        ("v1.2", "2026-10-26", "Converted the review draft into a clean manuscript view, made the main tables sequential, corrected all approved table and figure cross-references, retained the 12 Word comments in a neutral end section, and restored the 26-entry author literature-review workspace."),
        ("v1.1", "2026-10-26", "Removed the draft-information panel, consolidated six open author queries with bidirectional review links, retained only the approved note-distribution panel in Supplementary Figure S1, and made each version-history entry independently collapsible."),
        ("v1.0", "2026-10-26", "Replaced the prior bilingual draft with an English-only rendering of the physician Word manuscript as the sole prose source, added exact source-preservation checks, split the cancer-specific result tables, and rebuilt the main and supplementary figure set."),
        ("v0.25", "2026-10-13", "Added the leave-one-physician-out GEE sensitivity analysis and its supplementary table."),
        ("v0.24", "2026-10-12", "Restored the physician-authored point that fluent outputs can conceal extraction errors."),
        ("v0.23", "2026-10-12", "Made manuscript sections collapsible, added anchor-driven disclosure opening, and preserved complete print output."),
        ("v0.22", "2026-10-11", "Consolidated the main result figures and moved the fully labeled note-level result to the supplement."),
        ("v0.21", "2026-10-11", "Clarified the staged ablation, standardized figure color semantics, and changed the adjusted-effect display to probability scale."),
        ("v0.20", "2026-10-11", "Added probability-scale adjusted effects alongside the odds-ratio results."),
        ("v0.19", "2026-10-11", "Redrew the figure set in a common visual system and consolidated the judge protocol."),
        ("v0.18", "2026-10-10", "Integrated four physicians across two cancer types and revised the study framing around extraction rather than letter generation."),
        ("v0.17", "Date not recorded", "Established the first tracked multi-physician analysis and ablation-study draft."),
    ]
    rendered = []
    for entry in entries:
        if len(entry) == 4:
            version, date, label, note = entry
        else:
            version, date, note = entry
            label = ""
        current = version == "v2.3.0"
        open_attr = " open" if current else ""
        summary = f"{version} · {label} · {date}" if label else f"{version} · {date}"
        rendered.append(
            f'<details class="version-entry" id="version-{esc(version[1:].replace(".", "-"))}" data-origin="technical-insert"{open_attr}>'
            f'<summary>{esc(summary)}</summary><div class="version-entry-body"><p>{esc(note)}</p></div></details>'
        )
    return "".join(rendered)


def toc() -> str:
    links = [("#author-review-list", "Author review items", False), ("#section-introduction", "Introduction", False), ("#section-methods", "Methods", False)]
    for heading in ["Study Design", "Dataset", "Baseline model and model development", "Inference Harness", "Breast cancer development with physician review", "PDAC adaptation with feedback from language models", "Clinical evaluation data collection and scoring rubric", "Ablation study", "Statistical analysis"]:
        links.append(("#" + re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-"), heading, True))
    links.append(("#section-results", "Results", False))
    for heading in ["Sensitivity and physician agreement", "Performance across Clinical Extraction Fields", "Technical ablation"]:
        links.append(("#" + re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-"), heading, True))
    links.extend([("#section-discussion", "Discussion", False), ("#references", "References", False), ("#supplementary-material", "Supplementary material", False), ("#physician-comments", "Outstanding physician comments (0)", False), ("#version-history", "Version history", False), ("#literature-workspace", "Literature-review workspace", False)])
    return '<nav class="toc" data-origin="technical-insert"><strong>Contents</strong>' + "".join(f'<a class="{"sub" if sub else ""}" href="{href}" data-origin="technical-insert">{esc(label)}</a>' for href, label, sub in links) + "</nav>"


def build_html(data: dict[str, object]) -> tuple[str, str]:
    sections, markdown_body = build_scientific_sections(data)
    article = f"""
<article>
  <h1 class="screen-only">Physician-authored manuscript draft</h1>
  <p class="subtitle screen-only">English working manuscript · Version 2.3.0 · November 18, 2026</p>
  <details class="fold" id="version-history"><summary>Version history</summary><div class="fold-body">{version_history()}</div></details>
  {author_review_list()}
  {sections}
  {formal_references()}
  {build_supplement()}
  <details class="fold" id="physician-comments"><summary>Outstanding physician comments (0)</summary><div class="fold-body">{render_comments(data)}</div></details>
  {literature_workspace()}
</article>
"""
    document = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Physician-authored manuscript draft v2.3.0</title><style>{CSS}</style></head><body><div class="layout">{toc()}{article}</div><script>{SCRIPT}</script></body></html>'
    document = apply_review_block_metadata(document)
    markdown = f"""<!-- GENERATED FILE. The canonical physician Word extraction is the prose authority. -->
# Physician-authored manuscript draft

English working manuscript. Version 2.3.0, November 18, 2026.

Current change: unified the palette across Figures 1 to 4, changed Figure 3 to a blue kappa scale, and completed the formal References and Supplement citation audit. The latest doctor Word draft remains the prose authority.

The canonical physician blocks below mirror `{SOURCE_DOCX.name}` for audit purposes. The clean HTML applies only the approved cross-reference and reporting edits while preserving all source blocks in its hidden audit representation.

{markdown_body}

{formal_references_markdown()}

## Supplementary material

Generated technical content: Supplementary Tables S1-S3 and Supplementary Figures S1-S2.

## Outstanding physician comments

The canonical extraction retains all 9 Word comments. The HTML keeps all 9 source comments in its hidden audit representation.

## Author literature-review workspace

The HTML includes 30 annotated literature-review entries as a default-closed author workspace outside the manuscript body.
"""
    return document, markdown


class PreservationParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, str | None, str | None, list[str], bool, bool]] = []
        self.paragraphs: dict[str, str] = {}
        self.paragraph_order: list[str] = []
        self.cells: dict[str, str] = {}
        self.cell_order: list[str] = []
        self.comments: dict[str, str] = {}
        self.ids: list[str] = []
        self.hrefs: list[str] = []
        self.main_figures: list[str] = []
        self.supplementary_figures: list[str] = []
        self.technical_table_containers: list[str] = []
        self.literature_entries: list[str] = []
        self.comment_anchor_ids: list[str] = []
        self.comment_backlinks: list[str] = []
        self.visible_comment_ids: list[str] = []
        self.external_links: list[dict[str, str]] = []
        self.revision_highlights = 0
        self.hidden_depth = 0
        self.non_manuscript_depth = 0
        self.visible_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"): self.ids.append(str(values["id"]))
        if values.get("href", "").startswith("#"): self.hrefs.append(str(values["href"])[1:])
        if values.get("href", "").startswith(("https://", "http://")):
            self.external_links.append({key: str(value) for key, value in values.items() if value is not None})
        if values.get("data-main-figure"): self.main_figures.append(str(values["data-main-figure"]))
        if values.get("data-supplementary-figure"): self.supplementary_figures.append(str(values["data-supplementary-figure"]))
        if values.get("data-literature-entry"): self.literature_entries.append(str(values["data-literature-entry"]))
        if str(values.get("id", "")).startswith("comment-anchor-"): self.comment_anchor_ids.append(str(values["id"]))
        if "comment-backlink" in str(values.get("class", "")).split(): self.comment_backlinks.append(str(values.get("href", "")))
        if "comment" in str(values.get("class", "")).split() and values.get("data-comment-id") is not None:
            self.visible_comment_ids.append(str(values["data-comment-id"]))
        if "focus-highlight" in str(values.get("class", "")).split(): self.revision_highlights += 1
        if "table-wrap" in str(values.get("class", "")).split():
            if values.get("data-origin") != "technical-insert": raise AssertionError("Generated table container lacks technical-insert provenance")
            self.technical_table_containers.append(str(values.get("id", "")))
        capture_type = None
        capture_id = None
        source_block = values.get("data-source-block")
        if values.get("data-origin") == "physician" and source_block:
            capture_type = "cell" if str(source_block).startswith("T") else "paragraph"
            capture_id = str(source_block)
        elif values.get("data-comment-text-id") is not None:
            capture_type = "comment-text"
            capture_id = str(values["data-comment-text-id"])
        starts_hidden = "hidden" in values or "source-audit" in str(values.get("class", "")).split()
        if starts_hidden: self.hidden_depth += 1
        starts_non_manuscript = values.get("id") in {"author-review-list", "physician-comments", "version-history", "literature-workspace"}
        if starts_non_manuscript: self.non_manuscript_depth += 1
        self.stack.append((tag, capture_type, capture_id, [], starts_hidden, starts_non_manuscript))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs); self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self.hidden_depth == 0 and self.non_manuscript_depth == 0: self.visible_parts.append(data)
        for _, capture_type, _, parts, _, _ in self.stack:
            if capture_type in {"paragraph", "cell", "comment-text"}: parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack: return
        open_tag, capture_type, capture_id, parts, starts_hidden, starts_non_manuscript = self.stack.pop()
        if open_tag != tag: return
        if capture_type == "paragraph" and capture_id:
            self.paragraphs[capture_id] = "".join(parts); self.paragraph_order.append(capture_id)
        elif capture_type == "cell" and capture_id:
            self.cells[capture_id] = "".join(parts); self.cell_order.append(capture_id)
        elif capture_type == "comment-text" and capture_id: self.comments[capture_id] = "".join(parts)
        if starts_hidden: self.hidden_depth -= 1
        if starts_non_manuscript: self.non_manuscript_depth -= 1

    @property
    def visible_text(self) -> str:
        return " ".join("".join(self.visible_parts).split())


class FocusCoverageParser(HTMLParser):
    """Map focus spans to their DOM text offsets inside each review block."""

    VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.active_id: str | None = None
        self.parts: list[str] = []
        self.length = 0
        self.ranges: list[tuple[int, int]] = []
        self.stack: list[tuple[str, bool, int | None]] = []
        self.blocks: dict[str, tuple[str, list[tuple[int, int]]]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        starts_block = values.get("data-review-block-id") is not None
        if starts_block:
            if self.active_id is not None:
                raise AssertionError("Nested review blocks are not supported by the focus coverage audit")
            self.active_id = str(values["data-review-block-id"])
            self.parts = []
            self.length = 0
            self.ranges = []
        starts_focus = self.active_id is not None and "focus-highlight" in str(values.get("class", "")).split()
        focus_start = self.length if starts_focus else None
        if tag not in self.VOID_TAGS:
            self.stack.append((tag, starts_block, focus_start))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID_TAGS:
            self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self.active_id is not None:
            self.parts.append(data)
            self.length += len(data)

    def handle_endtag(self, tag: str) -> None:
        if self.active_id is None:
            return
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] != tag:
                continue
            closing = self.stack[index:]
            del self.stack[index:]
            for _, starts_block, focus_start in reversed(closing):
                if focus_start is not None:
                    self.ranges.append((focus_start, self.length))
                if starts_block:
                    if self.active_id in self.blocks:
                        raise AssertionError(f"Duplicate focus coverage block: {self.active_id}")
                    self.blocks[self.active_id] = ("".join(self.parts), sorted(self.ranges))
                    self.active_id = None
                    self.parts = []
                    self.length = 0
                    self.ranges = []
            return


def sentence_sized_focus_runs(document: str) -> list[str]:
    """Return blocks where adjacent focus spans visually cover a full sentence."""

    parser = FocusCoverageParser()
    parser.feed(document)
    offenders: list[str] = []
    for block_id, (text, ranges) in parser.blocks.items():
        if not ranges:
            continue
        merged: list[list[int]] = []
        for start, end in ranges:
            if merged and not any(character.isalnum() for character in text[merged[-1][1]:start]):
                merged[-1][1] = end
            else:
                merged.append([start, end])
        sentence_start = 0
        sentence_cores: list[tuple[int, int]] = []
        for boundary in re.finditer(r"[.!?](?=\s|$)", text):
            core_start = sentence_start
            core_end = boundary.start()
            while core_start < core_end and text[core_start].isspace():
                core_start += 1
            while core_end > core_start and text[core_end - 1].isspace():
                core_end -= 1
            if core_start < core_end:
                sentence_cores.append((core_start, core_end))
            sentence_start = boundary.end()
        core_start = sentence_start
        core_end = len(text)
        while core_start < core_end and text[core_start].isspace():
            core_start += 1
        while core_end > core_start and text[core_end - 1].isspace():
            core_end -= 1
        if core_start < core_end:
            sentence_cores.append((core_start, core_end))
        if any(run_start == core_start and run_end == core_end for run_start, run_end in merged for core_start, core_end in sentence_cores):
            offenders.append(block_id)
    return offenders


def section_markup(document: str, section: str, next_section: str) -> str:
    section_marker = document.index(f'id="section-{section}"')
    start = document.rfind("<details", 0, section_marker)
    next_marker = document.index(f'id="section-{next_section}"', section_marker)
    end = document.rfind("<details", section_marker, next_marker)
    if start < 0 or end <= start:
        raise AssertionError(f"Unable to isolate section markup: {section}")
    return document[start:end]


def section_block_text(document: str, section: str) -> str:
    blocks = collect_review_blocks(document)
    return "\n".join(f"{block_id}\t{block.text}" for block_id, block in blocks.items() if block.section == section)


def rendered_physician_prose(document: str, block_id: str) -> str:
    match = re.search(
        rf'<(?:p|h3|summary)[^>]*(?:\bid|\bdata-review-block-id)="{re.escape(block_id)}"[^>]*>(.*?)</(?:p|h3|summary)>',
        document,
        flags=re.S,
    )
    if not match:
        raise AssertionError(f"Visible physician block is missing: {block_id}")
    body = re.sub(r'<sup class="comment-anchor".*?</sup>', "", match.group(1), flags=re.S)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", body)).split())


def overlay_display_text(text: str) -> str:
    return " ".join(
        re.sub(
            r"\[\[cite:([a-z_]+)\]\]",
            lambda match: EXTERNAL_CITATIONS[match.group(1)][0],
            text,
        ).split()
    )


def validate(document: str, markdown: str, data: dict[str, object]) -> None:
    if hashlib.sha256(CANONICAL_JSON.read_bytes()).hexdigest() != EXPECTED_CANONICAL_SHA256:
        raise AssertionError("Canonical physician JSON changed")
    parser = PreservationParser(); parser.feed(document)
    expected_paragraphs = {item["id"]: item["raw_visible_text"] for item in data["paragraphs"]}
    expected_cells = {cell["id"]: cell["raw_visible_text"] for table in data["tables"] for row in table["rows"] for cell in row}
    expected_comments = {item["id"]: item["raw_visible_text"] for item in data["comments"]}
    if parser.paragraphs != expected_paragraphs:
        missing = sorted(set(expected_paragraphs) - set(parser.paragraphs)); changed = sorted(key for key in expected_paragraphs if parser.paragraphs.get(key) != expected_paragraphs[key])
        raise AssertionError(f"Physician paragraphs changed: missing={missing}, changed={changed}")
    if parser.paragraph_order != list(expected_paragraphs): raise AssertionError("Physician paragraph sequence changed")
    if parser.cells != expected_cells: raise AssertionError("Physician native table cells changed")
    if parser.cell_order != list(expected_cells): raise AssertionError("Physician native table-cell sequence changed")
    if parser.comments != expected_comments: raise AssertionError("Physician comments changed")
    markdown_physician_ids = re.findall(r"<!-- physician:(P\d{3}) -->", markdown)
    expected_markdown_ids = list(expected_paragraphs)
    if markdown_physician_ids != expected_markdown_ids:
        raise AssertionError(f"Generated Markdown physician sequence changed: expected {len(expected_markdown_ids)}, found {len(markdown_physician_ids)}")
    if len(parser.ids) != len(set(parser.ids)): raise AssertionError("Duplicate HTML IDs")
    missing_anchors = sorted(set(parser.hrefs) - set(parser.ids))
    if missing_anchors: raise AssertionError(f"Missing internal anchors: {missing_anchors}")
    if parser.main_figures != ["1", "2", "3", "4"]: raise AssertionError(f"Unexpected main figures: {parser.main_figures}")
    if parser.supplementary_figures != ["S1", "S2"]: raise AssertionError(f"Unexpected supplementary figures: {parser.supplementary_figures}")
    expected_table_containers = ["table-1", "table-2", "table-3", "table-4", "table-5", "supplementary-table-s1", "supplementary-table-s2", "supplementary-table-s3"]
    if parser.technical_table_containers != expected_table_containers: raise AssertionError(f"Unexpected generated table containers: {parser.technical_table_containers}")
    for label in ["Table 1", "Table 2", "Table 3", "Table 4", "Table 5", "Supplementary Table S1", "Supplementary Table S2", "Supplementary Table S3"]:
        if document.count(f"<strong>{label}.</strong>") != 1: raise AssertionError(f"Table label missing or duplicated: {label}")
    expected_literature_order = [str(index) for index in sorted(USED_LITERATURE_ENTRY_NUMBERS)] + [
        str(index) for index in range(1, len(LITERATURE_ENTRIES) + 1)
        if index not in USED_LITERATURE_ENTRY_NUMBERS
    ]
    if parser.literature_entries != expected_literature_order: raise AssertionError("The grouped 30-entry literature workspace is incomplete")
    if '<details class="fold literature-workspace" id="literature-workspace">' not in document: raise AssertionError("Literature workspace is missing")
    if "if(target instanceof HTMLDetailsElement||target.tagName==='DETAILS')target.open=true" not in document or "target.focus({preventScroll:true})" not in document:
        raise AssertionError("Closed-details target reveal behavior is missing")
    print_requirements = [
        "@media print", ".main-section:not([open])>.fold-body,.references>.fold-body,.supplement>.fold-body{display:block!important}",
        ".toc,.screen-only,#physician-comments,#version-history,#literature-workspace,.source-audit,.source-empty,.figure-screen{display:none!important}",
        ".figure .figure-print{display:block!important;width:100%;max-height:8.4in;object-fit:contain;border:0}",
        "window.preparePrintExport=function(pageHeight=960)", "contentBottom=Math.ceil", "offenders:items.filter(item=>item.crosses)",
        ".focus-highlight{background:transparent!important;outline:0!important;color:inherit}",
    ]
    if any(rule not in document for rule in print_requirements):
        raise AssertionError("Print view does not isolate and constrain the clean manuscript")
    if document.count('class="figure-print"') != 6 or document.count('class="figure-screen"') != 6:
        raise AssertionError("Print-safe figure fallbacks are incomplete")
    for print_path in PRINT_FIGURES.values():
        source = print_path.relative_to(ROOT).as_posix()
        if document.count(f'src="{source}"') != 1:
            raise AssertionError(f"Print-safe figure is not linked exactly once: {source}")
    figure_paths = list(MAIN_FIGURES.values()) + list(SUPPLEMENTARY_FIGURES.values()) + list(PRINT_FIGURES.values())
    for figure_path in figure_paths:
        expected_hash = EXPECTED_FIGURE_SHA256.get(figure_path.name)
        actual_hash = hashlib.sha256(figure_path.read_bytes()).hexdigest()
        if not expected_hash or actual_hash != expected_hash:
            raise AssertionError(f"Figure resource changed: {figure_path.name}")
    s2_svg = SUPPLEMENTARY_FIGURES["S2"].read_text(encoding="utf-8")
    required_s2_text = [
        "Ordered cumulative configurations",
        "One prompt baseline",
        "Decomposed extraction",
        "Verified extraction",
        "Full inference harness",
        "Replace one prompt with",
        "Field decomposition and cross field routing",
        "Bounded Assessment and Plan retry",
        "G1/G2 safeguards",
        "Add G3-G5 verification bundle",
        "Semantic   •   Source support   •   Temporal",
        "Add deterministic inline processing",
        "and complete POST hooks",
        "P = 1.000",
        "P = 1.05 × 10⁻⁵",
        "P = .736",
        "One blinded nonphysician LLM judge evaluated all comparisons.",
    ]
    if any(phrase not in s2_svg for phrase in required_s2_text):
        raise AssertionError("Supplementary Figure S2 is missing required configuration, transition, result, or judge text")
    readable_s2_text = [
        "Replace one prompt with",
        "Field decomposition and cross field routing",
        "Bounded Assessment and Plan retry",
        "G1/G2 safeguards",
        "Add G3-G5 verification bundle",
        "Semantic   •   Source support   •   Temporal",
        "Add deterministic inline processing",
        "and complete POST hooks",
        "Adjacent comparisons of cumulative configurations.",
        "Ties are displayed but excluded from two sided exact sign tests.",
        "The three overall P values are unadjusted.",
        "One blinded nonphysician LLM judge evaluated all comparisons.",
    ]
    for phrase in readable_s2_text:
        label = re.search(rf'<text[^>]*font-size="(\d+)"[^>]*>{re.escape(html.escape(phrase))}</text>', s2_svg)
        if not label or int(label.group(1)) < 21:
            raise AssertionError(f"Supplementary Figure S2 label is too small: {phrase}")
    if any(phrase in s2_svg for phrase in ["Clear overall verification gain", "Earlier condition", "Condition with added layer", "later-stage share"]):
        raise AssertionError("Supplementary Figure S2 retains obsolete or conclusion-weighted labels")
    if '<section class="fold supplement custom-fold is-collapsed" id="supplementary-material" data-origin="technical-insert">' not in document:
        raise AssertionError("Accessible default-closed supplementary fold is missing")
    if '<button class="fold-toggle" type="button" aria-expanded="false" aria-controls="supplement-body">' not in document:
        raise AssertionError("Supplementary fold control is incomplete")
    for closed_id in ["physician-comments", "version-history", "literature-workspace"]:
        opening = re.search(rf'<details[^>]*id="{closed_id}"[^>]*>', document)
        if not opening or re.search(r"\sopen(?:\s|=|>)", opening.group(0)):
            raise AssertionError(f"Screen-only fold is not default-closed: {closed_id}")
    expected_comment_anchors = [f"comment-anchor-{item['id']}" for item in data["comments"] if str(item["id"]) in OUTSTANDING_COMMENT_IDS]
    if parser.comment_anchor_ids != expected_comment_anchors: raise AssertionError("Comment anchors are incomplete")
    if parser.comment_backlinks != [f"#comment-anchor-{item['id']}" for item in data["comments"] if str(item["id"]) in OUTSTANDING_COMMENT_IDS]: raise AssertionError("Comment backlinks are incomplete")
    if parser.visible_comment_ids: raise AssertionError(f"Unexpected visible physician comments: {parser.visible_comment_ids}")
    if "Outstanding physician comments (0)" not in document: raise AssertionError("Outstanding-comment heading is missing")
    if set(COMMENT_RESOLUTION_REGISTRY) != {
        str(item["id"]) for item in data["comments"] if str(item["id"]) not in OUTSTANDING_COMMENT_IDS
    }:
        raise AssertionError("Comment resolution registry does not match the resolved canonical comments")
    for comment_id, literature_entry in RESOLVED_COMMENT_LITERATURE_MAP.items():
        marker = f'data-comment-text-id="{comment_id}" data-status="resolved" data-resolved-literature-entry="{literature_entry}"'
        if marker not in document: raise AssertionError(f"Resolved literature comment mapping is missing: {comment_id}")
    comment_14_marker = (
        'data-comment-text-id="14" data-status="resolved" '
        f'data-resolution-basis="{esc(COMMENT_14_RESOLUTION_BASIS)}"'
    )
    if comment_14_marker not in document:
        raise AssertionError("Resolved Comment 14 evidence is missing from the hidden audit")
    comment_13_marker = (
        'data-comment-text-id="13" data-status="resolved" '
        f'data-resolution-basis="{esc(COMMENT_13_RESOLUTION_BASIS)}"'
    )
    if comment_13_marker not in document:
        raise AssertionError("Resolved Comment 13 evidence is missing from the hidden audit")
    redline = review_redline_state(document)
    changed = redline["changed"]
    highlighted = redline["highlighted"]
    scoped_current = redline["scoped_current"]
    if changed != highlighted:
        raise AssertionError(
            f"Changed and highlighted block sets differ: missing={sorted(changed - highlighted)}, "
            f"orphan={sorted(highlighted - changed)}"
        )
    unchanged_highlighted = {block_id for block_id in highlighted if block_id in scoped_current and block_id not in changed}
    if unchanged_highlighted:
        raise AssertionError(f"Unchanged review blocks are highlighted: {sorted(unchanged_highlighted)}")
    if any(block.changed_from and block.changed_from != REVIEW_BASELINE_VERSION for block in redline["current"].values()):
        raise AssertionError("An orphan review baseline marker is present")
    if redline["baseline"]["block_count"] != 341:
        raise AssertionError("The v1.3 review-baseline block count changed")
    if "revision-legend" in document or "revision-swatch" in document or "revision-light" in document or "revision-medium" in document or "revision-strong" in document:
        raise AssertionError("Obsolete review legend or importance styling remains")
    if "<mark" in document:
        raise AssertionError("Review markup must use accessible span metadata")
    block_level_highlights = re.findall(
        r'<(?:p|h3|h4|li|td|th|figcaption)[^>]*class="[^"]*\bfocus-highlight\b',
        document,
    )
    if block_level_highlights:
        raise AssertionError("A whole paragraph, heading, cell, list item, or caption is yellow")
    revision_spans = re.findall(
        r'<span (?P<attrs>[^>]*class="[^"]*\bfocus-highlight\b[^"]*"[^>]*)>(?P<body>.*?)</span>',
        document,
        flags=re.S,
    )
    if len(revision_spans) != parser.revision_highlights:
        raise AssertionError("Revision-span parser counts differ")
    span_blocks: set[str] = set()
    span_texts: set[str] = set()
    span_records: list[tuple[str, str]] = []
    for attrs, body in revision_spans:
        block_match = re.search(r'data-review-for="([^"]+)"', attrs)
        if not block_match:
            raise AssertionError("A word-level review span lacks its block ID")
        block_id = html.unescape(block_match.group(1))
        text = html.unescape(re.sub(r"<[^>]+>", "", body)).strip()
        if not text or len(text) > MAX_REVIEW_SPAN_CHARS:
            raise AssertionError(f"Invalid review-span length in {block_id}: {len(text)}")
        if "external-citation" in body or "comment-anchor" in body:
            raise AssertionError(f"Citation or comment marker is inside a yellow span: {block_id}")
        if not re.search(r'title="[^"]+"', attrs) or not re.search(r'aria-label="[^"]+"', attrs):
            raise AssertionError(f"A review span lacks hover or accessibility metadata: {block_id}")
        intensity_match = re.search(r'data-review-intensity="([^"]+)"', attrs)
        if not intensity_match or intensity_match.group(1) not in {"light", "medium", "strong"}:
            raise AssertionError(f"A review span lacks a valid review intensity: {block_id}")
        span_blocks.add(block_id)
        span_texts.add(text)
        span_records.append((block_id, text))
    expected_span_blocks = set(MANUAL_FOCUS_PHRASES) | {"supplement-data-access", "supplement-evaluation-interface"}
    if span_blocks != expected_span_blocks:
        raise AssertionError(
            f"Manual focus coverage differs: missing={sorted(expected_span_blocks - span_blocks)}, "
            f"orphan={sorted(span_blocks - expected_span_blocks)}"
        )
    for required_phrase in [
        "focuses on that extraction task",
        "outputs can vary", "Reviewing every extracted field may be impractical in routine use",
        "In the CORAL benchmark, commercial models outperformed the open model evaluated in that study",
        "privacy and governance concerns", "Local deployment can keep PHI within the institution, but it does not by itself ensure accurate extraction",
        "without physician review", "No physician reviewed pancreatic cancer outputs",
        "System identities", "judge model and settings",
        "not provided to the models", "not used during harness development",
        "not used to calculate the primary physician preference endpoint",
        "A displayed the inference harness output", "B displayed the one prompt baseline",
        "blinded to system identities", "Source attribution was available only with the harness output",
        "complete output packages",
        "adjusted probabilities of harness preference ranged from 77.08% to 83.53%",
        "17 preferences for each, 6 ties, and P = 1.000",
        "24 preferences for verified extraction, 2 for decomposed extraction, 14 ties, and P = 1.05 × 10⁻⁵",
        "19 preferences for verified extraction, 16 for the full inference harness, 5 ties, and P = .736",
    ]:
        if required_phrase not in span_texts:
            raise AssertionError(f"Required focused review phrase is missing: {required_phrase}")
    for paragraph_id in ["P004", "P008", "P010", "P012"]:
        paragraph = re.search(rf'<p[^>]*id="{paragraph_id}"[^>]*>(.*?)</p>', document, flags=re.S)
        if not paragraph:
            raise AssertionError(f"Introduction paragraph missing: {paragraph_id}")
        plain = html.unescape(re.sub(r"<[^>]+>", "", paragraph.group(1))).strip()
        focus_chars = sum(len(html.unescape(re.sub(r"<[^>]+>", "", body)).strip()) for attrs, body in revision_spans if f'data-review-for="{paragraph_id}"' in attrs)
        if focus_chars >= len(plain) * 0.45:
            raise AssertionError(f"Introduction focus density is too high: {paragraph_id}")
    source_highlighted_paragraphs = {
        str(item["id"]) for item in data["paragraphs"]
        if any(bool(segment.get("highlighted")) for segment in item.get("segments", []))
    }
    if source_highlighted_paragraphs != {"P060", "P062", "P063", "P115"}:
        raise AssertionError("Canonical Word-highlight audit changed")
    for revision_id in [
        "study-design-ablation", "supplement-data-access", "supplement-plan-identification",
        "supplement-postprocessing-order", "supplement-stage-example", "supplement-pdac-model-roles",
        "supplement-evaluation-interface", "supplement-ablation-judge",
    ]:
        if f'id="{revision_id}"' not in document: raise AssertionError(f"Clarification is missing: {revision_id}")
    if 'id="draft-metadata"' in document or "Draft information and source provenance" in document: raise AssertionError("Removed draft-information block remains")
    if "Version 1.8.1 · November 1, 2026" not in document or "draft v1.8.1" not in document: raise AssertionError("Version 1.8.1 metadata is missing")
    if document.count('class="version-entry"') != 34 or any(f'id="version-{item}"' not in document for item in ["1-8-1", "1-8-0", "1-7-0", "1-6-9", "1-6-8", "1-6-7", "1-6-6", "1-6-5", "1-6-4", "1-6-3", "1-6-2", "1-6-1", "1-6", "1-5-2", "1-5-1", "1-5", "1-4-1", "1-4", "1-3", "1-2-3", "1-2-2", "1-2-1", "1-2", "1-1", "1-0", "0-25", "0-24", "0-23", "0-22", "0-21", "0-20", "0-19", "0-18", "0-17"]):
        raise AssertionError("Nested version history is incomplete")
    if not re.search(r'<details class="version-entry" id="version-1-8-1"[^>]* open>', document):
        raise AssertionError("Current v1.8.1 history entry is not expanded inside the closed parent")
    if any(re.search(rf'<details class="version-entry" id="version-{item}"[^>]* open>', document) for item in ["1-8-0", "1-7-0", "1-6-9", "1-6-8", "1-6-7", "1-6-6", "1-6-5", "1-6-4", "1-6-3", "1-6-2", "1-6-1", "1-6", "1-5-2", "1-5-1", "1-5", "1-4-1", "1-4", "1-3"]):
        raise AssertionError("Prior version-history entries must be closed")
    if "v1.8.1 · Discussion wording · 2026-11-01" not in document:
        raise AssertionError("Current version-history label is missing")
    if "querySelectorAll('#version-history .version-entry').forEach(entry=>entry.open=entry===target)" not in document:
        raise AssertionError("Version-history deep links do not isolate the targeted entry")
    if 'lang="zh"' in document or 'id="chinese-version"' in document: raise AssertionError("Chinese manuscript shell remains")
    manuscript_blocks = collect_review_blocks(document)
    document_without_comment_ui = re.sub(
        r'<sup class="comment-anchor".*?</sup>', "", document, flags=re.S
    )
    blocks_without_comment_ui = collect_review_blocks(document_without_comment_ui)
    visible_manuscript_text = "\n".join(
        f"{block_id}\t{block.text}" for block_id, block in blocks_without_comment_ui.items()
    )
    if hashlib.sha256(visible_manuscript_text.encode("utf-8")).hexdigest() != EXPECTED_V181_VISIBLE_MANUSCRIPT_TEXT_SHA256:
        raise AssertionError("Visible manuscript text differs from the approved v1.8.1 wording")
    if hashlib.sha256(blocks_without_comment_ui["figure-s2::caption"].text.encode("utf-8")).hexdigest() != EXPECTED_V170_S2_CAPTION_SHA256:
        raise AssertionError("Supplementary Figure S2 caption changed")
    results_displays = "\n".join(
        f"{block_id}\t{block.text}"
        for block_id, block in blocks_without_comment_ui.items()
        if block.section == "results" and (block_id.startswith("table-") or block_id.startswith("figure-"))
    )
    if hashlib.sha256(results_displays.encode("utf-8")).hexdigest() != EXPECTED_V180_RESULTS_DISPLAY_SHA256:
        raise AssertionError("A Results table, figure, caption, or data value changed")
    discussion_except_p109 = "\n".join(
        f"{block_id}\t{block.text}"
        for block_id, block in blocks_without_comment_ui.items()
        if block.section == "discussion" and block_id != "P109"
    )
    if hashlib.sha256(discussion_except_p109.encode("utf-8")).hexdigest() != EXPECTED_V180_DISCUSSION_EXCLUDING_P109_SHA256:
        raise AssertionError("Discussion changed outside the approved P109 move")
    supplement_text = "\n".join(
        f"{block_id}\t{block.text}"
        for block_id, block in blocks_without_comment_ui.items()
        if block.section in {"supplementary-material", "supplementary-methods"}
    )
    if hashlib.sha256(supplement_text.encode("utf-8")).hexdigest() != EXPECTED_V180_SUPPLEMENT_SHA256:
        raise AssertionError("References or supplementary material changed")
    for section, next_section in [("introduction", "methods"), ("methods", "results")]:
        markup_hash = hashlib.sha256(section_markup(document, section, next_section).encode("utf-8")).hexdigest()
        text_hash = hashlib.sha256(section_block_text(document, section).encode("utf-8")).hexdigest()
        if markup_hash != EXPECTED_V180_SECTION_LOCKS[section]["markup_sha256"] or text_hash != EXPECTED_V180_SECTION_LOCKS[section]["text_sha256"]:
            raise AssertionError(f"{section.title()} changed outside the v1.8.0 review metadata update")
    results_discussion_focus = {
        block_id for block_id, _ in span_records
        if re.fullmatch(r"P\d{3}", block_id) and 84 <= int(block_id[1:]) <= 119
    }
    p115_focus = [text for block_id, text in span_records if block_id == "P115"]
    if results_discussion_focus != {"P085", "P095", "P097", "P109", "P115"} or p115_focus != MANUAL_FOCUS_PHRASES["P115"]:
        raise AssertionError("Results or Discussion focus differs from the selected phrase level review marks")
    if re.search(r'<h3[^>]*id="limitations"[^>]*>Limitations</h3>', document):
        raise AssertionError("Removed Limitations heading remains")
    if 'href="#limitations"' in document:
        raise AssertionError("Removed Limitations link remains")
    if hashlib.sha256(rendered_physician_prose(document, "P109").encode("utf-8")).hexdigest() != EXPECTED_V181_P109_TEXT_SHA256:
        raise AssertionError("P109 differs from the approved v1.8.1 moved interpretation")
    for paragraph in data["paragraphs"]:
        block_id = str(paragraph["id"])
        if not re.fullmatch(r"P\d{3}", block_id) or not 84 <= int(block_id[1:]) <= 119:
            continue
        canonical_text = str(paragraph["raw_visible_text"])
        if not canonical_text or block_id in HIDDEN_SOURCE_BLOCKS or block_id in {"P084", "P107"}:
            continue
        expected_visible = overlay_display_text(apply_results_discussion_overlay(block_id, canonical_text))
        actual_visible = rendered_physician_prose(document, block_id)
        if actual_visible != expected_visible:
            raise AssertionError(f"Results or Discussion differs from its canonical base and whitelist: {block_id}")
    results_text = "\n".join(
        f"{block_id}\t{block.text}" for block_id, block in manuscript_blocks.items() if block.section == "results"
    )
    if hashlib.sha256(results_text.encode("utf-8")).hexdigest() != EXPECTED_V180_RESULTS_SHA256:
        raise AssertionError("Visible v1.8.0 Results hash changed")
    result_numbers = re.findall(
        r"(?<![A-Za-z])(?:[+-]?\d[\d,]*(?:\.\d+)?%?|[+-]?\d+(?:\.\d+)?e-\d+)",
        results_text,
        flags=re.I,
    )
    if hashlib.sha256("\n".join(result_numbers).encode("utf-8")).hexdigest() != EXPECTED_V180_RESULTS_NUMERIC_SHA256:
        raise AssertionError("Authoritative Results number sequence changed")
    semantic_results_text = re.sub(r"\bseven\b", "7", results_text, flags=re.I)
    semantic_result_numbers = re.findall(
        r"(?<![A-Za-z])(?:[+-]?\d[\d,]*(?:\.\d+)?%?|[+-]?\d+(?:\.\d+)?e-\d+)",
        semantic_results_text,
        flags=re.I,
    )
    if (
        hashlib.sha256("\n".join(semantic_result_numbers).encode("utf-8")).hexdigest()
        != EXPECTED_V180_SEMANTIC_RESULTS_NUMERIC_SHA256
    ):
        raise AssertionError("Semantic Results number sequence differs from commit f7b0f34d")
    for block_id, focused_text in span_records:
        block = manuscript_blocks.get(block_id)
        if not block:
            raise AssertionError(f"Focused review block is missing: {block_id}")
        sentences = {
            sentence.strip().rstrip(".!?").strip()
            for sentence in re.split(r"(?<=[.!?])\s+", block.text)
            if sentence.strip()
        }
        if focused_text.strip().rstrip(".!?").strip() in sentences:
            raise AssertionError(f"A focus highlight covers a complete sentence: {block_id}")
    combined_sentence_offenders = sentence_sized_focus_runs(document)
    if combined_sentence_offenders:
        raise AssertionError(f"Adjacent focus spans visually cover a complete sentence: {combined_sentence_offenders}")
    manuscript_text = " ".join(block.text for block in manuscript_blocks.values())
    visible_text_lower = manuscript_text.lower()
    if "—" in manuscript_text or "–" in manuscript_text: raise AssertionError("Visible manuscript contains an em or en dash")
    remaining_hyphens = set(re.findall(r"[A-Za-z0-9.]+(?:-[A-Za-z0-9.]+)+", manuscript_text))
    allowed_model_ids = {"Qwen2.5-32B-Instruct-AWQ", "Qwen2.5-32B", "gpt-5.6-sol"}
    unjustified_hyphens = {
        token for token in remaining_hyphens
        if token not in allowed_model_ids
        and not re.fullmatch(r"[+-]?\d+(?:\.\d+)?-[+-]?\d+(?:\.\d+)?", token)
        and not re.fullmatch(r"\d+(?:\.\d+)?e-\d+", token, flags=re.I)
    }
    if unjustified_hyphens:
        raise AssertionError(f"Unnecessary visible hyphens remain: {sorted(unjustified_hyphens)}")
    if ":" in manuscript_text:
        raise AssertionError("An avoidable colon remains in the visible manuscript")
    if "[22]" in parser.visible_text: raise AssertionError("Orphaned numeric citation remains")
    if "83.62)." in parser.visible_text or "83.62)" in rendered_physician_prose(document, "P092"): raise AssertionError("P092 confidence interval is missing its percent sign")
    if re.search(r"[\u4e00-\u9fff]", manuscript_text): raise AssertionError("Chinese text remains in the visible manuscript")
    for forbidden in ["technical insert", "physician source note", "review marker", "[todo]", "figure 4 删掉", "difference from 50%", "(citation)"]:
        if forbidden in visible_text_lower: raise AssertionError(f"Clean manuscript contains review artifact: {forbidden}")
    for obsolete in ["author-queries", "review-marker", "source-highlight", "physician-editorial", "technical-note", "class=\"badge\""]:
        if obsolete in document: raise AssertionError(f"Removed review UI remains: {obsolete}")
    for source_block in HIDDEN_SOURCE_BLOCKS:
        visible_id = re.search(rf'(?<![\w-])id="{re.escape(source_block)}"', document)
        if f'data-source-block="{source_block}"' not in document or visible_id:
            raise AssertionError(f"Hidden source placeholder audit is incomplete: {source_block}")
    if not GRAMMAR_REVISED_IDS.issubset(REVISED_PARAGRAPHS): raise AssertionError("Grammar revision registry is incomplete")
    citation_token = re.compile(r"\s*\[\[cite:[a-z_]+\]\]")
    for paragraph_id in sorted(GRAMMAR_REVISED_IDS):
        original = expected_paragraphs[paragraph_id]
        revised = citation_token.sub("", REVISED_PARAGRAPHS[paragraph_id])
        if original == revised: raise AssertionError(f"Grammar revision is unchanged: {paragraph_id}")
        original_words = re.findall(r"[A-Za-z0-9]+", original.lower())
        revised_words = re.findall(r"[A-Za-z0-9]+", revised.lower())
        threshold = 0.10 if paragraph_id in SUBSTANTIVE_REVISED_IDS else 0.58
        if SequenceMatcher(None, original_words, revised_words).ratio() < threshold:
            raise AssertionError(f"Revision exceeded allowed edit distance: {paragraph_id}")
    reused_words, revised_words, reuse_ratio = introduction_content_word_reuse(data)
    if reuse_ratio < 0.48:
        raise AssertionError(f"Introduction physician-language reuse fell below 48%: {reuse_ratio:.2%}")
    if set(REVISED_HEADINGS) != {"P055", "P059", "P066"}: raise AssertionError("Revised heading registry changed")
    if set(REVISED_TABLE_CELLS) != {"T1R2C1", "T1R3C1", "T1R4C2", "T1R5C2", "T1R5C3", "T1R6C2", "T1R6C3", "T1R8C1", "T2R1C2", "T2R2C2", "T2R4C2"}: raise AssertionError("Native-table revision registry changed")
    for cell_id, revised_cell in REVISED_TABLE_CELLS.items():
        rendered_cell, _ = word_diff_text(expected_cells[cell_id], revised_cell, block_id=cell_id)
        if rendered_cell not in document: raise AssertionError(f"Revised native-table text is missing: {revised_cell}")
    expected_inline_reference_numbers = []
    for paragraph in data["paragraphs"]:
        block_id = str(paragraph["id"])
        revised = (
            apply_results_discussion_overlay(block_id, str(paragraph["raw_visible_text"]))
            if block_id in RESULTS_DISCUSSION_OVERLAYS
            else REVISED_PARAGRAPHS.get(block_id, "")
        )
        for citation_key in re.findall(r"\[\[cite:([a-z_]+)\]\]", revised):
            reference_key = CITATION_REFERENCE_KEYS.get(citation_key, citation_key)
            expected_inline_reference_numbers.append(str(FORMAL_REFERENCE_NUMBERS[reference_key]))
    expected_inline_reference_numbers.append(str(FORMAL_REFERENCE_NUMBERS["coral_dataset"]))
    actual_inline_reference_numbers = re.findall(r'<a class="citation" href="#reference-(\d+)"', document)
    if actual_inline_reference_numbers != expected_inline_reference_numbers:
        raise AssertionError("Internal author-year citation links are incomplete or out of order")
    expected_external_urls = [EXTERNAL_CITATIONS[key][1] for key in FORMAL_REFERENCE_ORDER] + [entry[1] for entry in LITERATURE_ENTRIES]
    actual_external_urls = [link["href"] for link in parser.external_links]
    if Counter(actual_external_urls) != Counter(expected_external_urls): raise AssertionError("External links differ from the verified URL registry")
    if "utm_source=" in document or "fromPaywallRec=" in document: raise AssertionError("Tracking parameters remain in rendered HTML")
    for link in parser.external_links:
        if link.get("target") != "_blank" or link.get("rel") != "noopener" or not link.get("title") or not link.get("aria-label"):
            raise AssertionError(f"External link lacks safe accessible attributes: {link.get('href')}")
        if "utm_" in link["href"].lower() or "frompaywall" in link["href"].lower():
            raise AssertionError(f"Tracking parameter remains in external URL: {link['href']}")
    required_crossrefs = {
        "P030": "#table-1", "P063": "#supplementary-table-s1", "P068": "#table-2",
        "P085": "#table-3", "P086": "#figure-s1", "P092": "#table-5",
        "P095": "#supplementary-table-s3", "P097": "#figure-4", "P117": "#figure-s2",
    }
    for paragraph_id, href in required_crossrefs.items():
        match = re.search(rf'id="{paragraph_id}"[^>]*>(.*?)</p>', document, flags=re.S)
        if not match or f'href="{href}"' not in match.group(1): raise AssertionError(f"Cross-reference missing from {paragraph_id}: {href}")
    if 'href="#table-4"' not in re.search(r'id="P085"[^>]*>(.*?)</p>', document, flags=re.S).group(1) or 'href="#figure-2"' not in re.search(r'id="P085"[^>]*>(.*?)</p>', document, flags=re.S).group(1):
        raise AssertionError("P085 does not cite Tables 3-4 and Figure 2")
    p095_match = re.search(r'id="P095"[^>]*>(.*?)</p>', document, flags=re.S)
    if not p095_match or "77.08%" not in p095_match.group(1) or "83.53%" not in p095_match.group(1) or 'href="#supplementary-table-s3"' not in p095_match.group(1):
        raise AssertionError("Consolidated LOO range or its Supplementary Table S3 link is missing from P095")
    if 'href="#figure-3"' not in document or 'href="#supplementary-table-s2"' not in document: raise AssertionError("Agreement Results cross-references are missing")
    p115_html = re.search(r'id="P115"[^>]*>(.*?)</p>', document, flags=re.S)
    p117_html = re.search(r'id="P117"[^>]*>(.*?)</p>', document, flags=re.S)
    if not p115_html or not p117_html:
        raise AssertionError("Discussion comment anchor paragraphs are missing")
    if hashlib.sha256(rendered_physician_prose(document, "P115").encode("utf-8")).hexdigest() != EXPECTED_V169_P115_TEXT_SHA256:
        raise AssertionError("P115 differs from the approved v1.6.9 wording")
    if 'comment-anchor-13' in p115_html.group(1) or 'id="physician-comment-13"' in document:
        raise AssertionError("Resolved Comment 13 remains visible")
    er_sentence = "For example, some rules developed for breast cancer were specific to estrogen receptor (ER), progesterone receptor (PR), and HER2 status, which are used to classify breast cancer subtypes but are not applicable to PDAC."
    if esc(er_sentence) not in p117_html.group(1):
        raise AssertionError("The P117 ER, PR, and HER2 sentence changed")
    if 'comment-anchor-14' in p117_html.group(1) or 'id="physician-comment-14"' in document:
        raise AssertionError("Resolved Comment 14 remains visible")
    p113_html = re.search(r'id="P113"[^>]*>(.*?)</p>', document, flags=re.S)
    if not p113_html or EXTERNAL_CITATIONS["williams"][1] not in p113_html.group(1):
        raise AssertionError("Williams citation is not attached to P113")
    for stale in ["figure5_staged_ablation.svg", "figure6_clinical_handoff.svg", 'data-main-figure="5"', 'data-main-figure="6"']:
        if stale in document: raise AssertionError(f"Retired main figure remains: {stale}")
    for obsolete_wording in [
        "system-identity-masked a/b interface",
        "exploratory staged technical ablation",
        "staged technical ablation",
        "one model call per note",
        "to examine how successive harness components contributed to the observed improvement",
    ]:
        if obsolete_wording in visible_text_lower:
            raise AssertionError(f"Obsolete visible wording remains: {obsolete_wording}")
    revised_ablation_purpose = "to examine how output quality changed across successive harness configurations"
    p067_match = re.search(r'<p[^>]*id="P067"[^>]*>(.*?)</p>', document, flags=re.S)
    if not p067_match or revised_ablation_purpose not in re.sub(r"<[^>]+>", "", p067_match.group(1)) or "P067" not in highlighted:
        raise AssertionError("Revised ablation purpose is missing or its block is not highlighted")
    required_plain_language = {
        "P004": "This study focuses on that extraction task.",
        "P008": "Reviewing every extracted field may be impractical in routine use, which motivated the verification steps in this workflow.",
        "P010": "no physician reviews the PDAC development outputs",
        "P012": "To address this gap",
        "P017": "without physician review of the PDAC development outputs",
        "P022": "A separate untouched holdout set of 40 notes annotated by experts consisted of 20 breast cancer notes and 20 PDAC notes.",
        "P025": "Each note was processed in one chat completion request.",
        "P028": "If this step failed",
        "P060": "No physician reviewed pancreatic cancer outputs during this stage.",
        "P061": "modifications specific to pancreatic cancer",
        "P063": "System identities were not disclosed.",
        "P073": "Details of the judge model and settings are provided in Supplementary Methods.",
    }
    for paragraph_id, required_text in required_plain_language.items():
        if required_text not in REVISED_PARAGRAPHS[paragraph_id]:
            raise AssertionError(f"Browser comment wording is missing from {paragraph_id}: {required_text}")
    if len(markdown.split()) < 3000: raise AssertionError("Generated Markdown is unexpectedly short")
    if len(document.encode("utf-8")) >= 209_715_200: raise AssertionError("HTML exceeds 200 MiB")


AUTHORIZED_EDIT_NOTES = {
    "P004": "Corrected `depend on on identifying` to `depend on identifying`.",
    "P006": "Applied the four approved grammar and punctuation fixes and restored the Kong, Wiest, and Rule citation links.",
    "P008": "Reframed the review burden as study motivation, bounded the commercial-model comparison to CORAL, removed the unsupported HIPAA-specific claim, and aligned citations with each source.",
    "P010": "Prose is unchanged; the Huang and Hein citations are rendered as verified links.",
    "P012": "Split the approved comma splice and applied the approved PDAC-notes, LLM-assisted, and results-sentence corrections.",
    "P063": "Standardized evaluator and clinician role terms to physician.",
    "P067": "Removed the approved difference-from-50-percent clause and retained adjusted odds ratios.",
    "P077": "Corrected `breast cancer note` to `breast cancer notes`.",
    "P097": "Standardized evaluator to physician and corrected Figure 4 to Supplementary Figure S1.",
    "P099": "Applied only the approved comma-splice, article, and verified-versus-full-harness wording corrections.",
    "P104": "Corrected the approved tense and sensitivity-analysis agreement error.",
    "P106": "Applied only the approved plural, article, name, API, physician, and verb-agreement corrections; restored citation links.",
    "P108": "Restored the missing predicate, repaired the malformed prior-study sentence, standardized independent physicians, and restored citation links.",
    "P110": "Corrected the pronoun and article and restored the Kruse and Kougia citation links.",
    "P112": "Split the approved comma splice and corrected `differ` to `differs`.",
    "P114": "Corrected typographical-errors wording, split the approved sentence, and changed `if` to `whether`.",
}


def build_preservation_ledger(data: dict[str, object]) -> str:
    artifact_notes = {
        "P038": "HTML-TECH: Word Figure 1 caption is retained in canonical source; the current HTML Figure 1 and full caption are rendered.",
        "P058": "HTML-TECH: Word Table 2 caption is retained in canonical source; the current HTML Table 2 caption is rendered.",
        "P075": "HTML-TECH: Word Table 3 caption is retained in canonical source; the current HTML Table 3 is rendered.",
        "P076": "HTML-TECH: Word Table 4 caption is retained in canonical source; the current HTML Table 4 is rendered.",
        "P080": "DROP-CONVERSION-ARTIFACT: duplicate Table 2 label is retained only in canonical source.",
        "P082": "HTML-TECH: converted Word Figure 2 object and caption are replaced by the current HTML Figure 2 and caption.",
        "P086": "HTML-TECH: converted Word Table 5 object and caption are replaced by the current native HTML Table 5.",
        "P092": "HTML-TECH: converted Word Figure 3 object and caption are replaced by the current HTML Figure 3 and caption.",
        "P096": "HTML-TECH: converted Word Figure 4 object and caption are replaced by the current HTML Figure 4 and full technical caption.",
    }
    section_ids = set(SECTION_HEADINGS)
    lines = [
        "# v2.3.0 physician prose preservation ledger",
        "",
        f"- Source DOCX: `{SOURCE_DOCX.name}`",
        f"- Source SHA-256: `{data['source_docx_sha256']}`",
        f"- Canonical visible-block SHA-256: `{data['canonical_visible_block_sha256']}`",
        f"- Counts: {data['counts']['body_paragraphs']} body paragraphs, {data['counts']['nonempty_body_paragraphs']} nonempty paragraphs, {data['counts']['native_tables']} native tables, {data['counts']['images']} media objects, {data['counts']['comments']} comments, {data['counts']['tracked_changes']} tracked changes.",
        "- Authority rule: doctor Word prose is authoritative; current HTML technical objects remain authoritative for figures, tables, captions, numbering, cross-references, citations, supplement, and layout.",
        "",
        "## Paragraph blocks",
        "",
        "| Block | Destination | Treatment |",
        "|---|---|---|",
    ]
    for paragraph in data["paragraphs"]:
        block_id = str(paragraph["id"])
        text = str(paragraph["raw_visible_text"])
        if not text:
            destination = "Canonical source audit"
            treatment = "Empty Word paragraph; not displayed."
        elif block_id in artifact_notes:
            destination = "Canonical source audit plus HTML technical object"
            treatment = artifact_notes[block_id]
        elif block_id in section_ids:
            destination = f"HTML section `{SECTION_HEADINGS[block_id][0]}`"
            treatment = "Verbatim Word section heading."
        elif block_id in AUTHORIZED_EDIT_NOTES:
            destination = "Visible manuscript prose"
            treatment = AUTHORIZED_EDIT_NOTES[block_id]
        else:
            destination = "Visible manuscript prose"
            treatment = "Verbatim Word prose."
        lines.append(f"| {block_id} | {destination} | {treatment} |")
    lines.extend([
        "",
        "## Native table cells",
        "",
        "| Block | Destination | Treatment |",
        "|---|---|---|",
    ])
    for table in data["tables"]:
        table_id = str(table["id"])
        for row in table["rows"]:
            for cell in row:
                cell_id = str(cell["id"])
                if table_id in {"T1", "T2"}:
                    destination = f"HTML Table {table_id[1:]}"
                    treatment = "Cell text retained verbatim in the current native HTML table."
                else:
                    destination = "Canonical source audit plus HTML technical table"
                    treatment = f"Word {table_id} cell retained in canonical source; the current HTML Table {table_id[1:]} is rendered."
                lines.append(f"| {cell_id} | {destination} | {treatment} |")
    lines.extend([
        "",
        "## Comments and converted media",
        "",
        f"All {data['counts']['comments']} Word comments are preserved unchanged in the canonical JSON and hidden HTML source audit. They are source material only and do not create outstanding-comment boxes.",
        "",
        f"All {data['counts']['images']} Word media objects remain in the unmodified DOCX archive. Converted or duplicated Word figure and table images are not rendered. The HTML uses the six current SVG figure assets and their validated print PNG derivatives.",
        "",
    ])
    return "\n".join(lines)


def _plain_display_text(text: str) -> str:
    return re.sub(
        r"\[\[cite:([a-z_]+)\]\]",
        lambda match: EXTERNAL_CITATIONS[match.group(1)][0],
        text,
    )


def validate_v2(document: str, markdown: str, ledger: str, data: dict[str, object]) -> None:
    if hashlib.sha256(SOURCE_DOCX.read_bytes()).hexdigest() != EXPECTED_DOCX_SHA256:
        raise AssertionError("Doctor Word source changed")
    if hashlib.sha256(CANONICAL_JSON.read_bytes()).hexdigest() != EXPECTED_CANONICAL_SHA256:
        raise AssertionError("Canonical JSON changed")
    parser = PreservationParser()
    parser.feed(document)
    expected_paragraphs = {str(item["id"]): str(item["raw_visible_text"]) for item in data["paragraphs"]}
    expected_cells = {
        str(cell["id"]): str(cell["raw_visible_text"])
        for table in data["tables"] for row in table["rows"] for cell in row
    }
    expected_comments = {str(item["id"]): str(item["raw_visible_text"]) for item in data["comments"]}
    if parser.paragraphs != expected_paragraphs:
        raise AssertionError("Canonical paragraph source audit is incomplete")
    if parser.cells != expected_cells:
        raise AssertionError("Canonical table-cell source audit is incomplete")
    if parser.comments != expected_comments:
        raise AssertionError("Canonical comment source audit is incomplete")
    if parser.main_figures != ["1", "2", "3", "4"] or parser.supplementary_figures != ["S1", "S2"]:
        raise AssertionError("Figure inventory changed")
    expected_tables = {
        "table-1", "table-2", "table-3", "table-4", "table-5",
        "supplementary-table-s1", "supplementary-table-s2", "supplementary-table-s3",
    }
    if set(parser.technical_table_containers) != expected_tables:
        raise AssertionError(f"Table inventory changed: {parser.technical_table_containers}")
    duplicate_ids = [item for item, count in Counter(parser.ids).items() if count > 1]
    if duplicate_ids:
        raise AssertionError(f"Duplicate HTML IDs: {duplicate_ids}")
    missing_targets = sorted(set(parser.hrefs) - set(parser.ids))
    if missing_targets:
        raise AssertionError(f"Dangling internal links: {missing_targets}")
    if parser.visible_comment_ids or parser.comment_anchor_ids:
        raise AssertionError("Word source comments became visible outstanding comments")
    if parser.revision_highlights or 'class="focus-highlight"' in document:
        raise AssertionError("Legacy yellow body highlights remain")
    underline_matches = re.findall(
        r'<span class="author-review-underline" id="([^"]+)"([^>]*)>(.*?)</span>',
        document,
        flags=re.S,
    )
    expected_specs = [spec for specs in AUTHOR_REVIEW_SPECS.values() for spec in specs]
    actual_underlines = [
        (anchor_id, html.unescape(re.sub(r"<[^>]+>", "", body)))
        for anchor_id, _, body in underline_matches
    ]
    if any('class="citation"' in body for _, _, body in underline_matches):
        raise AssertionError("A citation marker was included inside an author-review underline")
    expected_underlines = [(anchor_id, phrase) for anchor_id, phrase, _, _ in expected_specs]
    if actual_underlines != expected_underlines:
        raise AssertionError(f"Author review underlines changed: {actual_underlines}")
    if len(actual_underlines) != 24 or any(len(text) > 180 for _, text in actual_underlines):
        raise AssertionError("Author review underlines are not phrase sized")
    actual_details = []
    for anchor_id, attributes, _ in underline_matches:
        reason_match = re.search(r'\bdata-review-reason="([^"]*)"', attributes)
        suggestion_match = re.search(r'\bdata-review-suggestion="([^"]*)"', attributes)
        actual_details.append(
            (
                anchor_id,
                html.unescape(reason_match.group(1)) if reason_match else "",
                html.unescape(suggestion_match.group(1)) if suggestion_match else "",
                'data-review-paired="true"' in attributes,
            )
        )
        for required_attribute in ['tabindex="0"', 'aria-describedby="author-review-tooltip"']:
            if required_attribute not in attributes:
                raise AssertionError(f"Author review accessibility attribute is missing from {anchor_id}: {required_attribute}")
    expected_details = [
        (anchor_id, reason, suggestion, anchor_id in AUTHOR_REVIEW_PAIRED)
        for anchor_id, _, reason, suggestion in expected_specs
    ]
    if actual_details != expected_details or any(not reason or not suggestion for _, reason, suggestion, _ in actual_details):
        raise AssertionError(f"Author review tooltip metadata changed: {actual_details}")
    review_list = re.search(r'<details[^>]+id="author-review-list".*?</details>', document, flags=re.S)
    if not review_list or any(f'href="#{anchor_id}"' not in review_list.group() for anchor_id, _ in actual_underlines):
        raise AssertionError("Author review list is incomplete")
    if re.match(r'<details[^>]*\sopen(?:\s|>)', review_list.group()):
        raise AssertionError("Author review list must be collapsed by default")
    if document.count('href="#author-review-list"') != len(actual_underlines) + 1:
        raise AssertionError("Author review backlinks are incomplete")
    blocks = collect_review_blocks(document)
    block_snapshot = "\n".join(f"{block_id}\t{block.text}" for block_id, block in blocks.items())
    block_snapshot_sha256 = hashlib.sha256(block_snapshot.encode("utf-8")).hexdigest()
    if block_snapshot_sha256 != EXPECTED_V200_MANUSCRIPT_BLOCK_TEXT_SHA256:
        raise AssertionError(
            "Visible manuscript text differs from the approved v2.2.0 boundary: "
            f"{block_snapshot_sha256}"
        )
    for paragraph in data["paragraphs"]:
        block_id = str(paragraph["id"])
        source_text = str(paragraph["raw_visible_text"])
        if not source_text or block_id in HIDDEN_SOURCE_BLOCKS or block_id in SECTION_HEADINGS:
            continue
        if block_id not in blocks:
            raise AssertionError(f"Visible physician block missing: {block_id}")
        expected_text = _plain_display_text(REVISED_PARAGRAPHS.get(block_id, source_text))
        if blocks[block_id].text != " ".join(expected_text.split()):
            raise AssertionError(f"Unauthorized prose difference: {block_id}")
    if not blocks["P006"].text.startswith("It is estimated that about 80% of healthcare data are unstructured (Kong, 2019)"):
        raise AssertionError("P006 does not use the source-bounded healthcare data estimate")
    for forbidden_p008 in ["including HIPAA compliance", "approach the cost of manual extraction"]:
        if forbidden_p008 in blocks["P008"].text:
            raise AssertionError(f"Unsupported P008 wording remains: {forbidden_p008}")
    if "In the CORAL benchmark, commercial models outperformed the open model evaluated in that study (Sushil et al., 2024)" not in blocks["P008"].text:
        raise AssertionError("P008 does not attach the model-comparison claim to CORAL")
    if "raises privacy and governance concerns (Wiest et al., 2024)" not in blocks["P008"].text:
        raise AssertionError("P008 did not retain the approved privacy and governance wording")
    if "high concordance" in blocks["P108"].text or "agreement varying by rubric and setting" not in blocks["P108"].text:
        raise AssertionError("P108 does not use the cautious LLM-judge evidence boundary")
    p027_body = re.search(r'id="P027"[^>]*>(.*?)</p>', document, flags=re.S)
    if not p027_body or not re.search(r'Qwen2\.5-32B-Instruct \(<a class="citation" href="#reference-8".*?</a>\) <span class="author-review-underline" id="author-review-14"', p027_body.group(1), flags=re.S):
        raise AssertionError("P027 does not cite Qwen immediately after the model name and before local serving details")
    p114_body = re.search(r'id="P114"[^>]*>(.*?)</p>', document, flags=re.S)
    if not p114_body:
        raise AssertionError("P114 is missing")
    p114_html = p114_body.group(1)
    boundary_checks = [
        ("follow reporting guidance for model and evaluation procedures", 'href="#reference-13"'),
        ("use structured approaches to human evaluation", 'href="#reference-14"'),
        ("evaluate extraction accuracy against expert reference standards", 'href="#reference-15"'),
    ]
    cursor = 0
    for phrase, citation_href in boundary_checks:
        phrase_position = p114_html.find(phrase, cursor)
        citation_position = p114_html.find(citation_href, phrase_position)
        if phrase_position < 0 or citation_position < phrase_position:
            raise AssertionError(f"P114 citation boundary is missing: {phrase}")
        cursor = citation_position
    if 'id="author-review-15d"' not in p114_html or 'href="#reference-' in p114_html[p114_html.find('id="author-review-15d"'):]:
        raise AssertionError("P114 dataset and cross-model recommendation must remain uncited by the three frameworks")
    visible_lower = parser.visible_text.lower()
    if "difference from 50%" in visible_lower:
        raise AssertionError("Deleted difference-from-50-percent clause remains visible")
    if "a always displayed the harness" in visible_lower or "fixed position mapping" in visible_lower:
        raise AssertionError("Deleted fixed A/B order disclosure remains visible")
    if "harness was always displayed as a" in visible_lower or "randomized placement" in visible_lower:
        raise AssertionError("The rejected long presentation limitation remains visible")
    reference_entries = re.findall(
        r'<li id="reference-(\d+)" data-reference-key="([^"]+)">',
        document,
    )
    expected_reference_entries = [
        (str(index), key) for index, key in enumerate(FORMAL_REFERENCE_ORDER, 1)
    ]
    if reference_entries != expected_reference_entries:
        raise AssertionError(f"Formal reference order changed: {reference_entries}")
    citation_targets = re.findall(r'<a class="citation" href="#reference-(\d+)"', document)
    valid_reference_targets = {str(index) for index in range(1, len(FORMAL_REFERENCE_ORDER) + 1)}
    if not citation_targets or set(citation_targets) != valid_reference_targets:
        raise AssertionError(
            "Every formal reference must be cited and every citation must target a formal reference: "
            f"{citation_targets}"
        )
    first_seen_targets = list(dict.fromkeys(citation_targets))
    if first_seen_targets != [str(index) for index in range(1, len(FORMAL_REFERENCE_ORDER) + 1)]:
        raise AssertionError(f"Formal references are not numbered by first citation: {first_seen_targets}")
    if re.search(r'<a[^>]+class="[^"]*\bexternal-citation\b', document):
        raise AssertionError("Inline citations must link to the formal reference list, not directly off site")
    references_match = re.search(
        r'<section class="fold references custom-fold is-collapsed" id="references" data-origin="technical-insert">.*?</section>',
        document,
        flags=re.S,
    )
    if (
        not references_match
        or '<button class="fold-toggle" type="button" aria-expanded="false" aria-controls="references-body">References</button>' not in references_match.group()
        or '<div class="fold-body" id="references-body">' not in references_match.group()
    ):
        raise AssertionError("The formal reference list is missing or not collapsed by default")
    discussion_position = document.find('id="section-discussion"')
    references_position = document.find('id="references"')
    supplement_position = document.find('id="supplementary-material"')
    if not (discussion_position < references_position < supplement_position):
        raise AssertionError("References must follow Discussion and precede Supplementary material")
    expected_external_urls = [
        EXTERNAL_CITATIONS[key][1] for key in FORMAL_REFERENCE_ORDER
    ] + [entry[1] for entry in LITERATURE_ENTRIES]
    actual_external_urls = [link["href"] for link in parser.external_links]
    if Counter(actual_external_urls) != Counter(expected_external_urls):
        raise AssertionError("External links differ from the formal-reference and author-workspace registries")
    for link in parser.external_links:
        if link.get("target") != "_blank" or link.get("rel") != "noopener" or not link.get("title") or not link.get("aria-label"):
            raise AssertionError(f"External link lacks safe accessible attributes: {link.get('href')}")
    formal_dois = [
        EXTERNAL_CITATIONS[key][1].removeprefix("https://doi.org/").casefold()
        for key in FORMAL_REFERENCE_ORDER
        if EXTERNAL_CITATIONS[key][1].startswith("https://doi.org/")
    ]
    if len(formal_dois) != len(set(formal_dois)):
        raise AssertionError("The formal reference list contains duplicate DOI values")
    expected_literature_order = [str(index) for index in sorted(USED_LITERATURE_ENTRY_NUMBERS)] + [
        str(index) for index in range(1, len(LITERATURE_ENTRIES) + 1)
        if index not in USED_LITERATURE_ENTRY_NUMBERS
    ]
    if parser.literature_entries != expected_literature_order:
        raise AssertionError("The grouped 30-entry author literature workspace is incomplete")
    literature_match = re.search(
        r'<details class="fold literature-workspace" id="literature-workspace">.*?</details>',
        document,
        flags=re.S,
    )
    if not literature_match or "<h3>Used in the manuscript</h3>" not in literature_match.group() or "<h3>Background, not cited</h3>" not in literature_match.group():
        raise AssertionError("The author literature workspace groups are incomplete")
    if "<ol>" in literature_match.group():
        raise AssertionError("The author-only literature workspace must not create a second numbered reference list")
    expected_citations_by_block = {
        "P024": ["4", "7"],
        "P027": ["8"],
        "P114": ["13", "14", "15"],
        "supplement-data-access": ["7"],
    }
    for block_id, expected_targets in expected_citations_by_block.items():
        block_match = re.search(rf'id="{re.escape(block_id)}"[^>]*>(.*?)</p>', document, flags=re.S)
        if not block_match:
            raise AssertionError(f"Cited block is missing: {block_id}")
        actual_targets = re.findall(r'href="#reference-(\d+)"', block_match.group(1))
        if actual_targets != expected_targets:
            raise AssertionError(f"Citation targets changed in {block_id}: {actual_targets}")
    if "Prespecified core fields used in the exploratory field analysis" not in document:
        raise AssertionError("Supplementary Table S1 retains the incorrect primary-analysis caption")
    if "The blue scale encodes kappa" not in document or "The green scale encodes kappa" in document:
        raise AssertionError("Figure 3 caption does not match the approved blue kappa scale")
    if "Fourteen entries in this workspace are cited in the manuscript. The formal reference list also cites the CORAL dataset record" not in document:
        raise AssertionError("The author literature workspace does not explain the 14 literature plus 1 dataset source split")
    for required_reference_text in [
        "Findings of the Association for Computational Linguistics: EMNLP 2025",
        "Proceedings of the 23rd Workshop on Biomedical Natural Language Processing",
        "2026;9(1):878",
    ]:
        if required_reference_text not in document:
            raise AssertionError(f"Verified formal reference metadata is missing: {required_reference_text}")
    if "utm_source=" in document or "fromPaywallRec=" in document:
        raise AssertionError("Tracking parameters remain in rendered HTML")
    for number in ["1", "2", "3", "4", "S1", "S2"]:
        if f'id="figure-{number.lower()}"' not in document:
            raise AssertionError(f"Figure is missing: {number}")
    if "Version 2.3.0 · November 18, 2026" not in document or "draft v2.3.0" not in document:
        raise AssertionError("v2.3.0 metadata is missing")
    if 'id="version-2-3-0"' not in document or not re.search(r'<details class="version-entry" id="version-2-3-0"[^>]* open>', document):
        raise AssertionError("v2.3.0 history entry is missing or closed")
    if "Unified the palette across Figures 1 to 4, changed Figure 3 to a blue kappa scale, and completed the formal References and Supplement citation audit." not in document:
        raise AssertionError("v2.3.0 history is incomplete")
    for required_mobile_css in [
        ".figure{max-width:100%;margin-left:0;margin-right:0;overflow-x:auto",
        ".figure .figure-screen{width:700px;max-width:none}",
        ".figure{max-width:none;margin:14px 0 18px;overflow:visible}",
    ]:
        if required_mobile_css not in document:
            raise AssertionError(f"v2.3.0 figure overflow CSS is missing: {required_mobile_css}")
    for required_tooltip_code in ["initializeAuthorReviewTooltips", "role','tooltip", "为什么需要复核", "建议改为", "event.key==='Escape'", "window.innerWidth-width-margin"]:
        if required_tooltip_code not in document:
            raise AssertionError(f"Author review tooltip implementation is incomplete: {required_tooltip_code}")
    if "P080" not in document or re.search(r'<p[^>]+id="P080"', document):
        raise AssertionError("Duplicate Word Table 2 label was not retained only as source audit")
    if len(markdown.split()) < 3500 or len(ledger.splitlines()) < 200:
        raise AssertionError("Generated audit artifacts are unexpectedly short")
    if len(document.encode("utf-8")) >= 209_715_200:
        raise AssertionError("HTML exceeds 200 MiB")


def main() -> None:
    data = load_canonical()
    document, markdown = build_html(data)
    ledger = build_preservation_ledger(data)
    validate_v2(document, markdown, ledger, data)
    SOURCE_MD.write_text(markdown, encoding="utf-8")
    OUTPUT_HTML.write_text(document, encoding="utf-8")
    PRESERVATION_LEDGER.write_text(ledger, encoding="utf-8")
    print(f"Wrote {SOURCE_MD}")
    print(f"Wrote {OUTPUT_HTML}")
    print(f"Wrote {PRESERVATION_LEDGER}")
    reused_words, revised_words, reuse_ratio = introduction_content_word_reuse(data)
    print(f"Introduction physician-language content-word reuse: {reused_words}/{revised_words} ({reuse_ratio:.2%}).")
    cell_count = sum(len(row) for table in data["tables"] for row in table["rows"])
    print(f"Preserved {len(data['paragraphs'])}/{len(data['paragraphs'])} paragraphs, {cell_count}/{cell_count} native-table cells, and {len(data['comments'])}/{len(data['comments'])} comments; rendered 4 main and 2 supplementary figures.")


if __name__ == "__main__":
    main()
