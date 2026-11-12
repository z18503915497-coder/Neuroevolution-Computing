# -*- coding: utf-8 -*-
"""Verify the generated Lab 6 report against saved artifacts."""
from __future__ import annotations

import json
import re
from pathlib import Path

import docx
import pymupdf

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验6/分析"
REPORT_DIR = PROJECT / "实验报告/实验6"
DOCX = REPORT_DIR / "实验6_正式报告.docx"
PDF = REPORT_DIR / "实验6_正式报告.pdf"
OUT = ANALYSIS / "Lab6_report_check.json"
CJK = re.compile(r"[一-鿿]")
ENGLISH_SENTENCES = [
    "no eta satisfied",
    "smallest depth after which",
    "DK decreases",
    "With the sigma",
    "short-run",
    "the first visible departure",
]


def load(name):
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


def document_text(document) -> str:
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def docx_page_count(path: Path):
    try:
        import win32com.client as win32

        word = win32.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        word.AutomationSecurity = 3
        try:
            document = word.Documents.Open(
                str(path), ConfirmConversions=False, ReadOnly=True, AddToRecentFiles=False
            )
            pages = int(document.ComputeStatistics(2))
            document.Close(False)
        finally:
            word.Quit()
        return pages, None
    except Exception as error:  # noqa: BLE001
        return None, repr(error)


def registry() -> dict:
    latest = {}
    for item in (PROJECT / "实验结果/实验6/runs").glob("*/summary.json"):
        summary = json.loads(item.read_text(encoding="utf-8"))
        tag = summary.get("tag")
        if not tag:
            continue
        stamp = item.stat().st_mtime
        if tag not in latest or stamp > latest[tag][0]:
            latest[tag] = (stamp, summary["run_id"])
    return {tag: run_id for tag, (_, run_id) in latest.items()}


def style_checks(document) -> dict:
    section = document.sections[0]
    body_paragraphs = [
        paragraph
        for paragraph in document.paragraphs
        if paragraph.text.strip() and paragraph.style.name.startswith("Normal")
    ]
    body_font_ok = 0
    for paragraph in body_paragraphs:
        for run in paragraph.runs:
            if (
                run.font.name == "Times New Roman"
                and run.font.size is not None
                and run.font.size.pt == 14
            ):
                body_font_ok += 1
                break
    return {
        "page_width_pt": round(section.page_width.pt, 1),
        "page_height_pt": round(section.page_height.pt, 1),
        "margins_mm": [
            round(section.left_margin.mm, 1),
            round(section.right_margin.mm, 1),
            round(section.top_margin.mm, 1),
            round(section.bottom_margin.mm, 1),
        ],
        "body_paragraphs_tnr14": body_font_ok,
        "a4": abs(section.page_width.pt - 595.3) < 1.0
        and abs(section.page_height.pt - 841.9) < 1.0,
    }


def main() -> None:
    e1 = load("E1_summary.json")
    e2 = load("E2_summary.json")
    e3 = load("E3_comparison.json")
    answers = load("Q1_Q5_answers.json")
    freeze = load("E3_freeze.json")
    limits = load("Lab6_energy_limits.json")
    noise = load("E3_sampling_noise.json")
    document = docx.Document(str(DOCX))
    text = document_text(document)
    runs = registry()
    required_tags = ["e1_ebm"] + [f"e2_flow_kf{kf}" for kf in (2, 4, 8, 16)]
    required_tags += [f"e3_ebm_s{seed}" for seed in (1, 2, 3)]
    required_tags += [f"e3_flow_s{seed}" for seed in (1, 2, 3)]
    missing_runs = [
        f"{tag}:{runs[tag]}" for tag in required_tags if tag not in runs or runs[tag] not in text
    ]
    styles = style_checks(document)
    two_case = next(case for case in limits["cases"] if case["target"] == "two_blobs")
    four_case = next(case for case in limits["cases"] if case["target"] == "four_corners")
    checks = {
        "docx_exists": DOCX.is_file(),
        "pdf_exists": PDF.is_file(),
        "has_five_sections": all(f"{index} " in text for index in range(1, 6)),
        "table_count": len(document.tables),
        "figure_count": len(document.inline_shapes),
        "full_run_ids_embedded": len(missing_runs) == 0,
        "missing_run_ids": missing_runs,
        "target_present": freeze["target"] in text,
        "selected_eta_present": f"{freeze['selected_eta_from_E1']:g}" in text,
        "selected_kf_present": f"Kf = {freeze['selected_kf_from_E2']}" in text,
        "e1_variance_present": f"{e1['variance_rows'][-1]['predicted_variance']:.4f}" in text,
        "e3_mean_delta_present": f"{e3['difference_mmd2']['mean']:+.4f}" in text,
        "bridge_values_present": all(
            f"{row['true_log_p']:.3f}" in text for row in e3["bridge"]
        ),
        "e3_conclusion_present": e3["difference_mmd2"]["conclusion_ru"] in text,
        "q1_q5_present": all(f"Q{index}." in text for index in range(1, 6)),
        "no_chinese": not bool(CJK.search(text)),
        "gost_table_captions": all(f"Таблица {index} —" in text for index in range(1, 14))
        and not re.search(r"Таблица (1[0-3]|[1-9])\\.", text),
        "no_python_booleans": "True" not in text and "False" not in text,
        "no_negative_zero": "-0.0000" not in text,
        "near_zero_marker": "≈0" in text,
        "mmd_unbiased_note": "несмещённ" in text and "отрицательными" in text,
        "q1_direction": "DK растёт с η" in text,
        "energy_bound_two_blobs": (
            f"{two_case['true_log_ratio']:.4f}" in text
            and f"{two_case['max_energy_contrast']:.4f}" in text
        ),
        "energy_bound_four_corners": (
            f"{four_case['true_log_ratio']:.4f}" in text
            and f"{four_case['max_energy_contrast']:.4f}" in text
        ),
        "expressiveness_vs_sampling": "ограничение представления" in text
        and "короткой цепи" in text,
        "sampling_noise_section": "Устойчивость к семени сэмплирования" in text
        and str(noise["all_cross_deltas"]["count"]) in text
        and "0.001793" in text,
        "eta_protocol_note": "test не для выбора" in text and "тот же η = 0.02" in text,
        "no_english_sentences": not any(phrase in text for phrase in ENGLISH_SENTENCES),
        "style": styles,
        "style_ok": bool(
            styles["a4"]
            and styles["body_paragraphs_tnr14"] >= 30
            and abs(styles["margins_mm"][0] - 30.0) < 1.0
            and abs(styles["margins_mm"][1] - 15.0) < 1.0
            and abs(styles["margins_mm"][2] - 20.0) < 1.0
            and abs(styles["margins_mm"][3] - 20.0) < 1.0
        ),
    }
    docx_pages, docx_error = docx_page_count(DOCX)
    pdf = pymupdf.open(str(PDF)) if PDF.is_file() else None
    pdf_pages = pdf.page_count if pdf is not None else None
    short_pages = []
    if pdf is not None:
        for page_index in range(pdf.page_count):
            page_text = pdf[page_index].get_text("text").strip()
            threshold = 40 if page_index == 0 else 200
            if len(page_text) < threshold:
                short_pages.append({"page": page_index + 1, "chars": len(page_text)})
        pdf.close()
    checks.update(
        {
            "docx_pages": docx_pages,
            "docx_page_error": docx_error,
            "pdf_pages": pdf_pages,
            "short_pages": short_pages,
            "page_counts_match": docx_pages is not None
            and pdf_pages is not None
            and docx_pages == pdf_pages,
            "no_short_pages": len(short_pages) == 0,
            "min_pages": pdf_pages is not None and pdf_pages >= 10,
            "no_duplicate_template_heading": "1 Профиль и конфигурация" not in text,
        }
    )
    checks["passed"] = all(
        [
            checks["docx_exists"],
            checks["pdf_exists"],
            checks["has_five_sections"],
            checks["table_count"] >= 13,
            checks["figure_count"] >= 5,
            checks["full_run_ids_embedded"],
            checks["target_present"],
            checks["selected_eta_present"],
            checks["selected_kf_present"],
            checks["e1_variance_present"],
            checks["e3_mean_delta_present"],
            checks["bridge_values_present"],
            checks["e3_conclusion_present"],
            checks["q1_q5_present"],
            checks["no_chinese"],
            checks["gost_table_captions"],
            checks["no_python_booleans"],
            checks["no_negative_zero"],
            checks["near_zero_marker"],
            checks["mmd_unbiased_note"],
            checks["q1_direction"],
            checks["energy_bound_two_blobs"],
            checks["energy_bound_four_corners"],
            checks["expressiveness_vs_sampling"],
            checks["sampling_noise_section"],
            checks["eta_protocol_note"],
            checks["no_english_sentences"],
            checks["style_ok"],
            checks["page_counts_match"],
            checks["no_short_pages"],
            checks["min_pages"],
            checks["no_duplicate_template_heading"],
        ]
    )
    OUT.write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
