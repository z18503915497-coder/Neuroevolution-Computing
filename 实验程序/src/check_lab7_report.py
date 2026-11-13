# -*- coding: utf-8 -*-
"""Verify the generated Lab 7 report against saved artifacts."""
from __future__ import annotations

import json
import re
from pathlib import Path

import docx
import pymupdf

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验7/分析"
REPORT_DIR = PROJECT / "实验报告/实验7"
DOCX = REPORT_DIR / "实验7_正式报告.docx"
PDF = REPORT_DIR / "实验7_正式报告.pdf"
OUT = ANALYSIS / "Lab7_report_check.json"
CJK = re.compile(r"[一-鿿]")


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
            document = word.Documents.Open(str(path), ConfirmConversions=False, ReadOnly=True, AddToRecentFiles=False)
            pages = int(document.ComputeStatistics(2))
            document.Close(False)
        finally:
            word.Quit()
        return pages, None
    except Exception as error:  # noqa: BLE001
        return None, repr(error)


def registry() -> dict:
    latest = {}
    for item in (PROJECT / "实验结果/实验7/runs").glob("*/summary.json"):
        summary = json.loads(item.read_text(encoding="utf-8"))
        tag = summary.get("tag")
        if not tag:
            continue
        stamp = item.stat().st_mtime
        if tag not in latest or stamp > latest[tag][0]:
            latest[tag] = (stamp, summary["run_id"])
    return {tag: run_id for tag, (_, run_id) in latest.items()}


def main() -> None:
    e1 = load("E1_summary.json")
    e2 = load("E2_summary.json")
    e3 = load("E3_comparison.json")
    answers = load("Q1_Q5_answers.json")
    freeze = load("E3_freeze.json")
    full_val = load("Lab7_full_val_lsimple.json")
    document = docx.Document(str(DOCX))
    text = document_text(document)
    runs = registry()
    tags = ["e1_linear", "e1_cosine"]
    tags += [f"e3_cosine_s{seed}" for seed in (1, 2, 3)]
    tags += [f"e3_linear_s{seed}" for seed in (1, 2, 3)]
    tags += ["q1_T5000"]
    missing = [f"{tag}:{runs[tag]}" for tag in tags if tag not in runs or runs[tag] not in text]
    section = document.sections[0]
    body_count = sum(
        1
        for paragraph in document.paragraphs
        if paragraph.text.strip()
        and paragraph.style.name.startswith("Normal")
        and any(run.font.name == "Times New Roman" and run.font.size and run.font.size.pt == 14 for run in paragraph.runs)
    )
    linear = next(row for row in e1["rows"] if row["schedule"] == "linear")
    cosine = next(row for row in e1["rows"] if row["schedule"] == "cosine")
    full_linear = next(row for row in full_val["rows"] if row["tag"] == "e1_linear")
    full_cosine = next(row for row in full_val["rows"] if row["tag"] == "e1_cosine")
    checks = {
        "docx_exists": DOCX.is_file(),
        "pdf_exists": PDF.is_file(),
        "has_six_sections": all(f"{index} " in text for index in range(1, 7)),
        "table_count": len(document.tables),
        "figure_count": len(document.inline_shapes),
        "full_run_ids_embedded": not missing,
        "missing_run_ids": missing,
        "target_present": freeze["target"]["M"] == 8 and "M = 8" in text,
        "alpha_bar_linear_present": f"{linear['alpha_bar_T']:.2e}" in text or f"{linear['alpha_bar_T']:.1e}" in text,
        "alpha_bar_cosine_present": f"{cosine['alpha_bar_T']:.2e}" in text or f"{cosine['alpha_bar_T']:.1e}" in text,
        "selected_K_present": str(e2["selected_K"]) in text,
        "e3_mean_delta_present": f"{e3['difference']['mean']:+.5f}" in text,
        "q1_q5_present": all(f"Q{index}." in text for index in range(1, 6)),
        "full_val_uniform_present": (
            f"{full_linear['uniform_t']['lsimple']:.4f}" in text
            and f"{full_cosine['uniform_t']['lsimple']:.4f}" in text
        ),
        "full_val_legacy_present": (
            f"{full_linear['legacy_log_grid']['lsimple']:.4f}" in text
            and f"{full_cosine['legacy_log_grid']['lsimple']:.4f}" in text
        ),
        "full_val_protocol_present": (
            "Uniform{1,...,T}" in text
            and f"{full_val['settings']['draws_per_point']} независимых t" in text
        ),
        "no_chinese": not bool(CJK.search(text)),
        "no_python_booleans": "True" not in text and "False" not in text,
        "gost_table_captions": all(f"Таблица {index} —" in text for index in range(1, 8))
        and not re.search(r"Таблица [1-7]\\.", text),
        "style": {
            "page_width_pt": round(section.page_width.pt, 1),
            "page_height_pt": round(section.page_height.pt, 1),
            "margins_mm": [
                round(section.left_margin.mm, 1), round(section.right_margin.mm, 1),
                round(section.top_margin.mm, 1), round(section.bottom_margin.mm, 1),
            ],
            "body_paragraphs_tnr14": body_count,
        },
    }
    checks["style_ok"] = bool(
        abs(section.page_width.pt - 595.3) < 1.0
        and abs(section.page_height.pt - 841.9) < 1.0
        and body_count >= 25
        and abs(section.left_margin.mm - 30.0) < 1.0
        and abs(section.right_margin.mm - 15.0) < 1.0
        and abs(section.top_margin.mm - 20.0) < 1.0
        and abs(section.bottom_margin.mm - 20.0) < 1.0
    )
    docx_pages, docx_error = docx_page_count(DOCX)
    pdf = pymupdf.open(str(PDF)) if PDF.is_file() else None
    pdf_pages = pdf.page_count if pdf is not None else None
    short_pages = []
    if pdf is not None:
        for page_index in range(pdf.page_count):
            page_text = pdf[page_index].get_text("text").strip()
            if len(page_text) < (40 if page_index == 0 else 200):
                short_pages.append({"page": page_index + 1, "chars": len(page_text)})
        pdf.close()
    checks.update({
        "docx_pages": docx_pages,
        "docx_page_error": docx_error,
        "pdf_pages": pdf_pages,
        "short_pages": short_pages,
        "page_counts_match": docx_pages is not None and pdf_pages is not None and docx_pages == pdf_pages,
        "no_short_pages": not short_pages,
        "min_pages": pdf_pages is not None and pdf_pages >= 10,
        "no_duplicate_template_heading": "1 Профиль и конфигурация" not in text,
    })
    checks["passed"] = all([
        checks["docx_exists"], checks["pdf_exists"], checks["has_six_sections"],
        checks["table_count"] >= 6, checks["figure_count"] >= 8,
        checks["full_run_ids_embedded"], checks["target_present"],
        checks["alpha_bar_linear_present"], checks["alpha_bar_cosine_present"],
        checks["selected_K_present"], checks["e3_mean_delta_present"],
        checks["q1_q5_present"], checks["full_val_uniform_present"],
        checks["full_val_legacy_present"], checks["full_val_protocol_present"],
        checks["no_chinese"], checks["no_python_booleans"],
        checks["gost_table_captions"], checks["style_ok"],
        checks["page_counts_match"], checks["no_short_pages"], checks["min_pages"],
        checks["no_duplicate_template_heading"],
    ])
    OUT.write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
