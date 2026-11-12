# -*- coding: utf-8 -*-
"""Verify the generated Lab 5 report against saved artifacts."""
from __future__ import annotations

import json
import re
from pathlib import Path

import docx
import pymupdf

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验5/分析"
REPORT_DIR = PROJECT / "实验报告/实验5"
DOCX = REPORT_DIR / "实验5_正式报告.docx"
PDF = REPORT_DIR / "实验5_正式报告.pdf"
OUT = ANALYSIS / "Lab5_report_check.json"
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
    selection = json.loads((ANALYSIS / "grid_selection.json").read_text(encoding="utf-8"))
    selected_grid = {entry["tag"] for entry in selection.values()}
    latest = {}
    for item in (PROJECT / "实验结果/实验5/runs").glob("*/summary.json"):
        summary = json.loads(item.read_text(encoding="utf-8"))
        tag = summary.get("tag")
        if not tag:
            continue
        if tag.startswith("grid_") and tag not in selected_grid:
            continue
        stamp = item.stat().st_mtime
        if tag not in latest or stamp > latest[tag][0]:
            latest[tag] = (stamp, summary["run_id"])
    return {tag: run_id for tag, (_, run_id) in latest.items()}


def main() -> None:
    e1 = load("E1_index.json")
    e2 = load("E2_null_model.json")
    e3 = load("E3_depth.json")
    answers = load("Q1_Q5_answers.json")
    document = docx.Document(str(DOCX))
    text = document_text(document)
    runs = registry()
    missing_runs = [f"{tag}:{run_id}" for tag, run_id in runs.items() if run_id not in text]
    checks = {
        "docx_exists": DOCX.is_file(),
        "pdf_exists": PDF.is_file(),
        "has_six_sections": all(f"{index} " in text for index in range(1, 7)),
        "table_count": len(document.tables),
        "figure_count": len(document.inline_shapes),
        "full_run_ids_embedded": len(missing_runs) == 0,
        "missing_run_ids": missing_runs,
        "e2_mean_delta_present": f"{e2['mean_delta']:.4f}" in text,
        "e3_lstar_present": f"l* = {e3['lstar']['depth']}" in text,
        "e1_gtop_present": f"{e1['Gtop_gcn']:+.4f}" in text,
        "q1_q5_present": all(f"Q{index}." in text for index in range(1, 6)),
        "no_chinese": not bool(CJK.search(text)),
        "gost_table_captions": all(f"Таблица {index} —" in text for index in range(1, 6))
        and not re.search(r"Таблица [1-5]\.", text),
        "e3_heuristic_wording": "эвристическая диагностика" in text
        and "0.5 dex" in text
        and "не причинное доказательство" in text,
    }
    docx_pages, docx_error = docx_page_count(DOCX)
    pdf = pymupdf.open(str(PDF)) if PDF.is_file() else None
    pdf_pages = pdf.page_count if pdf is not None else None
    short_pages = []
    if pdf is not None:
        for page_index in range(pdf.page_count):
            page_text = pdf[page_index].get_text("text").strip()
            # The cover is deliberately sparse; every other page must carry
            # substantive text, so a near-blank page is a layout defect.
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
            "page_counts_match": docx_pages is not None and pdf_pages is not None and docx_pages == pdf_pages,
            "no_short_pages": len(short_pages) == 0,
            "min_pages": pdf_pages is not None and pdf_pages >= 8,
            "no_duplicate_template_heading": "1 Профиль и конфигурация" not in text,
        }
    )
    checks["passed"] = all(
        [
            checks["docx_exists"],
            checks["pdf_exists"],
            checks["has_six_sections"],
            checks["table_count"] >= 5,
            checks["figure_count"] >= 6,
            checks["full_run_ids_embedded"],
            checks["e2_mean_delta_present"],
            checks["e3_lstar_present"],
            checks["e1_gtop_present"],
            checks["q1_q5_present"],
            checks["no_chinese"],
            checks["gost_table_captions"],
            checks["e3_heuristic_wording"],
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
