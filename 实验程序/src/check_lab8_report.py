# -*- coding: utf-8 -*-
"""Verify the generated Lab 8 report against saved artifacts."""
from __future__ import annotations

import json
import re
from pathlib import Path

import docx
import pymupdf

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验8/分析"
REPORT_DIR = PROJECT / "实验报告/实验8"
DOCX = REPORT_DIR / "实验8_正式报告.docx"
PDF = REPORT_DIR / "实验8_正式报告.pdf"
OUT = ANALYSIS / "Lab8_report_check.json"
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
            document = word.Documents.Open(str(path), ConfirmConversions=False,
                                           ReadOnly=True, AddToRecentFiles=False)
            pages = int(document.ComputeStatistics(2))
            document.Close(False)
        finally:
            word.Quit()
        return pages, None
    except Exception as error:  # noqa: BLE001
        return None, repr(error)


def registry() -> dict:
    latest = {}
    root = PROJECT / "实验结果/实验8/runs"
    for item in root.glob("*/summary.json") if root.is_dir() else []:
        summary = json.loads(item.read_text(encoding="utf-8"))
        latest[summary.get("stage", item.parent.name)] = summary["run_id"]
    return latest


def main() -> None:
    e1 = load("E1_summary.json")
    e2 = load("E2_summary.json")
    e3 = load("E3_summary.json")
    ood = load("Lab8_ood_summary.json")
    profile_cnn = load("reliability_cnn_seed1.json")
    fpr_details = profile_cnn["ood"]["svhn"]["t1"]["umsp"]["fpr_at_95_details"]
    document = docx.Document(str(DOCX))
    text = document_text(document)
    runs = registry()
    missing = [f"{stage}:{run_id}" for stage, run_id in runs.items() if run_id not in text]
    checks = {
        "docx_exists": DOCX.is_file(),
        "pdf_exists": PDF.is_file(),
        "has_six_sections": all(f"{index} " in text for index in range(1, 7)),
        "table_count": len(document.tables),
        "figure_count": len(document.inline_shapes),
        "full_run_ids_embedded": not missing,
        "missing_run_ids": missing,
        "e1_ece_present": f"{e1['rows'][0]['test_t1']['ece']['value']:.4f}" in text,
        "e2_mean_delta_present": f"{e2['difference']['mean']:+.5f}" in text,
        "e3_pgd_present": f"{e3['rows'][0]['pgd']['accuracy']:.4f}" in text,
        "ood_auroc_present": (
            f"{profile_cnn['ood']['svhn']['t1']['umsp']['auroc']:.4f}" in text
            and str(ood["rows"][0]["num_ood"]) in text
        ),
        "fpr95_present": (
            f"{fpr_details['id_fpr']:.4f}" in text
            and f"{fpr_details['ood_tpr']:.4f}" in text
            and "TPR" in text
        ),
        "correction_present": "Исправление протокола" in text,
        "old_fpr95_absent": "0.0346" not in text and "0.0513" not in text,
        "undefined_present": "Неопределённые комбинации" in text,
        "no_old_ood_english": "OOD data not available" not in text,
        "no_chinese": not bool(CJK.search(text)),
        "no_python_booleans": "True" not in text and "False" not in text,
    }
    section = document.sections[0]
    body_count = sum(
        1 for paragraph in document.paragraphs
        if paragraph.text.strip()
        and paragraph.style.name.startswith("Normal")
        and any(run.font.name == "Times New Roman" and run.font.size and run.font.size.pt == 14
                for run in paragraph.runs)
    )
    checks["style"] = {
        "page_width_pt": round(section.page_width.pt, 1),
        "page_height_pt": round(section.page_height.pt, 1),
        "margins_mm": [round(section.left_margin.mm, 1), round(section.right_margin.mm, 1),
                       round(section.top_margin.mm, 1), round(section.bottom_margin.mm, 1)],
        "body_paragraphs_tnr14": body_count,
    }
    checks["style_ok"] = bool(
        abs(section.page_width.pt - 595.3) < 1.0
        and abs(section.page_height.pt - 841.9) < 1.0
        and body_count >= 20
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
        "min_pages": pdf_pages is not None and pdf_pages >= 8,
        "no_duplicate_template_heading": "1 Профиль и конфигурация" not in text,
    })
    checks["passed"] = all([
        checks["docx_exists"], checks["pdf_exists"], checks["has_six_sections"],
        checks["table_count"] >= 6, checks["figure_count"] >= 5,
        checks["full_run_ids_embedded"], checks["e1_ece_present"],
        checks["e2_mean_delta_present"], checks["e3_pgd_present"],
        checks["ood_auroc_present"], checks["fpr95_present"],
        checks["correction_present"], checks["old_fpr95_absent"],
        checks["undefined_present"], checks["no_old_ood_english"],
        checks["no_chinese"], checks["no_python_booleans"],
        checks["style_ok"], checks["page_counts_match"], checks["no_short_pages"],
        checks["min_pages"], checks["no_duplicate_template_heading"],
    ])
    OUT.write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
