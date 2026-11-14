# -*- coding: utf-8 -*-
"""Check the Lab 9 report structure, page count and numeric traceability."""
from __future__ import annotations

import json
from pathlib import Path

import docx
from pypdf import PdfReader

PROJECT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT / "实验报告/实验9"
DOCX = REPORT_DIR / "实验9_正式报告.docx"
PDF = REPORT_DIR / "实验9_正式报告.pdf"
ANALYSIS = PROJECT / "实验结果/实验9/分析"


def main() -> dict:
    document = docx.Document(str(DOCX))
    paragraph_text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    table_text = "\n".join(
        cell.text
        for table in document.tables
        for row in table.rows
        for cell in row.cells
    )
    text = paragraph_text + "\n" + table_text
    reader = PdfReader(str(PDF))
    pages = len(reader.pages)
    page_texts = [page.extract_text() or "" for page in reader.pages]
    short_pages = [index + 1 for index, value in enumerate(page_texts)
                   if len(value.strip()) < 80 and index > 0]

    required_sections = [
        "1 Профиль и протокол",
        "2 E1",
        "3 E2",
        "4 E3",
        "5 Ответы на контрфактические вопросы",
        "6 Ограничения",
        "Приложение A",
    ]
    missing_sections = [section for section in required_sections if section not in text]

    search = json.loads((ANALYSIS / "E1_search.json").read_text(encoding="utf-8"))
    main_result = json.loads((ANALYSIS / "E1_main.json").read_text(encoding="utf-8"))
    e2 = json.loads((ANALYSIS / "E2.json").read_text(encoding="utf-8"))
    e3 = json.loads((ANALYSIS / "E3.json").read_text(encoding="utf-8"))
    answers = json.loads((ANALYSIS / "Q1_Q5.json").read_text(encoding="utf-8"))
    audit = json.loads((ANALYSIS / "Lab9_audit.json").read_text(encoding="utf-8"))

    run_ids = [e2["audio_cnn_run"]]
    for name in ("video", "audio", "early", "gated", "late"):
        run_ids.append(search["models"][name]["run_id"])
    for name in ("ctrl_video", "ctrl_audio"):
        run_ids.append(search["controls"][name]["run_id"])
    for seed in (1, 2, 3):
        run_ids.append(main_result["runs"][str(seed)]["F"]["run_id"])
        run_ids.append(main_result["runs"][str(seed)]["U"]["run_id"])
    run_ids.append(e2["models"]["gated_dropout"]["run_id"])
    run_ids.append(answers["Q2"]["double_control_run"])
    missing_run_ids = [run_id for run_id in run_ids if run_id not in text]

    key_numbers = [
        "0.4670", "0.0689", "0.0714", "0.0164",
        "0.0195", "0.0046", "0.3856", "0.1270",
        "0.1400", "0.4386", "0.69", "0.5135",
        "105 проверок", "103 пройдены", "−0.26581333",
        "−0.17335359", "−0.25861407", "−0.25684847",
        "средний gate",
    ]
    missing_numbers = [value for value in key_numbers if value not in text]
    table7_pages = [index + 1 for index, value in enumerate(page_texts) if "Таблица 7" in value]
    table7_single_page = (
        len(table7_pages) == 1
        and "late (λ=1/2)" in page_texts[table7_pages[0] - 1]
        and "0.6885" in page_texts[table7_pages[0] - 1]
    )

    body_paragraphs = 0
    bad_font = 0
    for paragraph in document.paragraphs:
        if not paragraph.text.strip():
            continue
        body_paragraphs += 1
        for run in paragraph.runs:
            if run.font.name and run.font.name not in {"Times New Roman", "Courier New"}:
                bad_font += 1
                break

    checks = {
        "pdf_pages": pages,
        "docx_paragraphs": len(document.paragraphs),
        "tables": len(document.tables),
        "inline_shapes": len(document.inline_shapes),
        "short_pages_excluding_cover": short_pages,
        "missing_sections": missing_sections,
        "run_id_total": len(run_ids),
        "missing_run_ids": missing_run_ids,
        "missing_key_numbers": missing_numbers,
        "audit_passed": bool(audit["passed"]),
        "bad_font_paragraphs": bad_font,
        "table7_pages": table7_pages,
        "table7_single_page": table7_single_page,
    }
    checks["passed"] = bool(
        pages >= 8
        and not short_pages
        and not missing_sections
        and not missing_run_ids
        and not missing_numbers
        and audit["passed"]
        and len(document.tables) >= 7
        and len(document.inline_shapes) >= 6
        and table7_single_page
    )
    (ANALYSIS / "Lab9_report_check.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2), flush=True)
    return checks


if __name__ == "__main__":
    main()
