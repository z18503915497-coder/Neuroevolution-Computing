# -*- coding: utf-8 -*-
"""Verify the generated Lab 2 DOCX/PDF against saved JSON artifacts."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import docx
from docx.oxml.ns import qn

PROJECT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT / "实验报告/实验2"
DOCX = REPORT_DIR / "实验2_正式报告.docx"
PDF = REPORT_DIR / "实验2_正式报告.pdf"
ANALYSIS = PROJECT / "实验结果/实验2/分析"
OUT = ANALYSIS / "Lab2_report_check.json"

TEXT_WIDTH_TWIPS = 9355  # A4 11906 twips minus 30 mm + 15 mm margins


def load(name):
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


def f4(value):
    return f"{float(value):.4f}"


def fsigned(value):
    return f"{float(value):+.4f}"


def table_grid_twips(table):
    grid = table._tbl.find(qn("w:tblGrid"))
    if grid is None:
        return []
    return [int(col.get(qn("w:w"))) for col in grid.findall(qn("w:gridCol")) if col.get(qn("w:w"))]


def find_e2_table(document):
    for table in document.tables:
        headers = [cell.text.strip() for cell in table.rows[0].cells]
        if "δ_CNN" in headers and "δ_ViT" in headers:
            return table, headers
    return None, None


def check_e2_table(document, e2):
    table, headers = find_e2_table(document)
    if table is None:
        return {"passed": False, "reason": "table with delta_CNN/delta_ViT not found"}
    issues = []
    expected_rows = 1 + len(e2["corruptions"]) * 5
    if len(table.rows) != expected_rows:
        issues.append(f"row count {len(table.rows)} != {expected_rows}")
    if len(table.columns) != 7:
        issues.append(f"column count {len(table.columns)} != 7")
    expected_headers = ["Искажение", "s", "M_CNN", "M_ViT", "δ_CNN", "δ_ViT", "Δ"]
    if headers != expected_headers:
        issues.append(f"headers {headers} != {expected_headers}")
    clean_cnn = float(e2["clean_accuracy"]["cnn"])
    clean_vit = float(e2["clean_accuracy"]["vit"])
    row_index = 1
    for name in e2["corruptions"]:
        for severity in (0, 1, 2, 3):
            entry = e2["table"][name][str(severity)]
            delta_cnn = 0.0 if severity == 0 else (clean_cnn - entry["cnn_accuracy"]) / (clean_cnn + 1e-12)
            delta_vit = 0.0 if severity == 0 else (clean_vit - entry["vit_accuracy"]) / (clean_vit + 1e-12)
            expected = [
                name,
                str(severity),
                f4(entry["cnn_accuracy"]),
                f4(entry["vit_accuracy"]),
                f4(delta_cnn),
                f4(delta_vit),
                fsigned(entry["delta_vit_minus_cnn"]),
            ]
            actual = [cell.text.strip() for cell in table.rows[row_index].cells]
            if actual != expected:
                issues.append(f"row {row_index} {name} s={severity}: {actual} != {expected}")
            row_index += 1
        summary = e2["table"][name]["summary"]
        expected = [
            name,
            "среднее",
            f4(summary["cnn_mean_accuracy"]),
            f4(summary["vit_mean_accuracy"]),
            f4(summary["cnn_mean_relative_drop"]),
            f4(summary["vit_mean_relative_drop"]),
            fsigned(summary["mean_difference_vit_minus_cnn"]),
        ]
        actual = [cell.text.strip() for cell in table.rows[row_index].cells]
        if actual != expected:
            issues.append(f"mean row {name}: {actual} != {expected}")
        row_index += 1
    # table must not split its rows and must repeat its header
    for row in table.rows:
        tr_pr = row._tr.find(qn("w:trPr"))
        if tr_pr is None or tr_pr.find(qn("w:cantSplit")) is None:
            issues.append("missing cantSplit")
            break
    header_tr = table.rows[0]._tr.find(qn("w:trPr"))
    if header_tr is None or header_tr.find(qn("w:tblHeader")) is None:
        issues.append("missing repeating header")
    caption_found = any("δ_c(s)" in paragraph.text and "M̄_c" in paragraph.text for paragraph in document.paragraphs)
    if not caption_found:
        issues.append("table 5 caption with delta_c(s) and mean M_c not found")
    return {
        "passed": not issues,
        "issues": issues,
        "headers": headers,
        "rows": len(table.rows),
        "columns": len(table.columns),
        "grid_twips": table_grid_twips(table),
        "grid_cm": round(sum(table_grid_twips(table)) / 567.0, 2),
    }


def check_q5(text):
    required = [
        "Сдвиг 2 px не кратен ни P = 4, ни шагу 8",
        "сдвиг 4 px кратен P = 4, но не кратен 8",
        "сдвиг 8 px кратен и P = 4, и шагу 8",
        "Политика A1 (pad 4) покрывает сдвиги 2 и 4 px, но не 8 px",
    ]
    forbidden = [
        "Сдвиги 2 и 4 пикселя кратны P = 4",
        "Сдвиги 2 и 4 пикселя кратны",
    ]
    missing = [item for item in required if item not in text]
    present_forbidden = [item for item in forbidden if item in text]
    return {
        "passed": not missing and not present_forbidden,
        "missing": missing,
        "forbidden_present": present_forbidden,
    }


def check_test_usage(text):
    required = [
        "не является полностью независимой внешней слепой проверкой",
        "не независимая внешняя слепая проверка",
        "val используется для выбора скорости обучения",
        "результаты E2 на test служат для выбора ξ* в E3",
        "seed j = 1 повторно использует запуски E1 согласно PDF",
    ]
    forbidden = [
        "test применяется только для итоговых чисел",
        "test использован только для итоговых чисел",
        "test только для итоговых чисел",
    ]
    missing = [item for item in required if item not in text]
    present_forbidden = [item for item in forbidden if item in text]
    return {
        "passed": not missing and not present_forbidden,
        "missing": missing,
        "forbidden_present": present_forbidden,
    }


def check_key_numbers(text, e3, e2):
    required = [
        f"Δ̄ = {e3['mean']:.6f}",
        f"sΔ = {e3['sample_std']:.9f}",
        f"2sΔ = {e3['two_std']:.9f}",
    ]
    for name in e2["corruptions"]:
        summary = e2["table"][name]["summary"]
        required.append(f"{summary['cnn_mean_accuracy']:.4f}")
        required.append(f"{summary['vit_mean_accuracy']:.4f}")
    missing = [item for item in required if item not in text]
    return {"passed": not missing, "missing": missing}


def check_table_widths(document):
    widths = []
    for index, table in enumerate(document.tables):
        total = sum(table_grid_twips(table))
        widths.append({"table": index, "twips": total, "cm": round(total / 567.0, 2)})
    return {
        "passed": all(item["twips"] <= TEXT_WIDTH_TWIPS for item in widths),
        "text_width_twips": TEXT_WIDTH_TWIPS,
        "tables": widths,
    }


def page_count_docx(path):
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
            return pages, None
        finally:
            word.Quit()
    except Exception as error:  # noqa: BLE001
        return None, str(error)


def page_count_pdf(path):
    result = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", str(path), "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if result.returncode != 0:
        return None, result.stderr[-500:]
    return result.stdout.count("\f"), None


def main():
    e2 = load("E2_corruption_eval.json")
    e3 = load("E3_comparison.json")
    document = docx.Document(str(DOCX))
    all_text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    for table in document.tables:
        for row in table.rows:
            all_text += "\n" + "\t".join(cell.text for cell in row.cells)

    docx_pages, docx_error = page_count_docx(DOCX)
    pdf_pages, pdf_error = page_count_pdf(PDF)
    checks = {
        "e2_delta_table": check_e2_table(document, e2),
        "q5_math": check_q5(all_text),
        "test_usage": check_test_usage(all_text),
        "key_numbers": check_key_numbers(all_text, e3, e2),
        "table_width": check_table_widths(document),
    }
    checks["page_count"] = {
        "passed": docx_pages is not None and pdf_pages is not None and docx_pages == pdf_pages and pdf_pages >= 12,
        "docx": docx_pages,
        "pdf": pdf_pages,
        "docx_error": docx_error,
        "pdf_error": pdf_error,
    }
    checks["no_template_leaks"] = {
        "passed": "{{" not in all_text and "row[" not in all_text and "None" not in all_text,
        "detail": {
            "double_brace": all_text.count("{{"),
            "row_access": all_text.count("row["),
            "none_literal": all_text.count("None"),
        },
    }
    record = {
        "stage": "Lab 2 report verification",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "docx": str(DOCX.relative_to(PROJECT)),
        "pdf": str(PDF.relative_to(PROJECT)),
        "page_count_docx": docx_pages,
        "page_count_pdf": pdf_pages,
        "checks": checks,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: check["passed"] for name, check in checks.items()}, ensure_ascii=False, indent=2))
    print("pages:", docx_pages, pdf_pages)


if __name__ == "__main__":
    main()
