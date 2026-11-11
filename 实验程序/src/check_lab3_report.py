# -*- coding: utf-8 -*-
"""Verify the generated Lab 3 DOCX/PDF against saved JSON artifacts."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import docx
from docx.oxml.ns import qn

PROJECT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT / "实验报告/实验3"
DOCX = REPORT_DIR / "实验3_正式报告.docx"
PDF = REPORT_DIR / "实验3_正式报告.pdf"
ANALYSIS = PROJECT / "实验结果/实验3/分析"
OUT = ANALYSIS / "Lab3_report_check.json"
TEXT_WIDTH_TWIPS = 9355


def load(name, default=None):
    path = ANALYSIS / name
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def f(value, digits=4):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def table_grid_twips(table):
    grid = table._tbl.find(qn("w:tblGrid"))
    if grid is None:
        return []
    return [int(col.get(qn("w:w"))) for col in grid.findall(qn("w:gridCol")) if col.get(qn("w:w"))]


def find_table(document, header_token):
    for table in document.tables:
        headers = [cell.text.strip() for cell in table.rows[0].cells]
        if any(header_token in header for header in headers):
            return table, headers
    return None, None


def check_e1(document, e1):
    table, headers = find_table(document, "M(256)")
    if table is None:
        return {"passed": False, "reason": "E1 table not found"}
    issues = []
    row_index = 1
    for mode in ("none", "learned", "sinusoidal", "rope"):
        row = e1["modes"][mode]
        expected = [mode, f(row["val_L0"])]
        for length in (256, 512, 1024, 2048):
            entry = row["test"].get(str(length), {})
            expected.append(f(entry["accuracy"]) if entry.get("status") == "evaluated" else entry.get("status", "n/a"))
        expected.append(row["boundary_status"] if row["boundary"] is None else f"{row['boundary_status']}: {row['boundary']}")
        actual = [cell.text.strip() for cell in table.rows[row_index].cells]
        if actual != expected:
            issues.append(f"{mode}: {actual} != {expected}")
        row_index += 1
    return {"passed": not issues, "issues": issues, "headers": headers, "rows": len(table.rows)}


def check_e2(document, e2):
    if e2 is None:
        return {"passed": False, "reason": "E2 missing"}
    table, headers = find_table(document, "α времени")
    if table is None:
        return {"passed": False, "reason": "E2 table not found"}
    issues = []
    row_index = 1
    for backend, row in e2["backends"].items():
        expected = [
            backend,
            f(row["time_alpha"], 3),
            f(row["time_alpha_two_largest"], 3),
            f(row["memory_alpha"], 3),
            f(row["memory_alpha_two_largest"], 3),
            str(row["time_ok"]),
            str(row["memory_ok"]),
        ]
        actual = [cell.text.strip() for cell in table.rows[row_index].cells]
        if actual != expected:
            issues.append(f"{backend}: {actual} != {expected}")
        row_index += 1
    return {"passed": not issues, "issues": issues, "headers": headers, "rows": len(table.rows)}


def check_e3(document, e3):
    if e3 is None:
        return {"passed": False, "reason": "E3 missing"}
    table, headers = find_table(document, "Δs")
    if table is None:
        return {"passed": False, "reason": "E3 table not found"}
    issues = []
    for index, row in enumerate(e3["per_seed"], 1):
        expected = [str(row["seed"]), f(row["a_metric"]), f(row["b_metric"]), f"{row['delta']:+.4f}"]
        actual = [cell.text.strip() for cell in table.rows[index].cells]
        if actual != expected:
            issues.append(f"seed {row['seed']}: {actual} != {expected}")
    return {"passed": not issues, "issues": issues, "headers": headers, "rows": len(table.rows)}


def check_text(document, e1, e2, e3, q):
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    for table in document.tables:
        for row in table.rows:
            text += "\n" + "\t".join(cell.text for cell in row.cells)
    issues = []
    if e3 is not None:
        for token in (f"{e3['mean']:.6f}", f"{e3['sample_std']:.9f}", f"{e3['two_std']:.9f}"):
            if token not in text:
                issues.append(f"missing E3 number {token}")
    p1 = e1["modes"]["learned"].get("p1") or {}
    if p1.get("status") == "evaluated" and f(p1["accuracy"]) not in text:
        issues.append("missing P1 accuracy")
    for heading in ("Q1.", "Q2.", "Q3.", "Q4.", "Q5."):
        if heading not in text:
            issues.append(f"missing {heading}")
    if "None" in text or "nan" in text or "{{" in text or "row[" in text:
        issues.append("template leak")
    return {"passed": not issues, "issues": issues}


def check_widths(document):
    rows = []
    for index, table in enumerate(document.tables):
        total = sum(table_grid_twips(table))
        rows.append({"table": index, "twips": total, "cm": round(total / 567.0, 2)})
    return {"passed": all(row["twips"] <= TEXT_WIDTH_TWIPS for row in rows), "tables": rows}


def page_count_docx(path):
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
    e1 = load("E1_summary.json")
    e2 = load("E2_summary.json")
    e3 = load("E3_comparison.json")
    q = load("Q1_Q5_answers.json")
    document = docx.Document(str(DOCX))
    checks = {
        "e1_table": check_e1(document, e1),
        "e2_table": check_e2(document, e2),
        "e3_table": check_e3(document, e3),
        "text": check_text(document, e1, e2, e3, q),
        "table_width": check_widths(document),
    }
    docx_pages, docx_error = page_count_docx(DOCX)
    pdf_pages, pdf_error = page_count_pdf(PDF)
    checks["page_count"] = {
        "passed": docx_pages is not None and pdf_pages is not None and docx_pages == pdf_pages and pdf_pages >= 12,
        "docx": docx_pages,
        "pdf": pdf_pages,
        "docx_error": docx_error,
        "pdf_error": pdf_error,
    }
    record = {
        "stage": "Lab 3 report verification",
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
