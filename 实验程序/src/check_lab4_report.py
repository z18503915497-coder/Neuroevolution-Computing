# -*- coding: utf-8 -*-
"""Verify the generated Lab 4 report against saved artifacts."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import docx

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验4/分析"
REPORT_DIR = PROJECT / "实验报告/实验4"
DOCX = REPORT_DIR / "实验4_正式报告.docx"
PDF = REPORT_DIR / "实验4_正式报告.pdf"
OUT = ANALYSIS / "Lab4_report_check.json"
TEXT_WIDTH_TWIPS = 9355


def load(name):
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


def find_table(document, token):
    for table in document.tables:
        headers = [cell.text.strip() for cell in table.rows[0].cells]
        if any(token in header for header in headers):
            return table, headers
    return None, None


def f(value, digits=4):
    return f"{float(value):.{digits}f}"


def check_e1(document, e1):
    table, headers = find_table(document, "probe test")
    if table is None:
        return {"passed": False, "reason": "E1 table not found"}
    issues = []
    for index, name in enumerate(("b0", "b1", "simclr"), 1):
        item = e1[name]["evaluation"]
        expected = [name.upper(), f(item["probe"]["test_accuracy"]), f(item["knn"]["accuracy"])]
        actual = [cell.text.strip() for cell in table.rows[index].cells][:3]
        if actual != expected:
            issues.append(f"{name}: {actual} != {expected}")
    return {"passed": not issues, "issues": issues}


def check_e2(document, e2):
    table, headers = find_table(document, "Δj")
    if table is None:
        return {"passed": False, "reason": "E2 table not found"}
    issues = []
    for index, (name, item) in enumerate(e2["deltas"].items(), 1):
        z_stats = e2["variants"][name]["evaluation"]["diagnostics"].get("z_hat", {})
        z_value = z_stats.get("reff_over_d")
        reason = "Δ ≥ G0/2" if item["delta_probe"] >= float(e2["g0"]) / 2.0 else "absolute reff/d < 0.2"
        expected = [name, f(item["accuracy"]), f"{item['delta_probe']:+.4f}", f(z_value, 3), str(item["collapse"]), reason]
        actual = [cell.text.strip() for cell in table.rows[index].cells]
        if actual != expected:
            issues.append(f"{name}: {actual} != {expected}")
    return {"passed": not issues, "issues": issues}


def check_e3(document, e3):
    table, headers = find_table(document, "Δs")
    if table is None:
        return {"passed": False, "reason": "E3 table not found"}
    issues = []
    for index, (seed, delta) in enumerate(zip(e3["seeds"], e3["deltas_rmin"]), 1):
        expected = [str(seed), f"{delta:+.4f}"]
        actual = [cell.text.strip() for cell in table.rows[index].cells]
        if actual != expected:
            issues.append(f"seed {seed}: {actual} != {expected}")
    return {"passed": not issues, "issues": issues}


def check_text(document, e1, e2, e3):
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    for table in document.tables:
        for row in table.rows:
            text += "\n" + "\t".join(cell.text for cell in row.cells)
    issues = []
    for token in (f"{e3['mean']:.6f}", f"{e3['sample_std']:.9f}", f"{e3['two_std']:.9f}", f(e2["g0"], 4)):
        if token not in text:
            issues.append(f"missing number {token}")
    for heading in ("Q1.", "Q2.", "Q3.", "Q4.", "Q5."):
        if heading not in text:
            issues.append(f"missing {heading}")
    if "None" in text or "nan" in text or "row[" in text:
        issues.append("template leak")
    return {"passed": not issues, "issues": issues}


def table_widths(document):
    rows = []
    for index, table in enumerate(document.tables):
        total = 0
        for column in table.columns:
            width = column.width
            if width is not None:
                total += int(width.twips)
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
    e1 = load("E1_index.json")
    e2 = load("E2_augmentation.json")
    e3 = load("E3_label_efficiency.json")
    document = docx.Document(str(DOCX))
    checks = {
        "e1_table": check_e1(document, e1),
        "e2_table": check_e2(document, e2),
        "e3_table": check_e3(document, e3),
        "text": check_text(document, e1, e2, e3),
        "table_width": table_widths(document),
    }
    docx_pages, docx_error = page_count_docx(DOCX)
    pdf_pages, pdf_error = page_count_pdf(PDF)
    checks["page_count"] = {
        "passed": docx_pages is not None and pdf_pages is not None and docx_pages == pdf_pages and pdf_pages >= 8,
        "docx": docx_pages,
        "pdf": pdf_pages,
        "docx_error": docx_error,
        "pdf_error": pdf_error,
    }
    record = {
        "stage": "Lab 4 report verification",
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
