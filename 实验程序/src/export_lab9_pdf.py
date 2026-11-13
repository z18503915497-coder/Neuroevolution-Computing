# -*- coding: utf-8 -*-
"""Export the Lab 9 DOCX to PDF with Microsoft Word (Windows only)."""
from __future__ import annotations

from pathlib import Path

import win32com.client as win32

PROJECT = Path(__file__).resolve().parents[2]
DOCX = PROJECT / "实验报告/实验9/实验9_正式报告.docx"
PDF = PROJECT / "实验报告/实验9/实验9_正式报告.pdf"


def main() -> None:
    if not DOCX.is_file():
        raise SystemExit(f"DOCX not found: {DOCX}")
    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    word.AutomationSecurity = 3
    try:
        document = word.Documents.Open(
            str(DOCX), ConfirmConversions=False, ReadOnly=True, AddToRecentFiles=False
        )
        document.SaveAs(str(PDF), FileFormat=17)
        document.Close(False)
    finally:
        word.Quit()
    print(f"saved: {PDF}")


if __name__ == "__main__":
    main()
