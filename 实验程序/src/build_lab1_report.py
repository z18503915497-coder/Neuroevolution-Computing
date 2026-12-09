# -*- coding: utf-8 -*-
"""Build the Russian Lab 1 report DOCX from saved experimental artifacts.

Run with the system Python that has python-docx:
    python 实验程序/src/build_lab1_report.py
The Lab 0 report is used only as a cover/format template; its body is removed
before the Lab 1 content is appended.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验1/分析"
REPORT_DIR = PROJECT / "实验报告/实验1"
FIG_DIR = REPORT_DIR / "figures"
TEMPLATE = PROJECT / "实验报告/实验0/实验0_正式报告.docx"
OUT_DOCX = REPORT_DIR / "实验1_正式报告.docx"

BODY_FONT = "Times New Roman"
MONO_FONT = "Courier New"


def load(name: str) -> dict:
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# RUN_ID registry (short label -> full RUN_ID)
# --------------------------------------------------------------------------
def collect_run_ids() -> dict[str, dict]:
    import yaml

    runs = {}
    for run_dir in sorted((PROJECT / "实验结果/实验1").iterdir()):
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        config = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
        runs[run_dir.name] = {"summary": summary, "config": config}

    registry = {}

    def register(label, run_id, meta):
        registry[label] = {"run_id": run_id, **meta}

    e1_short = {"he": "He", "xavier": "X", "gaussian": "G"}
    for name, run in runs.items():
        s, c = run["summary"], run["config"]
        commit = s.get("git", {}).get("commit", "")
        if s.get("kind") == "lab1_probe" and commit.startswith("e323b36"):
            depth = int(c["model"]["depth"])
            init = str(c["model"]["init"]).lower()
            register(f"E1-{e1_short[init]}-d{depth}", s["run_id"], {"commit": commit})
        if s.get("kind") == "lab1_probe" and str(s.get("run_id", "")).startswith("2e25e82b"):
            register("Q2-G-w1024-d16", s["run_id"], {"commit": commit})
        if s.get("kind") != "lab1_probe" and commit.startswith("34df3f0"):
            if c["experiment"]["name"] == "lab1_e2_depth_residual" and int(c["model"]["depth"]) == 8:
                lr = float(c["optimizer"]["lr"])
                register(f"LR-{lr:g}", s["run_id"], {"commit": commit})
        if s.get("kind") != "lab1_probe" and commit.startswith("416606b"):
            if c["experiment"]["name"] == "lab1_e2_depth_residual":
                depth = int(c["model"]["depth"])
                model_name = c["model"]["name"]
                if model_name == "deep_mlp":
                    tag = f"E2-P-d{depth}"
                else:
                    alpha = str(c["model"]["residual_alpha"])
                    tag = f"E2-{'R1' if alpha == 'one' else 'RS'}-d{depth}"
                register(tag, s["run_id"], {"commit": commit})
        if s.get("kind") != "lab1_probe" and commit.startswith("8a8e2cd"):
            if c["experiment"]["name"] == "lab1_e3_main_comparison":
                seed = int(s["seed"])
                alpha = str(c["model"]["residual_alpha"])
                tag = f"E3-{'A' if alpha == 'inv_sqrt' else 'B'}-s{seed}"
                register(tag, s["run_id"], {"commit": commit})
        if s.get("kind") != "lab1_probe" and commit.startswith("e323b36"):
            if c["experiment"]["name"] == "lab1_e1_pretrain_signal" and int(c["train"]["epochs"]) == 1:
                register("E1-Bound", s["run_id"], {"commit": commit})
    return registry


# --------------------------------------------------------------------------
# Document helpers
# --------------------------------------------------------------------------
def set_run_font(run, size=14, bold=False, italic=False, name=BODY_FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        from docx.oxml import OxmlElement

        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)


def body(doc, text: str, first_indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.line_spacing = 1.5
    pf.first_line_indent = Pt(42.5) if first_indent else None
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    run = p.add_run(text)
    set_run_font(run, 14)
    return p


def heading1(doc, text: str, page_break: bool = False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.line_spacing = 1.5
    pf.first_line_indent = Pt(42.5)
    pf.page_break_before = page_break
    pf.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, 14, bold=True)
    return p


def heading2(doc, text: str):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.line_spacing = 1.5
    pf.first_line_indent = Pt(42.5)
    pf.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, 14, bold=True)
    return p


def formula(doc, text: str):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.line_spacing = 1.5
    run = p.add_run(text)
    set_run_font(run, 14, italic=False)
    return p


def caption(doc, text: str, keep_next: bool = True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.line_spacing = 1.5
    pf.keep_with_next = keep_next
    pf.keep_together = True
    pf.space_before = Pt(6)
    run = p.add_run(text)
    set_run_font(run, 14)
    return p


def figure(doc, path: Path, caption_text: str, width_cm=16.2):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    caption(doc, caption_text, keep_next=False)


def _cell_text(cell, text, size=10.5, mono=False, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.alignment = align
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.first_line_indent = None
    run = p.add_run(text)
    set_run_font(run, size, bold=bold, name=MONO_FONT if mono else BODY_FONT)


def table(doc, headers, rows, widths_cm, mono_cols=(), size=10.5, first_col_left=False):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    for row in tbl.rows:
        for cell, width in zip(row.cells, widths_cm):
            cell.width = Cm(width)
    for col, width in zip(tbl.columns, widths_cm):
        col.width = Cm(width)
    for j, text in enumerate(headers):
        _cell_text(tbl.rows[0].cells[j], str(text), size=size, bold=True)
    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            align = (
                WD_ALIGN_PARAGRAPH.LEFT
                if (first_col_left and j == 0)
                else WD_ALIGN_PARAGRAPH.CENTER
            )
            _cell_text(
                tbl.rows[i].cells[j],
                "" if value is None else str(value),
                size=size,
                mono=j in mono_cols,
                align=align,
            )
    from docx.oxml import OxmlElement

    for r_index, row in enumerate(tbl.rows):
        tr_pr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.append(cant)
        if r_index == 0:
            header = OxmlElement("w:tblHeader")
            header.set(qn("w:val"), "true")
            tr_pr.append(header)
    return tbl


def short_sci(value, digits=1):
    if value is None:
        return "n/a"
    text = f"{float(value):.{digits}e}"
    mantissa, exponent = text.split("e")
    return f"{mantissa}e{int(exponent)}"


def fmt(value, digits=4):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def sci(value, digits=3):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}e}"


# --------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------
def main() -> None:
    e1 = load("E1_summary.json")
    e1_boundary = load("E1_boundary.json")
    e2 = load("E2_summary.json")
    e3 = load("E3_comparison.json")
    q = load("Q1_Q5_answers.json")
    registry = collect_run_ids()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_files = {}
    for name in [
        "E1_layers_d8.png",
        "E1_layers_d24.png",
        "E1_layers_d48.png",
        "E1_layers_d96.png",
        "E1_boundary_gaussian_d96.png",
        "E2_rhoT_vs_depth.png",
        "E2_rhoT_vs_depth_zoom.png",
        "E2_GI_vs_depth.png",
        "E2_trainability_map.png",
        "E3_paired_differences.png",
    ]:
        shutil.copy2(ANALYSIS / name, FIG_DIR / name)
        fig_files[name] = FIG_DIR / name

    doc = docx.Document(str(TEMPLATE))

    # --- cover edits ---
    cover_number = None
    cover_title = None
    for p in doc.paragraphs[:40]:
        if p.text.strip().startswith("Лабораторная работа"):
            cover_number = p
        if p.text.strip().startswith("«Инфраструктура"):
            cover_title = p
    if cover_number is not None:
        cover_number.runs[0].text = "Лабораторная работа № 1"
        for run in cover_number.runs[1:]:
            run.text = ""
    if cover_title is not None:
        cover_title.runs[0].text = (
            "«Почему глубокая сеть обучается или не обучается: "
            "инициализация, нормализация и остаточные связи»"
        )
        for run in cover_title.runs[1:]:
            run.text = ""

    props = doc.core_properties
    props.author = "Чжи Жуйпэн"
    props.last_modified_by = "Чжи Жуйпэн"
    props.title = (
        "Лабораторная работа № 1. Почему глубокая сеть обучается или не обучается: "
        "инициализация, нормализация и остаточные связи"
    )
    props.subject = "Лабораторная работа № 1 по курсу «Нейронные сети»"
    props.comments = ""
    props.category = ""

    # --- drop the Lab 0 body, keep sectPr ---
    body_el = doc.element.body
    started = False
    for child in list(body_el):
        if child.tag == qn("w:sectPr"):
            continue
        if not started:
            if child.tag == qn("w:p"):
                text = "".join(node.text or "" for node in child.iter(qn("w:t")))
                if text.strip().startswith("1 Профиль"):
                    started = True
        if started:
            body_el.remove(child)
    # ensure no leftover paragraphs before sectPr from removed run
    doc.add_paragraph()

    # --- Part 1 ---
    heading1(doc, "1 Профиль и протокол эксперимента")
    heading2(doc, "1.1 Индивидуальный профиль")
    body(
        doc,
        "Работа выполнена с индивидуальным профилем P0de9b5 (test_only = false), вычисленным по правилу "
        "lab_pick: от строки «<student_id>:lab1» берётся SHA-256, срезы 0:2, 2:4 и 4:6 задают набор "
        "глубин, масштаб σ гауссовской инициализации и оптимизатор. Профиль задаёт "
        "lab1_depths = [8, 24, 48, 96], lab1_bad_sigma = 0.1, lab1_optimizer = adamw, "
        "base_seed = 1355489063.",
    )
    body(
        doc,
        "В E1 и E2 используется seed профиля; в E3, согласно заданию, применяются три общих seed "
        "s = 1, 2, 3, переопределяющие профиль через командную строку. Проверено, что переопределение "
        "действует после слияния профиля.",
    )
    heading2(doc, "1.2 Данные и разбиение")
    body(
        doc,
        "Использован FashionMNIST (70 000 изображений 28×28, 10 классов). Разбиение создано механизмом "
        "Lab 0: train / val / cal / test = 53000 / 5000 / 2000 / 10000; роли не пересекаются, test при "
        "обучении не загружается, cal не используется. Это проектное разбиение, а не официальный "
        "«Протокол данных курса» (он отсутствует); доли 5000/2000 выбраны проектом. Полные отпечатки "
        "(Courier New, 10 pt):",
    )
    def fingerprint_paragraph(label: str, value: str):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.line_spacing = 1.0
        pf.first_line_indent = None
        pf.space_before = Pt(2)
        pf.space_after = Pt(2)
        pf.keep_together = True
        r1 = p.add_run(label)
        set_run_font(r1, 10.5)
        r1.add_break()
        r2 = p.add_run(value)
        set_run_font(r2, 10, name=MONO_FONT)

    fingerprint_paragraph(
        "data fingerprint:", "f9dbe33394abe5cf17a7c6f73e8c3e7c4ccf6283f83e237b223ab586ab26c980"
    )
    fingerprint_paragraph(
        "split fingerprint:", "ce744d8fb9da57a1390e31a0b6200facb221e3b49df95d339247eac4822d8273"
    )
    heading2(doc, "1.3 Модели и инициализация")
    body(
        doc,
        "Обычная сеть DeepMLP состоит из L скрытых блоков Linear → (нормализация) → активация и "
        "выходного слоя. Остаточная ResidualMLP: stem Linear → активация, L блоков "
        "h(l+1) = h(l) + α·F(h(l)) (F — два линейных слоя) и выходной слой; глубина означает число "
        "блоков L, как в (1.13) и в критерии (qL/q0)^(1/L).",
    )
    body(
        doc,
        "Инициализация задаётся явно: He — σ² = 2/n(l−1) (kaiming normal, fan_in, ReLU), Xavier — "
        "σ² = 2/(n(l−1)+n(l)), гауссовская — N(0, σ²) с фиксированным σ; смещения нулевые. Порядок "
        "«нормализация, затем активация» фиксирован. В E1 и E2 ширина 256, ReLU, без нормализации; в E2 "
        "сравниваются обычная сеть и остаточные с α = 1 и α = 1/√L.",
    )
    heading2(doc, "1.4 Метрики обучаемости")
    body(
        doc,
        "Ошибка после обучения нормируется на случайное угадывание: ρT = L_T / ln K, где L_T — "
        "кросс-энтропия на фиксированном подмножестве train после T шагов, K = 10; ρT ≤ 0.5 — обучаема, "
        "ρT ≥ 0.9 — необучаема. Далее g_l = ||∇θ_l L||₂ / √|θ_l|, "
        "GI = log10((max g_l + ε)/(min g_l + ε)), AVD = max_l |log10(v_l + ε) − log10(v_1 + ε)|, ε = 10−12.",
    )
    body(
        doc,
        "До обучения используется безметочная проба L_probe = (1/B)·Σ uᵀh(L) с фиксированным единичным "
        "вектором u. Множитель на слой: χ̂fwd = (q(L)/q(1))^(1/(L−1)), "
        "χ̂bwd = ((δ(1))²/(δ(L))²)^(1/(L−1)); слои с q < 10−30 исключаются из хвоста. Статистики "
        "считаются в float64; при NaN/Inf выставляется numerical_failure.",
    )
    body(
        doc,
        "GI и AVD в E2 измеряются на фиксированном размеченном батче реальной кросс-энтропией в конце "
        "каждой эпохи: для каждого слоя g_l берётся медианой по эпохам, и только затем вычисляется GI. "
        "Безметочная проба используется для структурной диагностики до обучения и для χ̂ после одной "
        "эпохи в граничном опыте §2.3. При численном сбое (NaN/Inf) GI и AVD не считаются допустимыми "
        "измерениями.",
    )
    heading2(doc, "1.5 Оптимизатор и выбор скорости обучения")
    body(
        doc,
        "По профилю используется AdamW. LR выбран один раз на самой мелкой обычной сети (depth = 8) по "
        "сетке {10−3, 3·10−3, 10−2, 3·10−2, 10−1}, по три эпохи на вариант. Правило зафиксировано заранее: "
        "максимум final val accuracy, при равенстве — меньший final val loss, затем меньший LR. Победил "
        "LR = 0.001 (таблица 1); пять запусков имеют отдельные RUN_ID, test/cal не использовались.",
    )
    table(
        doc,
        ["LR", "final val acc", "final val loss", "Время, с", "RUN_ID"],
        [
            [
                f"{c['lr']:g}",
                fmt(c["final_val_accuracy"]),
                fmt(c["final_val_loss"]),
                f"{c['train_time_sec']:.1f}",
                f"LR-{c['lr']:g}",
            ]
            for c in sorted(load("E2_LR_selection.json")["candidates"], key=lambda x: x["lr"])
        ],
        [1.6, 3.0, 3.2, 2.4, 3.2],
        mono_cols=(4,),
        size=10.5,
    )
    caption(doc, "Таблица 1 – Кандидаты скорости обучения (depth = 8, обычная сеть, 3 эпохи)")
    body(
        doc,
        "Значения 0.03 и 0.1 деградируют примерно до 10 % точности; NaN/Inf не обнаружены, поэтому они "
        "не помечены как числовой сбой, но и не выбраны. LR = 0.001 заморожен в конфигурациях E2 и E3.",
    )
    table(
        doc,
        ["Параметр", "Значение"],
        [
            ["Профиль", "P0de9b5 (test_only = false)"],
            ["base_seed", "1355489063"],
            ["lab1_depths", "[8, 24, 48, 96]"],
            ["lab1_bad_sigma / lab1_optimizer", "0.1 / adamw"],
            ["Данные", "FashionMNIST, проектное разбиение 53000/5000/2000/10000"],
            ["Ширина / активация / нормализация", "256 / ReLU / нет"],
            ["Инициализация", "He (E1/E2); He, Xavier, Gaussian в E1"],
            ["Оптимизатор / LR / batch / эпохи", "AdamW / 0.001 / 128 / 3"],
            ["Режим", "CPU, deterministic = true, num_workers = 0, test выключен"],
            ["data / split fingerprint", "f9dbe333… / ce744d8f…"],
        ],
        [5.2, 11.2],
        first_col_left=True,
        size=10.5,
    )
    caption(doc, "Таблица 2 – Профиль, данные и условия обучения")

    # --- Part 2: E1 ---
    heading1(doc, "2 E1: распространение сигнала до обучения")
    heading2(doc, "2.1 Метод")
    body(
        doc,
        "E1 — поисковый эксперимент без оптимизатора. Для каждой пары «глубина × инициализация» "
        "(4 глубины × He/Xavier/Gaussian σ = 0.1) строится сеть ширины 256, выполняется прямой проход на "
        "фиксированном батче B = 128 из train, вычисляется проба (1.18) и обратный проход. Сохраняются "
        "q(l), средний квадрат δ(l), g_l, χ̂fwd, χ̂bwd, относительные ошибки и статус приёмки 20 %. Все "
        "12 запусков имеют отдельные RUN_ID.",
    )
    heading2(doc, "2.2 Результаты и приёмка")
    e1_rows = []
    init_names = {"he": ("He", "He"), "xavier": ("Xavier", "X"), "gaussian": ("Gaussian", "G")}
    for row in sorted(e1["runs"], key=lambda x: (["he", "xavier", "gaussian"].index(x["Инициализация"]), x["Глубина"])):
        full_init, short_init = init_names[row["Инициализация"]]
        e1_rows.append(
            [
                row["Глубина"],
                full_init,
                fmt(row["chi_теор"], 3),
                fmt(row["chi_fwd"]),
                fmt(row["chi_bwd"]),
                f"{row['rel_err_fwd']*100:.2f} %",
                f"{row['rel_err_bwd']*100:.2f} %",
                f"{row['слоёв_использовано']}/{row['слоёв_всего']}",
                row["статус"],
                f"E1-{short_init}-d{row['Глубина']}",
            ]
        )
    table(
        doc,
        ["L", "Иниц.", "χ теор.", "χ̂fwd", "χ̂bwd", "err fwd", "err bwd", "слои", "статус", "RUN_ID"],
        e1_rows,
        [1.0, 1.7, 1.5, 1.5, 1.5, 1.5, 1.5, 1.4, 1.4, 2.4],
        mono_cols=(9,),
        size=9.5,
    )
    caption(doc, "Таблица 3 – E1: измеренный множитель на слой и приёмка 20 %")
    body(
        doc,
        "Результаты сведены в таблице 3. Во всех 12 конфигурациях χ̂fwd и χ̂bwd отличаются от "
        "теоретического χ не более чем на 3.3 %, то есть порог 20 % выполнен; на глубине 96 "
        "относительные ошибки не превышают 0.63 %. Слоёв с q < 10−30 нет (layers_used = layers_total), "
        "что согласуется с (1.5)–(1.7): χ = 1 для He, 1/2 для Xavier, 1.28 для гауссовской схемы при "
        "n = 256 и σ = 0.1.",
    )
    figure(doc, fig_files["E1_layers_d8.png"], "Рисунок 1 – E1, глубина 8: q(l), средний квадрат δ(l) и g_l по слоям (лог. шкала)")
    figure(doc, fig_files["E1_layers_d24.png"], "Рисунок 2 – E1, глубина 24: q(l), средний квадрат δ(l) и g_l по слоям")
    figure(doc, fig_files["E1_layers_d48.png"], "Рисунок 3 – E1, глубина 48: q(l), средний квадрат δ(l) и g_l по слоям")
    figure(doc, fig_files["E1_layers_d96.png"], "Рисунок 4 – E1, глубина 96: q(l), средний квадрат δ(l) и g_l по слоям")
    body(
        doc,
        "На рисунках 1–4 He сохраняет масштаб сигнала, Xavier ослабляет его примерно вдвое на слой, "
        "гауссовская схема усиливает. Направление δ(l) отвечает порядку обратного прохода; это не то же "
        "поведение, что у g_l (разбор — в Q3).",
    )
    h23 = heading2(doc, "2.3 Граница применимости: обучение Gaussian в течение одной эпохи")
    h23.paragraph_format.page_break_before = True
    b = e1_boundary
    table(
        doc,
        ["Метрика", "До обучения", "После 1 эпохи", "Относительное изменение"],
        [
            ["χ̂fwd", fmt(b["chi_comparison"]["chi_fwd_pre"]), fmt(b["chi_comparison"]["chi_fwd_post"]), f"{b['chi_comparison']['rel_change_fwd']*100:.2f} %"],
            ["χ̂bwd", fmt(b["chi_comparison"]["chi_bwd_pre"]), fmt(b["chi_comparison"]["chi_bwd_post"]), f"{b['chi_comparison']['rel_change_bwd']*100:.2f} %"],
            ["ρT", "—", fmt(b["rho_T"]), f"{b['rho_T_status']}"],
            ["final val accuracy", "—", fmt(b["final_val_accuracy"]), "—"],
        ],
        [4.4, 4.0, 4.0, 4.0],
        size=10.5,
    )
    caption(doc, "Таблица 4 – E1, граница применимости: Gaussian σ = 0.1, L = 96, одна эпоха AdamW")
    body(
        doc,
        "После одной эпохи χ̂fwd уменьшается с 1.2756 до 1.0133 (20.56 %), χ̂bwd — с 1.2880 до 1.0195 "
        "(20.84 %), а q(l) (рисунок 5) перестаёт расти экспоненциально. Формула (1.4) после обучения не "
        "выполняется: смещения становятся ненулевыми, веса теряют независимость от входов и исходную "
        "дисперсию. ρT = 0.6858 — пограничный режим (0.5 < ρT < 0.9), то есть одной эпохи недостаточно "
        "для вывода об обучаемости. Запуск один, без подбора LR; RUN_ID E1-Bound.",
    )
    figure(doc, fig_files["E1_boundary_gaussian_d96.png"], "Рисунок 5 – E1: q(l) до и после одной эпохи обучения (Gaussian, L = 96)")

    # --- Part 3: E2 ---
    heading1(doc, "3 E2: глубина и остаточные связи")
    heading2(doc, "3.1 Метод")
    body(
        doc,
        "E2 сравнивает обычную сеть и остаточные с α = 1 и α = 1/√L на четырёх глубинах профиля по три "
        "эпохи (He, ReLU, без нормализации, AdamW lr = 0.001, batch = 128, seed 1355489063). Все 12 "
        "запусков независимы и имеют отдельные RUN_ID; test/cal не читались. До обучения для остаточных "
        "сетей измеряются q0 (выход stem), qL (выход последнего блока) и c (средний квадрат выхода ветви "
        "первого блока, делённый на средний квадрат входа).",
    )
    heading2(doc, "3.2 Результаты")
    e2_rows = []
    arch_label = {"plain": "обычная", "residual_alpha1": "res. α=1", "residual_inv_sqrt": "res. α=1/√L"}
    tag_map = {"plain": "E2-P", "residual_alpha1": "E2-R1", "residual_inv_sqrt": "E2-RS"}
    for row in sorted(e2["runs"], key=lambda r: (["plain", "residual_alpha1", "residual_inv_sqrt"].index(r["arch"]), r["depth"])):
        e2_rows.append(
            [
                arch_label[row["arch"]],
                row["depth"],
                sci(row["rho_T"], 3) if row["rho_T"] is not None and row["rho_T"] > 10 else fmt(row["rho_T"]),
                row["class"],
                fmt(row["GI"], 3) if row["GI"] is not None else "n/a",
                fmt(row["AVD"], 3) if row["AVD"] is not None else "n/a",
                fmt(row["final_val_accuracy"]),
                "нет" if not row["numerical_failure"] else "да",
                f"{tag_map[row['arch']]}-d{row['depth']}",
            ]
        )
    table(
        doc,
        ["Архитектура", "L", "ρT", "класс", "GI", "AVD", "val acc", "числ. сбой", "RUN_ID"],
        e2_rows,
        [2.4, 0.9, 2.0, 2.2, 1.5, 1.5, 1.6, 1.5, 2.2],
        mono_cols=(8,),
        size=9.5,
    )
    caption(doc, "Таблица 5 – E2: ρT, GI, AVD и точность для 12 конфигураций")
    body(
        doc,
        "По таблице 5 обычная сеть теряет обучаемость на глубине 96 (ρT = 1.000, val accuracy 0.1000); "
        "остаточная с α = 1 — уже на 24 (ρT = 22.93), а при L = 96 нормированная потеря ρT достигает 4.12·10^16 при "
        "численной конечности. Сеть с α = 1/√L обучаема на всех четырёх глубинах (ρT = 0.14–0.16). "
        "Здесь ρT = L_T / ln 10 — нормированная потеря, а не сырая кросс-энтропия. Наименьшая "
        "необучаемая глубина в профиле: 96 для обычной сети и 24 для остаточных сетей с α = 1; для "
        "α = 1/√L такой глубины в диапазоне профиля не обнаружено. Динамика ρT и GI — на рисунках 6–8.",
    )
    figure(doc, fig_files["E2_rhoT_vs_depth.png"], "Рисунок 6 – E2: ρT от глубины для трёх архитектур (лог. шкала)")
    figure(doc, fig_files["E2_rhoT_vs_depth_zoom.png"], "Рисунок 7 – E2: увеличенный участок ρT (0.05–2); кривые выше верхней границы обрезаны")
    figure(doc, fig_files["E2_GI_vs_depth.png"], "Рисунок 8 – E2: GI от глубины для трёх архитектур")
    heading2(doc, "3.3 Рост сигнала в остаточных сетях")
    growth_rows = []
    for row in sorted(e2["residual_growth"], key=lambda r: (r["arch"], r["depth"])):
        if row["arch"] == "plain":
            continue
        threshold = row["theory"] if row["alpha_mode"] == "one" else row["threshold"]
        growth_rows.append(
            [
                arch_label[row["arch"]],
                row["depth"],
                short_sci(row["q0"]),
                short_sci(row["qL"]),
                short_sci(row["ratio"]),
                fmt(row["c"], 3),
                fmt(threshold, 2) if row["alpha_mode"] == "one" else short_sci(threshold),
                f"{row['rel_err']*100:.1f} %" if row["rel_err"] is not None else "—",
                "да" if row["pass"] else "нет",
                f"{tag_map[row['arch']]}-d{row['depth']}",
            ]
        )
    table(
        doc,
        ["Арх.", "L", "q0", "qL", "qL/q0", "c", "1+c / порог", "отн. ош.", "приёмка", "RUN_ID"],
        growth_rows,
        [1.9, 0.7, 1.4, 1.4, 1.4, 1.3, 1.5, 1.3, 1.7, 2.3],
        mono_cols=(9,),
        size=9,
    )
    caption(doc, "Таблица 6 – E2: рост сигнала остаточных сетей до обучения")
    gs = e2["residual_growth_summary"]
    body(
        doc,
        "Из таблицы 6 для α = 1 критерий (qL/q0)^(1/L) против 1 + c выполнен на всех четырёх глубинах "
        "(относительные ошибки 8.37–17.17 %). Критерий корневого роста относится только к α = 1; для "
        "α = 1/√L проверяется полное отношение qL/q0 ≤ 1.2·exp(c), и на глубине 8 оно не выполнено: "
        "qL/q0 = 6.3578 при пороге 5.5605 (превышение 14.34 %). Итог: α = 1 — 4/4, α = 1/√L — 3/4, всего "
        "7/8; расхождение сохранено. Диагностика без обучения подтвердила накопление реального роста "
        "(неоднородность c_l = 1.533–2.397, тождество q(l+1)/q(l) = 1 + α²c_l + 2α·E[h·F]/q(l) выполнено "
        "с точностью 4.4·10−16), поэтому это не ошибка измерения.",
    )

    # --- Part 4: map ---
    heading1(doc, "4 Карта обучаемости")
    body(
        doc,
        "Двумерный срез «глубина × архитектура → ρT» построен по 12 запускам E2 (рисунок 9). Факторы "
        "зафиксированы: FashionMNIST (проектное разбиение 53000/5000/2000/10000), width = 256, He, ReLU, "
        "без нормализации, AdamW lr = 0.001, batch = 128, 3 эпохи, num_workers = 0, "
        "seed = 1355489063, test выключен; полный список — в таблице 2. Цвет — log10(ρT), подписи — "
        "значение ρT и класс.",
    )
    figure(doc, fig_files["E2_trainability_map.png"], "Рисунок 9 – Карта обучаемости: глубина × архитектура → ρT (лог. цвет)")
    body(
        doc,
        "Карта показывает монотонное ухудшение обычной сети с глубиной, ранний выход в необучаемый "
        "режим у α = 1 и устойчивое положение α = 1/√L в обучаемой области; это описание конкретного "
        "среза, а не универсальная карта.",
    )

    # --- Part 5: E3 ---
    heading1(doc, "5 E3: предрегистрация и парные различия")
    heading2(doc, "5.1 Гипотеза и протокол")
    body(
        doc,
        "Конфигурация A — ResidualMLP, 24 остаточных блока, α = 1/√24; B — та же сеть с α = 1; "
        "единственный исследуемый фактор — α. Основная метрика m = final val accuracy. Гипотеза: "
        "Δ_s = m(A,s) − m(B,s) > 0 для s = 1, 2, 3. Критерий задания: все три Δ_s одного знака и "
        "|Δ̄| ≥ 2sΔ, иначе «различие не установлено». Гипотеза зафиксирована в hypothesis.md и в Git до "
        "первого запуска (коммит 8a8e2cd, 2026-11-09T23:54:24+07:00; первый запуск в 16:54:38Z — "
        "предрегистрация строго раньше). Поисковое наблюдение E2 (+0.1630) статистику E3 не заменяет.",
    )
    heading2(doc, "5.2 Результаты")
    body(doc, "Результаты шести запусков приведены в таблице 7; парные различия и итоговая статистика — в таблице 8 и на рисунке 10.")
    e3_rows = []
    label = {"A": "A (α=1/√24)", "B": "B (α=1)"}
    for row in sorted(e3["runs"], key=lambda r: (r["config"], r["seed"])):
        e3_rows.append(
            [
                label[row["config"]],
                row["seed"],
                fmt(row["val_accuracy"]),
                fmt(row["rho_T"]) if row["rho_T"] is not None and row["rho_T"] < 10 else sci(row["rho_T"]),
                fmt(row["GI"], 3),
                fmt(row["AVD"], 3),
                f"E3-{row['config']}-s{row['seed']}",
            ]
        )
    table(
        doc,
        ["Конфигурация", "seed", "val acc", "ρT", "GI", "AVD", "RUN_ID"],
        e3_rows,
        [3.2, 1.2, 2.0, 2.4, 1.6, 1.6, 3.4],
        mono_cols=(6,),
        size=10,
    )
    caption(doc, "Таблица 7 – E3: шесть запусков (три общих seed)")
    d = e3["decision"]
    diff_rows = [
        [x["seed"], fmt(x["m_A"]), fmt(x["m_B"]), f"{x['delta']:+.4f}"] for x in e3["paired_differences"]
    ]
    diff_rows.append(["Δ̄", "—", "—", fmt(d["mean"])])
    diff_rows.append(["sΔ (n−1=2)", "—", "—", f"{d['sample_std']:.9f}"])
    diff_rows.append(["2sΔ", "—", "—", f"{d['two_std']:.9f}"])
    table(doc, ["seed", "m(A)", "m(B)", "Δ_s"], diff_rows, [3.2, 3.6, 3.6, 5.4], size=10.5)
    caption(doc, "Таблица 8 – E3: парные различия, среднее и стандартное отклонение")
    figure(doc, fig_files["E3_paired_differences.png"], "Рисунок 10 – E3: парные различия Δ_s, среднее и полоса ±2sΔ")
    body(
        doc,
        "Получены (таблица 8, рисунок 10) Δ₁ = +0.2114, Δ₂ = +0.1790, Δ₃ = +0.2054; Δ̄ = 0.1986; "
        "sΔ = 0.017237 (n−1 = 2); 2sΔ = 0.034474. Все три различия положительны и |Δ̄| ≥ 2sΔ, поэтому "
        "различие A и B установлено; вывод относится только к текущему разбиению FashionMNIST и трём "
        "seeds.",
    )

    # --- Part 6: Q1-Q5 ---
    heading1(doc, "6 Ответы на контрфактические вопросы")
    heading2(doc, "Q1. Множитель He и очень глубокая сеть")
    q1 = q["Q1"]
    body(
        doc,
        f"По E1 для He χ̂fwd лежит в диапазоне 0.9695–0.9966 (L = 8–96), поэтому при "
        f"χ̂ = {q1['extrapolation']['chi_used']:.6f} формула (1.4) даёт q(256)/q(1) = "
        f"{q1['extrapolation']['q256_over_q1']:.4f} и q(16)/q(1) = "
        f"{q1['extrapolation']['q16_over_q1']:.4f}; это экстраполяция. По E2 обычная сеть необучаема уже "
        f"на 96 (ρT = 1.0000), то есть χ̂ ≈ 1 не гарантирует обучаемость: отклонения от 1 накапливаются "
        f"экспоненциально, а обучение зависит также от оптимизатора и корреляций активаций. Данные E1/E2 "
        f"не позволяют установить, какое предположение нарушается первым: независимость весов выполнена "
        f"по построению, с глубиной растут флуктуации и ошибка среднеполевого приближения, после "
        f"обучения веса зависят от данных, а смещения ненулевые. Среднеполевое приближение — "
        f"правдоподобная интерпретация, но не изолированно доказанная причина.",
    )
    heading2(doc, "Q2. Увеличение ширины в 4 раза")
    q2 = q["Q2"]
    body(
        doc,
        f"При σ = 0.1 гауссовская схема даёт χ = nσ²/2: 1.28 при n = 256 и 5.12 при n = 1024. "
        f"Дополнительный прогон E1 (depth = 16, width = 1024, B = 128) дал χ̂fwd = "
        f"{q2['measured']['chi_fwd']:.4f} (ошибка {q2['measured']['rel_err_fwd']*100:.2f} %) и χ̂bwd = "
        f"{q2['measured']['chi_bwd']:.4f} ({q2['measured']['rel_err_bwd']*100:.2f} %), статус pass, "
        f"RUN_ID Q2-G-w1024-d16. У He σ² = 2/fan_in пересчитывается, и χ = 1 не зависит от n; прогон — "
        f"контрфактическое дополнение вне сетки E1.",
    )
    heading2(doc, "Q3. Затухание δ(l) и поведение g_l")
    q3 = q["Q3"]
    xs = q3["case_vanishing_xavier"]["summary"]
    gsm = q3["case_exploding_gaussian"]["summary"]
    body(
        doc,
        f"Случай затухания — Xavier (χ ≈ 0.5, L = 96): δ² убывает с {sci(xs['delta_last'], 3)} до "
        f"{sci(xs['delta_first'], 3)} (примерно на 28 порядков), а g_l меняются с "
        f"{sci(xs['g_l_total_first'], 3)} до {sci(xs['g_l_total_max_hidden2'], 3)} — примерно на 14 "
        f"порядков, то есть НЕ остаются почти одинаковыми. Диагностика показала, что норма градиента "
        f"весов остаётся порядка 1e-14, а норма градиента смещений растёт вместе с δ(l) и на глубоких "
        f"слоях даёт почти 100 % энергии градиента. Идеализированное утверждение «g_l почти равны, кроме "
        f"первого слоя» здесь не подтверждается; это честный контрпример.",
    )
    body(
        doc,
        f"Случай взрыва — Gaussian σ = 0.1 (χ ≈ 1.28, L = 96): δ² растёт с {sci(gsm['delta_last'], 3)} до "
        f"{sci(gsm['delta_first'], 3)} (в 2.8·10^10 раз), а g_l на скрытых слоях 2–96 меняется лишь в "
        f"{gsm['g_l_total_hidden_ratio']:.1f} раза; доминирует градиент весов, вклад смещений близок к "
        f"нулю. Это согласуется с δ(l)⊗h(l−1): при q(l) ∝ χ^l и δ²(l) ∝ χ^(L−l) произведение почти не "
        f"зависит от l. Первый слой — исключение: его fan-in равен размеру входа, а h(0) — исходный "
        f"вход, а не масштабированная скрытая активация. δ(l) — градиент по активациям, g_l — норма "
        f"градиента по параметрам. Ограничение: один seed, один фиксированный батч, L = 96, "
        f"width = 256.",
    )
    heading2(doc, "Q4. Рост сигнала в остаточной сети при α = 1")
    q4 = q["Q4"]
    body(doc, "Сопоставление измеренного и теоретического роста сигнала приведено в таблице 9.")
    q4_rows = []
    for row in q4["rows"]:
        q4_rows.append(
            [
                row["depth"],
                sci(row["qL_over_q0_measured"], 3),
                sci(row["theory_1_plus_c_pow_L"], 3),
                f"{row['whole_network_relative_error']*100:.1f} %",
                fmt(row["root_growth_measured"], 4),
                f"{row['root_relative_error']*100:.2f} %",
                "да" if row["pdf_acceptance_root_20pct"] else "нет",
                f"E2-R1-d{row['depth']}",
            ]
        )
    table(
        doc,
        ["L", "qL/q0 измер.", "(1+c)^L", "отн. ош. полн.", "корневой рост", "отн. ош. корня", "приёмка 20 %", "RUN_ID"],
        q4_rows,
        [0.9, 2.1, 2.1, 1.9, 1.9, 1.8, 1.9, 2.1],
        mono_cols=(7,),
        size=9,
    )
    caption(doc, "Таблица 9 – Q4: измеренный и теоретический рост сигнала при α = 1")
    body(
        doc,
        "Приёмка относится к корневому росту (qL/q0)^(1/L) против 1 + c и не означает близости полного "
        "qL/q0 к (1 + c)^L: при L = 24 измерено 4.23·10^11 против 4.18·10^10, полная ошибка ≈ 912 % при "
        "корневой 10.13 %. При α = 1 прямое прохождение градиента не спасает от роста сигнала: q(l) "
        "растёт экспоненциально, нормированная потеря ρT = L_T / ln 10 достигает 22.93 при L = 24 и "
        "4.12·10^16 при L = 96, поэтому сеть неустойчива при большой глубине.",
    )
    heading2(doc, "Q5. Близкая точность при разном GI")
    q5 = q["Q5"]
    sp = q5["selected_pair"]
    nd = q5["next_depth_check"]
    body(
        doc,
        f"Выбрана пара depth = 8 (обычная сеть и остаточная α = 1/√L): val accuracy "
        f"{fmt(sp['val_accuracy_a'])} и {fmt(sp['val_accuracy_b'])} (разница "
        f"{sp['accuracy_gap_percentage_points']:.2f} п.п.) при GI {fmt(sp['GI_a'], 3)} и "
        f"{fmt(sp['GI_b'], 3)}. На глубине 24 по имеющимся запускам E2 точности "
        f"{fmt(nd['rows'][2]['val_accuracy'])} и {fmt(nd['rows'][3]['val_accuracy'])} (разница "
        f"{nd['accuracy_gap_percentage_points']:.2f} п.п.), GI {fmt(nd['rows'][2]['GI'], 3)} и "
        f"{fmt(nd['rows'][3]['GI'], 3)}: различие GI сопровождалось расхождением точности. Это наблюдение "
        f"на одной паре, а не доказательство универсальной предсказательной силы GI.",
    )

    # --- references ---
    heading1(doc, "Список использованных источников")
    refs = [
        "Лабораторная работа 1. Почему глубокая сеть обучается или не обучается: инициализация, "
        "нормализация и остаточные связи. Курс «Нейронные сети», редакция 4 от 8 октября 2026 г. "
        "(файл lab1_trainability_1010.pdf).",
        "СТО ТПУ 2.5.01. Общие требования к оформлению учебных документов; разделы 6.1 и 6.10. "
        "Методические материалы ТПУ: https://portal.tpu.ru/SHARED/h/HUBUS/metodichka/Tab4/IDZ_oformlenie.pdf.",
        "He K., Zhang X., Ren S., Sun J. Delving deep into rectifiers: Surpassing human-level "
        "performance on ImageNet classification. Proc. ICCV, 2015, pp. 1026–1034.",
        "Glorot X., Bengio Y. Understanding the difficulty of training deep feedforward neural "
        "networks. Proc. AISTATS, PMLR 9:249–256, 2010.",
        "Ioffe S., Szegedy C. Batch normalization: Accelerating deep network training by reducing "
        "internal covariate shift. Proc. ICML, PMLR 37:448–456, 2015.",
        "Ba J. L., Kiros J. R., Hinton G. E. Layer normalization. arXiv:1607.06450, 2016.",
        "He K., Zhang X., Ren S., Sun J. Deep residual learning for image recognition. Proc. CVPR, "
        "2016, pp. 770–778.",
        "Hanin B., Rolnick D. How to start training: The effect of initialization and architecture. "
        "Advances in NeurIPS, 2018.",
        "PyTorch Documentation: torch.nn.init; torch.nn.Module (register_forward_hook, "
        "register_full_backward_hook). https://docs.pytorch.org/docs/stable/",
    ]
    for index, text in enumerate(refs, start=1):
        body(doc, f"{index}. {text}")

    # --- appendix ---
    heading1(doc, "Приложение A. Полные RUN_ID")
    body(
        doc,
        "В основном тексте используются короткие метки. Ниже приведены полные RUN_ID всех "
        "запусков, на которые ссылается отчёт: E1 (12), граница E1 (1), выбор LR (5), E2 (12), "
        "E3 (6) и дополнительный прогон Q2 (1).",
    )
    order = (
        [f"E1-{t}-d{d}" for d in [8, 24, 48, 96] for t in ["He", "X", "G"]]
        + ["E1-Bound"]
        + [f"LR-{lr:g}" for lr in [0.001, 0.003, 0.01, 0.03, 0.1]]
        + [f"E2-{t}-d{d}" for d in [8, 24, 48, 96] for t in ["P", "R1", "RS"]]
        + [f"E3-{t}-s{s}" for s in [1, 2, 3] for t in ["A", "B"]]
        + ["Q2-G-w1024-d16"]
    )
    rows = []
    for label in order:
        run_id = registry[label]["run_id"]
        rows.append([label, run_id[:64] + "\n" + run_id[64:]])
    tbl = doc.add_table(rows=len(rows) + 1, cols=2)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Cm(3.0), Cm(13.4)]
    for row in tbl.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = width
    for j, header in enumerate(["Метка", "Полный RUN_ID"]):
        _cell_text(tbl.rows[0].cells[j], header, size=10.5, bold=True)
    for i, (label, run_id) in enumerate(rows, start=1):
        _cell_text(tbl.rows[i].cells[0], label, size=10.5, align=WD_ALIGN_PARAGRAPH.LEFT)
        _cell_text(tbl.rows[i].cells[1], run_id, size=10, mono=True, align=WD_ALIGN_PARAGRAPH.LEFT)
    from docx.oxml import OxmlElement

    for r_index, row in enumerate(tbl.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if r_index == 0:
            header_el = OxmlElement("w:tblHeader")
            header_el.set(qn("w:val"), "true")
            tr_pr.append(header_el)
    body(
        doc,
        "Каждый RUN_ID связан с manifest.json, config.resolved.yaml, summary.json и диагностическими "
        "файлами каталога «实验结果/实验1/».",
    )

    # Word convention for this report series: the table caption sits above the table.
    body_children = list(doc.element.body)
    for child in body_children:
        if child.tag != qn("w:p"):
            continue
        text_value = "".join(node.text or "" for node in child.iter(qn("w:t")))
        if not text_value.strip().startswith("Таблица"):
            continue
        previous = child.getprevious()
        while previous is not None and previous.tag != qn("w:tbl"):
            previous = previous.getprevious()
        if previous is not None:
            doc.element.body.remove(child)
            previous.addprevious(child)

    doc.save(str(OUT_DOCX))
    print("saved:", OUT_DOCX)


if __name__ == "__main__":
    main()


