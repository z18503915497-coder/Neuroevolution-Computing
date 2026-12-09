# -*- coding: utf-8 -*-
"""Build the Russian Lab 2 report from saved artifacts (Lab 0 template for format only)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import docx
import yaml
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验2/分析"
REPORT_DIR = PROJECT / "实验报告/实验2"
FIG_DIR = REPORT_DIR / "figures"
TEMPLATE = PROJECT / "实验报告/实验0/实验0_正式报告.docx"
OUT_DOCX = REPORT_DIR / "实验2_正式报告.docx"

BODY_FONT = "Times New Roman"
MONO_FONT = "Courier New"


def load(name):
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


def set_run_font(run, size=14, bold=False, name=BODY_FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia"):
        rfonts.set(qn(attr), name)


def body(doc, text, first_indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.line_spacing = 1.5
    pf.first_line_indent = Pt(42.5) if first_indent else None
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    set_run_font(p.add_run(text), 14)
    return p


def heading1(doc, text, page_break=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.line_spacing = 1.5
    pf.first_line_indent = Pt(42.5)
    pf.page_break_before = page_break
    pf.keep_with_next = True
    set_run_font(p.add_run(text), 14, bold=True)
    return p


def heading2(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.line_spacing = 1.5
    pf.first_line_indent = Pt(42.5)
    pf.keep_with_next = True
    set_run_font(p.add_run(text), 14, bold=True)
    return p


def formula(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.line_spacing = 1.5
    set_run_font(p.add_run(text), 14)
    return p


def caption(doc, text, keep_next=True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.line_spacing = 1.5
    pf.keep_with_next = keep_next
    pf.keep_together = True
    pf.space_before = Pt(6)
    set_run_font(p.add_run(text), 14)
    return p


def figure(doc, path, caption_text, width_cm=16.0):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(doc, caption_text, keep_next=False)


def _cell(cell, text, size=10.5, mono=False, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    tc_pr = cell._tc.get_or_add_tcPr()
    v_align = OxmlElement("w:vAlign")
    v_align.set(qn("w:val"), "top")
    tc_pr.append(v_align)
    p = cell.paragraphs[0]
    p.paragraph_format.alignment = align
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.first_line_indent = None
    set_run_font(p.add_run("" if text is None else str(text)), size, bold=bold, name=MONO_FONT if mono else BODY_FONT)


def table(doc, headers, rows, widths, mono_cols=(), size=10.5, first_left=False):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    for row in tbl.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Cm(width)
    for col, width in zip(tbl.columns, widths):
        col.width = Cm(width)
    for j, h in enumerate(headers):
        _cell(tbl.rows[0].cells[j], h, size=size, bold=True)
    for i, row in enumerate(rows, 1):
        for j, value in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if (first_left and j == 0) else WD_ALIGN_PARAGRAPH.CENTER
            _cell(tbl.rows[i].cells[j], value, size=size, mono=j in mono_cols, align=align)
    for r_index, row in enumerate(tbl.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if r_index == 0:
            hdr = OxmlElement("w:tblHeader")
            hdr.set(qn("w:val"), "true")
            tr_pr.append(hdr)
    return tbl


def f(value, digits=4):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def sci(value, digits=3):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}e}"


def collect_run_ids():
    registry = {}
    root = PROJECT / "实验结果/实验2"
    for run_dir in sorted(root.iterdir()):
        sp = run_dir / "summary.json"
        if not sp.is_file():
            continue
        summary = json.loads(sp.read_text(encoding="utf-8"))
        if summary.get("kind") != "lab2_train":
            continue
        config = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
        name = config["experiment"]["name"]
        model = summary["model"]
        role = "C" if model == "resnet8" else "V"
        if name == "lab2_lr_selection":
            label = f"LR-{role}-{summary['lr']:g}"
        elif name == "lab2_e1_data_efficiency":
            label = f"E1-{role}-r{summary['fraction']:g}"
        elif name == "lab2_e3_main_comparison":
            label = f"E3-{role}-s{summary['seed']}"
        elif name == "lab2_q2_epoch_matched_cnn":
            label = "Q2-C"
        else:
            continue
        registry[label] = summary["run_id"]
    return registry


def main():
    e1 = load("E1_summary.json")
    e2 = load("E2_corruption_eval.json")
    e3 = load("E3_comparison.json")
    lr = load("LR_selection.json")
    q = load("Q1_Q5_answers.json")
    lab8 = load("Lab8_artifacts.json")
    acceptance = load("Lab2_acceptance.json")
    registry = collect_run_ids()
    cnn_summary = None
    vit_summary = None
    for run_dir in (PROJECT / "实验结果/实验2").iterdir():
        sp = run_dir / "summary.json"
        if not sp.is_file():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        if s.get("kind") != "lab2_train" or s["fraction"] != 1.0 or s["seed"] != 1:
            continue
        cfg = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
        if cfg["experiment"]["name"] != "lab2_e1_data_efficiency":
            continue
        if s["model"] == "resnet8":
            cnn_summary = s
        elif s["model"] == "vit_tiny":
            vit_summary = s
    if cnn_summary is None or vit_summary is None:
        raise SystemExit("missing r=1 E1 summaries")
    cm_ratio = cnn_summary["resources"]["cm_measured"] / vit_summary["resources"]["cm_measured"]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figs = {}
    for name in [
        "E1_curves.png",
        "E1_time_accuracy.png",
        "E2_corruption_curves.png",
        "Lab2_delta_map.png",
        "E3_paired_differences.png",
    ]:
        shutil.copy2(ANALYSIS / name, FIG_DIR / name)
        figs[name] = FIG_DIR / name

    doc = docx.Document(str(TEMPLATE))
    props = doc.core_properties
    props.author = "Чжи Жуйпэн"
    props.last_modified_by = "Чжи Жуйпэн"
    props.title = (
        "Лабораторная работа № 2. Архитектурные inductive biases в компьютерном зрении: "
        "CNN vs Vision Transformer"
    )
    props.subject = "Лабораторная работа № 2 по курсу «Нейронные сети»"
    props.comments = ""
    props.category = ""

    cover_number = None
    cover_title = None
    for p in doc.paragraphs[:40]:
        text = p.text.strip()
        if text.startswith("Лабораторная работа"):
            cover_number = p
        if text.startswith("«Инфраструктура"):
            cover_title = p
    if cover_number is not None:
        cover_number.runs[0].text = "Лабораторная работа № 2"
        for run in cover_number.runs[1:]:
            run.text = ""
    if cover_title is not None:
        cover_title.runs[0].text = (
            "«Архитектурные inductive biases в компьютерном зрении: "
            "CNN vs Vision Transformer — sample efficiency, augmentation и distribution shift»"
        )
        for run in cover_title.runs[1:]:
            run.text = ""

    body_el = doc.element.body
    started = False
    for child in list(body_el):
        if child.tag == qn("w:sectPr"):
            continue
        if not started and child.tag == qn("w:p"):
            text = "".join(node.text or "" for node in child.iter(qn("w:t")))
            if text.strip().startswith("1 Профиль"):
                started = True
        if started:
            body_el.remove(child)
    doc.add_paragraph()

    # ---- Part 1 ----
    heading1(doc, "1 Профиль и протокол эксперимента")
    heading2(doc, "1.1 Индивидуальный профиль и режимы")
    body(
        doc,
        "Профиль P0de9b5 (lab_pick); доли r, искажения и A2 — в таблице 1. Перемешивание "
        "индексов — base_seed=1071358815. В E1/E2 seed j = 1; в E3 — seeds 1, 2, 3, причём запуски "
        "j = 1 при доле ξ* входят в E3 согласно PDF.",
    )
    body(
        doc,
        "Данные — CIFAR-10, проектное разбиение ЛР0: train 43000, val 5000, cal 2000, test 10000; "
        "официального протокола курса нет, cal не читается. val — выбор LR; E1/E2 — test по "
        "протоколу PDF; E2 на test задаёт ξ*, E3 проверяет его на трёх seeds (seed 1 повторно из "
        "E1), поэтому E3 не является полностью независимой внешней слепой проверкой.",
    )
    body(
        doc,
        "Модели — CPU-вариант из PDF: ResNet-8 (3×3, блоки 64/128/256, шаги 1, 2, 2) и ViT-tiny "
        "(patch 4, D = 192, 3 головы, 3 блока, MLP 768), Er = S·B/nr. A1 — случайный фрагмент "
        "32×32 (pad 4) и горизонтальное отражение.",
    )
    body(
        doc,
        "Режим сравнения — param_matched: параметры различаются на 10.7 % (≤ 20 %), но по "
        f"вычислениям модели не сопоставимы (Cm различается в {cm_ratio:.2f} раза), поэтому "
        "compute_matched не заявляется.",
    )
    table(
        doc,
        ["Параметр", "Значение"],
        [
            ["Профиль / seed ЛР0", "P0de9b5 / 1071358815"],
            ["Доли r", "[0.05, 0.1, 0.25, 0.5, 1.0]"],
            ["Искажения профиля", "gaussian_noise, occlusion, translation (s=0..3)"],
            ["A2", "trivialaugment + mixup"],
            ["Модели", "ResNet-8 (1 227 594) / ViT-tiny (1 358 986)"],
            ["Протокол", "AdamW wd=0.05, warmup 5 %, cosine; S=3000, B=128; A1"],
            ["Скорости обучения", f"CNN {lr['selected']['cnn']['lr']:g}; ViT {lr['selected']['vit']['lr']:g}"],
            ["Режим сравнения", "param_matched (10.7 % по параметрам)"],
            ["Данные", "проектное разбиение 43000/5000/2000/10000; val — выбор LR, test — протокол E1/E2 и ξ*, E3 — три seed"],
        ],
        [4.9, 11.5],
        first_left=True,
        size=10.5,
    )
    caption(doc, "Таблица 1 – Профиль, данные и условия обучения Lab 2")
    heading2(doc, "1.2 Выбор скорости обучения")
    body(doc, "Кандидаты LR при r = 1 по val accuracy:")
    lr_rows = []
    for c in sorted(lr["candidates"], key=lambda x: (x["role"], x["lr"])):
        lr_rows.append(
            [c["role"].upper(), f"{c['lr']:g}", f(c["final_val_accuracy"]), f(c["final_val_loss"]), f"{c['train_time_sec']/60:.1f}", f"LR-{'C' if c['role']=='cnn' else 'V'}-{c['lr']:g}"]
        )
    table(doc, ["Модель", "LR", "val acc", "val loss", "время, мин", "RUN_ID"], lr_rows, [2.2, 1.8, 2.4, 2.4, 2.6, 4.2], mono_cols=(5,), size=10.5)
    caption(doc, "Таблица 2 – Сетка скоростей обучения при r = 1")
    body(
        doc,
        f"Выбраны LR = {lr['selected']['cnn']['lr']:g} для CNN и {lr['selected']['vit']['lr']:g} для ViT "
        "(максимальная val accuracy, при равенстве — меньший val loss, затем меньший LR).",
    )

    # ---- Part 2: resources ----
    heading1(doc, "2 Ресурсы моделей", page_break=False)
    cnn_r1 = next(c for c in e1["curves"] if c["fraction"] == 1.0)
    vit_r1 = cnn_r1
    cnn_summary = None
    vit_summary = None
    root = PROJECT / "实验结果/实验2"
    for run_dir in root.iterdir():
        sp = run_dir / "summary.json"
        if not sp.is_file():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        if s.get("kind") != "lab2_train" or s["fraction"] != 1.0 or s["seed"] != 1:
            continue
        cfg = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
        if cfg["experiment"]["name"] != "lab2_e1_data_efficiency":
            continue
        if s["model"] == "resnet8":
            cnn_summary = s
        elif s["model"] == "vit_tiny":
            vit_summary = s
    if cnn_summary is None or vit_summary is None:
        raise SystemExit("missing r=1 E1 summaries")
    resource_rows = []
    for label, s in (("CNN (ResNet-8)", cnn_summary), ("ViT-tiny", vit_summary)):
        r = s["resources"]
        resource_rows.append(
            [
                label,
                f"{r['num_parameters']:,}".replace(",", " "),
                sci(r["cm_measured"]),
                f(r["latency_b1_median_sec"] * 1000, 2) + " мс",
                f(r["throughput_b128_samples_per_sec"], 0),
                "n/a (CPU)",
                f"{s['train_time_sec']/60:.1f} мин",
            ]
        )
    table(
        doc,
        ["Модель", "|θ|", "Cm", "latency B=1", "throughput B=128, обр./с", "пик. память", "время r=1"],
        resource_rows,
        [3.0, 2.0, 1.9, 2.1, 2.9, 1.9, 2.2],
        size=10,
    )
    caption(doc, "Таблица 3 – Паспорт ресурсов (медиана 30 замеров после 10 прогревочных)")
    body(
        doc,
        "Измеренные Cm совпадают с формулами (2.6)/(2.7) с ошибкой 0.00 % (для ViT добавлены QKᵀ, "
        "AV и QKV); профилировщик параметры не меняет.",
    )

    # ---- Part 3: E1 ----
    heading1(doc, "3 E1: эффективность по объёму данных", page_break=False)
    body(
        doc,
        "Обе модели обучены на каждой доле при S = 3000, B = 128 (таблица 4). Подмножества Dr "
        "вложены, сбалансированы по классам, индексы перемешаны один раз с base_seed ЛР0.",
    )
    e1_rows = []
    for c, d in zip(e1["curves"], e1["deltas"]):
        e1_rows.append(
            [
                f"{c['fraction']:g}",
                c["subset_size"],
                f(c["cnn_test"]),
                f(c["vit_test"]),
                f"{d['delta_test']:+.4f}",
                f"{c['cnn_epochs']}/{c['vit_epochs']}",
                f"E1-C-r{c['fraction']:g}",
                f"E1-V-r{c['fraction']:g}",
            ]
        )
    table(doc, ["r", "|Dr|", "CNN test", "ViT test", "Δ", "эпохи C/V", "RUN_ID CNN", "RUN_ID ViT"], e1_rows, [1.3, 1.5, 2.0, 2.0, 1.8, 2.0, 2.9, 2.9], mono_cols=(6, 7), size=9.5)
    caption(doc, "Таблица 4 – E1: точность на test по долям r")
    figure(doc, figs["E1_curves.png"], "Рисунок 1 – E1: M(r) и Δ(r) = M_ViT − M_CNN (лог. ось r)")
    figure(doc, figs["E1_time_accuracy.png"], "Рисунок 2 – E1: время обучения и точность при r = 1")
    r_star = e1["r_star"]
    body(
        doc,
        f"Порог смены лидера r* = {r_star if r_star is not None else 'null (в диапазоне профиля не найден)'}. "
        "Каждый запуск — 3000 шагов, число эпох растёт как 1/nr. За r = 1 кривую не продолжить: "
        "новых изображений CIFAR-10 в train нет.",
    )

    # ---- Part 4: E2 ----
    heading1(doc, "4 E2: сдвиг распределения", page_break=False)
    body(
        doc,
        "Использованы модели E1 при r = 1. Для трёх искажений и s = 0..3 измерены M_c(s), "
        "δ_c(s) = (M_clean − M_c(s))/(M_clean + 10⁻¹²) и M̄_c по s = 1, 2, 3; Δ = M_ViT − M_CNN. "
        "Искажения применяются к изображениям в [0,1] до нормализации, метки не меняются; один "
        "seed задаёт шум, серый квадрат, сдвиг и перестановку блоков; изображения одинаковы для "
        "обеих моделей. Отрицательное δ означает рост точности.",
    )
    e2_rows = []
    clean_cnn = float(e2["clean_accuracy"]["cnn"])
    clean_vit = float(e2["clean_accuracy"]["vit"])
    for name in e2["corruptions"]:
        for s in (0, 1, 2, 3):
            entry = e2["table"][name][str(s)]
            delta_cnn = 0.0 if s == 0 else (clean_cnn - entry["cnn_accuracy"]) / (clean_cnn + 1e-12)
            delta_vit = 0.0 if s == 0 else (clean_vit - entry["vit_accuracy"]) / (clean_vit + 1e-12)
            e2_rows.append([
                name,
                s,
                f(entry["cnn_accuracy"]),
                f(entry["vit_accuracy"]),
                f(delta_cnn),
                f(delta_vit),
                f"{entry['delta_vit_minus_cnn']:+.4f}",
            ])
        summary = e2["table"][name]["summary"]
        e2_rows.append([
            name,
            "среднее",
            f(summary["cnn_mean_accuracy"]),
            f(summary["vit_mean_accuracy"]),
            f(summary["cnn_mean_relative_drop"]),
            f(summary["vit_mean_relative_drop"]),
            f"{summary['mean_difference_vit_minus_cnn']:+.4f}",
        ])
    table(
        doc,
        ["Искажение", "s", "M_CNN", "M_ViT", "δ_CNN", "δ_ViT", "Δ"],
        e2_rows,
        [2.7, 2.0, 2.0, 2.0, 2.1, 2.1, 2.2],
        size=10,
    )
    caption(doc, "Таблица 5 – E2: M_c(s), δ_c(s) и среднее M̄_c на искажённом test")
    figure(doc, figs["E2_corruption_curves.png"], "Рисунок 3 – E2: M_c(s) для трёх искажений профиля")
    leader = e2["leader_changes"]
    body(
        doc,
        "Смена лидера — разные знаки разностей на чистом test и по M̄_c при обеих не меньше "
        "1 п.п. (2·√(0.25/10000) = 0.01). Результаты: "
        + "; ".join(f"{name}: {'есть' if value else 'нет'}" for name, value in leader.items())
        + ". Выводы относятся только к искажениям, сохраняющим метку.",
    )

    # ---- Part 5: E3 and map ----
    heading1(doc, "5 E3 и карта относительного преимущества", page_break=False)
    body(
        doc,
        "Режим главного вывода ξ* — r = 1 при gaussian_noise; основная метрика — M̄_c по "
        "s = 1, 2, 3 (PDF 2.11), чистая точность — вспомогательная. Гипотеза предрегистрирована в "
        f"hypothesis_lab2.md (коммит {e3['preregistration_commit']}); предрегистрация раньше "
        f"запусков: {e3['preregistration_before_runs']}. Условия — как в §1; seed "
        f"искажений = {e3['corruption_seed']}. LR выбраны по val и заморожены: сравнение "
        "архитектурное при фиксированном рецепте, а не изоляция причинного эффекта при одинаковом "
        "LR. Аудит коммитов 6a0ab14/7909930: код и данные не менялись.",
    )
    body(
        doc,
        "Файл предрегистрации — hypothesis_lab2.md (не перезаписывает hypothesis.md ЛР1); его "
        "blob-хеш после коммита 7909930 не изменился. Копия hypothesis.md создана после обучения "
        "и не выдаётся за предрегистрацию.",
    )
    e3_run_rows = []
    for seed in e3["seeds"]:
        e3_run_rows.append([seed["seed"], f(seed["cnn_metric"]), f(seed["vit_metric"]), f"{seed['delta']:+.4f}", f"{seed['delta_clean_aux']:+.4f}"])
    table(doc, ["seed j", "M_c CNN", "M_c ViT", "Δj", "clean Δ (вспом.)"], e3_run_rows, [1.8, 3.0, 3.0, 2.8, 3.2], size=10.5)
    caption(doc, "Таблица 6 – E3: парные разности средней точности при gaussian_noise (r = 1)")
    figure(doc, figs["E3_paired_differences.png"], "Рисунок 4 – E3: Δj средней точности на gaussian_noise, среднее и полоса ±2sΔ")
    body(
        doc,
        f"Δ̄ = {e3['mean']:.6f}; sΔ = {e3['sample_std']:.9f} (n−1 = 2); 2sΔ = {e3['two_std']:.9f}. "
        f"Все три Δj одного знака: {e3['same_sign']}; критерий PDF |Δ̄| ≥ 2sΔ выполняется: "
        f"{abs(e3['mean']) >= e3['two_std']}. Итог: «{e3['conclusion']}». Три seed описывают разброс "
        "весов и порядка batch, но не разброс от выбора Dr и рецепта.",
    )
    figure(doc, figs["Lab2_delta_map.png"], "Рисунок 5 – Карта Δ(ξ): по долям r и по чистому/искажённому test (среднее по s = 1..3)")
    body(
        doc,
        "Карта (рисунок 5) построена при условиях §1; seed j = 1 для E1/E2, три seed для E3; "
        "E3 — предрегистрированная проверка, а не внешний blind test.",
    )

    # ---- Part 6: counterfactuals ----
    heading1(doc, "6 Контрфактические вопросы и ограничения", page_break=False)
    heading2(doc, "Q1. Изменение Δ(r)")
    q1 = q["Q1"]
    body(
        doc,
        f"Δ(r) по точкам профиля: " + ", ".join(f"r={k}: {v:+.4f}" for k, v in q1["delta_by_fraction"].items())
        + f"; изменение от наименьшей доли к r = 1: {q1['delta_change_min_to_r1']:+.4f}. "
        "За r = 1 кривую не продолжить: новых изображений CIFAR-10 в train нет. Причиной могут "
        "быть также аугментация, рецепт и бюджет вычислений.",
    )
    if q["Q2"] is not None:
        heading2(doc, "Q2. CNN при числе шагов, равном эпохам r = 1")
        q2 = q["Q2"]
        body(
            doc,
            f"При r = 1 S = 3000 шагов — это {q2['epochs_at_r1']:.3f} эпох (336 batch/эпоха); "
            f"на наименьшей доле (17 batch/эпоха) — {q2['q2_steps']} шага. CNN с этим числом шагов "
            f"(RUN_ID Q2-C): test accuracy {q2['q2_test_accuracy']:.4f} против "
            f"{q2['e1_test_accuracy']:.4f} у E1 с 3000 шагов; разница {q2['delta_test_pp']:+.2f} п.п. — "
            "вклад числа обновлений при фиксированной доле данных.",
        )
    heading2(doc, "Q3. Cm, время и режимы сравнения")
    q3 = q["Q3"]
    body(
        doc,
        f"Параметры: CNN {q3['parameters']['cnn']:,}, ViT {q3['parameters']['vit']:,}, отношение "
        f"{q3['parameters']['ratio_vit_over_cnn']:.3f} → режим param_matched выполнен "
        f"({q3['param_matched']}). Cm: {sci(q3['cm']['cnn'])} и {sci(q3['cm']['vit'])}, отношение "
        f"{q3['cm']['ratio_vit_over_cnn']:.3f} → compute_matched НЕ выполнен "
        f"({q3['compute_matched']}). Время при r = 1: {q3['train_time_sec_r1']['cnn']/60:.1f} мин "
        f"и {q3['train_time_sec_r1']['vit']/60:.1f} мин.",
    )
    heading2(doc, "Q4. Уменьшение патча вдвое")
    q4 = q["Q4"]
    body(
        doc,
        f"При P = 2: N = 256, N′ = 257; слагаемое 2N′²D растёт в {q4['attention_term_ratio']:.2f} "
        f"раза. Cm: {sci(q4['cm_original'])} → {sci(q4['cm_new_measured'])} "
        f"(формула {sci(q4['cm_new_formula'])}). Параметры почти не меняются "
        f"({q4['parameters_original']:,} → {q4['parameters_new']:,}, {q4['parameters_relative_change']*100:+.2f} %): "
        "проекция патча и позиционные вложения добавляют немного, основные матрицы D×D от N не зависят.",
    )
    if q["Q5"] is not None:
        heading2(doc, "Q5. Сдвиги 2, 4 и 8 пикселей")
        q5 = q["Q5"]
        body(
            doc,
            "Относительное падение точности при translation: "
            + "; ".join(
                f"s={s} ({v['shift_pixels']} px): CNN {v['cnn_relative_drop']*100:.2f} %, ViT {v['vit_relative_drop']*100:.2f} %"
                for s, v in q5["levels"].items()
            )
            + ". P = 4, шаг CNN = 8: 2 px не кратен ни P, ни шагу; 4 px кратен P, но не шагу; 8 px "
            "кратен обоим. A1 (pad 4) покрывает сдвиги 2 и 4 px, но не 8 px.",
        )
        body(
            doc,
            "Формула (2.2) описывает эквивариантность свёртки к сдвигу в идеальных условиях; нулевое "
            "дополнение и шаг 8 нарушают её, а A1 включает сдвиги 2 и 4 px в обучение. Наблюдаемые "
            "числа лучше согласуются с A1 и шагом CNN, чем с (2.2); это объяснение, а не "
            "доказанная причина.",
        )
    body(
        doc,
        "Ограничения: официального протокола данных курса нет, разбиение CIFAR-10 проектное. "
        "E1 и E2 — один seed, E3 — три общих seed; вывод E3 относится только к текущим данным и "
        "рецепту. E1/E2 используют test по протоколу PDF; ξ* "
        "выбран по E2 test и проверен на трёх seeds с повторным seed 1 — это не независимая внешняя "
        "слепая проверка. LR выбраны по val отдельно и заморожены, поэтому сравнение архитектурное, "
        "а не причинная изоляция при одинаковом LR. A1 применяется в E1–E3, A2 "
        "(trivialaugment+mixup) доступна через конфигурацию. Режим сравнения — param_matched; по "
        "вычислениям модели не сопоставимы.",
    )

    # ---- references ----
    heading1(doc, "Список использованных источников", page_break=True)
    refs = [
        "Лабораторная работа 2. Архитектурные inductive biases в компьютерном зрении: CNN vs Vision "
        "Transformer. Курс «Нейронные сети», редакция 4 от 8 октября 2026 г. (файл lab2_cnn_vs_vit_1010.pdf).",
        "СТО ТПУ 2.5.01. Общие требования к оформлению учебных документов; разделы 6.1 и 6.10.",
        "He K., Zhang X., Ren S., Sun J. Deep residual learning for image recognition. Proc. CVPR, 2016.",
        "Dosovitskiy A., Beyer L., Kolesnikov A. et al. An image is worth 16x16 words: Transformers for "
        "image recognition at scale. Proc. ICLR, 2021.",
        "Touvron H., Cord M., Douze M. et al. Training data-efficient image transformers & distillation "
        "through attention. Proc. ICML, 2021.",
        "Hendrycks D., Dietterich T. Benchmarking neural network robustness to common corruptions and "
        "perturbations. Proc. ICLR, 2019.",
        "Bhojanapalli S., Chakrabarti A., Glasner D. et al. Understanding robustness of transformers for "
        "image classification. Proc. ICCV, 2021.",
        "PyTorch Documentation: torchvision.models; torchvision.transforms; torch.utils.benchmark.",
    ]
    for index, text in enumerate(refs, 1):
        body(doc, f"{index}. {text}")

    # ---- appendix ----
    heading1(doc, "Приложение A. Полные RUN_ID", page_break=True)
    body(
        doc,
        "Короткие метки сопоставлены полным RUN_ID: LR (6), E1 (10), E3 (6), Q2 (1); E2 — модели "
        "E1 при r = 1. Файлы — manifest/config/summary/metrics.",
    )
    order = [f"LR-{r}-{lr:g}" for r in ["C", "V"] for lr in [0.0003, 0.001, 0.003]]
    order += [f"E1-{r}-r{fr:g}" for fr in [0.05, 0.1, 0.25, 0.5, 1] for r in ["C", "V"]]
    order += [f"E3-{r}-s{s}" for s in [1, 2, 3] for r in ["C", "V"]]
    order += ["Q2-C"]
    seed1_map = {
        "E3-C-s1": e3["runs_seed1"][0]["run_id"],
        "E3-V-s1": e3["runs_seed1"][1]["run_id"],
    }
    rows = []
    for label in order:
        rid = seed1_map.get(label) or registry.get(label)
        if rid is None:
            continue
        rows.append([label, rid])
    groups = [rows[:16], rows[16:]]
    for group_index, group_rows in enumerate(groups):
        if group_index == 1:
                    body(doc, "Продолжение приложения A: запуски E3 и Q2.")
        tbl = doc.add_table(rows=len(group_rows) + 1, cols=2)
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        widths = [Cm(2.4), Cm(14.0)]
        for row in tbl.rows:
            for cell, width in zip(row.cells, widths):
                cell.width = width
        for col, width in zip(tbl.columns, widths):
            col.width = width
        for j, header in enumerate(["Метка", "Полный RUN_ID"]):
            _cell(tbl.rows[0].cells[j], header, size=10.5, bold=True)
        for i, (label, rid) in enumerate(group_rows, 1):
            _cell(tbl.rows[i].cells[0], label, size=10.5, align=WD_ALIGN_PARAGRAPH.LEFT)
            cell = tbl.rows[i].cells[1]
            cell.text = ""
            tc_pr = cell._tc.get_or_add_tcPr()
            v_align = OxmlElement("w:vAlign")
            v_align.set(qn("w:val"), "top")
            tc_pr.append(v_align)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_before = Pt(1)
            paragraph.paragraph_format.space_after = Pt(1)
            first = paragraph.add_run(rid[:64])
            set_run_font(first, 10, name=MONO_FONT)
            first.add_break()
            second = paragraph.add_run(rid[64:])
            set_run_font(second, 10, name=MONO_FONT)
        for r_index, row in enumerate(tbl.rows):
            tr_pr = row._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:cantSplit"))
            if r_index == 0:
                hdr = OxmlElement("w:tblHeader")
                hdr.set(qn("w:val"), "true")
                tr_pr.append(hdr)

    # move table captions above tables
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


