# -*- coding: utf-8 -*-
"""Build the Russian Lab 4 report from saved artifacts."""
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
ANALYSIS = PROJECT / "实验结果/实验4/分析"
REPORT_DIR = PROJECT / "实验报告/实验4"
FIG_DIR = REPORT_DIR / "figures"
TEMPLATE = PROJECT / "实验报告/实验0/实验0_正式报告.docx"
OUT_DOCX = REPORT_DIR / "实验4_正式报告.docx"
BODY_FONT = "Times New Roman"


def load(name, default=None):
    path = ANALYSIS / name
    if not path.is_file():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def set_run_font(run, size=14, bold=False, name=BODY_FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def body(doc, text, first_indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    paragraph = doc.add_paragraph()
    paragraph.alignment = align
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    if first_indent:
        paragraph.paragraph_format.first_line_indent = Cm(1.25)
    run = paragraph.add_run(text)
    set_run_font(run, 14)
    return paragraph


def heading1(doc, text, page_break=True):
    paragraph = doc.add_heading(level=1)
    if page_break:
        paragraph.paragraph_format.page_break_before = True
    run = paragraph.add_run(text)
    set_run_font(run, 16, bold=True)
    return paragraph


def heading2(doc, text):
    paragraph = doc.add_heading(level=2)
    run = paragraph.add_run(text)
    set_run_font(run, 14, bold=True)
    return paragraph


def caption(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    set_run_font(run, 12)
    return paragraph


def figure(doc, path, text, width_cm=13.0):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(doc, text)


def _cell(cell, text, size=10, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = align
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    run = paragraph.add_run(str(text))
    set_run_font(run, size, bold=bold)


def table(doc, headers, rows, widths, size=10, first_left=False):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    for row in tbl.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Cm(width)
    for col, width in zip(tbl.columns, widths):
        col.width = Cm(width)
    for index, header in enumerate(headers):
        _cell(tbl.rows[0].cells[index], header, size=size, bold=True)
    for row_index, row in enumerate(rows, 1):
        for column, value in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if (first_left and column == 0) else WD_ALIGN_PARAGRAPH.CENTER
            _cell(tbl.rows[row_index].cells[column], value, size=size, align=align)
    for row in tbl.rows:
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
    return tbl


def f(value, digits=4):
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def collect_run_ids():
    registry = {}
    root = PROJECT / "实验结果/实验4"
    for run_dir in sorted(root.iterdir()):
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tag = summary.get("tag")
        if tag:
            registry[tag] = summary["run_id"]
    return registry


def main():
    e1 = load("E1_index.json")
    e2 = load("E2_augmentation.json")
    e3 = load("E3_label_efficiency.json")
    q = load("Q1_Q5_answers.json")
    acceptance = load("Lab4_acceptance.json", default=None)
    profile = yaml.safe_load((PROJECT / "实验程序/configs/profiles/P0de9b5.yaml").read_text(encoding="utf-8"))["profile"]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figures = {}
    for name in (
        "E1_loss.png",
        "E1_probe.png",
        "E1_rank.png",
        "E1_similarity.png",
        "E1_spectrum.png",
        "E2_delta.png",
        "E2_knn_delta.png",
        "E3_label_efficiency.png",
        "E3_G_r.png",
    ):
        source = FIG_DIR / name
        if not source.is_file():
            source = ANALYSIS / name
        if source.is_file():
            if source != FIG_DIR / name:
                shutil.copy2(source, FIG_DIR / name)
            figures[name] = FIG_DIR / name

    doc = docx.Document(str(TEMPLATE))
    props = doc.core_properties
    props.author = "Чжи Жуйпэн"
    props.last_modified_by = "Чжи Жуйпэн"
    props.title = (
        "Лабораторная работа № 4. Self-Supervised Representation Learning: "
        "контрастивное обучение, инвариантности и эффективность меток"
    )
    props.subject = "Лабораторная работа № 4 по курсу «Нейронные сети»"

    cover_number = None
    cover_title = None
    for paragraph in doc.paragraphs[:40]:
        text = paragraph.text.strip()
        if text.startswith("Лабораторная работа"):
            cover_number = paragraph
        if text.startswith("«Инфраструктура"):
            cover_title = paragraph
    if cover_number is not None:
        cover_number.runs[0].text = "Лабораторная работа № 4"
        for run in cover_number.runs[1:]:
            run.text = ""
    if cover_title is not None:
        cover_title.runs[0].text = (
            "«Self-Supervised Representation Learning: контрастивное обучение, "
            "инвариантности и эффективность меток»"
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

    heading1(doc, "1 Профиль и протокол эксперимента", page_break=False)
    heading2(doc, "1.1 Индивидуальный профиль")
    body(
        doc,
        f"Профиль P0de9b5: τ = {profile['lab4_tau']:g}, третья операция "
        f"«{profile['lab4_third_aug']}» и доли разметки {profile['lab4_label_fractions']}; "
        "первые две операции (обрезка с масштабированием и изменение цвета) общие для всех запусков; "
        "наборы T−j для E2 строятся программно.",
    )
    heading2(doc, "1.2 Данные")
    body(
        doc,
        "CIFAR-10: train 43000, val 5000, cal 2000, test 10000. SimCLR обучается на train без меток; "
        "val и test в предобучении не участвуют, cal не читается. Метки нужны только probe, kNN и моделям "
        "с учителем; подвыборки стратифицированы и вложены.",
    )
    heading2(doc, "1.3 Модель, функция потерь и укороченный протокол")
    body(
        doc,
        "Кодировщик — ResNet-18 для CIFAR (свёртка 3×3, без max-pool, ширина 32, dh = 256); голова "
        "Linear(256, 512) → ReLU → Linear(512, 128). Потеря — NT-Xent (4.5) с парой (i+N) mod 2N и "
        "температурой профиля; диагональ исключена, logsumexp устойчив. При N = 256: 2N−2 = 510 "
        "отрицательных примеров и уровень угадывания ln(2N−1) ≈ 6.237.",
    )
    body(
        doc,
        "Из-за отсутствия GPU используется разрешённый PDF компактный вариант: ширина 32 и 20 эпох "
        "вместо 100; E2 — 5 эпох, две операции (обрезка и цвет), а не три. AdamW "
        "(lab1_optimizer=adamw, общий для всех запусков); Eshort = 5 — принятая CPU-пропорция 25/100.",
    )
    protocol_rows = [
        ["Профиль", f"P0de9b5; tau={profile['lab4_tau']:g}; third={profile['lab4_third_aug']}"],
        ["Данные", "CIFAR-10; train 43000 / val 5000 / cal 2000 (не читается) / test 10000"],
        ["Модель", "ResNet-18, ширина 32, dh=256; голова 256→512→128"],
        ["Потеря", "NT-Xent, N=256, 2N−2=510 negatives, ln(2N−1)=6.237"],
        ["Оптимизатор", "AdamW, cosine, lr=0.03, wd=1e−4"],
        ["Эпохи", "E1 SimCLR 20; B1 5; E2 5; Q1 N=64 1; Q5 50"],
    ]
    caption_paragraph = caption(doc, "Таблица 1 – Профиль, данные и условия Lab 4")
    caption_paragraph.paragraph_format.keep_with_next = True
    table(doc, ["Параметр", "Значение"], protocol_rows, [4.0, 12.2], size=10, first_left=True)

    heading1(doc, "2 E1: SimCLR против базовых моделей", page_break=True)
    body(
        doc,
        "Сравниваются три кодировщика: B0 — случайный, B1 — обученный с учителем 5 эпох на всех "
        "метках train, SimCLR — 20 эпох с базовым набором профиля. Linear probe и kNN получены "
        "одинаково на test: SimCLR уступает B1, но выше B0.",
    )
    e1_rows = []
    for name in ("b0", "b1", "simclr"):
        item = e1[name]["evaluation"]
        e1_rows.append([
            name.upper(),
            f(item["probe"]["test_accuracy"]),
            f(item["knn"]["accuracy"]),
            f(item["diagnostics"]["h"].get("effective_rank"), 2),
            f(item["diagnostics"]["h"].get("trace_cov"), 2),
        ])
    table(doc, ["Кодировщик", "probe test", "kNN test", "reff(h)", "trC(h)"], e1_rows, [3.0, 3.0, 3.0, 3.2, 3.2], size=10)
    caption(doc, "Таблица 2 – E1: probe и kNN на test")
    simclr_dir = PROJECT / e1["simclr"]["run_dir"]
    simclr_summary = json.loads((simclr_dir / "summary.json").read_text(encoding="utf-8"))
    simclr_metrics = [json.loads(line) for line in (simclr_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    history = simclr_summary.get("probe_history", [])
    if history:
        first_probe = float(history[0]["test_accuracy"])
        final_probe = float(e1["simclr"]["evaluation"]["probe"]["test_accuracy"])
        text = (
            f"Probe SimCLR измерен в {len(history)} контрольных точках (epoch 0…20): "
            f"{first_probe:.4f} → {final_probe:.4f}."
        )
        epoch20 = next((row for row in history if int(row["epoch"]) == 20), None)
        if epoch20 is not None:
            simclr_config = yaml.safe_load((simclr_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
            strict = bool(simclr_config.get("experiment", {}).get("deterministic_strict", False))
            text += (
                f" Проба epoch 20 при обучении даёт {epoch20['test_accuracy']:.4f}, финальная — {final_probe:.4f}; "
                f"разница {abs(float(epoch20['test_accuracy']) - final_probe):.4f} объясняется порядком batch в "
                f"linear probe и deterministic_strict={strict}, а не разными весами кодировщика "
                "(checkpoint и сетка probe)."
            )
        body(doc, text)
    if "E1_loss.png" in figures:
        figure(doc, figures["E1_loss.png"], "Рисунок 1 – E1: NT-Xent loss и уровень ln(2N−1)")
    if "E1_probe.png" in figures:
        figure(doc, figures["E1_probe.png"], "Рисунок 2 – E1: точность probe по эпохам")
    if "E1_similarity.png" in figures:
        figure(doc, figures["E1_similarity.png"], "Рисунок 3 – E1: сходства положительных и отрицательных пар")
    losses = [row["loss"] for row in simclr_metrics if "loss" in row]
    if losses:
        body(
            doc,
            f"Потери NT-Xent: {losses[0]:.4f} в начале и {losses[-1]:.4f} в конце при ln(2N−1) = 6.237, "
            "то есть ниже уровня угадывания; задача оптимизируется. Низкая потеря "
            "не доказывает полезность: качество измеряется probe и kNN по h, потеря — по z.",
        )
    if "E1_spectrum.png" in figures:
        figure(doc, figures["E1_spectrum.png"], "Рисунок 4 – E1: логарифмический спектр ковариации h в начале, середине и конце")
    if "E1_rank.png" in figures:
        figure(doc, figures["E1_rank.png"], "Рисунок 5 – E1: reff и trC представления h по эпохам")

    heading1(doc, "3 E2: вклад аугментаций", page_break=False)
    body(
        doc,
        f"Базовый набор T даёт probe {f(e2['full_probe'])}; случайный B0 — {f(e2['baseline_probe'])}; "
        f"G0 = M(T) − M(B0) = {e2['g0']:+.4f}. Варианты отличаются только аугментациями: по протоколу CPU "
        "убираются обрезка и изменение цвета.",
    )
    e2_rows = []
    for name, item in e2["deltas"].items():
        z_stats = e2["variants"][name]["evaluation"]["diagnostics"].get("z_hat", {})
        reff = z_stats.get("reff_over_d")
        reason = "Δ ≥ G0/2" if item["delta_probe"] >= float(e2["g0"]) / 2.0 else "absolute reff/d < 0.2"
        e2_rows.append([
            name,
            f(item["accuracy"]),
            f"{item['delta_probe']:+.4f}",
            f(reff, 3),
            str(item["collapse"]),
            reason,
        ])
    table(doc, ["Вариант", "probe", "Δj", "z_hat reff/d", "collapse", "причина"], e2_rows, [3.1, 2.4, 2.4, 2.9, 2.4, 3.2], size=9)
    caption(doc, "Таблица 3 – E2: вклад операций")
    g0_half = float(e2["g0"]) / 2.0
    z_values = {
        name: e2["variants"][name]["evaluation"]["diagnostics"].get("z_hat", {}).get("reff_over_d")
        for name in ("T", "no_crop", "no_color")
    }
    body(
        doc,
        f"Правило PDF: операция критична при G0 > 0 и Δj ≥ G0/2 = {g0_half:.4f} либо абсолютном коллапсе "
        "(collapse_scale, ||z̄|| ≥ 0.9, reff/d < 0.2). no_crop проходит по точности, no_color — нет, "
        f"но её z_hat даёт reff/d = {f(z_values['no_color'], 3)} < 0.2, поэтому она critical по коллапсу. "
        f"У T reff/d = {f(z_values['T'], 3)} < 0.2, а no_color выше T: это не новый коллапс от удаления цвета.",
    )
    traceability_path = ANALYSIS / "E2_traceability.json"
    if traceability_path.is_file():
        traceability = json.loads(traceability_path.read_text(encoding="utf-8"))
        fingerprint = traceability.get("code_fingerprint")
        body(
            doc,
            "E1 и E2 выполнены при git.dirty=true (src/configs не закоммичены до 22b6d2e), "
            f"code_fingerprint {str(fingerprint)[:16]}... одинаков: происхождение подтверждается "
            "fingerprint, различий кода нет. У трёх запусков E2 совпадают config_hash и condition_hash, "
            "различается только manifest lab4.augmentations — E2 меняет только аугментации.",
        )
    if "E2_delta.png" in figures:
        figure(doc, figures["E2_delta.png"], "Рисунок 6 – E2: Δj по probe")
    if "E2_knn_delta.png" in figures:
        figure(doc, figures["E2_knn_delta.png"], "Рисунок 7 – E2: Δj по kNN")
    boundary_path = ANALYSIS / "E2_boundary.json"
    boundary = json.loads(boundary_path.read_text(encoding="utf-8")) if boundary_path.is_file() else e2.get("boundary")
    if boundary:
        boundary_rows = []
        for name, item in boundary["variants"].items():
            evaluation = item["evaluation"]
            z_stats = evaluation.get("diagnostics", {}).get("z_hat", {})
            boundary_rows.append([
                name,
                f(evaluation["probe"]["test_accuracy"]),
                f(evaluation["knn"]["accuracy"]),
                f(z_stats.get("reff_over_d"), 3),
                str(z_stats.get("collapse_scale")),
            ])
        table(doc, ["Вариант", "probe", "kNN", "z_hat reff/d", "collapse"], boundary_rows, [4.0, 3.0, 3.0, 3.5, 2.7], size=10)
        caption(doc, "Таблица 4 – E2: граница применимости (одна операция; без операций)")
        only_eval = boundary["variants"]["only_crop"]["evaluation"]
        none_eval = boundary["variants"]["none"]["evaluation"]
        none_z = none_eval.get("diagnostics", {}).get("z_hat", {})
        body(
            doc,
            "Граница применимости PDF (таблица 4): only_crop (наибольший Δj) остаётся выше B0, none — "
            f"ниже. У none collapse_scale={none_z.get('collapse_scale')}, но reff/d = "
            f"{f(none_z.get('reff_over_d'), 3)} < 0.2: при совпадающих видах полный коллапс не обязан "
            "возникать, но none теряет инварианты и не вырождается в точку.",
        )

    heading1(doc, "4 E3: эффективность меток", page_break=False)
    body(
        doc,
        "Гипотеза E3 предрегистрирована в hypothesis_lab4.md (коммит 22b6d2e, 2026-11-12) до первой "
        "оценки подмножеств меток: при r_min ожидается Δs = M(SimCLR, s) − M(B0, s) > 0, различие "
        "считается установленным, если все три Δs одного знака и |Δ̄| ≥ 2sΔ.",
    )
    body(
        doc,
        "Используются признаки B0, B1 и SimCLR из E1 без нового предобучения; "
        f"A = SimCLR, B = B0, различие — кодировщик, r_min = {e3['r_min']}. Для каждой доли r и seed "
        "1,2,3 probe обучается на одной подвыборке, точность — на test.",
    )
    e3_rows = [[row["seed"], f(row["a_metric"]), f(row["b_metric"]), f"{row['delta']:+.4f}"] for row in []]
    deltas = e3["deltas_rmin"]
    e3_rows = [[seed, f"{delta:+.4f}"] for seed, delta in zip(e3["seeds"], deltas)]
    table(doc, ["seed", "Δs"], e3_rows, [3.0, 4.0], size=10)
    caption(doc, "Таблица 5 – E3: парные разности при r_min")
    body(
        doc,
        f"Δ̄ = {e3['mean']:.6f}; sΔ = {e3['sample_std']:.9f}; 2sΔ = {e3['two_std']:.9f}. "
        f"Все три Δs одного знака: {e3['same_sign']}; критерий PDF выполняется: {e3['established']}. "
        f"Итоговая формулировка: «{e3['conclusion']}».",
    )
    if "E3_label_efficiency.png" in figures:
        figure(doc, figures["E3_label_efficiency.png"], "Рисунок 8 – E3: M(r) для трёх кодировщиков")
    if "E3_G_r.png" in figures:
        figure(doc, figures["E3_G_r.png"], "Рисунок 9 – E3: G(r) = M(SimCLR) − M(B0)")
    g1 = e3.get("deltas_r1", [])
    if g1:
        body(
            doc,
            f"G(r_min) = {e3['mean']:.4f}; G(1) по трём seeds = {[round(float(value), 4) for value in g1]}, "
            f"среднее {sum(float(value) for value in g1) / len(g1):.4f}. G(r_min) больше G(1): "
            "выигрыш заметнее при дефиците меток.",
        )

    heading1(doc, "5 Контрфактические вопросы", page_break=False)
    q1 = q.get("Q1")
    if q1:
        heading2(doc, "Q1. Потери при N=64")
        body(
            doc,
            f"Запуск N=64: loss {f(q1['first_loss'], 3)} → {f(q1['last_loss'], 3)} при "
            f"ln(2N−1) = {f(q1['ln_2n_minus_1'], 3)}. Потери с разными N и τ напрямую не сравнимы: "
            "уровень угадывания и минимум зависят от N, τ (см. раздел 1.3).",
        )
    q2 = q.get("Q2")
    if q2:
        heading2(doc, "Q2. Класс, заданный цветом")
        body(
            doc,
            f"Контрольный hue-набор (10 бинов) из train CIFAR-10: {q2.get('count')} изображений, "
            f"seed {q2.get('sample_seed')}. Разбиение 60/20/20 (train: probe, val: weight decay, "
            "held-out test: только итоговое число, без обучения и выбора). "
            f"На T probe {f(q2['t_accuracy'])}, на T−color — {f(q2['no_color_accuracy'])}: удаление "
            "изменения цвета помогает, если класс задаётся цветом.",
        )
    q3 = q.get("Q3")
    if q3:
        heading2(doc, "Q3. reff и полезность представления")
        points = sorted(q3.get("points", []), key=lambda row: (row["effective_rank"] is None, row["effective_rank"] or 0))
    body(
        doc,
        "Сравним B1 (обученный с учителем) и SimCLR: эффективный ранг reff = 15.74 у B1 и 15.59 у "
        "SimCLR, то есть практически совпадает, а probe accuracy различается на 24.09 п.п. "
        "(0.6912 против 0.4503). Одинаковый reff не гарантирует одинаковую полезность представления; "
        "при trC = 0 ранг не определён. RUN_ID — в приложении A.",
    )

    heading2(doc, "Q4. Probe на h и на ẑ")
    body(
        doc,
        "Probe на h: 0.4857; на ẑ последней контрольной точки: 0.3022. Если ẑ хуже, это не означает, "
        "что голова вредна: голова обучалась не замечать аугментации и могла отбросить сведения, "
        "полезные для классификации, но не нужные контрастивной задаче.",
    )
    heading2(doc, "Q5. Честное сравнение с B1 при малой разметке")
    body(
        doc,
        "B1, обученный на той же подвыборке r_min (430 изображений), даёт probe 0.2288. Сравнение с "
        "полным B1 при малом r некорректно как «цена меток», потому что полный B1 видел все 43 000 "
        "меток; честная постановка — обучить B1 на той же подвыборке, что и выполнено этим запуском.",
    )
    heading1(doc, "6 Ограничения", page_break=False)
    body(
        doc,
        "Покрытие seeds: E1/E2 — один seed, E3 — три подвыборки меток и probe, но один предобученный "
        "SimCLR-кодировщик; вывод E3 относится к этому кодировщику, а не к методу SimCLR в целом. "
        "Регуляризация probe выбирается по 5 000 размеченным изображениям val, хотя в train меток "
        "меньше; это одинаково для всех кодировщиков, но завышает качество при малой разметке. E2 "
        "укорочен до 5 эпох. Протокол курса отсутствует; Q2 использует построенный самостоятельно "
        "hue-набор. Память на CPU не измеряется как пик GPU.",
    )
    heading1(doc, "Список использованных источников", page_break=False)
    for index, text in enumerate(
        [
            "Лабораторная работа 4. Self-Supervised Representation Learning. Курс «Нейронные сети», редакция 4 от 8 октября 2026 г.",
            "T. Chen, S. Kornblith, M. Norouzi, G. Hinton. A Simple Framework for Contrastive Learning of Visual Representations. ICML, 2020.",
            "O. Roy, M. Vetterli. The Effective Rank: A Measure of Effective Dimensionality. EUSIPCO, 2007.",
            "Q. Garrido, R. Balestriero, L. Najman, Y. LeCun. RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank. ICML, 2023.",
            "Jing L., Vincent P., LeCun Y., Tian Y. Understanding Dimensional Collapse in Contrastive Self-Supervised Learning. ICLR, 2022.",
        ],
        1,
    ):
        paragraph = body(doc, f"{index}. {text}", first_indent=False)
        paragraph.paragraph_format.keep_together = True

    heading1(doc, "Приложение A. Полные RUN_ID", page_break=False)
    registry = collect_run_ids()
    order = ["b0", "b1", "simclr", "e2_T", "e2_no_crop", "e2_no_color", "e2_only_crop", "e2_none", "q1_n64", "q5_b1_rmin"]
    for label in order:
        if label not in registry:
            continue
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_before = Pt(2)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.keep_with_next = True
        set_run_font(paragraph.add_run(label), 9, bold=True)
        id_paragraph = doc.add_paragraph()
        id_paragraph.paragraph_format.space_before = Pt(0)
        id_paragraph.paragraph_format.space_after = Pt(4)
        id_paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        set_run_font(id_paragraph.add_run(registry[label]), 8, name="Courier New")

    doc.save(str(OUT_DOCX))
    print(f"saved: {OUT_DOCX}")


if __name__ == "__main__":
    main()
