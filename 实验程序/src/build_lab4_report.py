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
    if page_break:
        doc.add_page_break()
    paragraph = doc.add_heading(level=1)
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


def figure(doc, path, text, width_cm=16.0):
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
    for name in ("E1_loss.png", "E1_probe.png", "E1_rank.png", "E2_delta.png", "E3_label_efficiency.png"):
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
        f"Профиль P0de9b5 задаёт температуру τ = {profile['lab4_tau']:g}, третью операцию "
        f"«{profile['lab4_third_aug']}» и доли разметки {profile['lab4_label_fractions']}. "
        "Первые две операции одинаковы во всех запусках: случайная обрезка с масштабированием "
        "и изменение цвета. Наборы T−j для E2 строятся программно из базового набора.",
    )
    heading2(doc, "1.2 Данные")
    body(
        doc,
        "CIFAR-10: train 43000, val 5000, cal 2000, test 10000. SimCLR обучается на train без меток; "
        "val и test не используются в предобучении; cal не читается (запрос cal завершается ошибкой). "
        "Метки нужны только линейному probe, kNN и базовым моделям с учителем. Все подвыборки меток "
        "стратифицированы по классам и вложены друг в друга.",
    )
    heading2(doc, "1.3 Модель, функция потерь и укороченный протокол")
    body(
        doc,
        "Кодировщик — компактный ResNet-18 для CIFAR: первая свёртка 3×3, без max-pool, ширина 32 "
        "(выход dh = 256). Проекционная голова: Linear(256, 512) → ReLU → Linear(512, 128), без смещений. "
        "Функция потерь — NT-Xent (4.5) с положительной парой (i+N) mod 2N и температурой из профиля; "
        "диагональ исключена, logsumexp считается устойчиво. N = 256, поэтому у каждого вида 2N−2 = 510 "
        "отрицательных примеров, а уровень случайного угадывания ln(2N−1) ≈ 6.237.",
    )
    body(
        doc,
        "Из-за отсутствия GPU используется разрешённый PDF компактный вариант: ширина 32 и 20 эпох "
        "вместо 100; E2 обучается 5 эпох и убирает две операции (обрезку и изменение цвета), а не все три. "
        "Оптимизатор SGD с импульсом 0.9, косинусное расписание, начальный lr 0.03, weight decay 1e−4. "
        "Число эпох Eshort = 5 является принятой CPU-пропорцией 25/100 от полного протокола.",
    )
    protocol_rows = [
        ["Профиль", f"P0de9b5; tau={profile['lab4_tau']:g}; third={profile['lab4_third_aug']}"],
        ["Данные", "CIFAR-10; train 43000 / val 5000 / cal 2000 (не читается) / test 10000"],
        ["Модель", "ResNet-18, ширина 32, dh=256; голова 256→512→128"],
        ["Потеря", "NT-Xent, N=256, 2N−2=510 negatives, ln(2N−1)=6.237"],
        ["Оптимизатор", "SGD momentum=0.9, cosine, lr=0.03, wd=1e−4"],
        ["Эпохи", "E1 SimCLR 20; B1 5; E2 5; Q1 N=64 1; Q5 50"],
    ]
    table(doc, ["Параметр", "Значение"], protocol_rows, [4.0, 12.2], size=10, first_left=True)
    caption(doc, "Таблица 1 – Профиль, данные и условия Lab 4")

    heading1(doc, "2 E1: SimCLR против базовых моделей")
    body(
        doc,
        "Сравниваются три кодировщика одной архитектуры: B0 — случайный, B1 — обученный с учителем "
        "5 эпох на всех метках train с обрезкой и отражением, SimCLR — 20 эпох с базовым набором профиля. "
        "Для каждого кодировщика одной и той же процедурой получены linear probe и kNN на test.",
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
        body(
            doc,
            f"Probe SimCLR измерен в {len(history)} контрольных точках, включая начальную (epoch 0): "
            + ", ".join(f"{row['epoch']}→{row['test_accuracy']:.4f}" for row in history)
            + ".",
        )
    if "E1_loss.png" in figures:
        figure(doc, figures["E1_loss.png"], "Рисунок 1 – E1: NT-Xent loss и уровень ln(2N−1)")
    if "E1_probe.png" in figures:
        figure(doc, figures["E1_probe.png"], "Рисунок 2 – E1: точность probe по эпохам")
    losses = [row["loss"] for row in simclr_metrics if "loss" in row]
    if losses:
        body(
            doc,
            f"Первый и последний зарегистрированные потери NT-Xent: {losses[0]:.4f} и {losses[-1]:.4f} "
            f"при ln(2N−1) = 6.237. Потери не выше уровня случайного угадывания в конце обучения, "
            "то есть контрастивная задача оптимизируется. Низкая потеря сама по себе не доказывает "
            "полезность представления: качество измеряется probe и kNN по h, а потеря считается по z.",
        )
    if "E1_rank.png" in figures:
        figure(doc, figures["E1_rank.png"], "Рисунок 3 – E1: reff и trC представления h по эпохам")

    heading1(doc, "3 E2: вклад аугментаций")
    body(
        doc,
        f"Базовый набор T даёт probe {f(e2['full_probe'])}; случайный B0 — {f(e2['baseline_probe'])}; "
        f"G0 = M(T) − M(B0) = {e2['g0']:+.4f}. Варианты отличаются только аугментациями. "
        "По протоколу CPU убираются две операции: обрезка и изменение цвета.",
    )
    e2_rows = []
    for name, item in e2["deltas"].items():
        e2_rows.append([
            name,
            f(item["accuracy"]),
            f"{item['delta_probe']:+.4f}",
            item["group"],
            str(item["collapse"]),
        ])
    table(doc, ["Вариант", "probe", "Δj", "группа", "collapse"], e2_rows, [4.0, 3.0, 3.0, 3.5, 2.7], size=10)
    caption(doc, "Таблица 3 – E2: вклад операций")
    body(
        doc,
        "Правило PDF: операция критична, если G0 > 0 и Δj ≥ G0/2, либо при коллапсе "
        "(collapse_scale, ||z̄|| ≥ 0.9, reff/d < 0.2); операция мешает, если коллапса нет, G0 > 0 "
        "и Δj ≤ −G0/2; иначе эффект на одном запуске неотличим от шума. Для каждой операции указана "
        "её инвариантность: обрезка — положение и масштаб, изменение цвета — цвет, третья операция профиля — "
        "отражение/оттенки серого/размытие.",
    )
    if "E2_delta.png" in figures:
        figure(doc, figures["E2_delta.png"], "Рисунок 4 – E2: Δj по probe")

    heading1(doc, "4 E3: эффективность меток")
    body(
        doc,
        f"Используются сохранённые признаки B0, B1 и SimCLR из E1; новое предобучение не выполняется. "
        f"A = SimCLR, B = B0; различие только в кодировщике. r_min = {e3['r_min']}. "
        f"Для каждой доли r и seed 1,2,3 обучается probe на одной и той же подвыборке; "
        "точность измеряется на test.",
    )
    e3_rows = [[row["seed"], f(row["a_metric"]), f(row["b_metric"]), f"{row['delta']:+.4f}"] for row in []]
    deltas = e3["deltas_rmin"]
    e3_rows = [[seed, f"{delta:+.4f}"] for seed, delta in zip(e3["seeds"], deltas)]
    table(doc, ["seed", "Δs"], e3_rows, [3.0, 4.0], size=10)
    caption(doc, "Таблица 4 – E3: парные разности при r_min")
    body(
        doc,
        f"Δ̄ = {e3['mean']:.6f}; sΔ = {e3['sample_std']:.9f}; 2sΔ = {e3['two_std']:.9f}. "
        f"Все три Δs одного знака: {e3['same_sign']}; критерий PDF выполняется: {e3['established']}. "
        f"Итоговая формулировка: «{e3['conclusion']}».",
    )
    if "E3_label_efficiency.png" in figures:
        figure(doc, figures["E3_label_efficiency.png"], "Рисунок 5 – E3: M(r) для трёх кодировщиков")

    heading1(doc, "5 Контрфактические вопросы")
    q1 = q.get("Q1")
    if q1:
        heading2(doc, "Q1. Потери при N=64")
        body(
            doc,
            f"Короткий запуск N=64: первый loss {f(q1['first_loss'], 3)}, последний {f(q1['last_loss'], 3)}, "
            f"ln(2N−1) = {f(q1['ln_2n_minus_1'], 3)}. Потери с разными N и τ сравнивать напрямую нельзя: "
            "уровень случайного угадывания ln(2N−1) и достижимый минимум зависят от N и τ (раздел 5.3).",
        )
    q2 = q.get("Q2")
    if q2:
        heading2(doc, "Q2. Класс, заданный цветом")
        body(
            doc,
            f"Контрольный набор построен по оттенку (10 бинов) из test CIFAR-10; протокол курса отсутствует, "
            f"поэтому набор построен самостоятельно, и это ограничение отмечено. На признаках T probe {f(q2['t_accuracy'])}, "
            f"на признаках T−color probe {f(q2['no_color_accuracy'])}. "
            "Если класс определяется цветом, удаление изменения цвета должно помогать; знак разности "
            "проверяется по этим числам.",
        )
    q3 = q.get("Q3")
    if q3:
        heading2(doc, "Q3. reff и полезность представления")
        points = sorted(q3.get("points", []), key=lambda row: (row["effective_rank"] is None, row["effective_rank"] or 0))
        body(
            doc,
            "Сравнение reff и probe по сохранённым запускам: "
            + "; ".join(f"{row['run']}: reff={f(row['effective_rank'],2)}, probe={f(row['probe'])}" for row in points[:6])
            + ". Одинаковый reff не гарантирует одинаковую полезность; при trC = 0 эффективный ранг не определён.",
        )
    q4 = q.get("Q4")
    if q4:
        heading2(doc, "Q4. Probe на h и на ẑ")
        body(
            doc,
            f"Probe на h: {f(q4['h_accuracy'])}; на ẑ последней контрольной точки: {f(q4['z_accuracy'])}. "
            "Если ẑ хуже, это не означает, что голова вредна: голова обучалась не замечать аугментации и "
            "могла отбросить сведения, полезные для классификации, но не нужные контрастивной задаче.",
        )
    q5 = q.get("Q5")
    if q5:
        heading2(doc, "Q5. Честное сравнение с B1 при малой разметке")
        body(
            doc,
            f"B1, обученный на той же подвыборке r_min ({q5['subset_size']} изображений), даёт probe "
            f"{f(q5['probe']['test_accuracy'])}. Сравнение с полным B1 при малой r некорректно как «цена меток», "
            "потому что полный B1 видел все 43000 меток; честная постановка — обучить B1 на той же подвыборке, "
            "что и выполнено этим запуском.",
        )

    heading1(doc, "6 Ограничения")
    body(
        doc,
        "Покрытие seeds: E1/E2 — один seed, E3 — три подвыборки меток и probe, но один предобученный "
        "SimCLR-кодировщик; вывод E3 относится к этому кодировщику, а не к методу SimCLR в целом. "
        "Регуляризация probe выбирается по 5000 размеченным изображениям val, хотя в train меток меньше; "
        "это одинаково для всех кодировщиков, но завышает качество при малой разметке. E2 укорочен до 5 эпох. "
        "Протокол курса отсутствует; Q2 использует построенный самостоятельно hue-набор. Память на CPU не измеряется как пик GPU.",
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
        body(doc, f"{index}. {text}", first_indent=False)

    heading1(doc, "Приложение A. Полные RUN_ID")
    registry = collect_run_ids()
    order = ["b0", "b1", "simclr", "e2_T", "e2_no_crop", "e2_no_color", "q1_n64", "q5_b1_rmin"]
    for label in order:
        if label not in registry:
            continue
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_before = Pt(2)
        paragraph.paragraph_format.space_after = Pt(0)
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
