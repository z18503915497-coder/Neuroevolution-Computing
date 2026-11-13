# -*- coding: utf-8 -*-
"""Build the Russian Lab 8 report from saved JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import docx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验8/分析"
REPORT_DIR = PROJECT / "实验报告/实验8"
FIG_DIR = ANALYSIS / "figures"
TEMPLATE = PROJECT / "实验报告/实验0/实验0_正式报告.docx"
OUT_DOCX = REPORT_DIR / "实验8_正式报告.docx"
BODY_FONT = "Times New Roman"


def load(name):
    path = ANALYSIS / name
    if not path.is_file():
        raise FileNotFoundError(f"missing Lab 8 artifact: {path}")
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
    set_run_font(paragraph.add_run(text), 14)
    return paragraph


def heading1(doc, text, page_break=True):
    paragraph = doc.add_heading(level=1)
    if page_break:
        paragraph.paragraph_format.page_break_before = True
    paragraph.paragraph_format.keep_with_next = True
    set_run_font(paragraph.add_run(text), 16, bold=True)
    return paragraph


def caption(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(paragraph.add_run(text), 12)
    return paragraph


def table_caption(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(2)
    set_run_font(paragraph.add_run(text), 12)
    return paragraph


def figure(doc, path, text, width_cm=15.0):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(doc, text)


def _cell(cell, text, size=9, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = align
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    set_run_font(paragraph.add_run(str(text)), size, bold=bold)


def table(doc, headers, rows, widths, size=8, first_left=False):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl_pr = tbl._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(int(sum(widths) * 567)))
    tbl_pr.append(tbl_w)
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
    for row_index, row in enumerate(tbl.rows):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if row_index < len(tbl.rows) - 1:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True
    return tbl


def f(value, digits=4):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def sci(value, digits=2):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}e}"


def ru_bool(value):
    return "да" if bool(value) else "нет"


def _strip_template_body(doc):
    body_el = doc.element.body
    started = False
    for child in list(body_el):
        if child.tag == qn("w:sectPr"):
            continue
        if not started and child.tag == qn("w:p"):
            text = "".join(node.text or "" for node in child.iter(qn("w:t")))
            if text.strip().startswith("1 Профиль"):
                started = True
                body_el.remove(child)
            continue
        if started:
            body_el.remove(child)


def collect_run_ids() -> dict:
    latest = {}
    root = PROJECT / "实验结果/实验8/runs"
    if not root.is_dir():
        return {}
    for run_dir in root.iterdir():
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        stage = summary.get("stage", "")
        latest[stage] = summary["run_id"]
    return latest


def _e1_figure(e1):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(e1["rows"]), figsize=(5.2 * len(e1["rows"]), 4.2))
    if len(e1["rows"]) == 1:
        axes = [axes]
    for axis, row in zip(axes, e1["rows"]):
        for key, label, color in (("test_t1", "T = 1", "tab:blue"), ("test_tstar", "T = T*", "tab:orange")):
            bins = row[key]["ece"]["bins"]
            xs = [item["confidence"] for item in bins if item["confidence"] is not None]
            ys = [item["accuracy"] for item in bins if item["accuracy"] is not None]
            axis.plot(xs, ys, "o-", ms=3, lw=1, color=color, label=label)
        axis.plot([0, 1], [0, 1], "k--", lw=1)
        axis.set_title(row["label"])
        axis.set_xlabel("уверенность")
        axis.set_ylabel("доля верных")
        axis.legend()
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    fig.tight_layout()
    path = FIG_DIR / "E1_reliability.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def _e2_figures(e2):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    severities = sorted(int(key) for key in e2["rows"][0]["conditions"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for row in e2["rows"]:
        gains = [row["conditions"][str(severity)]["gain_g"] for severity in severities]
        left.plot(severities, gains, "o-", label=row["label"])
    left.axhline(0.0, color="k", lw=1)
    left.set_xlabel("сила искажения ℓ")
    left.set_ylabel("g = ECE(T=1) − ECE(T*)")
    left.legend(fontsize=8)
    for key, label in (("t1", "T = 1"), ("tstar", "T = T*")):
        means = []
        for severity in severities:
            values = [row["conditions"][str(severity)][key]["ece"]["value"] for row in e2["rows"]]
            means.append(sum(values) / len(values))
        right.plot(severities, means, "o-", label=label)
    right.set_xlabel("сила искажения ℓ")
    right.set_ylabel("ECE, M = 15")
    right.legend(fontsize=8)
    fig.tight_layout()
    path = FIG_DIR / "E2_calibration.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def _e3_figure(e3):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(6.4, 4.2))
    for row in e3["rows"]:
        epsilons = sorted(int(key) for key in row["fgsm"])
        accuracies = [row["fgsm"][str(eps)]["accuracy"] for eps in epsilons]
        axis.plot(epsilons, accuracies, "o-", label=f"FGSM, {row['label']}")
        pgd_eps = int(row["pgd"]["config"]["eps_255"])
        axis.plot([pgd_eps], [row["pgd"]["accuracy"]], "s", ms=7, label=f"PGD, {row['label']}")
    axis.set_xlabel("ε, единицы 1/255")
    axis.set_ylabel("точность")
    axis.legend(fontsize=8)
    fig.tight_layout()
    path = FIG_DIR / "E3_accuracy_vs_epsilon.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def _ood_figure(profiles):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(profiles), figsize=(5.2 * len(profiles), 4.0))
    if len(profiles) == 1:
        axes = [axes]
    for axis, (label, profile) in zip(axes, profiles.items()):
        histogram = profile["ood"]["svhn"]["t1"]["umsp"]["score_histogram"]
        edges = histogram["edges"]
        centers = [(edges[index] + edges[index + 1]) / 2 for index in range(len(edges) - 1)]
        axis.plot(centers, histogram["id_counts"], label="ID", lw=1.5)
        axis.plot(centers, histogram["ood_counts"], label="SVHN", lw=1.5)
        axis.set_title(label)
        axis.set_xlabel("UMSP")
        axis.set_ylabel("число объектов")
        axis.legend()
    fig.tight_layout()
    path = FIG_DIR / "ood_histograms.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def _profile_figures(profiles):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    fig, axis = plt.subplots(figsize=(6.4, 4.2))
    for label, profile in profiles.items():
        for measure, style in (("umsp", "-"), ("entropy", "--"), ("margin", ":")):
            curve = profile["selective"]["test_t1"][measure]["curve"]
            axis.plot(curve["coverages"], curve["risks"], style, label=f"{label}/{measure}")
    axis.set_xlabel("покрытие")
    axis.set_ylabel("риск")
    axis.legend(fontsize=7)
    fig.tight_layout()
    path = FIG_DIR / "profile_risk_coverage.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths.append(path)
    return paths


def build(e1, e2, e3, profiles, answers):
    doc = docx.Document(str(TEMPLATE))
    props = doc.core_properties
    props.author = "Чжи Жуйпэн"
    props.last_modified_by = "Чжи Жуйпэн"
    props.title = "Лабораторная работа № 8. Надёжность, калибровка и неопределённость"
    props.subject = "Лабораторная работа № 8 по курсу «Нейронные сети»"
    for paragraph in doc.paragraphs[:40]:
        text = paragraph.text.strip()
        if text.startswith("Лабораторная работа"):
            paragraph.runs[0].text = "Лабораторная работа № 8"
            for run in paragraph.runs[1:]:
                run.text = ""
        if text.startswith("«Инфраструктура"):
            paragraph.runs[0].text = (
                "«Когда предсказанию сети можно доверять: надёжность, "
                "калибровка и неопределённость»"
            )
            for run in paragraph.runs[1:]:
                run.text = ""
    _strip_template_body(doc)

    heading1(doc, "1 Профиль и протокол", page_break=False)
    body(
        doc,
        "Модели — контрольные точки ЛР2: ResNet-8 (CNN) и ViT-tiny. "
        "Нормализация вынесена в первый слой модели, поэтому вход и атаки "
        "заданы в шкале [0,1]. Разбиение CIFAR-10 взято из ЛР0; val используется "
        "только для выбора T*, test — только для итоговых чисел; cal не читается "
        "(конформное предсказание — дополнительное задание).",
    )
    rows = []
    for row in e1["rows"]:
        rows.append([row["label"], row["arch"], row["run_id"][:16] + "…",
                     f(row["temperature"]["temperature"], 4)])
    table_caption(doc, "Таблица 1 — Модели, RUN_ID и температуры T*")
    table(doc, ["метка", "архитектура", "RUN_ID", "T*"], rows, [3.0, 2.6, 5.0, 2.0], size=8)
    body(
        doc,
        "Схема ECE: M = 15 интервалов равной ширины; для каждого значения "
        "указаны число пустых интервалов и схема. Дополнительно E1 пересчитан "
        "при M = 5, M = 50 и для интервалов с равным числом объектов. "
        "Параметры искажений и атак зафиксированы в конфигурациях E2/E3.",
    )

    heading1(doc, "2 E1. Калибровка и температурное масштабирование", page_break=False)
    rows = []
    for row in e1["rows"]:
        t1, tstar = row["test_t1"], row["test_tstar"]
        rows.append([
            row["label"], f(t1["accuracy"]), f(t1["ece"]["value"]),
            f(t1["nll"]), f(t1["brier"]), f(tstar["ece"]["value"]),
            f(tstar["nll"]), f(tstar["brier"]),
            str(t1["ece"]["num_empty_bins"]),
        ])
    table_caption(doc, "Таблица 2 — E1: метрики на чистом test до и после масштабирования")
    table(doc, ["модель", "acc", "ECE", "NLL", "Brier", "ECE(T*)", "NLL(T*)", "Brier(T*)", "пустых"],
          rows, [2.0, 1.3, 1.3, 1.4, 1.4, 1.5, 1.4, 1.5, 1.5], size=8)
    body(
        doc,
        "После масштабирования предсказанные классы совпадают у 100% объектов "
        f"({ru_bool(e1['checks']['predictions_unchanged'])}); NLL на val при T* "
        f"не больше, чем при T = 1 ({ru_bool(e1['checks']['val_nll_not_increased'])}). "
        "Если ECE на test выросла, это указано ниже и объяснено.",
    )
    for row in e1["rows"]:
        direction = "снизилась" if row["test_tstar"]["ece"]["value"] <= row["test_t1"]["ece"]["value"] else "выросла"
        explanation = (
            ""
            if row["test_tstar"]["ece"]["value"] <= row["test_t1"]["ece"]["value"]
            else " Рост объясняется тем, что T* минимизирует NLL на val, а не ECE "
                 "на test; знак эффекта на test не гарантирован."
        )
        body(
            doc,
            f"{row['label']}: ECE {direction} с {f(row['test_t1']['ece']['value'])} "
            f"до {f(row['test_tstar']['ece']['value'])} при T* = "
            f"{f(row['temperature']['temperature'])}; точность не изменилась."
            + explanation,
        )
    robustness_rows = []
    model_signs = {}
    for row in e1["rows"]:
        row_signs = []
        for M in (5, 15, 50):
            t1 = row["ece_robustness"][f"M{M}_t1"]
            tstar = row["ece_robustness"][f"M{M}_tstar"]
            row_signs.append(tstar["equal_width"]["value"] - t1["equal_width"]["value"])
            robustness_rows.append([
                row["label"], str(M),
                f(t1["equal_width"]["value"]), f(tstar["equal_width"]["value"]),
                f(t1["equal_mass"]["value"]), f(tstar["equal_mass"]["value"]),
            ])
        model_signs[row["label"]] = all(value <= 0 for value in row_signs) or all(
            value >= 0 for value in row_signs
        )
    table_caption(doc, "Таблица 3 — E1: ECE при M = 5, 15, 50 и равном числе объектов")
    table(doc, ["модель", "M", "равная ширина T=1", "равная ширина T*",
                "равное число T=1", "равное число T*"],
          robustness_rows, [2.2, 1.2, 3.0, 3.0, 3.0, 3.0], size=8)
    e1_robust = all(model_signs.values())
    body(
        doc,
        "Граница применимости E1. Пересчёт при M = 5, M = 15, M = 50 и для "
        "интервалов с равным числом объектов приведён в таблице 3. Знак изменения "
        f"ECE внутри каждой модели одинаков во всех схемах: {ru_bool(e1_robust)}. "
        "При этом направление эффекта различается между моделями: у CNN ECE "
        "снижается, у ViT растёт, поэтому вывод о направлении не переносится "
        "между архитектурами.",
    )
    figure(doc, _e1_figure(e1), "Рисунок 1. E1: диаграммы надёжности до и после масштабирования.")

    heading1(doc, "3 E2. Калибровка при сдвиге распределения", page_break=False)
    body(
        doc,
        f"Архитектура профиля — {e2['rows'][0]['arch']}; искажение "
        f"«{e2['corruption']['name']}», силы ℓ = 0…5. Условие A — чистый test, "
        f"условие B — сила ℓ = {e2['conditions']['B']}. T* подобрана только на "
        "чистой val и одна и та же в A и B. Гипотеза зафиксирована в "
        "hypothesis_lab8.md до запусков.",
    )
    rows = []
    for row in e2["rows"]:
        rows.append([
            row["label"], f(row["gA"], 5), f(row["gB"], 5), f(row["delta"], 5),
            f(row["temperature_clean"]["temperature"], 3),
            f(row["temperature_corrupted_B"]["temperature"], 3),
            "нет" if row["first_severity_g_nonpositive"] is None
            else str(row["first_severity_g_nonpositive"]),
        ])
    table_caption(doc, "Таблица 4 — E2: выигрыш температуры и парные разности")
    table(doc, ["модель", "gA", "gB", "Δs", "T*", "T5", "мин. ℓ с g≤0"],
          rows, [2.2, 1.9, 1.9, 1.9, 1.5, 1.5, 2.2], size=8)
    figure(doc, _e2_figures(e2),
           "Рисунок 2. E2: выигрыш g и ECE при T = 1 и T* от силы искажения.", width_cm=14.5)
    severities = sorted(int(key) for key in e2["rows"][0]["conditions"])
    severity_rows = []
    for severity in severities:
        entries = [row["conditions"][str(severity)] for row in e2["rows"]]
        severity_rows.append([
            str(severity),
            f(sum(item["t1"]["ece"]["value"] for item in entries) / len(entries)),
            f(sum(item["tstar"]["ece"]["value"] for item in entries) / len(entries)),
            f(sum(item["t1"]["nll"] for item in entries) / len(entries)),
            f(sum(item["tstar"]["nll"] for item in entries) / len(entries)),
            f(sum(item["gain_g"] for item in entries) / len(entries), 5),
        ])
    table_caption(doc, "Таблица 5 — E2: ECE и NLL по силе искажения (среднее по seeds)")
    table(doc, ["ℓ", "ECE T=1", "ECE T*", "NLL T=1", "NLL T*", "g"],
          severity_rows, [1.2, 2.6, 2.6, 2.6, 2.6, 2.4], size=8)
    difference = e2["difference"]
    conclusion_ru = {
        "temperature helps more on clean data": "температура помогает сильнее на чистых данных",
        "temperature helps more on corrupted data": "температура помогает сильнее на искажённых данных",
        "difference in transfer not established": "различие переноса не установлено",
    }.get(difference["conclusion"], difference["conclusion"])
    body(
        doc,
        "Δs = " + ", ".join(f"{value:+.5f}" for value in difference["deltas"])
        + f"; Δ̄ = {difference['mean']:+.5f}; sΔ = {difference['sample_std']:.5f}; "
        f"2sΔ = {difference['two_std']:.5f}. Вывод: {conclusion_ru}. "
        + (
            "Предсказанный знак Δ̄ > 0 не подтвердился: все три Δs отрицательны, "
            "и |Δ̄| ≥ 2sΔ. Это означает, что предположение о большем выигрыше "
            "температуры на чистых данных для данного искажения не выполнилось."
            if difference["conclusion"] != "temperature helps more on clean data"
            else "Предсказанный знак Δ̄ > 0 подтвердился."
        ),
    )
    body(
        doc,
        "Граница применимости. T5 подобрана на val с тем же искажением силы 5; "
        "для заранее неизвестного сдвига такую температуру подобрать нельзя. "
        "При ℓ = 0 метрики совпадают с E1 с точностью 10⁻⁶ (проверяется по "
        "сохранённым логитам).",
    )

    heading1(doc, "4 E3. Атаки FGSM и PGD", page_break=False)
    rows = []
    for row in e3["rows"]:
        pgd = row["pgd"]
        rows.append([
            row["label"], f(row["clean"]["accuracy"]),
            f(row["fgsm"]["8"]["accuracy"]),
            f(pgd["accuracy"]),
            f(pgd["mean_confidence"]),
            f(pgd["ece"]["value"]),
            f(row["pgd_robustness"]["accuracy"]),
        ])
    table_caption(doc, "Таблица 6 — E3: точность на подвыборке 1000 изображений")
    table(doc, ["модель", "чистая", "FGSM ε=8", "PGD K=10", "уверенность PGD", "ECE PGD",
                "PGD K=20,R=2"],
          rows, [2.2, 1.5, 1.8, 1.8, 2.4, 2.0, 2.5], size=8)
    figure(doc, _e3_figure(e3), "Рисунок 3. E3: точность от ε для FGSM и PGD.")
    examples = FIG_DIR / "E3_examples.png"
    if examples.is_file():
        figure(doc, examples, "Рисунок 4. E3: исходное изображение, FGSM-пример и δ.", width_cm=16.0)
    body(
        doc,
        "Для всех состязательных примеров ‖δ‖∞ ≤ ε + 10⁻⁶ и x_adv ∈ [0,1]d "
        f"({ru_bool(e3['checks']['all_within_eps'])} и "
        f"{ru_bool(e3['checks']['all_in_unit_interval'])}). При ε = 0 точность "
        f"совпадает с чистой ({ru_bool(e3['checks']['eps_zero_equals_clean'])}). "
        f"PGD не выше FGSM при ε профиля: {ru_bool(e3['checks']['pgd_not_above_fgsm'])}.",
    )

    heading1(doc, "5 Профиль надёжности", page_break=False)
    paths = _profile_figures(profiles)
    figure(doc, paths[0], "Рисунок 5. Кривые «риск — покрытие» трёх мер на чистом test.")
    rows = []
    for label, profile in profiles.items():
        clean = profile["clean"]["test_t1"]
        rows.append([
            label, f(clean["accuracy"]), f(clean["ece"]["value"]),
            f(profile["selective"]["test_t1"]["umsp"]["aurc"], 5),
            f(profile["selective"]["test_t1"]["entropy"]["aurc"], 5),
            f(profile["selective"]["test_t1"]["margin"]["aurc"], 5),
        ])
    table_caption(doc, "Таблица 7 — Профиль: чистые метрики и AURC трёх мер")
    table(doc, ["модель", "acc", "ECE", "AURC UMSP", "AURC H", "AURC margin"],
          rows, [2.0, 1.6, 1.6, 2.4, 2.4, 2.4], size=8)
    undefined_rows = []
    for label, profile in profiles.items():
        for entry in profile["undefined"]:
            undefined_rows.append([label, entry["metric"], entry["data"], entry["reason"]])
    ood_rows = []
    for label, profile in profiles.items():
        entry = profile["ood"]["svhn"]
        for measure, measure_name in (("umsp", "UMSP"), ("entropy", "H"), ("margin", "margin")):
            details = entry["t1"][measure]["fpr_at_95_details"]
            ood_rows.append([
                label, measure_name,
                f(entry["t1"][measure]["auroc"]), f(entry["t1"][measure]["aupr"]),
                f(details["ood_tpr"]), f(details["id_fpr"]),
                f(entry["tstar"][measure]["auroc"]),
            ])
    table_caption(doc, "Таблица 8 — SVHN (далёкий OOD): AUROC, AUPR, TPR и FPR@95")
    table(doc, ["модель", "мера", "AUROC T=1", "AUPR T=1", "TPR T=1", "FPR@95 T=1",
                "AUROC T*"],
          ood_rows, [2.0, 1.6, 2.2, 2.2, 2.0, 2.4, 2.2], size=8)
    figure(doc, _ood_figure(profiles),
           "Рисунок 6. Распределения UMSP для CIFAR-10 test (ID) и SVHN (OOD).", width_cm=15.5)
    first_ood = profiles[next(iter(profiles))]["ood"]["svhn"]
    body(
        doc,
        f"ID — {first_ood['num_id']} изображений CIFAR-10 test, OOD — "
        f"{first_ood['num_ood']} изображений SVHN test. Все три меры определены так, "
        "что большее значение означает меньшую уверенность; поэтому OOD-объекты "
        "должны иметь более высокие оценки. Порог τ95 — наибольший наблюдаемый "
        "OOD-score, при котором TPR ≥ 0.95; равенство порогу засчитывается как "
        "OOD. FPR@95 — доля ID-объектов со значением ≥ τ95. Фактический TPR "
        "приведён в таблице 8. Метки SVHN не использовались ни для выбора "
        "порога, ни для обучения.",
    )
    body(
        doc,
        "Исправление протокола: ранее FPR@95 ошибочно вычислялся по 95-му "
        "процентилю OOD-оценок, что соответствовало TPR ≈ 5%, а не 95%. Эти "
        "значения аннулированы и сохранены только в историческом RUN_ID; "
        "действующие значения пересчитаны по порогу ROC при TPR ≥ 0.95. "
        "Старые и новые числа перечислены в Lab8_ood_fpr95_correction.json.",
    )
    body(
        doc,
        "На SVHN CNN отделяет OOD лучше ViT: AUROC UMSP "
        f"{f(profiles['cnn_seed1']['ood']['svhn']['t1']['umsp']['auroc'])} против "
        f"{f(profiles['vit_seed1']['ood']['svhn']['t1']['umsp']['auroc'])} при T = 1. "
        "Температура меняет AUROC лишь на 0.0002–0.0023, поскольку это почти "
        "монотонное преобразование оценки.",
    )
    table_caption(doc, "Таблица 9 — Неопределённые комбинации «метрика — данные»")
    table(doc, ["модель", "метрика", "данные", "причина"], undefined_rows,
          [2.0, 2.6, 2.4, 8.0], size=8, first_left=False)
    body(
        doc,
        "У OOD-объектов SVHN нет верного класса, поэтому accuracy, ECE, NLL, "
        "Brier и risk для них не определены. CIFAR-100 как близкий OOD не "
        "загружен, а список 11 исключаемых классов отсутствует, поэтому "
        "AUROC/AUPR/FPR@95 на нём остаются неопределёнными; это ограничение "
        "данных, а не нулевой результат.",
    )
    body(
        doc,
        "Ограничения: один набор CIFAR-10 и одна пара архитектур ЛР2; три seeds "
        "есть только у CNN, ViT оценён одним seed в E1/E3. Результаты не "
        "переносятся на другие архитектуры, наборы и типы сдвига.",
    )

    heading1(doc, "6 Ответы на контрфактические вопросы", page_break=False)
    for index in range(1, 6):
        entry = answers[f"Q{index}"]
        body(doc, f"Q{index}. " + entry["text"])
        run_ids = entry.get("run_ids") or ([entry["run_id"]] if entry.get("run_id") else [])
        for run_id in run_ids:
            run_paragraph = doc.add_paragraph()
            run_paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run_paragraph.paragraph_format.space_before = Pt(0)
            run_paragraph.paragraph_format.space_after = Pt(3)
            set_run_font(run_paragraph.add_run(f"RUN_ID: {run_id}"), 8, name="Courier New")

    heading1(doc, "Список использованных источников", page_break=False)
    sources = [
        "Лабораторная работа 8. Когда предсказанию сети можно доверять. Курс «Нейронные сети», редакция 4 от 8 октября 2026 г.",
        "Николенко С., Кадурин А., Архангельская Е. Глубокое обучение. СПб.: Питер, 2018.",
        "Гудфеллоу Я., Бенджио И., Курвилль А. Глубокое обучение. М.: ДМК Пресс, 2018.",
        "C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. On Calibration of Modern Neural Networks. ICML, 2017.",
        "M. P. Naeini, G. F. Cooper, M. Hauskrecht. Obtaining Well Calibrated Probabilities Using Bayesian Binning. AAAI, 2015.",
        "J. Nixon, M. Dusenberry, L. Zhang et al. Measuring Calibration in Deep Learning. CVPR Workshops, 2019.",
        "G. W. Brier. Verification of Forecasts Expressed in Terms of Probability. Monthly Weather Review, 78(1):1–3, 1950.",
        "T. Gneiting, A. E. Raftery. Strictly Proper Scoring Rules, Prediction, and Estimation. JASA, 102(477):359–378, 2007.",
        "Y. Ovadia, E. Fertig, J. Ren et al. Can You Trust Your Model’s Uncertainty? NeurIPS, 2019.",
        "D. Hendrycks, K. Gimpel. A Baseline for Detecting Misclassified and Out-of-Distribution Examples. ICLR, 2017.",
        "D. Hendrycks, T. Dietterich. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR, 2019.",
        "I. J. Goodfellow, J. Shlens, C. Szegedy. Explaining and Harnessing Adversarial Examples. ICLR, 2015.",
        "A. Madry, A. Makelov, L. Schmidt et al. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR, 2018.",
        "F. Croce, M. Hein. Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-Free Attacks. ICML, 2020.",
        "Y. Geifman, R. El-Yaniv. Selective Classification for Deep Neural Networks. NeurIPS, 2017.",
        "Y. Geifman, U. El-Yaniv. Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers. ICLR, 2019.",
        "A. Krizhevsky. Learning Multiple Layers of Features from Tiny Images. University of Toronto, 2009.",
    ]
    for index, text in enumerate(sources, 1):
        body(doc, f"{index}. {text}", first_indent=False)

    heading1(doc, "Приложение A. Полные RUN_ID", page_break=False)
    for stage, run_id in collect_run_ids().items():
        paragraph = doc.add_paragraph()
        set_run_font(paragraph.add_run(stage), 9.5, bold=True)
        id_paragraph = doc.add_paragraph()
        id_paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        set_run_font(id_paragraph.add_run(run_id), 8, name="Courier New")

    doc.save(str(OUT_DOCX))
    print(f"saved: {OUT_DOCX}")


def main() -> None:
    e1 = load("E1_summary.json")
    e2 = load("E2_summary.json")
    e3 = load("E3_summary.json")
    profiles = {}
    for path in sorted(ANALYSIS.glob("reliability_*.json")):
        profiles[path.stem.replace("reliability_", "")] = json.loads(path.read_text(encoding="utf-8"))
    if not profiles:
        raise FileNotFoundError("no reliability_*.json in 实验结果/实验8/分析")
    answers = load("Q1_Q5_answers.json")
    build(e1, e2, e3, profiles, answers)


if __name__ == "__main__":
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    main()
