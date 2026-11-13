# -*- coding: utf-8 -*-
"""Build the Russian Lab 6 report from saved JSON artifacts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验6/分析"
REPORT_DIR = PROJECT / "实验报告/实验6"
FIG_DIR = ANALYSIS / "figures"
TEMPLATE = PROJECT / "实验报告/实验0/实验0_正式报告.docx"
OUT_DOCX = REPORT_DIR / "实验6_正式报告.docx"
BODY_FONT = "Times New Roman"


def load(name):
    path = ANALYSIS / name
    if not path.is_file():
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
    set_run_font(paragraph.add_run(text), 14)
    return paragraph


def heading1(doc, text, page_break=True):
    paragraph = doc.add_heading(level=1)
    if page_break:
        paragraph.paragraph_format.page_break_before = True
    paragraph.paragraph_format.keep_with_next = True
    set_run_font(paragraph.add_run(text), 16, bold=True)
    return paragraph


def heading2(doc, text):
    paragraph = doc.add_heading(level=2)
    paragraph.paragraph_format.keep_with_next = True
    set_run_font(paragraph.add_run(text), 14, bold=True)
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


def figure(doc, path, text, width_cm=14.0):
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
            align = (
                WD_ALIGN_PARAGRAPH.LEFT
                if (first_left and column == 0)
                else WD_ALIGN_PARAGRAPH.CENTER
            )
            _cell(tbl.rows[row_index].cells[column], value, size=size, align=align)
    for row in tbl.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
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


def ru_bool(value) -> str:
    return "да" if bool(value) else "нет"


def ru_pass(value) -> str:
    return "выполнена" if bool(value) else "не выполнена"


def fmt_mmd(value, noise):
    if value is None:
        return "n/a"
    if abs(float(value)) <= max(float(noise), 5e-5):
        return "≈0"
    return f"{float(value):.4f}"


def fmt_mmd_pair(a, b, noise):
    return f"{fmt_mmd(a, noise)} / {fmt_mmd(b, noise)}"


def collect_run_ids() -> dict:
    latest = {}
    root = PROJECT / "实验结果/实验6/runs"
    if not root.is_dir():
        return {}
    for run_dir in root.iterdir():
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tag = summary.get("tag")
        if not tag:
            continue
        stamp = summary_path.stat().st_mtime
        if tag not in latest or stamp > latest[tag][0]:
            latest[tag] = (stamp, summary["run_id"])
    return {tag: run_id for tag, (_, run_id) in latest.items()}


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


def _selection_note(regimes):
    if str(regimes.get("working_note", "")).startswith("no eta"):
        return (
            "Ни один η не дал одновременно отсутствия NaN, доли вне Ω не больше 5 % и "
            "перехода не менее 20 % цепей; по правилу 10.1 взят устойчивый шаг с "
            "наименьшим MMD²."
        )
    return "Рабочий шаг выбран по первому η, удовлетворившему правилу смешивания."


def _depth_selection_note(e2):
    if "all consecutive" in str(e2["selection_rule"]):
        return "Все последовательные улучшения NLL значимы, поэтому взято Kf = 8."
    return (
        "Выбрана наименьшая глубина, после которой следующий шаг NLL уже не "
        "отличается от предыдущего более чем на две стандартные ошибки парной разности."
    )


def build(e1, e2, e3, answers, freeze, limits, noise, eta_audit, timing, registry):
    doc = docx.Document(str(TEMPLATE))
    props = doc.core_properties
    props.author = "Чжи Жуйпэн"
    props.last_modified_by = "Чжи Жуйпэн"
    props.title = "Лабораторная работа № 6. Энергетические модели и нормализующие потоки"
    props.subject = "Лабораторная работа № 6 по курсу «Нейронные сети»"

    for paragraph in doc.paragraphs[:40]:
        text = paragraph.text.strip()
        if text.startswith("Лабораторная работа"):
            paragraph.runs[0].text = "Лабораторная работа № 6"
            for run in paragraph.runs[1:]:
                run.text = ""
        if text.startswith("«Инфраструктура"):
            paragraph.runs[0].text = (
                "«Энергетические модели и нормализующие потоки: плотность, "
                "сэмплирование и обратимость»"
            )
            for run in paragraph.runs[1:]:
                run.text = ""
    _strip_template_body(doc)

    noise_level = float(e3["noise"]["mmd2_abs_mean"])
    protocol = e1["profile_eta_grid"]
    heading1(doc, "1 Профиль и протокол", page_break=False)
    body(
        doc,
        "Работа сравнивает две модели плотности на одних и тех же двумерных целях. "
        "Профиль ЛР6: трудная цель E3 — "
        f"{e3['target']}; сетка шагов Ланжевена η = "
        + ", ".join(f"{value:g}" for value in protocol)
        + f"; предел масштаба слоя связи c = {freeze['scale_limit']:g}. "
        "Область Ω = [−15, 15]², удержание s = 3, нижняя граница остатка r_min = −1. "
        "Все запуски идут на CPU в детерминированном режиме.",
    )
    table_caption(doc, "Таблица 1 — Протокол ЛР6")
    table(
        doc,
        ["Параметр", "Значение"],
        [
            ["Цель E3", e3["target"]],
            ["Ω", "[−15, 15]²"],
            ["Сетка η", ", ".join(f"{value:g}" for value in protocol)],
            ["c", f"{freeze['scale_limit']:g}"],
            ["Шагов оптимизатора", "5000"],
            ["Пакет / lr", "256 / 0.001"],
            ["K, T", "50, 1"],
            ["Буфер / prestart", "10000 / 0.05"],
            ["Kf для E3", str(freeze["selected_kf_from_E2"])],
            ["η для E3", f"{freeze['selected_eta_from_E1']:g}"],
            ["семена E3", "1, 2, 3"],
        ],
        [7.0, 8.5],
        size=10,
        first_left=True,
    )
    body(
        doc,
        "Данные — смеси равных круговых нормальных компонент: two_blobs (2 моды, σ = 0.3), "
        "eight_gaussians (8 мод, σ = 0.2), four_corners (4 моды, σ = 0.3), "
        "three_blobs (3 моды, σ = 0.25). Train 20 000, val 5 000, test 5 000; "
        "генераторы train/val/test имеют начальные значения 601/602/603; cal не создаётся. "
        "Координаты не стандартизуются. Ширина ядра MMD² — медиана попарных расстояний "
        "по 2 000 точкам train, своя для каждой цели, семя 1729. "
        "В середине между центрами two_blobs истинный log p = −21.65.",
    )
    body(
        doc,
        "EBM: энергия (6.2), остаток — сеть 2 → 128 → 128 → 128 → 1 с ReLU и tanh на выходе; "
        "Adam, lr = 10⁻³, пакет 256, 5 000 шагов, K = 50, T = 1, буфер 10 000 с prestart = 0.05. "
        "Шаг Ланжевена — (6.6) при σ² = 2ηT, граница — отражение внутрь Ω. "
        "Flow: Kf слоёв связи (6.10)–(6.11), сети s и t ширины 64 с двумя скрытыми слоями ReLU, "
        f"предел c = {freeze['scale_limit']:g}, между слоями Kf − 1 перестановка; "
        "Adam, lr = 10⁻³, пакет 256, 5 000 шагов. "
        f"Для E3 выбраны η = {freeze['selected_eta_from_E1']:g} (E1) и Kf = {freeze['selected_kf_from_E2']} "
        f"(E2); ширина энергии {freeze['energy_width']} подобрана так, чтобы числа параметров "
        f"различались не более чем на 20 %: EBM {freeze['energy_parameters']}, flow {freeze['flow_parameters']}.",
    )
    heading1(doc, "2 E1. Шаг Ланжевена")
    two_case = next(case for case in limits["cases"] if case["target"] == "two_blobs")
    e1_model = next(item for item in limits["trained_models"] if item["tag"] == "e1_ebm")
    body(
        doc,
        f"Одна энергия обучена на two_blobs и заморожена (RUN_ID {e1['run_id']}). "
        f"Энергия в центрах: {f(e1['energy_at_centers'][0])} и {f(e1['energy_at_centers'][1])}; "
        f"в нуле: {f(e1['energy_at_zero'])}; средняя энергия на test: {f(e1['energy_test_mean'])}. "
        f"Оба центра ниже нуля: {ru_bool(e1['acceptance']['energy_centers_below_zero'])}.",
    )
    body(
        doc,
        "Однако разность энергий здесь упирается в структурный предел модели, а не "
        "только в качество обучения. При s = 3 и |r| < 1 энергия в центре не может быть "
        f"ниже {two_case['quadratic_center']:.4f} − 1 = {e1_model['center_lower_bound']:.4f}, "
        f"а в нуле — выше +1; наблюдаемые {e1_model['energy_center']:.4f} и "
        f"{e1_model['energy_zero']:.4f} совпадают с этими границами. Максимальная "
        f"разность E(0) − E(центр) равна {two_case['max_energy_contrast']:.4f}, тогда как "
        f"истинная разность log p(центр) − log p(0) равна {two_case['true_log_ratio']:.4f}. "
        "То есть модель может изобразить отношение плотностей не более "
        f"exp({two_case['max_energy_contrast']:.4f}) ≈ {math.exp(two_case['max_energy_contrast']):.2f}, "
        f"а цель требует exp({two_case['true_log_ratio']:.4f}); дефицит составляет "
        f"{two_case['deficit_nats']:.2f} нат. Это ограничение класса энергии, отдельное "
        "от ограничения короткой цепи.",
    )
    table_caption(doc, "Таблица 2 — E1: энергия в характерных точках")
    table(
        doc,
        ["Точка", "E_θ", "Граница модели"],
        [
            ["центр (−2, 0)", f(e1["energy_at_centers"][0]), f"{e1_model['center_lower_bound']:.4f}"],
            ["центр (2, 0)", f(e1["energy_at_centers"][1]), f"{e1_model['center_lower_bound']:.4f}"],
            ["ноль (0, 0)", f(e1["energy_at_zero"]), "+1.0000"],
            ["среднее на test", f(e1["energy_test_mean"]), "—"],
        ],
        [5.5, 4.0, 4.5],
        size=10,
        first_left=True,
    )
    table_caption(doc, "Таблица 3 — E1: предел выразительности энергии на two_blobs")
    table(
        doc,
        ["Величина", "Значение"],
        [
            ["истинная разность log p(центр) − log p(0)", f(two_case["true_log_ratio"])],
            ["максимальная разность E(0) − E(центр)", f(two_case["max_energy_contrast"])],
            ["максимальный log отношения плотностей", f(two_case["max_log_density_ratio"])],
            ["максимальное отношение плотностей", f(math.exp(two_case["max_energy_contrast"]), 2)],
            ["дефицит, нат", f(two_case["deficit_nats"])],
            ["наблюдаемая разность энергий", f(e1_model["energy_contrast_observed"])],
        ],
        [9.5, 4.5],
        size=9,
        first_left=True,
    )
    figure(
        doc,
        FIG_DIR / "E1_energy_density_maps.png",
        "Рисунок 1. E1: карта E_θ и карта log10 p̂_θ (нормировка на Ω) с точками test.",
        width_cm=15.0,
    )
    body(
        doc,
        f"Оценка хвоста (6.3) при R = 14: {f(e1['tail']['analytic_bound'], 5)}; "
        f"эмпирическая масса сетки вне радиуса 14: {sci(e1['tail']['empirical_grid_mass_outside'])}. "
        "Порог приёмки 0.01 выполнен.",
    )
    rows = []
    for row in e1["eta_rows"]:
        rows.append(
            [
                f"{row['eta']:g}",
                f(row["mmd2"]),
                f(row["cov"], 2),
                f(row["dk"], 3),
                f(row["outside_fraction"], 3),
                f(row["mode_switch_fraction"], 3),
                ru_bool(row["stable"]),
            ]
        )
    table_caption(doc, "Таблица 4 — E1: метрики сэмплера при T = 1, K = 50")
    table(
        doc,
        ["η", "MMD²", "Cov", "DK", "вне Ω", "смена моды", "устойчив"],
        rows,
        [1.5, 2.2, 1.4, 1.8, 1.6, 2.2, 1.8],
        size=9,
    )
    body(
        doc,
        "DK — среднее ‖x_K − x_0‖² по 5 000 цепям. Смена моды — минимальная доля цепей, "
        "стартовавших в одном центре и закончивших в другом (по 200 цепей на направление). "
        "Вне Ω — доля точек за границей квадрата после отражения.",
    )
    figure(doc, FIG_DIR / "E1_metrics_vs_eta.png", "Рисунок 2. E1: MMD², Cov, DK и смена моды от η.")
    rows = []
    for row in e1["variance_rows"]:
        rows.append(
            [
                f"{row['eta']:g}",
                f(row["sigma"], 4),
                f(row["measured_variance_mean"], 5),
                f(row["predicted_variance"], 5),
                f"{100.0 * row['relative_error']:.2f}%",
                ru_bool(row["within_5_percent"]),
            ]
        )
    control = e1["control"]
    rows.append(
        [
            f"{control['eta']:g} (контроль)",
            f(control["sigma"], 4),
            f(control["measured_variance_mean"], 5),
            f(control["predicted_variance"], 5),
            f"{100.0 * control['relative_error']:.2f}%",
            ru_bool(control["within_5_percent"]),
        ]
    )
    table_caption(doc, "Таблица 5 — E1: дисперсия квадратичной цепи против (6.7)")
    table(
        doc,
        ["η", "σ", "измеренная v", "v по (6.7)", "отн. ошибка", "≤5%"],
        rows,
        [2.4, 1.8, 2.6, 2.4, 2.2, 1.4],
        size=9,
    )
    body(
        doc,
        "Протокол: 8 цепей, 2·10⁵ шагов после отбрасывания 10⁴, энергия E(x)=x²/2 без границы. "
        "Контроль: σ второго η применён к наибольшему η без пересчёта; "
        f"эффективная температура T = σ²/(2η) = {control['effective_temperature']:.4f}, "
        f"измеренная дисперсия {control['measured_variance_mean']:.5f}. "
        "Цепь сходится к стационарному закону дискретной рекурсии; при малом шаге он близок "
        "к N(0, T), но имеет дисперсию σ²/(2η − η²).",
    )
    figure(doc, FIG_DIR / "E1_variance_vs_eta.png", "Рисунок 3. E1: измеренная дисперсия и (6.7).")
    regimes = e1["regimes"]
    body(
        doc,
        f"Режимы шага: слишком малый η = {regimes['too_small']:g} (при K = 50 цепь почти не "
        f"смещается, DK = {e1['eta_rows'][0]['dk']:.3f}), рабочий η = {regimes['working']:g}, "
        f"слишком большой η = {regimes['too_large']:g}. "
        + _selection_note(regimes)
        + f" Предсказанная v при наибольшем η = {e1['variance_rows'][-1]['predicted_variance']:.4f} ≥ 1.2. "
        f"Приёмка E1: {ru_pass(e1['acceptance']['passed'])}.",
    )
    body(
        doc,
        "Протокол выбора η: раздел 10.1 предписывает запасное правило «устойчивый шаг с "
        "наименьшим MMD²», а раздел 6.4 определяет MMD² через точки test; отдельного "
        "val-набора для этого правила PDF не задаёт. Исторический выбор η = 0.02 опирался "
        "на MMD² относительно test. Это соответствует букве ЛР6, но расходится с общим "
        "принципом ЛР0 «test не для выбора»; выбор не изменялся задним числом. Контрольный "
        "пересчёт по val даёт тот же η = 0.02 (таблица 6).",
    )
    rows = []
    for row in eta_audit["rows"]:
        rows.append(
            [
                f"{row['eta']:g}",
                f"{row['val_mmd2_mean']:.4f} ± {row['val_mmd2_std']:.4f}",
                f"{row['test_mmd2_mean']:.4f} ± {row['test_mmd2_std']:.4f}",
                f(row["val_cov_mean"], 2),
                ru_bool(row["historical_stable"]),
                ru_bool(row["historical_mixes"]),
            ]
        )
    table_caption(doc, "Таблица 6 — E1: контроль выбора η по val и test (5 семян сэмплирования)")
    table(
        doc,
        ["η", "MMD² val", "MMD² test", "Cov", "устойчив", "смеш."],
        rows,
        [1.3, 4.2, 4.2, 1.2, 1.8, 1.6],
        size=9,
    )

    heading1(doc, "3 E2. Глубина потока")
    rows = []
    for row in e2["rows"]:
        rows.append(
            [
                row["kf"],
                row["num_parameters"],
                f"{f(row['nll_val'])} ± {f(row['nll_val_sem'])}",
                f(row["nll_test"]),
                fmt_mmd(row["mmd2"], 1e-4),
                f(row["cov"], 2),
                f(row["generation_sec_5000"], 3),
            ]
        )
    table_caption(doc, "Таблица 7 — E2: глубина потока на two_blobs, семя 1")
    table(
        doc,
        ["Kf", "параметры", "NLL val", "NLL test", "MMD²", "Cov", "t(5000), с"],
        rows,
        [1.2, 2.2, 3.6, 2.4, 2.4, 1.6, 2.4],
        size=9,
    )
    body(
        doc,
        "NLL val приведён со стандартной ошибкой среднего по 5 000 точкам. "
        "Улучшение считается заметным, если NLL падает больше чем на две стандартные "
        "ошибки парной разности средних log p на одних и тех же точках val. "
        + _depth_selection_note(e2)
        + f" Выбранная глубина для E3: Kf = {e2['selected_kf']}. "
        f"Приёмка E2: {ru_pass(e2['acceptance']['passed'])}.",
    )
    figure(doc, FIG_DIR / "E2_depth_summary.png", "Рисунок 4. E2: NLL, MMD² и ε_inv от Kf.", width_cm=15.5)
    rows = []
    for row in e2["rows"]:
        rows.append(
            [
                row["kf"],
                sci(row["inv_median_test"]),
                sci(row["inv_max_test"]),
                sci(row["inv_median_norm20"]),
                sci(row["inv_max_norm20"]),
                sci(row["logdet_max_abs_difference"]),
                ru_bool(row["logdet_passed"] and row["inv_passed"]),
            ]
        )
    table_caption(doc, "Таблица 8 — E2: обратимость и логарифм определителя (float64)")
    table(
        doc,
        ["Kf", "ε_inv test, мед.", "ε_inv test, макс.", "ε_inv ‖x‖=20, мед.", "ε_inv ‖x‖=20, макс.", "logdet, макс. разн.", "приёмка"],
        rows,
        [1.0, 2.1, 2.1, 2.3, 2.3, 2.3, 1.8],
        size=8,
    )
    body(
        doc,
        "На test точки имеют ‖x‖ ≤ 5; отдельно взяты 100 точек с нормой 20. "
        "Аналитический логарифм определителя совпадает с автографом не хуже "
        f"{sci(max(row['logdet_max_abs_difference'] for row in e2['rows']))}. "
        "На норме 20 ошибка обратимости растёт с глубиной (до 1.38e−4 при Kf = 16), "
        "что согласуется с усилением exp(−s); порог 10⁻⁵ относится к точкам данных, "
        "а не к норме 20.",
    )
    selected_timing = next(row for row in timing["rows"] if row["tag"] == f"e2_flow_kf{e2['selected_kf']}")
    body(
        doc,
        f"Время порождения 5 000 точек для выбранной глубины: старое измерение "
        f"{selected_timing['old_generation_sec_5000']:.4f} с (один прогон без прогрева), "
        f"новое — медиана {selected_timing['new_median_sec']:.4f} с по трём прогонам после "
        f"прогрева (разброс {selected_timing['new_std_sec']:.4f} с). Исходные значения в "
        "summary не перезаписывались.",
    )

    heading1(doc, "4 E3. Энергетическая модель и поток на трудной цели")
    body(
        doc,
        "Гипотеза зафиксирована в hypothesis.md до запусков E3 (коммит b19ab4a). Q — MMD²; "
        "модель A — EBM, модель B — поток, поэтому Δ_s = MMD²(EBM, s) − MMD²(Flow, s). "
        "По итогам E1 ожидался знак Δ̄ > 0: цепь K = 50 при η = 0.02 не покрыла моды, "
        "поэтому качество примеров EBM должно быть хуже. Дополнительно ожидалось, что "
        "поток оставит на мосту между модами более высокую плотность, чем энергия. "
        "Опровержение основного предсказания — Δ̄ ≤ 0 при |Δ̄| ≥ 2s_Δ и |Δ̄| не ниже "
        "уровня шума; опровержение дополнительного — более низкая плотность потока на мосту.",
    )
    four_case = next(case for case in limits["cases"] if case["target"] == "four_corners")
    e3_model = next(item for item in limits["trained_models"] if item["tag"] == "e3_ebm_s1")
    heading2(doc, "4.1 Предел выразительности энергии")
    body(
        doc,
        "Энергия (6.2) с s = 3 и |r| < 1 не может создать произвольно большой перепад: "
        f"в центре четырёх углов она не ниже {e3_model['center_lower_bound']:.4f}, "
        f"а в середине моста — не выше {four_case['quadratic_bridge'] + 1:.4f}. "
        f"Максимальная разность E(мост) − E(центр) равна {four_case['max_energy_contrast']:.4f}, "
        f"тогда как истинная разность log p(центр) − log p(мост) равна "
        f"{four_case['true_log_ratio']:.4f}. Обученные модели достигают обеих границ: "
        f"E(центр) = {e3_model['energy_center']:.4f}, E(мост) = {e3_model['energy_bridge']:.4f}. "
        "Следовательно, EBM не может одновременно сделать центры глубокими, а промежуток "
        "пустым: класс энергии исчерпан. Это ограничение представления, а не только "
        "короткой цепи Ланжевена.",
    )
    table_caption(doc, "Таблица 9 — E3: предел выразительности энергии на four_corners")
    table(
        doc,
        ["Величина", "Значение"],
        [
            ["истинная разность log p(центр) − log p(мост)", f(four_case["true_log_ratio"])],
            ["максимальная разность E(мост) − E(центр)", f(four_case["max_energy_contrast"])],
            ["максимальный log отношения плотностей", f(four_case["max_log_density_ratio"])],
            ["максимальное отношение плотностей", f(math.exp(four_case["max_energy_contrast"]), 2)],
            ["дефицит, нат", f(four_case["deficit_nats"])],
            ["наблюдаемая разность энергий", f(e3_model["energy_contrast_observed"])],
        ],
        [9.5, 4.5],
        size=9,
        first_left=True,
    )
    heading2(doc, "4.2 Основные результаты")
    rows = []
    for row in e3["rows"]:
        rows.append(
            [
                row["seed"],
                row["ebm_parameters"],
                row["flow_parameters"],
                f(row["parameter_ratio"], 3),
                f(row["ebm_train_sec"], 1),
                f(row["flow_train_sec"], 1),
                f(row["ebm_generation_sec_5000"], 3),
                f(row["flow_generation_sec_5000"], 3),
            ]
        )
    table_caption(doc, "Таблица 10 — E3: параметры и время")
    table(
        doc,
        ["семя", "пар. EBM", "пар. flow", "отн.", "t EBM, с", "t flow, с", "t пор. EBM, с", "t пор. flow, с"],
        rows,
        [1.0, 1.8, 1.8, 1.2, 1.8, 1.8, 2.2, 2.2],
        size=9,
    )
    rows = []
    for row in e3["rows"]:
        rows.append(
            [
                row["seed"],
                f"{f(row['ebm_cov'], 2)} / {f(row['flow_cov'], 2)}",
                f"{f(row['ebm_dmode'])} / {f(row['flow_dmode'])}",
                fmt_mmd_pair(row["ebm_mmd2"], row["flow_mmd2"], noise_level),
                f(row["flow_nll_test"]),
                f(row["ebm_dgrid"], 5),
            ]
        )
    table_caption(doc, "Таблица 11 — E3: метрики моделей на цели профиля")
    table(
        doc,
        ["семя", "Cov E/F", "Dmode E/F", "MMD² E/F", "NLL flow", "Dgrid"],
        rows,
        [1.2, 2.2, 3.4, 3.6, 2.4, 2.0],
        size=9,
    )
    body(
        doc,
        "Для энергии указана нормировка на Ω и хвост (6.3); для потока — точное правдоподобие. "
        "Dgrid — ошибка сетки (6.12); Cov и Dmode посчитаны по 5 000 примерам модели и точкам test. "
        "Значения MMD² ниже уровня шума показаны как «≈0».",
    )
    body(
        doc,
        "MMD² — несмещённая U-статистика; её ожидание для двух независимых выборок "
        "одной цели равно нулю, поэтому отдельные значения могут быть слегка "
        f"отрицательными. В таблицах значения с |MMD²| ≤ {noise_level:.2e} показаны как «≈0».",
    )

    figure(doc, FIG_DIR / "E3_samples_and_bridge.png", "Рисунок 5. E3: примеры моделей и отрезок между центрами.", width_cm=15.5)
    figure(doc, FIG_DIR / "E3_paired_differences.png", "Рисунок 6. E3: три Δ_s и среднее.")
    rows = []
    for row in e3["bridge"]:
        rows.append(
            [
                row["seed"],
                f"{row['midpoint'][0]:g}, {row['midpoint'][1]:g}",
                f(row["true_log_p"], 3),
                f(row["flow_log_p"], 3),
                f(row["ebm_log_p_hat"], 3),
            ]
        )
    table_caption(doc, "Таблица 12 — E3: логарифмы плотности в середине между ближайшими центрами")
    table(
        doc,
        ["семя", "середина", "истинный log p", "log p потока", "log p̂ энергии"],
        rows,
        [1.2, 2.6, 3.2, 3.2, 3.2],
        size=9,
    )
    bridge = e3["bridge"]
    flow_values = [row["flow_log_p"] for row in bridge]
    ebm_values = [row["ebm_log_p_hat"] for row in bridge]
    true_value = bridge[0]["true_log_p"]
    flow_mean = sum(flow_values) / len(flow_values)
    ebm_mean = sum(ebm_values) / len(ebm_values)
    flow_higher = flow_mean > ebm_mean
    body(
        doc,
        "Мост между ближайшими центрами: истинный log p = "
        f"{true_value:.3f}; log p потока по семенам = "
        + ", ".join(f"{value:.3f}" for value in flow_values)
        + f" (среднее {flow_mean:.3f}); log p̂ энергии по семенам = "
        + ", ".join(f"{value:.3f}" for value in ebm_values)
        + f" (среднее {ebm_mean:.3f}). "
        + (
            "Дополнительное предсказание о более высоком мосте потока не подтвердилось: "
            "плотность энергии на мосту выше плотности потока. "
            if not flow_higher
            else "Плотность потока на мосту выше плотности энергии, как и предполагалось. "
        )
        + "При этом обе плотности на мосту далеки от истинной: энергия даёт на много "
        "порядков больше массы в промежутке, а поток сильно зависит от семени. "
        "Низкая энергия на точках данных сама по себе не показывает, что промежуток пуст.",
    )
    heading2(doc, "4.3 Устойчивость к семени сэмплирования")
    ebm_std_mean = sum(
        row["mmd2_std"] for row in noise["per_checkpoint"] if row["model_class"] == "ebm"
    ) / sum(1 for row in noise["per_checkpoint"] if row["model_class"] == "ebm")
    body(
        doc,
        "Для каждой из шести замороженных контрольных точек E3 взяты пять фиксированных "
        "семян сэмплирования (51001–51005) по 5 000 примеров. Это отделяет разброс между "
        "обучающими семенами от ошибки Монте-Карло при фиксированной модели. "
        f"Средний разброс MMD² EBM внутри одной точки — около {ebm_std_mean:.5f}, "
        f"что сравнимо с 2s_Δ = {e3['difference_mmd2']['two_std']:.5f}, вычисленной только "
        "по трём обучающим семенам. Поэтому 2s_Δ не описывает полную неопределённость.",
    )
    rows = []
    for row in noise["per_checkpoint"]:
        rows.append(
            [
                row["tag"],
                f"{row['mmd2_mean']:.4f}",
                f"{row['mmd2_std']:.4f}",
                f"{fmt_mmd(row['mmd2_min'], noise_level)}–{fmt_mmd(row['mmd2_max'], noise_level)}",
                f"{row['cov_min']:.2f}/{row['cov_max']:.2f}",
                row["num_samples"],
            ]
        )
    table_caption(doc, "Таблица 13 — E3: разброс MMD² при фиксированной контрольной точке")
    table(
        doc,
        ["точка", "среднее", "s", "диапазон", "Cov", "n"],
        rows,
        [3.6, 2.2, 2.0, 3.6, 2.2, 1.4],
        size=9,
    )
    body(
        doc,
        "Все 15 парных разностей (одинаковое семя сэмплирования для EBM и потока) "
        f"положительны; минимум {noise['paired_deltas_same_sampling_seed']['min']:.4f}, "
        f"среднее {noise['paired_deltas_same_sampling_seed']['mean']:.4f}. "
        "Все 225 перекрёстных разностей (любая точка EBM против любой точки потока) "
        f"также положительны; минимум {noise['all_cross_deltas']['min']:.4f}. "
        "Ошибка повторной оценки EBM, семя 3 (0.001793) в 1.59 раза больше 2s_Δ, то есть "
        "сопоставима с ошибкой сэмплирования, но средняя разность 0.0264 примерно в 50 раз "
        "больше стандартного отклонения фиксированной точки. Положительный знак различия "
        "устойчив; исторический вывод и предрегистрированное правило не изменяются.",
    )
    difference = e3["difference_mmd2"]
    body(
        doc,
        "Δ_s = "
        + ", ".join(f"{value:+.4f}" for value in difference["deltas"])
        + f"; Δ̄ = {difference['mean']:+.4f}; s_Δ = {difference['sample_std']:.4f}; "
        f"2s_Δ = {difference['two_std']:.4f}; уровень шума MMD² = {difference['noise_level']:.4f}. "
        f"Знаки совпали: {ru_bool(difference['same_sign'])}; |Δ̄| ≥ 2s_Δ: "
        f"{ru_bool(difference['magnitude_at_least_two_std'])}; |Δ̄| выше шума: "
        f"{ru_bool(difference['mean_above_noise'])}. Вывод: {difference['conclusion_ru']}.",
    )
    dmode_difference = e3["difference_dmode"]
    body(
        doc,
        "Вспомогательно для Dmode: Δ_s = "
        + ", ".join(f"{value:+.4f}" for value in dmode_difference["deltas"])
        + f"; Δ̄ = {dmode_difference['mean']:+.4f}; s_Δ = {dmode_difference['sample_std']:.4f}; "
        f"вывод: {dmode_difference['conclusion_ru']}.",
    )
    body(
        doc,
        "Итог E3 разделяет две причины. Во-первых, класс энергии (6.2) исчерпан по "
        "амплитуде: максимальный перепад 1.653 нат против истинных 34.029 нат, поэтому "
        "EBM не может представить нужную концентрацию даже при идеальном сэмплере. "
        "Во-вторых, короткая цепь K = 50 добавляет собственную ошибку: E1 показал Cov = 0 "
        "при всех η. Оба ограничения действуют одновременно; приписывать провал EBM "
        "только плохому перемешиванию нельзя.",
    )

    heading1(doc, "5 Ответы на контрфактические вопросы", page_break=False)
    q1 = answers["Q1"]
    body(
        doc,
        "Q1. Два наименьших η и их DK: "
        + "; ".join(
            f"η = {row['eta']:g}, DK = {row['dk']:.3f}, смена моды = {row['mode_switch_fraction']:.3f}"
            for row in q1["two_smallest"]
        )
        + ". "
        + q1["answer"]
        + f" RUN_ID: {q1['run_id']}.",
    )
    q2 = answers["Q2"]
    body(
        doc,
        f"Q2. При наибольшем η = {q2['largest_eta']:g} измеренная дисперсия квадратичной цепи "
        f"{q2['measured_variance']:.5f} против {q2['predicted_variance']:.5f} по (6.7), "
        f"относительная ошибка {100.0 * q2['relative_error']:.2f}%. "
        f"У выученной энергии: устойчивость {ru_bool(q2['learned_energy']['stable'])}, "
        f"Cov {q2['learned_energy']['cov']:.3f} против {q2['learned_energy']['working_cov']:.3f} "
        f"при рабочем η, MMD² {q2['learned_energy']['mmd2']:.4f} против "
        f"{q2['learned_energy']['working_mmd2']:.4f}. " + q2["answer"] + f" RUN_ID: {q2['run_id']}.",
    )
    q3 = answers["Q3"]
    body(
        doc,
        f"Q3. Эффективная температура {q3['effective_temperature']:.4f}, измеренная дисперсия "
        f"{q3['measured_variance']:.5f}, предсказание {q3['predicted_variance']:.5f}. "
        + q3["answer"] + f" RUN_ID: {q3['run_id']}.",
    )
    q4 = answers["Q4"]
    body(
        doc,
        "Q4. По глубинам E2: "
        + "; ".join(
            f"Kf = {row['kf']}: NLL = {row['nll_val']:.4f}, MMD² = {fmt_mmd(row['mmd2'], 1e-4)}"
            for row in q4["rows"]
        )
        + f". Лучшее правдоподобие при Kf = {q4['best_nll_kf']}, лучшие примеры при Kf = "
        f"{q4['best_mmd_kf']}. " + q4["answer"],
    )
    q5 = answers["Q5"]
    body(doc, "Q5. " + q5["answer"])

    heading1(doc, "Ограничения", page_break=False)
    body(
        doc,
        "Все выводы относятся к двумерным смесям, области Ω = [−15, 15]² и профилю ЛР6. "
        "E1 и E2 поисковые, один seed; E3 — три обучающих seed на одной цели. Плотность "
        "энергии известна только в нормировке на Ω; хвост оценивается по (6.3). Цепи "
        "Ланжевена короткие (K = 50), поэтому сэмплер даёт приближение короткой цепи, "
        "а не выборку из p_θ. Доказанное ограничение: класс энергии (6.2) с s = 3 и |r| < 1 "
        "не может представить отношение плотностей больше exp(1.7778) для two_blobs и "
        "exp(1.6528) для four_corners; наблюдаемые энергии стоят на границах r = −1 и r = +1. "
        "Выбор η = 0.02 исторически опирался на MMD² относительно test, как определено в 6.4; "
        "это расходится с общим принципом ЛР0, хотя контроль по val даёт то же значение. "
        "Ошибка сэмплирования при фиксированной модели сравнима с 2s_Δ, но не меняет знак "
        "различия. Дополнительные задания (число шагов цепи, OOD-правдоподобие, изображения) "
        "не входят в обязательный объём и не выполнялись.",
    )

    heading1(doc, "Список использованных источников", page_break=False)
    sources = [
        "Лабораторная работа 6. Deep Energy-Based Models и Normalizing Flows. Курс «Нейронные сети», редакция 4 от 8 октября 2026 г.",
        "Я. Гудфеллоу, И. Бенджио, А. Курвилль. Глубокое обучение. М.: ДМК Пресс, 2018.",
        "Y. LeCun, S. Chopra, R. Hadsell, M. Ranzato, F. J. Huang. A Tutorial on Energy-Based Learning. MIT Press, 2006.",
        "G. E. Hinton. Training Products of Experts by Minimizing Contrastive Divergence. Neural Computation, 14(8):1771–1800, 2002.",
        "Y. Du, I. Mordatch. Implicit Generation and Generalization in Energy-Based Models. NeurIPS, 2019.",
        "E. Nijkamp, M. Hill, S.-C. Zhu, Y. N. Wu. Learning Non-Convergent Non-Persistent Short-Run MCMC Toward Energy-Based Model. NeurIPS, 2019.",
        "Y. Song, D. P. Kingma. How to Train Your Energy-Based Models. arXiv:2101.03288, 2021.",
        "G. O. Roberts, R. L. Tweedie. Exponential Convergence of Langevin Distributions and Their Discrete Approximations. Bernoulli, 2(4):341–363, 1996.",
        "M. Welling, Y. W. Teh. Bayesian Learning via Stochastic Gradient Langevin Dynamics. ICML, 2011.",
        "D. J. Rezende, S. Mohamed. Variational Inference with Normalizing Flows. ICML, 2015.",
        "G. Papamakarios, E. Nalisnick, D. J. Rezende, S. Mohamed, B. Lakshminarayanan. Normalizing Flows for Probabilistic Modeling and Inference. JMLR, 22(57):1–64, 2021.",
        "L. Dinh, J. Sohl-Dickstein, S. Bengio. Density Estimation using Real NVP. ICLR, 2017.",
        "R. Cornish, A. Caterini, G. Deligiannidis, A. Doucet. Relaxing Bijectivity Constraints with Continuously Indexed Normalising Flows. ICML, 2020.",
        "J. Behrmann, P. Vicol, K.-C. Wang, R. Grosse, J.-H. Jacobsen. Understanding and Mitigating Exploding Inverses in Invertible Neural Networks. AISTATS, 2021.",
        "L. Theis, A. van den Oord, M. Bethge. A Note on the Evaluation of Generative Models. ICLR, 2016.",
        "A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, A. Smola. A Kernel Two-Sample Test. JMLR, 13:723–773, 2012.",
    ]
    for index, text in enumerate(sources, 1):
        body(doc, f"{index}. {text}", first_indent=False)

    heading1(doc, "Приложение A. Полные RUN_ID", page_break=False)
    order = ["e1_ebm"] + [f"e2_flow_kf{kf}" for kf in (2, 4, 8, 16)]
    order += [f"e3_ebm_s{seed}" for seed in (1, 2, 3)]
    order += [f"e3_flow_s{seed}" for seed in (1, 2, 3)]
    for label in order:
        if label not in registry:
            continue
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_before = Pt(3)
        paragraph.paragraph_format.space_after = Pt(0)
        set_run_font(paragraph.add_run(label), 9.5, bold=True)
        id_paragraph = doc.add_paragraph()
        id_paragraph.paragraph_format.space_before = Pt(0)
        id_paragraph.paragraph_format.space_after = Pt(3)
        id_paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        set_run_font(id_paragraph.add_run(registry[label]), 8, name="Courier New")

    doc.save(str(OUT_DOCX))
    print(f"saved: {OUT_DOCX}")


def main() -> None:
    e1 = load("E1_summary.json")
    e2 = load("E2_summary.json")
    e3 = load("E3_comparison.json")
    answers = load("Q1_Q5_answers.json")
    freeze = load("E3_freeze.json")
    limits = load("Lab6_energy_limits.json")
    noise = load("E3_sampling_noise.json")
    eta_audit = load("E1_eta_selection_audit.json")
    timing = load("Lab6_generation_timing.json")
    build(
        e1,
        e2,
        e3,
        answers,
        freeze,
        limits,
        noise,
        eta_audit,
        timing,
        collect_run_ids(),
    )


if __name__ == "__main__":
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    main()
