# -*- coding: utf-8 -*-
"""Build the Russian Lab 7 report from saved JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验7/分析"
REPORT_DIR = PROJECT / "实验报告/实验7"
FIG_DIR = ANALYSIS / "figures"
TEMPLATE = PROJECT / "实验报告/实验0/实验0_正式报告.docx"
OUT_DOCX = REPORT_DIR / "实验7_正式报告.docx"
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
            align = WD_ALIGN_PARAGRAPH.LEFT if (first_left and column == 0) else WD_ALIGN_PARAGRAPH.CENTER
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


def ru_bool(value):
    return "да" if bool(value) else "нет"


def ru_pass(value):
    return "выполнена" if bool(value) else "не выполнена"


def collect_run_ids() -> dict:
    latest = {}
    root = PROJECT / "实验结果/实验7/runs"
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


def build(e1, e2, e3, diagnostics, answers, freeze, full_val, registry):
    doc = docx.Document(str(TEMPLATE))
    props = doc.core_properties
    props.author = "Чжи Жуйпэн"
    props.last_modified_by = "Чжи Жуйпэн"
    props.title = "Лабораторная работа № 7. Диффузионные и score-based модели"
    props.subject = "Лабораторная работа № 7 по курсу «Нейронные сети»"
    for paragraph in doc.paragraphs[:40]:
        text = paragraph.text.strip()
        if text.startswith("Лабораторная работа"):
            paragraph.runs[0].text = "Лабораторная работа № 7"
            for run in paragraph.runs[1:]:
                run.text = ""
        if text.startswith("«Инфраструктура"):
            paragraph.runs[0].text = (
                "«Диффузионные и score-based генеративные модели: расписание шума, "
                "оценка score и численный reverse process»"
            )
            for run in paragraph.runs[1:]:
                run.text = ""
    _strip_template_body(doc)

    linear = next(row for row in e1["rows"] if row["schedule"] == "linear")
    cosine = next(row for row in e1["rows"] if row["schedule"] == "cosine")
    heading1(doc, "1 Профиль и протокол", page_break=False)
    body(
        doc,
        "Цель — смесь M гауссовских компонент на плоскости: центры на единичной "
        "окружности, ковариация ρ²I; мода 0 редкая с весом π0, остальные моды делят "
        "оставшуюся массу. Профиль ЛР7: T = "
        f"{freeze['T']}, β ∈ [{freeze['beta_min']:g}, {freeze['beta_max']:g}], "
        f"M = {freeze['target']['M']}, ρ = {freeze['target']['rho']:g}, "
        f"π0 = {freeze['target']['rare_weight']:g}. "
        "Train 20 000, val 5 000, test 5 000; у каждой части свой seed; cal пуст. "
        "Данные стандартизуют по train глобальным средним и стандартным отклонением; "
        "модель и точный score работают в стандартизованных координатах, метрики — "
        "в исходных.",
    )
    body(
        doc,
        "Сеть ϵθ: MLP ширины 256 и глубины 6, синусоидальное вложение времени de = 128 "
        "(7.8), вектор et прибавляется к выходу каждого скрытого слоя через обучаемую "
        "матрицу Wl. Adam, lr = 10⁻³, пакет 512, 20 000 шагов. Параметризация — "
        "предсказание шума (7.7). Сэмплеры: DDPM (7.16) и DDIM (7.17) с σt² = β̃t "
        "в основном режиме. "
        f"Ширина ядра MMD² — медиана попарных расстояний в train, h = {linear['bandwidth']:.4f}.",
    )
    body(
        doc,
        "Метрики качества: Cov, p̂m, Dmode и MMD² по 5 000 примерам и точкам test; "
        "mode_id берёт ближайший центр при расстоянии меньше 3ρ, иначе категорию M. "
        "Уровень шума метрик — пять сравнений свежих точек цели с test. "
        "Все числа сопровождаются RUN_ID; графики строятся из сохранённых результатов.",
    )
    table_caption(doc, "Таблица 1 — Протокол ЛР7")
    table(
        doc,
        ["Параметр", "Значение"],
        [
            ["T, β_min, β_max", f"{freeze['T']}, {freeze['beta_min']:g}, {freeze['beta_max']:g}"],
            ["M, ρ, π0", f"{freeze['target']['M']}, {freeze['target']['rho']:g}, {freeze['target']['rare_weight']:g}"],
            ["Сеть", "MLP 256 × 6, de = 128"],
            ["Шагов обучения", "20000"],
            ["Пакет / lr", "512 / 0.001"],
            ["Сэмплеры", "DDPM, DDIM (η = 0)"],
            ["σt²", "β̃t"],
            ["Стандартизация", "по train, глобальная"],
            ["seeds E3", "1, 2, 3"],
        ],
        [7.0, 8.5],
        size=10,
        first_left=True,
    )

    heading1(doc, "2 E1. Расписания шума")
    body(
        doc,
        "Сравниваются линейное (7.4) и косинусное расписания при T = 500 и одном "
        "числе шагов обучения. Линейное: ᾱ_T = "
        f"{sci(linear['alpha_bar_T'])}, DKL(7.5) = {sci(linear['dkl']['exact_mean'])}; "
        f"косинусное: ᾱ_T = {sci(cosine['alpha_bar_T'])}, "
        f"DKL = {sci(cosine['dkl']['exact_mean'])}. Оба значения ниже 10⁻³, поэтому "
        "конечный шум согласован с масштабом стандартизованных данных.",
    )
    table_caption(doc, "Таблица 2 — E1: расписания и проверка прямого процесса")
    table(
        doc,
        ["Расписание", "ᾱ_T", "DKL (7.5)", "4 SE", "RUN_ID"],
        [
            ["линейное", sci(linear["alpha_bar_T"]), sci(linear["dkl"]["exact_mean"]), ru_bool(linear["forward"]["passed"]), linear["run_id"][:16] + "…"],
            ["косинусное", sci(cosine["alpha_bar_T"]), sci(cosine["dkl"]["exact_mean"]), ru_bool(cosine["forward"]["passed"]), cosine["run_id"][:16] + "…"],
        ],
        [2.4, 2.4, 2.6, 1.6, 4.4],
        size=9,
    )
    rows = []
    for row in linear["forward"]["rows"]:
        rows.append([
            f"{row['t_over_T']:g}", f"{row['mean_error_x']:.4f}", f"{row['mean_bound']:.4f}",
            f"{row['variance_relative_error_x']:.4f}", f"{row['variance_bound']:.4f}",
        ])
    table_caption(doc, "Таблица 3 — E1: моменты q(x_t | x_0) для линейного расписания, N = 10⁴")
    table(
        doc,
        ["t/T", "|m̂ − √ᾱ x0|", "4 SE среднего", "|v̂/(1−ᾱ) − 1|", "4 SE дисперсии"],
        rows,
        [1.6, 3.4, 3.0, 3.4, 3.2],
        size=9,
    )
    figure(doc, FIG_DIR / "E1_schedules.png", "Рисунок 1. E1: β_t, ᾱ_t и log SNR для двух расписаний.", width_cm=15.5)
    figure(doc, FIG_DIR / "E1_forward_clouds.png", "Рисунок 2. E1: облака q(x_t | x_0) при разных t/T.", width_cm=15.5)
    figure(doc, FIG_DIR / "E1_training_and_error.png", "Рисунок 3. E1: L_simple и E_ϵ(t).", width_cm=15.5)
    figure(doc, FIG_DIR / "E1_quality_and_decomposition.png", "Рисунок 4. E1: частоты мод и разложение ошибки.", width_cm=15.5)
    rows = []
    for row in (linear, cosine):
        quality = row["sample_quality"]
        rows.append([
            row["schedule"], f(row["final_val_loss"]), f(quality["mmd2"]), f(quality["dmode"]),
            f(quality["cov"], 2), row["generation"]["NFE"], f(row["generation"]["time_sec"], 2),
        ])
    table_caption(doc, "Таблица 4 — E1: качество примеров DDPM (5000) и стоимость")
    table(
        doc,
        ["расписание", "L_simple val", "MMD²", "Dmode", "Cov", "NFE", "t, с"],
        rows,
        [2.6, 2.8, 2.4, 2.2, 1.6, 1.6, 1.8],
        size=9,
    )
    body(
        doc,
        "Обе модели обучены одинаково, кроме расписания: один seed, 20 000 шагов, "
        "одинаковая сеть. Все метрики таблицы 4 относятся к RUN_ID "
        f"{linear['run_id']} и {cosine['run_id']}. "
        f"Приёмка E1: {ru_pass(e1['acceptance']['passed'])}.",
    )
    full_linear = next(row for row in full_val["rows"] if row["tag"] == "e1_linear")
    full_cosine = next(row for row in full_val["rows"] if row["tag"] == "e1_cosine")
    draws = full_val["settings"]["draws_per_point"]
    body(
        doc,
        "L_simple val в таблице 4 — фиксированный probe из 512 точек с фиксированными t "
        "и шумом, а не полная val. Детерминированная полная val-оценка, согласованная "
        "с обучающим распределением t ~ Uniform{1,...,T}: каждая из 5000 val-точек "
        f"получает {draws} независимых t и шумов из общего фиксированного seed "
        f"({full_linear['uniform_t']['num_evaluations']} оценок на модель); линейное "
        f"{full_linear['uniform_t']['lsimple']:.4f} ± "
        f"{full_linear['uniform_t']['standard_error']:.4f}, косинусное "
        f"{full_cosine['uniform_t']['lsimple']:.4f} ± "
        f"{full_cosine['uniform_t']['standard_error']:.4f} (стандартная ошибка). "
        "Историческая диагностика на логарифмической сетке t с равным весом по t дала "
        f"{full_linear['legacy_log_grid']['lsimple']:.4f} и "
        f"{full_cosine['legacy_log_grid']['lsimple']:.4f}; она переоценивает малые t "
        "и сохранена в Lab7_full_val_lsimple.json только как справочная.",
    )
    heading2(doc, "2.1 Граница применимости: T в 10 раз меньше")
    body(
        doc,
        "При уменьшении T в 10 раз с тем же диапазоном β линейное расписание даёт "
        "ᾱ_T ≈ 0.36, и конечный шум уже не согласован с данными. Примеры DDPM с "
        "точным предсказателем ϵ* показывают влияние конечного шума без ошибки сети; "
        "подробные числа приведены в ответе Q1 (раздел 6).",
    )

    heading1(doc, "3 E2. Число шагов сэмплирования", page_break=False)
    rows = []
    for row in e2["rows"]:
        rows.append([
            row["variant"], row["sampler"], row["K"], row["NFE"], f(row["mmd2"], 5),
            f(row["dmode"], 5), f(row["cov"], 2), f(row["time_median_sec"], 3),
        ])
    table_caption(doc, "Таблица 5 — E2: DDIM и DDPM для сети и точного предсказателя")
    table(
        doc,
        ["модель", "сэмплер", "K", "NFE", "MMD²", "Dmode", "Cov", "t, с"],
        rows,
        [2.2, 1.8, 1.0, 1.2, 2.0, 2.0, 1.0, 1.8],
        size=8,
    )
    body(
        doc,
        f"Уровень шума MMD² = {sci(e2['noise']['mmd2_abs_mean'])} ± "
        f"{sci(e2['noise']['mmd2_std'])}; s_MMD = {sci(e2['s_mmd'])} по трём начальным "
        f"шумам при K = T. Наименьшее K, при котором MMD² сети отличается от K = T "
        f"не более чем на 2s_MMD: {e2['selected_K']}. "
        f"Приёмка E2: {ru_pass(e2['acceptance']['passed'])}.",
    )
    body(
        doc,
        "Выбор K=20 означает только попадание MMD² в допуск 2s_MMD относительно "
        "полного DDIM K=T, а не эквивалентность других метрик или DDPM: при K=20 "
        "Dmode=0.1604 и Cov=0.875, тогда как DDPM при T даёт Dmode=0.0282 и Cov=1. "
        "Исходный выбор использовал MMD² относительно test (PDF 5.6/9.2), что "
        "согласуется с протоколом ЛР6, но расходится с общим принципом ЛР0; "
        "контроль по val с теми же seed сэмплирования даёт |ΔMMD²|=0.000476 "
        "≤ 2s_MMD,val=0.000863. Исторический выбор не изменялся, аудит — в "
        "E2_selection_audit.json.",
    )
    figure(doc, FIG_DIR / "E2_quality_vs_nfe.png", "Рисунок 5. E2: MMD² и Dmode от NFE для сети и ϵ*.", width_cm=14.5)
    body(
        doc,
        "При K = 1 DDIM с ϵ* возвращает x̂0, вычисленное прямо из чистого шума; это "
        "соответствует формуле Твиди, поэтому примеры концентрируются около среднего "
        "по модам. Сеть при малых K воспроизводит лишь грубую смесь, а с ростом K "
        "приближается к полному DDPM. Разность кривых сети и ϵ* при одном K — вклад "
        "сети; рост кривой ϵ* при малых K — вклад численной схемы.",
    )

    heading1(doc, "4 Диагностика по шагам и траекториям", page_break=False)
    linear_diag = diagnostics["results"]["linear"]
    cosine_diag = diagnostics["results"]["cosine"]
    rows = []
    for kind, result in (("linear", linear_diag), ("cosine", cosine_diag)):
        last = max(result["timestep_errors"], key=lambda item: item["t"])
        rows.append([
            kind, f(last["E_eps"]), f(last["E_eps_star"]), f(last["E_net"]),
            f(last["E_x0"]), sci(last["snr"]),
        ])
    table_caption(doc, "Таблица 6 — Диагностика: ошибки при t = T")
    table(
        doc,
        ["тип", "E_ϵ(T)", "E_ϵ*(T)", "E_net(T)", "E_x0(T)", "SNR(T)"],
        rows,
        [2.0, 2.2, 2.2, 2.2, 2.2, 2.0],
        size=9,
    )
    figure(doc, FIG_DIR / "D_timestep_errors.png", "Рисунок 6. Диагностика: E_ϵ, E_ϵ*, E_net и E_x0 по шагам.", width_cm=15.5)
    figure(doc, FIG_DIR / "D_score_cosine.png", "Рисунок 7. Диагностика: косинус между sθ и s* на сетке 41×41.", width_cm=13.5)
    figure(doc, FIG_DIR / "D_trajectory_modes.png", "Рисунок 8. Диагностика: доля траекторий, выбирающих итоговую моду.", width_cm=12.5)
    body(
        doc,
        "Ошибки нормированы на размерность; E_x0 = E_ϵ / SNR(t) выполняется по "
        "построению (7.18). Точный предсказатель даёт E_net = 0; у сети E_net растёт "
        "к малым шумам, где ошибка по x0 усиливается в 1/SNR раз (7.7). Поля score "
        "усреднены с весом p_t(x), чтобы пустые области не доминировали. "
        "Эмпирическое разложение (7.19) включает конечный перекрёстный член; "
        "он равен "
        f"{max(abs(row['cross_term']) for result in diagnostics['results'].values() for row in result['timestep_errors']):.5f} "
        "по модулю и обращается в нуль в пределе, поскольку ϵ* = E[ϵ | x_t].",
    )

    heading1(doc, "5 E3. Покрытие мод", page_break=False)
    body(
        doc,
        "Гипотеза зафиксирована в hypothesis.md до запусков E3. A — косинусное "
        "расписание, B — линейное; Q = Dmode, Δs = Dmode(A,s) − Dmode(B,s). "
        "По итогам E1 ожидался знак Δ̄ > 0: линейное расписание имеет 32.6% шагов "
        "с SNR < 0.01 против 6.4% у косинусного, и более длинная зона высокого шума "
        "может лучше перемешивать редкую моду. Опровержение — Δ̄ ≤ 0 при |Δ̄| ≥ 2sΔ "
        "или все три Δs отрицательны. Все остальные факторы (цель, T, сеть, шаги "
        "обучения, сэмплер DDPM, K = T, seeds 1,2,3) зафиксированы.",
    )
    rows = []
    for row in sorted(e3["rows"], key=lambda item: (item["schedule"], item["seed"])):
        rows.append([
            row["schedule"], row["seed"], f(row["cov"], 2), f(row["dmode"], 5),
            f(row["rare_model"], 4), f(row["rare_true"], 4), f(row["mmd2"], 5),
        ])
    table_caption(doc, "Таблица 7 — E3: Cov, Dmode и частота редкой моды")
    table(
        doc,
        ["тип", "семя", "Cov", "Dmode", "p̂0", "p0", "MMD²"],
        rows,
        [2.4, 1.2, 1.2, 2.0, 1.6, 1.6, 2.2],
        size=9,
    )
    figure(doc, FIG_DIR / "E3_rare_mode_and_dmode.png", "Рисунок 9. E3: частота редкой моды и Dmode по seeds.", width_cm=15.0)
    figure(doc, FIG_DIR / "E3_deltas.png", "Рисунок 10. E3: три Δ_s и среднее.", width_cm=11.5)
    difference = e3["difference"]
    body(
        doc,
        "Δ_s = " + ", ".join(f"{value:+.5f}" for value in difference["deltas"])
        + f"; Δ̄ = {difference['mean']:+.5f}; sΔ = {difference['sample_std']:.5f}; "
        f"2sΔ = {difference['two_std']:.5f}; уровень шума Dmode = "
        f"{e3['noise']['dmode_mean']:.5f}. Знаки совпали: {ru_bool(difference['same_sign'])}; "
        f"|Δ̄| ≥ 2sΔ: {ru_bool(difference['magnitude_at_least_two_std'])}; |Δ̄| выше шума: "
        f"{ru_bool(difference['mean_above_noise'])}. Вывод: {difference['conclusion_ru']}. "
        + (
            "Предсказанный знак Δ̄ > 0 не подтвердился: три Δs не одного знака, "
            "поэтому различие расписаний по Dmode не установлено."
            if not difference["established"]
            else ""
        ),
    )

    heading1(doc, "6 Ответы на контрфактические вопросы", page_break=False)
    q1 = answers["Q1"]
    body(
        doc,
        f"Q1. T = {q1['T']}: ᾱ_T = {sci(q1['alpha_bar_T'])}, DKL(7.5) = "
        f"{sci(q1['dkl_exact_mean'])}; MMD² = {f(q1['mmd2'], 5)}, Dmode = "
        f"{f(q1['dmode'], 5)}, Cov = {f(q1['cov'], 2)}. NFE вырос в "
        f"{f(q1['nfe_factor_vs_E1'], 2)} раза, время — в {f(q1['time_factor_vs_E1'], 2)}. "
        + q1["answer"] + f" RUN_ID: {q1['run_id']}.",
    )
    q2 = answers["Q2"]
    body(
        doc,
        f"Q2. Измеренная дисперсия x0 при ϵθ ≡ 0: {sci(q2['measured_variance'])}; "
        f"аналитическая: {sci(q2['analytic_variance'])}; относительное расхождение "
        f"{f(q2['relative_difference'], 4)}. " + q2["answer"],
    )
    q3 = answers["Q3"]
    body(
        doc,
        "Q3. Линейное: L_simple = " + f(q3["linear"]["final_val_loss"], 4)
        + f", MMD² = {q3['linear']['mmd2']:.5f}, Dmode = {q3['linear']['dmode']:.5f}. "
        "Косинусное: L_simple = " + f(q3["cosine"]["final_val_loss"], 4)
        + f", MMD² = {q3['cosine']['mmd2']:.5f}, Dmode = {q3['cosine']['dmode']:.5f}. "
        f"Доля шагов с SNR < 0.01: линейное {100*q3['snr_fraction_below_0_01']['linear']:.1f}%, "
        f"косинусное {100*q3['snr_fraction_below_0_01']['cosine']:.1f}%. " + q3["answer"],
    )
    q4 = answers["Q4"]
    body(
        doc,
        f"Q4. E_net(T)/SNR(T): линейное {sci(q4['per_schedule']['linear']['E_net_over_snr'])}, "
        f"косинусное {sci(q4['per_schedule']['cosine']['E_net_over_snr'])}. "
        f"MMD² DDIM K=5: сеть {f(q4['ddim_K5_mmd2_network'], 5)}, "
        f"ϵ* {f(q4['ddim_K5_mmd2_exact'], 5)}. " + q4["answer"],
    )
    q5 = answers["Q5"]
    body(
        doc,
        f"Q5. RUN_ID {q5['run_id']}: Cov = {f(q5['cov'], 2)}, Dmode = {f(q5['dmode'], 5)}, "
        f"p̂0 = {f(q5['rare_model'], 4)} при p0 = {f(q5['rare_true'], 4)}. "
        "Доля редкой моды по траекториям: "
        + ", ".join(
            f"t/T={row['t_over_T']:.2f}: {row['rare_share']:.3f}" for row in q5["rare_share_by_t"]
        )
        + ". " + q5["answer"],
    )

    heading1(doc, "Ограничения", page_break=False)
    body(
        doc,
        "Все выводы относятся к одной двумерной цели профиля, T = 500 и сети 256 × 6. "
        "E1 и E2 поисковые, один seed; E3 — три обучающих seed на одной цели. "
        "Точный score доступен только для смеси гауссиан; для других данных его нет. "
        "Метрики качества измерены на 5 000 примерах, их уровень шума указан. "
        "Три seeds описывают разброс на данной цели и не переносят вывод на другие "
        "цели. Дополнительные задания (параметризации, изображения, сравнение с ЛР6) "
        "не входят в обязательный объём и не выполнялись.",
    )

    heading1(doc, "Список использованных источников", page_break=False)
    sources = [
        "Лабораторная работа 7. Diffusion и Score-Based Generative Models. Курс «Нейронные сети», редакция 4 от 8 октября 2026 г.",
        "Я. Гудфеллоу, И. Бенджио, А. Курвилль. Глубокое обучение. М.: ДМК Пресс, 2018.",
        "J. Sohl-Dickstein, E. Weiss, N. Maheswaranathan, S. Ganguli. Deep Unsupervised Learning using Nonequilibrium Thermodynamics. ICML, 2015.",
        "J. Ho, A. Jain, P. Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS, 2020.",
        "A. Nichol, P. Dhariwal. Improved Denoising Diffusion Probabilistic Models. ICML, 2021.",
        "J. Song, C. Meng, S. Ermon. Denoising Diffusion Implicit Models. ICLR, 2021.",
        "Y. Song, S. Ermon. Generative Modeling by Estimating Gradients of the Data Distribution. NeurIPS, 2019.",
        "Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole. Score-Based Generative Modeling through SDEs. ICLR, 2021.",
        "P. Vincent. A Connection Between Score Matching and Denoising Autoencoders. Neural Computation, 23(7):1661–1674, 2011.",
        "B. Efron. Tweedie's Formula and Selection Bias. JASA, 106(496):1602–1614, 2011.",
        "A. Vaswani et al. Attention Is All You Need. NeurIPS, 2017.",
        "A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, A. Smola. A Kernel Two-Sample Test. JMLR, 13:723–773, 2012.",
    ]
    for index, text in enumerate(sources, 1):
        body(doc, f"{index}. {text}", first_indent=False)

    heading1(doc, "Приложение A. Полные RUN_ID", page_break=False)
    order = ["e1_linear", "e1_cosine"]
    order += [f"e3_cosine_s{seed}" for seed in (1, 2, 3)]
    order += [f"e3_linear_s{seed}" for seed in (1, 2, 3)]
    order += ["q1_T5000"]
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
    diagnostics = load("Lab7_diagnostics.json")
    answers = load("Q1_Q5_answers.json")
    freeze = load("E3_freeze.json")
    full_val = load("Lab7_full_val_lsimple.json")
    build(e1, e2, e3, diagnostics, answers, freeze, full_val, collect_run_ids())


if __name__ == "__main__":
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    main()
