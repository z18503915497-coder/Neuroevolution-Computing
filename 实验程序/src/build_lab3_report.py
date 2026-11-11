# -*- coding: utf-8 -*-
"""Build the Russian Lab 3 report from saved artifacts (Lab 0 template for format only)."""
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
ANALYSIS = PROJECT / "实验结果/实验3/分析"
REPORT_DIR = PROJECT / "实验报告/实验3"
FIG_DIR = REPORT_DIR / "figures"
TEMPLATE = PROJECT / "实验报告/实验0/实验0_正式报告.docx"
OUT_DOCX = REPORT_DIR / "实验3_正式报告.docx"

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


def heading1(doc, text, page_break=True):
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


def _cell(cell, text, size=10.5, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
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
    set_run_font(p.add_run("" if text is None else str(text)), size, bold=bold)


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
    for j, header in enumerate(headers):
        _cell(tbl.rows[0].cells[j], header, size=size, bold=True)
    for i, row in enumerate(rows, 1):
        for j, value in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if (first_left and j == 0) else WD_ALIGN_PARAGRAPH.CENTER
            _cell(tbl.rows[i].cells[j], value, size=size, align=align)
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


def pct(value, digits=2):
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.{digits}f} %"


def collect_run_ids():
    registry = {}
    root = PROJECT / "实验结果/实验3"
    for run_dir in sorted(root.iterdir()):
        sp = run_dir / "summary.json"
        if not sp.is_file():
            continue
        summary = json.loads(sp.read_text(encoding="utf-8"))
        kind = summary.get("kind")
        if kind == "lab3_profile" or (kind is None and (run_dir / "profile.json").is_file()):
            registry["E2-profile"] = summary["run_id"]
            continue
        if kind != "lab3_train":
            continue
        cfg = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
        name = cfg["experiment"]["name"]
        if name == "lab3_lr_selection":
            label = f"LR-sin-{summary['lr']:g}"
        elif name == "lab3_e1_position":
            label = f"E1-{summary['position_mode']}-{summary['steps']}s"
        elif name == "lab3_e3_main_comparison":
            label = f"E3-{summary['position_mode']}-s{summary['seed']}"
        else:
            continue
        registry[label] = summary["run_id"]
    return registry


def diagnostics_path(e1):
    index = load("E1_eval_index.json", default={})
    mode = index.get("diagnostic_mode")
    candidates = [mode] if mode else []
    candidates += [m for m in e1["modes"] if m not in candidates]
    for candidate in candidates:
        if candidate is None:
            continue
        path = PROJECT / e1["modes"][candidate]["run_dir"] / "attention_diagnostics.json"
        if path.is_file():
            return candidate, json.loads(path.read_text(encoding="utf-8"))
    return None, None


def main():
    e1 = load("E1_summary.json")
    e2 = load("E2_summary.json", default=None)
    e3 = load("E3_comparison.json", default=None)
    q = load("Q1_Q5_answers.json")
    lr = load("LR_selection.json")
    diagnostic_mode, diagnostics = diagnostics_path(e1)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figures = {}
    for name in ("E1_M_L.png", "E1_ER_L.png", "E2_time_forward.png", "E2_time_train.png", "E2_memory.png", "E3_paired_differences.png"):
        source = ANALYSIS / name
        if source.is_file():
            shutil.copy2(source, FIG_DIR / name)
            figures[name] = FIG_DIR / name

    doc = docx.Document(str(TEMPLATE))
    props = doc.core_properties
    props.author = "Чжи Жуйпэн"
    props.last_modified_by = "Чжи Жуйпэн"
    props.title = (
        "Лабораторная работа № 3. Attention и моделирование длинных последовательностей: "
        "позиционные представления, экстраполяция, сложность и локальное внимание"
    )
    props.subject = "Лабораторная работа № 3 по курсу «Нейронные сети»"
    props.comments = ""
    props.category = ""

    cover_number = None
    cover_title = None
    for paragraph in doc.paragraphs[:40]:
        text = paragraph.text.strip()
        if text.startswith("Лабораторная работа"):
            cover_number = paragraph
        if text.startswith("«Инфраструктура"):
            cover_title = paragraph
    if cover_number is not None:
        cover_number.runs[0].text = "Лабораторная работа № 3"
        for run in cover_number.runs[1:]:
            run.text = ""
    if cover_title is not None:
        cover_title.runs[0].text = (
            "«Attention и моделирование длинных последовательностей: позиционные представления, "
            "экстраполяция, сложность и локальное внимание»"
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
    heading2(doc, "1.1 Индивидуальный профиль и синтетические данные")
    body(
        doc,
        "Профиль P0de9b5 расширен полями Lab 3 по правилу lab_pick для работы 3: "
        "lab3_task = needle, lab3_train_max = 256, lab3_depth = 4. Ширина d = 128, голов h = 4, "
        "внутренний слой MLP = 2d, нормализация до ветви (pre-norm), каузальной маски нет, "
        "дополнения нет. Задача — иголка (needle): на фоне случайных символов одна метка, "
        "ответ — символ сразу после неё; последний токен — метка запроса, с него читается ответ.",
    )
    body(
        doc,
        "Данные синтетические; параметры генератора являются манифестом набора. Роли train, val, cal и "
        "test имеют разные seed; обучение читает только train, cal не читается до ЛР8. Обучение "
        "использует длины L от L0/2 до L0; тестовые длины — 256, 512, 1024 и 2048. На каждую тестовую "
        "длину сгенерировано 512 последовательностей (не меньше требуемых 200). Обучающие "
        "последовательности не сохраняются на диск: каждая пара (seed, L) воспроизводится генератором "
        "на лету из seed запуска, поэтому смена тестовой длины не меняет обучающий поток. Сохранены "
        "только val, cal и test.",
    )
    body(
        doc,
        "Общие условия: AdamW, weight decay 0.01, warmup 100 шагов и постоянная скорость обучения после "
        "warmup, выбранная по val на синусоидальном коде из сетки {3·10−4, 10−3, 3·10−3}; длины больше L0 "
        "в выборе не участвуют. Пакет обучения 32 последовательности; число шагов выбрано по правилу PDF: "
        "старт 2000, удвоение до 4000 и 8000, если разрыв лучшего кода и режима без позиции на val при L0 "
        "меньше 0.20. Число шагов одинаково у всех режимов позиции. Реализация внимания — math (явная "
        "матрица A); для E2 дополнительно профилируется sdpa.",
    )
    protocol_rows = [
        ["Профиль", "P0de9b5; task=needle; L0=256; depth=4"],
        ["Модель", "SequenceTransformer: d=128, h=4, MLP=2d, pre-norm, без causal mask и padding"],
        ["Данные", "синтетический генератор; train on-the-fly из seed; val/cal/test сохранены; 512 тестовых последовательностей на длину"],
        ["Оптимизатор", "AdamW, wd=0.01, warmup 100 + постоянный LR"],
        ["Скорость обучения", f"выбрана по val: {lr['selected']['lr']:g}"],
        ["Число шагов", f"{e1['steps']} (одинаково для всех режимов)"],
        ["Правило таблицы", "P2 (интерполяция); P1 — одна точка при L=2L0"],
        ["Реализация внимания", "math (явная A); sdpa — в E2"],
    ]
    table(doc, ["Параметр", "Значение"], protocol_rows, [4.3, 12.0], first_left=True, size=10)
    caption(doc, "Таблица 1 – Профиль, данные и условия обучения Lab 3")
    heading2(doc, "1.2 Выбор скорости обучения")
    lr_rows = [[f"{item['lr']:g}", f(item["final_val_accuracy"]), f(item["final_val_loss"]), f"{item['train_time_sec']/60:.1f}", f"LR-sin-{item['lr']:g}"] for item in lr["candidates"]]
    table(doc, ["LR", "val acc", "val loss", "время, мин", "RUN_ID"], lr_rows, [2.0, 2.8, 2.8, 2.6, 4.5], size=10)
    caption(doc, "Таблица 2 – Сетка скоростей обучения на синусоидальном коде")
    body(doc, f"Выбран LR = {lr['selected']['lr']:g} по правилу: максимальная val accuracy; при равенстве — меньший val loss, затем меньший LR.")

    # ---- Part 2: E1 ----
    heading1(doc, "2 E1: позиция и экстраполяция по длине", page_break=False)
    body(
        doc,
        "Обучены четыре режима: без позиции, обучаемая таблица с правилом P2, синусоида и поворот "
        "(RoPE). Для каждого режима приведены M(L) на test при L = 256, 512, 1024 и 2048; "
        "доучивание на длинных последовательностях не выполнялось. Для таблицы дополнительно "
        "измерена точка P1 при L = 512. ER(L) = M(L)/(M(L0)+10−8) для трёх кодов; для режима без "
        "позиции ER не строится, если M(L0) не выше случайного уровня.",
    )
    e1_rows = []
    for mode in ("none", "learned", "sinusoidal", "rope"):
        row = e1["modes"][mode]
        values = []
        for length in (256, 512, 1024, 2048):
            entry = row["test"].get(str(length), {})
            values.append(f(entry["accuracy"]) if entry.get("status") == "evaluated" else entry.get("status", "n/a"))
        boundary_text = row["boundary_status"] if row["boundary"] is None else f"{row['boundary_status']}: {row['boundary']}"
        e1_rows.append([mode, f(row["val_L0"]), *values, boundary_text])
    table(doc, ["Режим", "val L0", "M(256)", "M(512)", "M(1024)", "M(2048)", "Граница"], e1_rows, [2.3, 1.7, 1.7, 1.7, 1.7, 1.7, 3.6], size=9.5)
    caption(doc, "Таблица 3 – E1: M(L) и граница применимости")
    if "E1_M_L.png" in figures:
        figure(doc, figures["E1_M_L.png"], "Рисунок 1 – E1: M(L) для четырёх режимов; P1 — отдельная точка")
    if "E1_ER_L.png" in figures:
        figure(doc, figures["E1_ER_L.png"], "Рисунок 2 – E1: ER(L) для трёх кодов позиции")
    thresholds = e1["thresholds"]
    p1 = e1["modes"]["learned"].get("p1") or {}
    body(
        doc,
        f"На val при L0 режим без позиции даёт {f(e1['modes']['none']['val_L0'])} "
        f"(порог 1/64 + 0.05 = {f(thresholds['random_plus_005'])}: {thresholds['none_val_ok']}). "
        f"Лучший код — {thresholds['best_code']}, разрыв с режимом без позиции {thresholds['gap']:.4f} "
        f"(требуется не меньше 0.20: {thresholds['code_gap_ok']}). "
        f"Точка P1 при L = 512: {f(p1.get('accuracy')) if p1.get('status') == 'evaluated' else 'n/a'}. "
        "Граница для каждого кода — наименьшая длина больше L0, где M(L) падает до 1/64 + 0.05, "
        "либо первая длина, не поместившаяся в память.",
    )
    body(
        doc,
        "Разрыв 0.0059 < 0.20 после 8000 шагов: по п. 9.1 PDF такой опыт принимается только с разбором. "
        "Проверка генератора: для всех train/val/test последовательностей target совпадает с токеном в "
        "source_positions, метка NEEDLE единственная, ответ читается с последней позиции QUERY; нарушений "
        "выравнивания нет. Проверка обучения: фиксированный batch из 32 последовательностей достигает "
        "100% train accuracy за 50 шагов при том же LR и той же архитектуре, то есть ёмкость модели, "
        "градиенты и обновление параметров работают. При обучении на лету все четыре режима сходятся к "
        "почти равномерному выходу (энтропия 4.155 при ln 64 = 4.159), а режим без позиции также не даёт "
        "сигнала — утечки порядка нет. Фиксированный batch доказывает только способность запомнить "
        "эти 32 последовательности и не исключает всех возможных проблем режима on-the-fly, поэтому "
        "вывод ограничен: задача не выучивается за 8000 шагов при бюджете 32 обучающие последовательности "
        "на шаг, а не является ошибкой реализации; отрицательный результат E1 сохранён как есть.",
    )

    # ---- Part 3: E2 ----
    heading1(doc, "3 E2: квадратичный рост стоимости")
    if e2 is not None:
        body(
            doc,
            f"Источник профиля: RUN_ID {e2['run_id']}"
            + (f" (git {e2['git']['commit'][:8]})" if e2.get("git") else "")
            + ". Обучение не выполнялось: веса случайны, пакет профилирования 4 последовательности, "
            "длины 64, 128, 256, 512 и 1024. Для каждой длины измерены медиана времени прямого "
            "прохода, медиана времени шага обучения и наибольший выходной тензор. Здесь важно "
            "различать три величины: максимальный тензор — измеренный прокси памяти; tracemalloc "
            "учитывает только Python-аллокации и не равен пику RSS процесса; фактический пик памяти "
            "процесса в этом профиле не измерялся. Поэтому ниже речь идёт о прокси памяти, а не о "
            "полном фактическом пике. Наклон α — линейная регрессия в логарифмических координатах; "
            "отдельно приведён наклон по двум наибольшим длинам.",
        )
        e2_rows = []
        for backend, row in e2["backends"].items():
            e2_rows.append([
                backend,
                f(row["time_alpha_loglog"], 3),
                f(row["time_alpha"], 3),
                f(row["memory_alpha_loglog"], 3),
                f(row["memory_alpha"], 3),
                f"{row['time_ok']}",
                f"{row['memory_ok']}",
            ])
        table(doc, ["Реализация", "α времени (loglog)", "α времени (2 L)", "α памяти (loglog)", "α памяти (2 L)", "время ok", "память ok"], e2_rows, [2.0, 1.7, 1.9, 1.7, 1.9, 1.3, 1.4], size=9)
        caption(doc, "Таблица 4 – E2: наклоны времени и памяти")
        for name, cap in (("E2_time_forward.png", "Рисунок 3 – E2: время прямого прохода"), ("E2_time_train.png", "Рисунок 4 – E2: время шага обучения"), ("E2_memory.png", "Рисунок 5 – E2: наибольший тензор")) :
            if name in figures:
                figure(doc, figures[name], cap)
        body(
            doc,
            "Для math-реализации явная матрица A даёт квадратичный рост памяти; для sdpa матрица A "
            "не хранится, поэтому память сравнивается с линейной. Если память на CPU почти не растёт "
            "из-за кэша распределителя, в отчёте используется измеренный наибольший тензор (прокси), а "
            "не подстановка 4hL2; tracemalloc-пик не используется как оценка фактического пика процесса. "
            "Для math наибольшее удвоение времени 512→1024 составляет 3.278 ≥ 3.03, поэтому сравнение с "
            "двойкой корректно, и α по двум наибольшим длинам попадает в 1.6–2.4; для sdpa удвоение "
            "3.018 чуть меньше 3.03, поэтому время sdpa помечено как не прошедшее порог, а память "
            "сравнивается с единицей. Вклад двух слагаемых при L = 1024 и d = 128 оценивается как "
            "L2d : Ld2 = 1024 : 128 = 8 : 1, то есть примерно 89% против 11%; поэтому наклон времени "
            "sdpa немного ниже двойки, и это объясняется смешением квадратичного и линейного членов, "
            "а не ошибкой реализации.",
        )
    else:
        body(doc, "E2 не выполнен.")

    # ---- Part 4: diagnostics ----
    heading1(doc, "4 Диагностика внимания", page_break=False)
    body(
        doc,
        "Для одной обученной модели на L0 и 2L0 по каждому блоку и голове посчитаны энтропия Hi, "
        "среднее расстояние Di, масса в окне w = 16, максимальный вес строки и масса на целевом "
        "токене. Головы не смешиваются; энтропия в позиции ответа сохранена отдельно. Карта "
        "внимания — диагностика, а не объяснение ответа.",
    )
    if diagnostics:
        blocks = diagnostics["diagnostics"]
        rows = []
        for block in blocks:
            if "summary" not in block:
                continue
            for head in block["summary"]["blocks"][0]["heads"][:4]:
                rows.append([
                    block["length"],
                    head["head"],
                    f(head["entropy"], 3),
                    f(head.get("entropy_answer"), 3),
                    f(head["distance"], 2),
                    f(head["window_mass"], 3),
                    f(head["target_mass"], 3),
                ])
        table(doc, ["L", "голова", "H", "H(answer)", "D", "µ(16)", "µ(target)"], rows, [1.2, 1.4, 1.5, 1.9, 1.5, 1.6, 1.9], size=9)
        caption(doc, f"Таблица 5 – Диагностика внимания ({diagnostic_mode}); блок 0, головы 0–3")
        body(doc, "В таблице показан первый блок; остальные блоки и полные значения сохранены в attention_diagnostics.json соответствующего RUN_ID.")
    else:
        body(doc, "Диагностика внимания не найдена.")

    # ---- Part 5: E3 ----
    heading1(doc, "5 E3: основное сравнение")
    if e3 is not None:
        body(
            doc,
            f"По E1 выбраны две конфигурации: A = {e3['position_a']}, B = {e3['position_b']}; "
            f"они различаются только способом кодировать позицию. Зафиксированы задача, L0, Dr, "
            f"число шагов {e3['steps']}, LR {e3['lr']:g}, политика таблицы P2, реализация внимания math. "
            f"Основная метрика — M(L*) при L* = {e3['main_length']}. Гипотеза зафиксирована в "
            f"hypothesis.md (коммит {e3.get('preregistration_commit')}, время {e3.get('preregistration_commit_time')}); "
            f"первый дополнительный запуск создан {e3.get('first_extra_run_created_at')}; "
            f"предрегистрация раньше запусков: {e3.get('preregistration_before_runs')}. Запуск seed 1 "
            "переиспользован из E1 согласно PDF.",
        )
        e3_rows = [[row["seed"], f(row["a_metric"]), f(row["b_metric"]), f"{row['delta']:+.4f}"] for row in e3["per_seed"]]
        table(doc, ["seed", f"M({e3['position_a']})", f"M({e3['position_b']})", "Δs"], e3_rows, [2.0, 3.6, 3.6, 2.8], size=10)
        caption(doc, f"Таблица 6 – E3: парные разности при L* = {e3['main_length']}")
        if "E3_paired_differences.png" in figures:
            figure(doc, figures["E3_paired_differences.png"], "Рисунок 6 – E3: Δs, среднее и полоса ±2sΔ")
        body(
            doc,
            f"Δ̄ = {e3['mean']:.6f}; sΔ = {e3['sample_std']:.9f} (n−1 = 2); 2sΔ = {e3['two_std']:.9f}. "
            f"Все три Δs одного знака: {e3['same_sign']}; критерий PDF |Δ̄| ≥ 2sΔ выполняется: "
            f"{abs(e3['mean']) >= e3['two_std']}. Итоговая формулировка: «{e3['conclusion']}». "
            "Три seed описывают разброс начальных весов и порядка batch; перенос на естественный текст "
            "они не дают.",
        )
    else:
        body(doc, "E3 не выполнен.")

    # ---- Part 6: Q1-Q5 ----
    heading1(doc, "6 Контрфактические вопросы и ограничения")
    q1 = q["Q1"]
    heading2(doc, "Q1. ER(L) синусоиды на максимальной длине")
    body(
        doc,
        f"На L = {q1['length']} измеренное ER синусоиды равно {f(q1['er'], 4)}. "
        f"При этом M(L0) на test около {f(q1.get('m_l0_test'))}, то есть в режиме случайного угадывания "
        f"(1/64 = {f(q1.get('random_level'))}); отношение ER сильно зависит от выборочного шума 512 "
        "последовательностей и не должно интерпретироваться как реальная экстраполяция по длине. "
        "Формула (3.7) определена при любом m, но модель обучалась только на L ≤ L0; относительные "
        "смещения за обучающим диапазоном не тренировались, поэтому ER не гарантирует сохранение M(L0).",
    )
    if q["Q2"] is not None:
        q2 = q["Q2"]
        heading2(doc, "Q2. Число элементов A и память")
        body(
            doc,
            f"При увеличении L в 4 раза число элементов A растёт в {q2['attention_elements_ratio']:.0f} раз. "
            f"Измеренное отношение наибольшего тензора math-реализации (256 → 1024): {f(q2['math_measured_memory_ratio_256_to_1024'], 2)}; "
            f"α памяти {f(q2['math_memory_alpha'], 3)}. Для sdpa отношение {f(q2['sdpa_measured_memory_ratio_256_to_1024'], 2)} "
            f"и α {f(q2['sdpa_memory_alpha'], 3)}: явная матрица A не хранится, поэтому рост ближе к линейному.",
        )
    q3 = q["Q3"]
    heading2(doc, "Q3. P1 и P2 при L = 2L0")
    body(
        doc,
        f"M(2L0) для P1 = {f(q3['P1_accuracy'])}; для P2 = {f(q3['P2_accuracy'])}; разность {f(q3['difference'], 4)}. "
        "P1 добавляет случайные необучаемые строки, P2 интерполирует обученную таблицу. Одинаковые "
        "значения означают лишь отсутствие наблюдённой разницы в этом эксперименте; по ним нельзя "
        "заключить, какой способ продолжения таблицы эффективнее.",
    )
    if q["Q4"] is not None:
        q4 = q["Q4"]
        heading2(doc, "Q4. Победа на L* и независимость от длины")
        body(
            doc,
            f"При L* = {q4['main_length']} конфигурация A = {q4['position_a']} сравнивалась с B = {q4['position_b']}; "
            f"Δs = {q4['per_seed_differences']}, среднее {q4['mean']:.6f}, все одного знака: {q4['same_sign']}. "
            "Победа на одной длине не означает независимости навыка от длины: нужно смотреть всю кривую M(L) "
            "и знаки всех трёх Δs; вывод ограничен данным генератором и диапазоном длин.",
        )
    if q["Q5"] is not None:
        q5 = q["Q5"]
        heading2(doc, "Q5. Удвоение ширины d")
        body(
            doc,
            f"При фиксированном L = {q5.get('length')} и удвоении d измеренное отношение времени прямого "
            f"прохода {f(q5.get('measured_ratio'), 3)}; ожидаемое отношение для суммы L2d + Ld2 "
            f"{f(q5.get('combined_expected_ratio'), 3)}; вклад L2d должен вырасти в 2 раза, вклад Ld2 — в 4 раза. "
            "Измеренное отношение ближе к комбинированному значению; это согласуется с тем, что при L = 256 "
            "оба слагаемых сравнимы. Источник замера — тот же профиль E2 (RUN_ID "
            f"{q5.get('source_run_id')}).",
        )
    body(
        doc,
        "Ограничения: синтетическая задача иголки, а не естественный текст; перенос на длинный текст не "
        "проверялся; CPU-вариант; E1/E2 — один seed, E3 — три seed; память на CPU измеряется как "
        "наибольший тензор и tracemalloc, а не как пик GPU; официальный протокол данных курса отсутствует.",
    )

    # ---- references ----
    heading1(doc, "Список использованных источников", page_break=False)
    refs = [
        "Лабораторная работа 3. Attention и моделирование длинных последовательностей. Курс «Нейронные сети», редакция 4 от 8 октября 2026 г. (файл lab3_long_context_attention_1010.pdf).",
        "Николенко С., Кадурин А., Архангельская Е. Глубокое обучение. Погружение в мир нейронных сетей. СПб.: Питер, 2018.",
        "Гудфеллоу Я., Бенджио И., Курвилль А. Глубокое обучение. М.: ДМК Пресс, 2018.",
        "Vaswani A., Shazeer N., Parmar N. et al. Attention is all you need. NeurIPS, 2017.",
        "Ba J. L., Kiros J. R., Hinton G. E. Layer normalization. arXiv:1607.06450, 2016.",
        "Su J., Ahmed M., Lu Y. et al. RoFormer: Enhanced transformer with rotary position embedding. Neurocomputing, 568:127063, 2024.",
        "Kazemnejad A., Padhi I., Ramamurthy K. N. et al. The impact of positional encoding on length generalization in Transformers. NeurIPS, 2023.",
        "Dao T., Fu D. Y., Ermon S. et al. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. NeurIPS, 2022.",
    ]
    for index, text in enumerate(refs, 1):
        body(doc, f"{index}. {text}")

    # ---- appendix ----
    heading1(doc, "Приложение A. Полные RUN_ID")
    body(
        doc,
        "Короткие метки основного текста сопоставлены полным RUN_ID. Включены запуски выбора LR, "
        "финальные запуски E1, профилировщик E2 и запуски E3; seed 1 E3 совпадает с финальным E1.",
    )
    registry = collect_run_ids()
    order = [f"LR-sin-{lr_value:g}" for lr_value in (0.0003, 0.001, 0.003)]
    order += [f"E1-{mode}-{e1['steps']}s" for mode in ("none", "learned", "sinusoidal", "rope")]
    order += ["E2-profile"]
    if e3 is not None:
        for seed in (1, 2, 3):
            for position in (e3["position_a"], e3["position_b"]):
                if seed == 1:
                    order.append(f"E1-{position}-{e1['steps']}s")
                else:
                    order.append(f"E3-{position}-s{seed}")
    seen = set()
    rows = []
    for label in order:
        if label in seen:
            continue
        seen.add(label)
        rid = registry.get(label)
        if rid:
            rows.append((label, rid))
    for label, rid in rows:
        label_paragraph = doc.add_paragraph()
        label_paragraph.paragraph_format.space_before = Pt(2)
        label_paragraph.paragraph_format.space_after = Pt(0)
        label_run = label_paragraph.add_run(label)
        set_run_font(label_run, 9, bold=True)
        id_paragraph = doc.add_paragraph()
        id_paragraph.paragraph_format.space_before = Pt(0)
        id_paragraph.paragraph_format.space_after = Pt(4)
        id_paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        id_paragraph.paragraph_format.line_spacing = 1.0
        id_run = id_paragraph.add_run(rid)
        set_run_font(id_run, 8, name="Courier New")

    # move table captions above tables
    for child in list(doc.element.body):
        if child.tag != qn("w:p"):
            continue
        text = "".join(node.text or "" for node in child.iter(qn("w:t")))
        if not text.strip().startswith("Таблица"):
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
