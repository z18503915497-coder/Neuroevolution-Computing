# -*- coding: utf-8 -*-
"""Build the Russian Lab 5 report from saved JSON artifacts."""
from __future__ import annotations

import json
import math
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
ANALYSIS = PROJECT / "实验结果/实验5/分析"
REPORT_DIR = PROJECT / "实验报告/实验5"
FIG_DIR = REPORT_DIR / "figures"
TEMPLATE = PROJECT / "实验报告/实验0/实验0_正式报告.docx"
OUT_DOCX = REPORT_DIR / "实验5_正式报告.docx"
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
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(text)
    set_run_font(run, 16, bold=True)
    return paragraph


def heading2(doc, text):
    paragraph = doc.add_heading(level=2)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(text)
    set_run_font(run, 14, bold=True)
    return paragraph


def caption(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    set_run_font(run, 12)
    return paragraph


def table_caption(doc, text):
    """ГОСТ-style table caption above the table, left-aligned, no final period."""
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(text)
    set_run_font(run, 12)
    return paragraph


def figure(doc, path, text, width_cm=13.0):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(doc, text)


def _cell(cell, text, size=10, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = align
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    run = paragraph.add_run(str(text))
    set_run_font(run, size, bold=bold)


def table(doc, headers, rows, widths, size=9, first_left=False):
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
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
    return tbl


def f(value, digits=4):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def pct(value, digits=2):
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def collect_run_ids():
    registry = {}
    root = PROJECT / "实验结果/实验5/runs"
    if not root.is_dir():
        return registry
    latest = {}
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


def make_figures(e1, e2, e3):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figures = {}

    ev = {round(float(row["p"]), 3): row for row in e1["mode_eval_on_perturbed"]}
    tr = {round(float(row["p"]), 3): row for row in e1["mode_train_on_perturbed"]}
    xs = sorted(ev)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(xs, [ev[x]["test_accuracy"] for x in xs], "o-", label="обучение на G, оценка на G_p")
    ax.plot(xs, [tr[x]["test_accuracy"] for x in xs], "s-", label="обучение и оценка на G_p")
    ax.axhline(e1["mlp"]["test_accuracy"], color="black", linestyle="--", label="перцептрон")
    ax.set_xlabel("доля удалённых рёбер p")
    ax.set_ylabel("accuracy на test")
    ax.set_title("E1: качество GCN при удалении рёбер")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    path = FIG_DIR / "fig_e1_mp.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["e1_mp"] = path

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(xs, [ev[x]["isolated_total"] for x in xs], "o-", label="фактически изолировано")
    ax.plot(xs, [ev[x]["isolated_expected"] for x in xs], "s--", label="ожидание (5.10)")
    ax.set_xlabel("p")
    ax.set_ylabel("число изолированных вершин")
    ax.set_title("E1: изолированные вершины после удаления рёбер")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    path = FIG_DIR / "fig_e1_isolated.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["e1_isolated"] = path

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    seeds = [row["seed"] for row in e2["rows"]]
    width = 0.26
    positions = range(len(seeds))
    ax.bar([p - width for p in positions], [row["gcn_g"]["test_accuracy"] for row in e2["rows"]], width, label="GCN на G")
    ax.bar(list(positions), [row["gcn_null"]["test_accuracy"] for row in e2["rows"]], width, label="GCN на G_null")
    ax.bar([p + width for p in positions], [row["mlp"]["test_accuracy"] for row in e2["rows"]], width, label="перцептрон")
    ax.set_xticks(list(positions))
    ax.set_xticklabels([f"seed {seed}" for seed in seeds])
    ax.set_ylabel("accuracy на test")
    ax.set_title("E2: исходный и нулевой графы")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    path = FIG_DIR / "fig_e2_accuracies.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["e2_accuracies"] = path

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar([f"s{seed}" for seed in seeds], e2["deltas"], color="#4c72b0")
    if e2["mean_delta"] is not None and e2["std_delta"] is not None:
        ax.axhline(e2["mean_delta"], color="black", linestyle="--", label="среднее Δ")
        ax.axhspan(
            e2["mean_delta"] - 2 * e2["std_delta"],
            e2["mean_delta"] + 2 * e2["std_delta"],
            alpha=0.15,
            color="black",
            label="±2 s_Δ",
        )
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_ylabel("Δ_s")
    ax.set_title("E2: парные разности GCN(G) − GCN(G_null)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    path = FIG_DIR / "fig_e2_deltas.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["e2_deltas"] = path

    depths = [row["depth"] for row in e3["rows"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(depths, [row["train_accuracy"] for row in e3["rows"]], "o-", label="train")
    ax.plot(depths, [row["val_accuracy"] for row in e3["rows"]], "s-", label="val")
    ax.plot(depths, [row["test_accuracy"] for row in e3["rows"]], "^-", label="test")
    ax.axvline(e3["lstar"]["depth"], color="gray", linestyle=":", label="l* по val")
    ax.set_xscale("log", base=2)
    ax.set_xticks(depths)
    ax.set_xticklabels([str(depth) for depth in depths])
    ax.set_xlabel("глубина GCN")
    ax.set_ylabel("accuracy")
    ax.set_title("E3: качество от глубины")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    path = FIG_DIR / "fig_e3_accuracy.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["e3_accuracy"] = path

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for row in e3["rows"]:
        measurements = row.get("smoothing", [])
        ax.plot(
            [item["layer"] for item in measurements],
            [item["E_hat"] for item in measurements],
            marker="o",
            markersize=3,
            label=f"L={row['depth']}",
        )
    max_row = max(e3["rows"], key=lambda row: row["depth"])
    untrained = max_row.get("smoothing_untrained", [])
    if untrained:
        ax.plot(
            [item["layer"] for item in untrained],
            [item["E_hat"] for item in untrained],
            "k--",
            label="A^l X без обучения",
        )
    ax.set_yscale("log")
    ax.set_xlabel("слой")
    ax.set_ylabel("E_hat (log)")
    ax.set_title("E3: энергия Дирихле по слоям")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    path = FIG_DIR / "fig_e3_energy.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["e3_energy"] = path

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for row in e3["rows"]:
        measurements = row.get("smoothing", [])
        ax.plot(
            [item["layer"] for item in measurements],
            [item["probe_val_accuracy"] for item in measurements],
            marker="s",
            markersize=3,
            label=f"L={row['depth']}",
        )
    ax.set_xlabel("слой")
    ax.set_ylabel("linear probe, val accuracy")
    ax.set_title("E3: линейный зонд по слоям")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    path = FIG_DIR / "fig_e3_probe.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures["e3_probe"] = path
    return figures


def build(e1, e2, e3, answers, quality_map, figures):
    doc = docx.Document(str(TEMPLATE))
    props = doc.core_properties
    props.author = "Чжи Жуйпэн"
    props.last_modified_by = "Чжи Жуйпэн"
    props.title = "Лабораторная работа № 5. Графовые нейронные сети"
    props.subject = "Лабораторная работа № 5 по курсу «Нейронные сети»"

    for paragraph in doc.paragraphs[:40]:
        text = paragraph.text.strip()
        if text.startswith("Лабораторная работа"):
            paragraph.runs[0].text = "Лабораторная работа № 5"
            for run in paragraph.runs[1:]:
                run.text = ""
        if text.startswith("«Инфраструктура"):
            paragraph.runs[0].text = "«Графовые нейронные сети: насколько результат определяется структурой графа»"
            for run in paragraph.runs[1:]:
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
                body_el.remove(child)
            continue
        if started:
            body_el.remove(child)

    selection = load("grid_selection.json")
    base = e1["gcn"]["summary"]["data"]["base_stats"]
    heading1(doc, "1 Профиль и протокол", page_break=False)
    body(
        doc,
        "Профиль ЛР5: набор данных "
        f"{e1['gcn']['summary']['dataset']}, вторая модель {e1['second']['model']}, "
        f"глубины E3 {e3['rows'][0]['depth']}–{max(row['depth'] for row in e3['rows'])}. "
        "Все эксперименты выполнены в трансдуктивном режиме: модель видит признаки и рёбра "
        "всех вершин, функция потерь считается только по train, метки test не используются "
        "ни для какого выбора. Роль cal пуста и не читается. Файл протокола курса отсутствует, "
        "поэтому используются стандартные маски Planetoid; это ограничение записано в паспортах запусков.",
    )
    body(
        doc,
        "Подготовка графа выполнена в одном месте: симметризация, удаление петель и повторов, "
        "подсчёт изолированных вершин. Статистики исходного графа приведены в таблице 1.",
    )
    table_caption(doc, "Таблица 1 — Статистики исходного графа (Задание 2)")
    table(
        doc,
        ["N", "|E|", "ср. степень", "мед.", "макс.", "комп.", "изол.", "h_E", "h_0", "h_deg"],
        [[
            base["num_nodes"], base["num_edges"], f(base["degree_mean"], 3),
            f(base["degree_median"], 1), base["degree_max"], base["num_components"],
            base["num_isolated"], f(base["h_edge"]), f(base["h_random"]), f(base["h_degree"]),
        ]],
        [1.3, 1.3, 1.8, 1.2, 1.3, 1.4, 1.2, 1.4, 1.4, 1.4],
        size=9,
    )
    body(
        doc,
        f"Источник статистик таблицы 1 — run e1_gcn, RUN_ID {e1['gcn']['run_id']}.",
    )
    second_name = e1["second"]["model"]
    body(
        doc,
        "Гиперпараметры выбраны по одной сетке {0.01; 0.005} × {5·10⁻⁴; 5·10⁻³} "
        "по точности на val для каждой модели. Итог: "
        f"GCN lr={selection['gcn']['lr']}, wd={selection['gcn']['weight_decay']}; "
        f"перцептрон lr={selection['mlp']['lr']}, wd={selection['mlp']['weight_decay']}; "
        f"{second_name} lr={selection[second_name]['lr']}, "
        f"wd={selection[second_name]['weight_decay']}. "
        "Ширина 64, dropout 0.5, Adam, до 200 эпох, эпоха выбирается по val. "
        f"RUN_ID выбора: {selection['gcn']['tag']}, {selection['mlp']['tag']}, "
        f"{selection[second_name]['tag']}; полные RUN_ID — в приложении A.",
    )

    heading1(doc, "2 E1. Помогает ли граф", page_break=True)
    body(
        doc,
        f"Gtop(GCN) = {e1['Gtop_gcn']:+.4f} относительно перцептрона; "
        f"Gtop({e1['second']['model']}) = {e1['Gtop_second']:+.4f}. "
        f"Точности на test: перцептрон {pct(e1['mlp']['test_accuracy'])}, "
        f"GCN {pct(e1['gcn']['test_accuracy'])}, "
        f"{e1['second']['model']} {pct(e1['second']['test_accuracy'])}. "
        "Положительный Gtop — необходимое, но не достаточное условие: конкретную структуру проверяет E2.",
    )
    rows = []
    for p in sorted(round(float(row["p"]), 3) for row in e1["mode_eval_on_perturbed"]):
        ev = next(row for row in e1["mode_eval_on_perturbed"] if round(float(row["p"]), 3) == p)
        tr = next(row for row in e1["mode_train_on_perturbed"] if round(float(row["p"]), 3) == p)
        rows.append([
            p, pct(ev["test_accuracy"]), pct(tr["test_accuracy"]),
            ev["isolated_total"], f(ev["isolated_expected"], 1), f(ev["h_edge"]),
        ])
    table_caption(doc, "Таблица 2 — E1: два режима удаления рёбер; GCN, seed 1")
    table(
        doc,
        ["p", "M(p): обучение на G", "M(p): обучение на G_p", "изолировано", "ожидание (5.10)", "h_E(G_p)"],
        rows,
        [1.2, 3.2, 3.6, 2.0, 2.6, 1.8],
    )
    body(
        doc,
        "RUN_ID таблицы 2: режим 1 — e1_gcn; режим 2 — e1_gcn_delete_p0.0 … e1_gcn_delete_p1.0; "
        "полные RUN_ID — в приложении A.",
    )
    figure(doc, figures["e1_mp"], "Рисунок 1. E1: M(p) в двух режимах и уровень перцептрона.")
    figure(doc, figures["e1_isolated"], "Рисунок 2. E1: изолированные вершины против формулы (5.10).")
    body(
        doc,
        "При p ∈ {0.3; 0.5; 0.8} фактическое число изолированных вершин сравнивается с (5.10); "
        "отклонение не должно превышать 20 %. Гомофилия h_E при p<1 меняется слабо: "
        "падение качества в основном связано с потерей соседей, а не с изменением гомофилии.",
    )

    heading1(doc, "3 E2. Нулевая модель с сохранением степеней", page_break=False)
    body(
        doc,
        "Гипотеза зафиксирована в hypothesis.md до запусков E2. Для каждого seed построен "
        "G_null двойными перестановками (5.11), Q=10. Сравниваются GCN на G, GCN на G_null и "
        "перцептрон при общих seeds. Критерий: все три Δ_s одного знака и |Δ̄| ≥ 2 s_Δ.",
    )
    rows = []
    for row in e2["rows"]:
        rows.append([
            row["seed"], pct(row["gcn_g"]["test_accuracy"]), pct(row["gcn_null"]["test_accuracy"]),
            pct(row["mlp"]["test_accuracy"]), f(row["delta"], 4),
            f(row["null_info"].get("success_rate"), 3),
            f(row["null_stats"].get("h_edge")), f(row["null_stats"].get("h_degree")),
        ])
    table_caption(doc, "Таблица 3 — E2: точности и парные разности")
    table(
        doc,
        ["seed", "GCN(G)", "GCN(G_null)", "перцептрон", "Δ_s", "успех swap", "h_E null", "h_deg"],
        rows,
        [1.1, 2.1, 2.5, 2.3, 1.7, 1.9, 1.8, 1.6],
    )
    body(
        doc,
        "RUN_ID таблицы 3: e2_gcn_g_s1…s3, e2_gcn_null_s1…s3, e2_mlp_s1…s3; "
        "полные RUN_ID — в приложении A.",
    )
    figure(doc, figures["e2_accuracies"], "Рисунок 3. E2: точности на исходном и нулевом графах.")
    figure(doc, figures["e2_deltas"], "Рисунок 4. E2: все Δ_s, среднее и полоса ±2 s_Δ.")
    body(
        doc,
        f"Δ̄ = {f(e2['mean_delta'])}; s_Δ = {f(e2['std_delta'])}; "
        f"все Δ_s одного знака: {e2['same_sign']}; критерий выполняется: {e2['established']}. "
        f"Проверка h_E(G_null) против h_deg: {'пройдена' if e2['hdeg_check_passed'] else 'не пройдена'}. "
        f"Граф Эрдёша–Реньи (seed 1): accuracy {pct(e2['erdos_renyi']['test_accuracy'])}, "
        f"h_E = {f(e2['erdos_renyi']['stats'].get('h_edge'))} при h_0 = "
        f"{f(e2['erdos_renyi']['stats'].get('h_random'))}.",
    )
    body(
        doc,
        "Сравнение с G_null проверяет, важна ли конкретная структура рёбер сверх степеней. "
        "Граф Эрдёша–Реньи дополнительно меняет степени, поэтому его отличие от G отдельно "
        "говорит о роли степеней, а не только структуры.",
    )

    heading1(doc, "4 E3. Глубина и чрезмерное сглаживание", page_break=False)
    cause_labels = {
        "reference_lstar": "l*",
        "oversmoothing": "сглаживание",
        "overfitting": "переобучение",
        "gradient_attenuation": "градиент",
        "not_trained": "не обучилась",
        "mixed": "смешанный",
    }
    rows = []
    for row in e3["rows"]:
        rows.append([
            row["depth"], pct(row["train_accuracy"]), pct(row["val_accuracy"]), pct(row["test_accuracy"]),
            row["best_epoch"], f(row["median_rho_T"], 3), f(row["median_GI"], 3),
            f(row["smoothing_last_energy"], 5), pct(row["probe_last"]),
            cause_labels.get(row["cause"], row["cause"]),
        ])
    table_caption(doc, "Таблица 4 — E3: глубина, качество и диагностика; seed 1")
    table(
        doc,
        ["L", "train", "val", "test", "эпоха", "ρ_T", "GI", "E_hat(L)", "probe(L)", "причина"],
        rows,
        [0.8, 1.6, 1.6, 1.6, 1.2, 1.2, 1.1, 1.5, 1.5, 2.8],
        size=8,
    )
    body(
        doc,
        "RUN_ID таблицы 4: e3_gcn_d2, e3_gcn_d4, e3_gcn_d8, e3_gcn_d16; "
        "полные RUN_ID — в приложении A.",
    )
    figure(doc, figures["e3_accuracy"], "Рисунок 5. E3: train/val/test от глубины; l* по val.")
    figure(doc, figures["e3_energy"], "Рисунок 6. E3: E_hat по слоям и кривая A^l X без обучения.")
    figure(doc, figures["e3_probe"], "Рисунок 7. E3: точность линейного зонда по слоям.")
    depth4 = e3.get("depth4_vs_depth2_test") or {}
    last_s = e3.get("last_layer_S") or []
    last_s_text = ", ".join(
        f"L={item['depth']}: {f(item['S'], 4)}" for item in last_s if item.get("S") is not None
    )
    body(
        doc,
        f"Лучшая глубина по val: l* = {e3['lstar']['depth']}; по test: "
        f"{e3['lstar_by_test']['depth']}. Стандартное отклонение val GCN по трём seeds E2 "
        f"s_m = {f(e3['sm_e2_val_std'])}; порог заметного падения 2 s_m = "
        f"{f(e3['noticeable_threshold'])}. "
        "Причины падения — эвристическая диагностика по E_hat, probe и ρ_T (GI используется "
        "как вспомогательный признак), а не причинное доказательство: другие механизмы не "
        "исключены. Глубина 4 имеет test "
        f"{pct(depth4.get('depth4_test_accuracy'))} против {pct(depth4.get('depth2_test_accuracy'))} "
        f"у глубины 2 (разница "
        f"{100.0 * float(depth4.get('absolute_difference') or 0.0):.2f} п.п.); заметное падение "
        "2.6 п.п. относится к val, а не к test. "
        f"S последнего слоя по глубинам: {last_s_text}; она не монотонна, поэтому один рост S "
        "не может служить доказательством сглаживания. "
        "GI считается большим только при превышении GI(l*) на 0.5 dex: это соглашение анализа, "
        "а не фиксированное число PDF и не предрегистрированный главный критерий; абсолютный "
        "порог ошибочно относил бы сам l* к затуханию градиента. Если приведённые признаки не "
        "позволяют исключить другие механизмы, в отчёте сохраняется эта ограниченность вывода.",
    )
    residual = e3.get("residual_d16")
    if residual:
        body(
            doc,
            f"Остаточная сеть на максимальной глубине: val {pct(residual['val_accuracy'])}, "
            f"test {pct(residual['test_accuracy'])}, ρ_T={f(residual['median_rho_T'], 3)}, "
            f"GI={f(residual['median_GI'], 3)}. Формула (5.14) к ней прямо не применима: "
            "остаток меняет оператор распространения, и предел A^L X уже не описывает слой.",
        )

    heading1(doc, "5 Карта зависимости качества от структуры графа", page_break=False)
    rows = [[row["condition"], pct(row["test_accuracy"]), row["run_id"][:16] + "…"] for row in quality_map["rows"]]
    table_caption(doc, "Таблица 5 — Карта качества; полные RUN_ID — в приложении A")
    table(doc, ["условие", "accuracy test", "RUN_ID (начало)"], rows, [7.8, 3.0, 3.8], size=9, first_left=True)
    body(doc, "Зафиксированные факторы: " + "; ".join(quality_map["fixed_factors"]) + ".")

    heading1(doc, "6 Ответы на контрфактические вопросы", page_break=False)
    q1 = answers["Q1"]
    body(
        doc,
        "Q1. Перцептрон на G_null: " + ", ".join(pct(value) for value in q1["mlp_on_null_test"]) +
        "; GCN на G_null: " + ", ".join(pct(value) for value in q1["gcn_on_null_test"]) +
        ". " + q1["explanation"] +
        f" Вес собственного представления вершины степени d_i равен {q1['self_weight_formula']}. "
        f"Вторая модель ({q1['second_model_on_null']['model']}, RUN_ID q1_{q1['second_model_on_null']['model']}_null_s1) "
        f"на G_null даёт {pct(q1['second_model_on_null']['test_accuracy'])}.",
    )
    q2 = answers["Q2"]
    body(
        doc,
        f"Q2. Добавлено {q2['added_edges']} случайных рёбер. Предсказание по h_E и h_0: "
        f"{f(q2['predicted_h_edge'])}; наблюдение: {f(q2['observed_h_edge'])}. "
        f"GCN на графе с добавленными рёбрами: {pct(q2['gcn_added_test'])}; "
        f"удаление половины рёбер: {pct(q2['gcn_deleted_half_test'])}. "
        "Более опасна та операция, которая сильнее снижает accuracy; добавление случайных рёбер "
        "не только размывает классы, но и меняет степени.",
    )
    q3 = answers["Q3"]
    body(
        doc,
        f"Q3. При p=0.5 обучение на G и оценка на G_p: {pct(q3['p05_eval_on_perturbed']['test_accuracy'] if q3['p05_eval_on_perturbed'] else None)}; "
        f"обучение и оценка на G_p: {pct(q3['p05_train_on_perturbed']['test_accuracy'] if q3['p05_train_on_perturbed'] else None)}. "
        f"Изолированных вершин test: {q3['p05_eval_on_perturbed']['isolated_test'] if q3['p05_eval_on_perturbed'] else 'n/a'} "
        f"из {q3['test_nodes']}. " + q3["interpretation"],
    )
    q4 = answers["Q4"]
    layer = q4["first_high_S_close_probe"]
    if layer:
        body(
            doc,
            f"Q4. Слой {layer['layer']} при L={layer['depth']}: S={f(layer['S'])}, "
            f"E_hat={f(layer['E_hat'], 5)}, probe={pct(layer['probe_val_accuracy'])} "
            f"(лучший probe {pct(layer['best_probe'])}). " + q4["answer"],
        )
    else:
        body(doc, "Q4. Слоя, где S уже высока, а probe ещё близок к лучшему, не найдено. " + q4["answer"])
    q5 = answers["Q5"]
    body(
        doc,
        f"Q5. l* по val = {q5['lstar_by_val']}; l* по test = {q5['lstar_by_test']}; "
        f"совпали: {q5['same']}. " + q5["answer"],
    )

    heading1(doc, "Ограничения", page_break=False)
    body(
        doc,
        "Один граф (CiteSeer) и один профиль; выводы не переносятся автоматически на другие "
        "наборы. Файл протокола курса отсутствует, используются стандартные маски Planetoid. "
        "E1 и E3 поисковые, один seed; E2 — три seeds на одном разбиении. CPU-реализация "
        "использует собственные слои GCN/SAGE/GAT, математически соответствующие формулам "
        "(5.4)–(5.6); PyG не установлен, поэтому численная сверка с PyG не выполнялась. "
        "Гиперпараметры выбраны по val. Исторические grid-run вычисляли test в конце run, "
        "хотя выбор использовал только val; будущий flow с train.evaluate_test=false test не "
        "читает. Причины E3 — эвристическая диагностика, а не причинное доказательство.",
    )

    heading1(doc, "Список использованных источников", page_break=False)
    sources = [
        "Лабораторная работа 5. Графовые нейронные сети. Курс «Нейронные сети», редакция 4 от 8 октября 2026 г.",
        "T. N. Kipf, M. Welling. Semi-Supervised Classification with Graph Convolutional Networks. ICLR, 2017.",
        "W. L. Hamilton, R. Ying, J. Leskovec. Inductive Representation Learning on Large Graphs. NeurIPS, 2017.",
        "P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, Y. Bengio. Graph Attention Networks. ICLR, 2018.",
        "J. Zhu, Y. Yan, L. Zhao, M. Heimann, L. Akoglu, D. Koutra. Beyond Homophily in Graph Neural Networks. NeurIPS, 2020.",
        "S. Maslov, K. Sneppen. Specificity and Stability in Topology of Protein Networks. Science, 296(5569):910–913, 2002.",
        "Q. Li, Z. Han, X.-M. Wu. Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning. AAAI, 2018.",
        "C. Cai, Y. Wang. A Note on Over-Smoothing for Graph Neural Networks. arXiv:2006.13318, 2020.",
    ]
    for index, text in enumerate(sources, 1):
        body(doc, f"{index}. {text}", first_indent=False)

    heading1(doc, "Приложение A. Полные RUN_ID")
    registry = collect_run_ids()
    order = [
        selection["mlp"]["tag"], selection["gcn"]["tag"], selection[second_name]["tag"],
        "e1_mlp", "e1_gcn", f"e1_{second_name}",
        *[f"e1_gcn_delete_p{p:g}" for p in (0.0, 0.1, 0.3, 0.5, 0.8, 1.0)],
        *[f"e2_gcn_g_s{seed}" for seed in (1, 2, 3)],
        *[f"e2_gcn_null_s{seed}" for seed in (1, 2, 3)],
        *[f"e2_mlp_s{seed}" for seed in (1, 2, 3)],
        "e2_gcn_erdos_s1",
        *[f"e3_gcn_d{row['depth']}" for row in e3["rows"]],
        f"e3_gcn_residual_d{max(row['depth'] for row in e3['rows'])}",
        f"q1_{second_name}_null_s1", "q2_gcn_add_s1",
    ]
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
    e1 = load("E1_index.json")
    e2 = load("E2_null_model.json")
    e3 = load("E3_depth.json")
    answers = load("Q1_Q5_answers.json")
    quality_map = load("graph_quality_map.json")
    figures = make_figures(e1, e2, e3)
    build(e1, e2, e3, answers, quality_map, figures)


if __name__ == "__main__":
    main()
