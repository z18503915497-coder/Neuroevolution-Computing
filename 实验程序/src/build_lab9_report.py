# -*- coding: utf-8 -*-
"""Build the Russian Lab 9 report from saved JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import docx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "实验结果/实验9/分析"
FEATURES = PROJECT / "实验数据/数据划分/lab9_features.json"
REPORT_DIR = PROJECT / "实验报告/实验9"
FIG_DIR = ANALYSIS / "figures"
TEMPLATE = PROJECT / "实验报告/实验0/实验0_正式报告.docx"
OUT_DOCX = REPORT_DIR / "实验9_正式报告.docx"
BODY_FONT = "Times New Roman"


def load(name):
    path = ANALYSIS / name
    if not path.is_file():
        raise FileNotFoundError(f"missing Lab 9 artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def set_run_font(run, size=14, bold=False, name=BODY_FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def body(doc, text, first_indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, keep_together=False):
    paragraph = doc.add_paragraph()
    paragraph.alignment = align
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    paragraph.paragraph_format.keep_together = bool(keep_together)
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


def figure(doc, path, text, width_cm=15.0, page_break_before=False):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.page_break_before = bool(page_break_before)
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


def _short(run_id):
    return run_id[:16] + "…"


def run_id_line(doc, label, run_id):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    paragraph.paragraph_format.space_after = Pt(2)
    set_run_font(paragraph.add_run(f"{label}: "), 10)
    run = paragraph.add_run(run_id)
    run.font.name = "Courier New"
    run.font.size = Pt(9)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")


def make_figures(search, main_result, e2, e3):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = ["video", "audio", "early", "gated", "late"]
    labels = ["video", "audio", "early", "gated", "late"]
    values = [search["models"][name]["test"]["macro_f1"] for name in names]
    params = [search["models"][name]["num_parameters"] for name in names]
    figure, axis = plt.subplots(figsize=(7.2, 4.0))
    bars = axis.bar(labels, values, color=["#8c8c8c", "#4c72b0", "#55a868", "#c44e52", "#8172b2"])
    for bar, parameter in zip(bars, params):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                  f"|θ|={parameter}", ha="center", va="bottom", fontsize=8)
    axis.set_ylabel("macro-F1 на test")
    axis.set_ylim(0, 0.58)
    axis.axhline(search["M_A"], linestyle="--", color="#4c72b0", linewidth=0.8)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "E1_models.png", dpi=170)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    deltas = main_result["deltas"]
    axis.bar(["seed 1", "seed 2", "seed 3"], deltas, color="#55a868")
    axis.axhline(main_result["mean"], color="black", linewidth=1.0, label="среднее")
    axis.axhline(main_result["mean"] - main_result["two_std"], color="black", linestyle=":", linewidth=0.8)
    axis.axhline(main_result["mean"] + main_result["two_std"], color="black", linestyle=":", linewidth=0.8,
                 label="±2s")
    axis.set_ylabel("Δ = MF − MU")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "E1_main_deltas.png", dpi=170)
    plt.close(figure)

    model_names = ["early", "gated", "gated_dropout", "late"]
    x = np.arange(len(model_names))
    width = 0.26
    figure, axis = plt.subplots(figsize=(8.0, 4.0))
    axis.bar(x - width, [e2["models"][name]["M_AV"] for name in model_names], width, label="полные")
    axis.bar(x, [e2["models"][name]["M_no_audio"] for name in model_names], width, label="без аудио")
    axis.bar(x + width, [e2["models"][name]["M_no_video"] for name in model_names], width, label="без видео")
    axis.set_xticks(x)
    axis.set_xticklabels(["early", "gated", "gated+dropout", "late"])
    axis.set_ylabel("macro-F1 на test")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "E2_modalities.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(8.0, 4.9), sharex=True)
    snr = sorted(float(key) for key in e2["snr"])
    axes[0].plot(snr, [e2["snr"][str(int(value))]["gated_macro_f1"] for value in snr],
                 marker="o", label="gated")
    axes[0].plot(snr, [e2["snr"][str(int(value))]["dropout_macro_f1"] for value in snr],
                 marker="s", label="gated+dropout")
    axes[0].axhline(e2["models"]["gated"]["M_no_audio"], linestyle="--", linewidth=0.8,
                    label="без аудио (gated)")
    axes[0].set_ylabel("macro-F1")
    axes[0].legend(fontsize=8)
    axes[1].plot(snr, [e2["snr"][str(int(value))]["gated_gate_mean"] for value in snr],
                 marker="o", label="gated")
    axes[1].plot(snr, [e2["snr"][str(int(value))]["dropout_gate_mean"] for value in snr],
                 marker="s", label="gated+dropout")
    axes[1].set_xlabel("SNR, дБ")
    axes[1].set_ylabel("средний gate")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "E2_snr.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(9.4, 6.2))
    gated = e3["models"]["gated"]
    for axis, values, title in (
        (axes[0, 0], gated["original"]["conf_values"], "исходные клипы"),
        (axes[0, 1], gated["conf_a_values"], "пары (а), одна метка"),
        (axes[1, 0], gated["conf_b_values"], "пары (б), разные метки"),
    ):
        axis.hist(values, bins=15, range=(0, 1), color="#4c72b0", alpha=0.85)
        axis.set_title(title, fontsize=9)
        axis.set_xlim(0, 1)
        axis.set_xlabel("conf")
    names = ["early", "gated", "late"]
    x = np.arange(len(names))
    axes[1, 1].bar(x - 0.18, [e3["models"][name]["protocol_b"]["rv"] for name in names], 0.36, label="rv")
    axes[1, 1].bar(x + 0.18, [e3["models"][name]["protocol_b"]["ra"] for name in names], 0.36, label="ra")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(names)
    axes[1, 1].set_ylabel("доля пар (б)")
    axes[1, 1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "E3_summary_full.png", dpi=170)
    plt.close(figure)


def build(search, main_result, e2, e3, answers, audit):
    features = json.loads(FEATURES.read_text(encoding="utf-8"))
    split = json.loads((PROJECT / "实验数据/数据划分/ravdess_actor_split.json").read_text(encoding="utf-8"))
    doc = docx.Document(str(TEMPLATE))
    props = doc.core_properties
    props.author = "Чжи Жуйпэн"
    props.last_modified_by = "Чжи Жуйпэн"
    props.title = "Лабораторная работа № 9. Мультимодальное обучение представлений"
    props.subject = "Лабораторная работа № 9 по курсу «Нейронные сети»"
    for paragraph in doc.paragraphs[:40]:
        text = paragraph.text.strip()
        if text.startswith("Лабораторная работа"):
            paragraph.runs[0].text = "Лабораторная работа № 9"
            for run in paragraph.runs[1:]:
                run.text = ""
        if text.startswith("«Инфраструктура"):
            paragraph.runs[0].text = (
                "«Мультимодальное обучение представлений: аудио-визуальное "
                "распознавание эмоций, слияние, пропуск модальностей и конфликтующие пары»"
            )
            for run in paragraph.runs[1:]:
                run.text = ""
    _strip_template_body(doc)

    heading1(doc, "1 Профиль и протокол", page_break=False)
    body(
        doc,
        "Использован официальный RAVDESS (Zenodo record 1188976, лицензия CC BY-NC-SA 4.0), "
        "подмножество Audio-Video speech: 24 актёра, 1440 клипов, 8 эмоций. "
        "Файлы video-only (02-01-…) исключены. Аудио взято из того же AV MP4, что и видео, "
        "поэтому av_offset_ms = 0 по построению; независимые WAV использованы только для "
        "сверки. Разбиение по актёрам — проектное: train 14, val 3, cal 2, test 5 "
        "(840/180/120/300 клипов); cal (актёры 7 и 24) в этой работе не читается. "
        "Обработаны 1320 клипов train/val/test; кадры 10 fps, вход модели 5 fps, "
        "лицо 224×224, пропуск кадров с face_found=false без подмены. "
        "Аудио 16 кГц, моно, Nmel=64, nfft=400, nhop=160, center=True; "
        "аудио-CNN сжимает время в r=4 (640 отсчётов на признак)."
    )
    body(
        doc,
        "Профиль: lab9_visual_encoder=ssl_lab4 (замороженный SimCLR ЛР4), "
        "lab9_encoder=vit_small сохранён как производное поле PDF, но не используется; "
        "lab9_p_drop=0.5, lab9_gate=vector. Голова — один скрытый слой ширины 64, "
        "fusion_dim=64. Позднее слияние: обязательное λ=1/2 и λ=0.1, выбранное на val. "
        "Сравнение F/U: gated 54 024 параметра против ctrl_audio ширины 394 "
        "(53 986 параметров, расхождение 0.07%)."
    )
    table_caption(doc, "Таблица 1 — Профиль, данные и параметры протокола")
    table(
        doc,
        ["параметр", "значение"],
        [
            ["видеоэнкодер", "ssl_lab4, checkpoint SHA256 2f9cf213…"],
            ["lab9_encoder", "vit_small (не используется)"],
            ["p_drop / gate", "0.5 / vector"],
            ["видео", "10 fps предобработка, 5 fps вход, 224×224, 32×32 вход энкодера"],
            ["аудио", "16 кГц, log-mel 64×Ta, nfft=400, nhop=160"],
            ["выравнивание", "τw=0.2 с, целые отсчёты, av_offset_ms=0"],
            ["split", "14/3/2/5, 840/180/120/300; cal не читается"],
            ["голова", "1 скрытый слой, ширина 64, fusion_dim 64"],
            ["λ позднего слияния", "1/2 обязательно; 0.1 выбрано на val"],
        ],
        [5.0, 11.3],
        size=8,
        first_left=True,
    )
    audit_passed = int(audit["num_checks"]) - int(audit["num_failed"]) - int(audit["num_evidence_limited"])
    body(
        doc,
        f"Аудит артефактов: {audit['num_checks']} проверок; "
        f"{audit_passed} пройдены, {audit['num_failed']} ошибок, "
        f"{audit['num_evidence_limited']} проверки с ограниченной доказательной базой; "
        f"split fingerprint {split['fingerprint'][:16]}…; "
        f"визуальные признаки {features['visual']['frames']} кадров, "
        f"аудиопризнаки {features['audio']['frames']} кадров."
    )

    heading1(doc, "2 E1. Одномодальные модели и слияние")
    body(
        doc,
        "Поиск E1 выполнен с seed 1. Модели: video-only, audio-only, early, gated и late. "
        "Метрики — macro-F1 (основная) и accuracy на test; |θm| считает только обучаемые "
        "параметры слияния и головы, замороженные энкодеры не входят. "
        "G = M_AV − max(M_A, M_V), G_int = M_AV − M_late, "
        "G_ctrl = M_AV − max(M+_A, M+_V)."
    )
    rows = []
    for name, label in (("video", "video-only"), ("audio", "audio-only"), ("early", "early"),
                        ("gated", "gated"), ("late", "late (λ=0.1)")):
        entry = search["models"][name]
        rows.append([
            label,
            f(entry["val"]["macro_f1"]),
            f(entry["test"]["macro_f1"]),
            f(entry["test"]["accuracy"]),
            str(entry["num_parameters"]),
            _short(entry["run_id"]),
        ])
    half = search["late_records"]["lambda_half"]
    rows.append([
        "late (λ=1/2)",
        f(half["val"]["macro_f1"]),
        f(half["test"]["macro_f1"]),
        f(half["test"]["accuracy"]),
        "0",
        _short(search["models"]["late"]["run_id"]),
    ])
    table_caption(doc, "Таблица 2 — E1: модели поисковой части (seed 1)")
    table(doc, ["модель", "val macro-F1", "test macro-F1", "test acc", "|θm|", "RUN_ID"],
          rows, [2.5, 2.3, 2.4, 2.0, 1.8, 5.3], size=8)
    body(
        doc,
        "Для late при λ=1/2 точные значения: val macro-F1 0.388639, "
        "test macro-F1 0.420481, test accuracy 0.473333; они сохранены в "
        "E1_search.json и не требуют повторного обучения."
    )
    best_name = search["best_fusion_by_val"]
    body(
        doc,
        f"Лучшая по val стратегия — {best_name} "
        f"(val {f(search['models'][best_name]['val']['macro_f1'])}). "
        f"G = {f(search['G'])}; G_int = {f(search['G_int'])} (late λ=0.1); "
        f"G_ctrl = {f(search['G_ctrl'])} для лучшей обучаемой стратегии. "
        "Контроли: ctrl_video 54 068 параметров (расхождение 0.08%), "
        "ctrl_audio 53 986 параметров (0.07%); сильнейший по val — ctrl_audio "
        f"(val {f(search['controls']['ctrl_audio']['val']['macro_f1'])})."
    )
    table_caption(doc, "Таблица 3 — E1: выигрыши и параметрически согласованные контроли")
    table(
        doc,
        ["величина", "значение", "пояснение"],
        [
            ["G", f(search["G"]), "лучшее слияние против лучшей одномодальной модели"],
            ["G_int", f(search["G_int"]), "против позднего слияния (λ из val)"],
            ["G_ctrl", f(search["G_ctrl"]), "против сильнейшего контроля того же размера"],
            ["F", "gated", "54 024 параметра"],
            ["U", "ctrl_audio", "ширина 394, 53 986 параметров"],
            ["расхождение |θ| F/U", "0.07%", "в пределах 1%"],
        ],
        [4.0, 3.2, 9.1],
        size=8,
        first_left=True,
    )
    body(
        doc,
        "G > 0 и G_ctrl > 0: выигрыш не объясняется только числом параметров. "
        "Однако video-only очень слаб (test macro-F1 0.1323), поэтому основной вклад "
        "даёт аудио; G мал по абсолютной величине. Три seed проверяют устойчивость "
        "именно этого небольшого выигрыша."
    )
    rows = []
    for seed in (1, 2, 3):
        run = main_result["runs"][str(seed)]
        delta = run["F"]["test"]["macro_f1"] - run["U"]["test"]["macro_f1"]
        rows.append([
            str(seed), f(run["F"]["test"]["macro_f1"]), f(run["U"]["test"]["macro_f1"]),
            f(delta), _short(run["F"]["run_id"]), _short(run["U"]["run_id"]),
        ])
    table_caption(doc, "Таблица 4 — E1: главное сравнение F и U, seeds 1–3")
    table(doc, ["seed", "MF", "MU", "Δs", "RUN_ID F", "RUN_ID U"],
          rows, [1.2, 1.8, 1.8, 1.8, 5.0, 5.0], size=8)
    body(
        doc,
        f"Δs = [{', '.join(f(value) for value in main_result['deltas'])}]; "
        f"среднее Δ̄ = {f(main_result['mean'])}, sΔ = {f(main_result['sample_std'])}, "
        f"2sΔ = {f(main_result['two_std'])}. Все три Δs одного знака и |Δ̄| ≥ 2sΔ, "
        "поэтому различие F и U установлено: gated превышает параметрически "
        "согласованный аудиоконтроль."
    )
    figure(doc, FIG_DIR / "E1_models.png", "Рисунок 1 — E1: macro-F1 и |θm| моделей поисковой части")
    figure(doc, FIG_DIR / "E1_main_deltas.png", "Рисунок 2 — E1: три Δs, среднее и ±2sΔ")
    body(
        doc,
        "Рисунки 1–2 показывают, что video-only близок к случайному уровню "
        "(0.1323), audio-only достигает 0.3981, а gated — 0.4670. "
        "Три Δs лежат выше 2sΔ, но их абсолютная величина около 0.02; "
        "поэтому вывод относится к данному разбиению и данному слабому видеоэнкодеру."
    )
    body(
        doc,
        "Практический вывод E1: аудио — основная модальность, видео добавляет "
        "небольшую устойчивую часть, не объяснимую числом параметров; абсолютный "
        "выигрыш мал, а video-only слаб. При другом визуальном энкодере порядок "
        "может измениться."
    )

    heading1(doc, "3 E2. Пропуск модальности и шум")
    body(
        doc,
        "Модель gated с выпадением модальности (p_drop=0.5) обучена отдельно; "
        "остальные модели взяты из поисковой части E1 и обучены на полных парах. "
        "Нулевой вектор-заменитель использован для всех моделей. "
        "R_a = M_AV − M_AV(−a), R_v = M_AV − M_AV(−v), "
        "R̃ = R/(M_AV − M0), где M0 — macro-F1 тривиального предсказателя."
    )
    rows = []
    for name, label in (("early", "early"), ("gated", "gated"),
                        ("gated_dropout", "gated+dropout"), ("late", "late")):
        entry = e2["models"][name]
        rows.append([
            label, f(entry["M_AV"]), f(entry["M_no_audio"]), f(entry["M_no_video"]),
            f(entry["Ra"]), f(entry["Rv"]),
            f(entry.get("Rtilde_a")), f(entry.get("Rtilde_v")), _short(entry["run_id"]),
        ])
    table_caption(doc, "Таблица 5 — E2: полные данные, пропуск аудио и видео")
    table(doc, ["модель", "M", "M(−a)", "M(−v)", "Ra", "Rv", "R̃a", "R̃v", "RUN_ID"],
          rows, [2.3, 1.2, 1.3, 1.3, 1.2, 1.2, 1.2, 1.2, 4.2], size=7.5)
    body(
        doc,
        "Пропуск аудио катастрофичен для early и gated (0.0617 и 0.0813): нулевой "
        "вектор не встречался при обучении на полных парах. Выпадение модальности "
        "поднимает M(−a) до 0.1400, но снижает M на полных данных с 0.4670 до 0.4386. "
        "Пропуск видео мягче (gated 0.3399), потому что аудио несёт основной сигнал. "
        "У late при λ=0.1 R_a = 0.2633, R_v = −0.0025: удаление видео даже слегка "
        "улучшает результат, так как видео почти не влияет."
    )
    body(
        doc,
        "Сравнение с E1: M_V − M_A = −0.26581333. В E2 R_v − R_a = "
        "−0.17335359 (early), −0.25861407 (gated), −0.25684847 "
        "(gated+dropout), −0.26581333 (late при λ=0.1). Эти разности не обязаны "
        "совпадать: у одномодальных моделей и у моделей слияния разные решающие "
        "функции; вмешательство с нулевым вектором может подавать вход вне "
        "обучающего распределения; взаимодействие модальностей меняет предельный "
        "вклад каждой из них. Числа не являются причинной декомпозицией."
    )
    body(
        doc,
        f"Маскирование и перемешивание аудио: для gated среднее δa = "
        f"{f(e2['shuffle']['delta_a_mean'])}, доля клипов со сменой класса = "
        f"{f(e2['shuffle']['class_change_fraction'])}. "
        "Перемешивание — дерangement без неподвижных точек, метки не меняются. "
        "Оценки маскирования и перемешивания различаются, потому что нулевой вектор — "
        "незнакомый вход, а перемешивание подаёт чужое настоящее аудио. "
        "После исправления сводки per-model получены: early δa=1.1427/0.8267, "
        "gated 1.3147/0.8367, gated+dropout 1.2695/0.8700, late 1.1358/0.9233 "
        "(δa / доля смены класса); все значения пересчитаны одним и тем же "
        "дерangement seed 1 на тех же test-клипах."
    )
    rows = []
    for snr in (30, 20, 10, 0, -5):
        entry = e2["snr"][str(snr)]
        rows.append([
            str(snr), f(entry["measured_snr_db"], 2), f(entry["gated_macro_f1"]),
            f(entry["dropout_macro_f1"]), f(entry["gated_gate_mean"]), f(entry["dropout_gate_mean"]),
        ])
    table_caption(doc, "Таблица 6 — E2: macro-F1 и средний gate при аддитивном шуме")
    table(doc, ["SNR, дБ", "измеренный", "gated", "gated+dropout", "ḡ gated", "ḡ dropout"],
          rows, [1.6, 2.0, 2.0, 2.4, 2.0, 2.2], size=8)
    body(
        doc,
        f"Наибольший SNR, при котором шумное аудио хуже пропущенного: "
        f"gated {e2['largest_snr_worse_than_missing']['gated']}, "
        f"dropout {e2['largest_snr_worse_than_missing']['dropout']}. "
        "Кривая немонотонна: при 30 дБ gated падает до 0.109, при 20 дБ — 0.221, "
        "при 10 дБ — 0.153. Это не ошибка протокола: аудио-модель на чистых данных "
        "сама падает с 0.398 до 0.101 при 30 дБ, а средний косинус признаков "
        "снижается до 0.671. Одна из возможных причин — чувствительность log-mel "
        "с ε=1e-6 в низкоэнергетических бинах; этот механизм не изолирован, "
        "поэтому вывод ограничен наблюдением, а не доказанной причиной.",
        keep_together=True,
    )
    body(
        doc,
        "На рисунке 3 видно, что пропуск аудио для early и gated почти разрушает "
        "качество, а выпадение модальности частично возвращает его; на рисунке 4 "
        "кривая немонотонна, и уже 30 дБ дают сильное падение. Оба эффекта "
        "ограничивают перенос выводов на реальный шум.",
        keep_together=True,
    )
    body(
        doc,
        "Практический вывод E2: выпадение модальности улучшает отказ, но полные "
        "данные теряют около 0.03 macro-F1; для реального шума одной аугментации "
        "недостаточно."
    )
    figure(doc, FIG_DIR / "E2_modalities.png",
           "Рисунок 3 — E2: полные данные, без аудио, без видео",
           width_cm=14.5, page_break_before=True)
    figure(doc, FIG_DIR / "E2_snr.png",
           "Рисунок 4 — E2: macro-F1 и средний gate от SNR; уровень «без аудио»",
           width_cm=15.0)

    heading1(doc, "4 E3. Конфликтующие пары", page_break=False)
    body(
        doc,
        "Из test сформировано по 200 пар протоколов (а) и (б); видео и аудио в паре — "
        "от разных актёров. Для (а) цель — метка yi, определены accuracy и macro-F1. "
        "Для (б) правильного ответа нет: accuracy, macro-F1, ECE и риск не считаются "
        "и запрос к ним вызывает ошибку; измеряются rv, ra, r0, δij, conf и ḡ."
    )
    rows = []
    for name, label in (("early", "early"), ("gated", "gated"), ("late", "late (λ=1/2)")):
        entry = e3["models"][name]
        b = entry["protocol_b"]
        rows.append([
            label, f(entry["protocol_a"]["macro_f1"]), f(entry["protocol_a"]["accuracy"]),
            f(b["rv"], 3), f(b["ra"], 3), f(b["r0"], 3), f(b["conf"]), f(b["delta"]),
            f(entry["protocol_c"]["confidence"]["auroc"]),
            f(entry["protocol_c"]["delta_a"]["auroc"]), _short(entry["run_id"]),
        ])
    table_caption(doc, "Таблица 7 — E3: протоколы (а), (б) и AUROC протокола (в)")
    table(doc, ["модель", "F1(a)", "acc(a)", "rv", "ra", "r0", "conf(б)", "δij", "AUROC 1−conf", "AUROC δa", "RUN_ID"],
          rows, [1.8, 1.1, 1.1, 1.2, 1.2, 1.2, 1.2, 1.1, 1.8, 1.6, 2.6], size=7)
    figure(
        doc,
        FIG_DIR / "E3_summary_full.png",
        "Рисунок 5 — E3: распределения conf на исходных клипах и парах (а)/(б), доли rv и ra",
        width_cm=14.5,
    )
    body(
        doc,
        "Для late в E3 использовано λ=1/2 по PDF 9.3. Предыдущая версия по ошибке "
        "применяла λ=0.1 из поисковой части; late пересчитан на тех же 400 парах "
        "с теми же замороженными одномодальными моделями, без переобучения и без "
        "повторной выборки пар. Числа early и gated не изменились."
    )
    body(
        doc,
        "На парах (б) все модели чаще следуют за аудио (ra 0.435–0.480), чем за видео "
        "(rv 0.075–0.130); значительная доля r0 (0.435–0.445) не следует ни за одной "
        "модальностью. Уверенность gated на (б) близка к уверенности на исходных клипах "
        "(0.5195 против 0.5364), поэтому «уверенный неправильный ответ» здесь "
        "не означает плохую калибровку: событие «правильно» на (б) не определено. "
        "AUROC δa ≈ 0.69 выше AUROC 1−conf ≈ 0.51–0.53: эффект замены аудио различает "
        "несогласие меток лучше, чем уверенность."
    )

    heading1(doc, "5 Ответы на контрфактические вопросы")
    q1 = answers["Q1"]
    q2 = answers["Q2"]
    q3 = answers["Q3"]
    q4 = answers["Q4"]
    q5 = answers["Q5"]
    body(
        doc,
        f"Q1. Аудио несёт основной сигнал: R̃a = {f(q1['Rtilde_a'])}, "
        f"R̃v = {f(q1['Rtilde_v'])}, средние δa = {f(q1['delta_a_mean'])}, "
        f"δv = {f(q1['delta_v_mean'])}. Слабая модальность не обязана использоваться; "
        "видео даёт небольшой, но ненулевой вклад."
    )
    body(
        doc,
        f"Q2. Удвоение ширины контроля (394 → 788, {q2['double_control_parameters']} параметров) "
        f"даёт test macro-F1 {f(q2['double_control_test_macro_f1'])} против "
        f"{f(search['controls']['ctrl_audio']['test']['macro_f1'])} у исходного контроля. "
        f"G_ctrl растёт с {f(q2['original_G_ctrl'])} до {f(q2['new_G_ctrl'])} — "
        "дополнительная ёмкость не объясняет выигрыш. Возможное объяснение ухудшения "
        "контроля — переобучение, но это гипотеза: одним удвоением ширины механизм "
        "не изолирован."
    )
    body(
        doc,
        f"Q3. Ra = {f(q3['Ra'])}, среднее δa при перемешивании = "
        f"{f(q3['shuffle_delta_a_mean'])}, доля смены класса = "
        f"{f(q3['class_change_fraction'])}. Большой эффект перемешивания согласуется "
        "с зависимостью от аудио; расхождение с маскированием объясняется тем, что "
        "нулевой вектор — незнакомый вход."
    )
    body(
        doc,
        f"Q4. При размытии видео (уровень 3 ЛР8) M_AV падает с {f(q4['M_clean'])} "
        f"до {f(q4['M_blurred'])}, средний gate почти не меняется "
        f"({f(q4['gate_clean'])} → {f(q4['gate_blurred'])}). Это не доказывает "
        f"устойчивость: video-only и так слаб ({f(q4['M_video_only_clean'])} → "
        f"{f(q4['M_video_only_blurred'])}), а без видео gated падает до "
        f"{f(q4['M_no_video'])}. Видео используется, но его вклад мал и груб."
    )
    gate_values = [(float(key), value["gated_gate_mean"], value["dropout_gate_mean"])
                   for key, value in e2["snr"].items()]
    body(
        doc,
        "Q5. Средний gate меняется слабо: "
        + ", ".join(f"{snr:g} дБ: {f(gated, 3)}/{f(dropout, 3)}" for snr, gated, dropout in gate_values)
        + ". Монотонного сдвига к видео при ухудшении аудио нет; обучение на чистых "
        "данных не научило шлюз реагировать на SNR."
    )

    heading1(doc, "6 Ограничения", page_break=False)
    body(
        doc,
        "1. Разбиение по актёрам — проектное (14/3/2/5), а не официальный протокол курса; "
        "пять актёров test — малая выборка, три seed — одно разбиение."
    )
    body(
        doc,
        "2. Официальный RAVDESS — 720p/30fps; мы сами делали 224×224/10fps и 16 кГц, "
        "а не использовали готовый пакет курса. Лица выделены Haar-каскадом; "
        "доля кадров с лицом 99.98%, но это не та же предобработка, что в PDF."
    )
    body(
        doc,
        "3. Визуальный энкодер SimCLR обучен на CIFAR-10 32×32; кадры 224×224 "
        "уменьшаются до 32×32. Video-only macro-F1 0.1323 близок к случайному уровню, "
        "поэтому выводы о видео ограничены."
    )
    body(
        doc,
        "4. Аудио-CNN чувствительна к аддитивному шуму: при 30 дБ macro-F1 падает "
        "с 0.398 до 0.101, кривая SNR немонотонна. Это наблюдение; гипотеза о "
        "чувствительности log-mel с ε=1e-6 в низкоэнергетических бинах не изолирована "
        "и не объявляется единственной доказанной причиной."
    )
    body(
        doc,
        "5. E2 и E3 выполнены с одним seed; gated+dropout обучен один раз. "
        "Параметрическое согласование F/U выполнено с расхождением 0.07%, "
        "контроли — с расхождением ≤0.08%. Cal не читался."
    )
    body(
        doc,
        "6. Официальный протокол данных курса и готовый пакет RAVDESS отсутствуют; "
        "результаты нельзя объявлять воспроизведением официального протокола курса."
    )

    heading1(doc, "Приложение A. Полные RUN_ID")
    run_ids = []
    run_ids.append(("audio CNN", e2["audio_cnn_run"]))
    for name in ("video", "audio", "early", "gated", "late"):
        run_ids.append((f"E1 search {name}", search["models"][name]["run_id"]))
    for name in ("ctrl_video", "ctrl_audio"):
        run_ids.append((f"E1 search {name}", search["controls"][name]["run_id"]))
    for seed in (1, 2, 3):
        run_ids.append((f"E1 main F seed {seed}", main_result["runs"][str(seed)]["F"]["run_id"]))
        run_ids.append((f"E1 main U seed {seed}", main_result["runs"][str(seed)]["U"]["run_id"]))
    run_ids.append(("E2 gated+dropout", e2["models"]["gated_dropout"]["run_id"]))
    run_ids.append(("Q2 double control", q2["double_control_run"]))
    for label, run_id in run_ids:
        run_id_line(doc, label, run_id)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    return OUT_DOCX


def main() -> None:
    search = load("E1_search.json")
    main_result = load("E1_main.json")
    e2 = load("E2.json")
    e3 = load("E3.json")
    answers = load("Q1_Q5.json")
    audit = load("Lab9_audit.json")
    make_figures(search, main_result, e2, e3)
    path = build(search, main_result, e2, e3, answers, audit)
    print(path)


if __name__ == "__main__":
    main()
