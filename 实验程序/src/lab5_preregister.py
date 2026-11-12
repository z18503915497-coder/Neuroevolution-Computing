# -*- coding: utf-8 -*-
"""Write the Lab 5 E2 preregistration after E1 and before any E2 run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .utils import load_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT_ROOT / "实验结果/实验5/分析"
REPORT_DIR = PROJECT_ROOT / "实验报告/实验5"
HYPOTHESIS = REPORT_DIR / "hypothesis.md"


def build_text() -> str:
    selection = load_json(ANALYSIS / "grid_selection.json")
    e1 = load_json(ANALYSIS / "E1_index.json")
    gcn = selection["gcn"]
    mlp = selection["mlp"]
    base = e1["gcn"]["summary"]["data"]["base_stats"]
    return f"""# Lab 5. Предрегистрация главного сравнения E2

Дата: 2026-11-12. Файл создан после E1 и до запуска E2; результаты E2 в нём не использованы.

## Вопрос

Важна ли конкретная структура рёбер, или GCN достаточно графа с теми же степенями
вершин и случайными соседями?

## Гипотеза

На CiteSeer доля рёбер внутри классов h_E = {base['h_edge']:.4f}, тогда как случайный
уровень h_0 = {base['h_random']:.4f}, а уровень с сохранением степеней
h_deg = {base['h_degree']:.4f}. Рёбра несут информацию о классах, поэтому
GCN на исходном графе G должен быть точнее GCN на нулевом графе G_null с теми же
степенями:

Δ_s = M_GCN(G, s) − M_GCN(G_null, s) > 0 для s = 1, 2, 3.

Ожидаемый порядок: положительный, несколько процентных пунктов; точная величина
не фиксируется, чтобы не подгонять порог под результат.

## Что зафиксировано

- Набор: {e1['gcn']['summary']['dataset']}; маски Planetoid (файл протокола курса отсутствует).
- Трансдуктивный режим; cal не используется; метки test не участвуют ни в каком выборе.
- GCN глубины 2, ширина 64, dropout 0.5, Adam, 200 эпох, выбор эпохи по val.
- Гиперпараметры GCN: lr = {gcn['lr']}, weight_decay = {gcn['weight_decay']}.
- Гиперпараметры перцептрона: lr = {mlp['lr']}, weight_decay = {mlp['weight_decay']}.
- seeds s = 1, 2, 3; seed задаёт инициализацию, dropout и нулевой граф G_null.
- Нулевой граф: Q = 10, double edge swap (5.11), степени сохраняются.

## Критерий

Сравнение считается установленным, если все три Δ_s одного знака и
|Δ̄| ≥ 2 s_Δ, где Δ̄ — среднее, s_Δ — выборочное стандартное отклонение разностей.
Иначе результат формулируется как «различие не установлено».

## Что опровергнет гипотезу

- Знаки Δ_s различаются или |Δ̄| < 2 s_Δ.
- h_E каждого нулевого графа отличается от h_deg более чем на 20 %: тогда
  перемешивание не выполнило свою роль, и сравнение недействительно.
- Степени G и G_null не совпадают.

## Ссылка на формулы

Δ_s и s_Δ — формула (5.13); h_E, h_0, h_deg — формулы (5.7)–(5.8); перемешивание —
(5.11); GCN — (5.4). Контекст E1: Gtop(GCN) = {e1['Gtop_gcn']:+.4f}, Gtop({e1['second']['model']}) = {e1['Gtop_second']:+.4f}.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Write Lab 5 hypothesis.md")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if HYPOTHESIS.exists() and not args.force:
        raise SystemExit(f"refusing to overwrite existing preregistration: {HYPOTHESIS}")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    HYPOTHESIS.write_text(build_text(), encoding="utf-8")
    print(f"written: {HYPOTHESIS}")


if __name__ == "__main__":
    main()
