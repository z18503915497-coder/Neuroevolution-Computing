# -*- coding: utf-8 -*-
"""Answer Lab 8 counterfactual questions from saved artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .lab8_common import (
    load_cifar10_roles,
    load_lab8_config,
    load_lab2_model,
    load_logits,
)
from .reliability.metrics import classification_metrics, ece
from .reliability.uncertainty import msp_uncertainty
from .utils import resolve_project_path, save_json

ANALYSIS = resolve_project_path("实验结果/实验8/分析")
RUNS = resolve_project_path("实验结果/实验8/runs")


def _load(name: str) -> dict:
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


def _run_dir(run_id: str) -> Path:
    return RUNS / run_id


def _q1(e1: dict) -> dict:
    rows = []
    for row in e1["rows"]:
        t1, tstar = row["test_t1"], row["test_tstar"]
        rows.append({
            "label": row["label"],
            "delta_ece": tstar["ece"]["value"] - t1["ece"]["value"],
            "delta_nll": tstar["nll"] - t1["nll"],
            "delta_brier": tstar["brier"] - t1["brier"],
            "val_delta_nll": row["val_nll_tstar"] - row["val_nll_t1"],
        })
    found = [
        row for row in rows
        if row["delta_ece"] < 0 and (row["delta_nll"] > 0 or row["delta_brier"] > 0)
    ]
    if found:
        text = (
            "Да. " + "; ".join(
                f"{row['label']}: ΔECE={row['delta_ece']:+.5f}, "
                f"ΔNLL={row['delta_nll']:+.5f}, ΔBrier={row['delta_brier']:+.5f}"
                for row in found
            ) + ". NLL на val вырасти не может: T* минимизирует NLL на val, "
            "и T = 1 входит в область поиска, поэтому NLL(T*) ≤ NLL(1) на val. "
            "На test такого ограничения нет."
        )
    else:
        text = (
            "В E1 такого случая нет: у CNN температура снизила и ECE, и NLL/Brier; "
            "у ViT ECE и NLL выросли одновременно. NLL на val вырасти не может: "
            "T* минимизирует NLL на val, и T = 1 входит в область поиска. "
            "На test ECE и NLL могут двигаться в разные стороны, потому что T* "
            "оптимальна для val, а не для test."
        )
    return {"text": text, "values": rows, "run_id": e1["run_id"]}


def _q2(e2: dict) -> dict:
    rows = []
    for row in e2["rows"]:
        b = row["conditions"]["5"]
        clean = row["conditions"]["0"]
        rows.append({
            "label": row["label"],
            "T_star": row["temperature_clean"]["temperature"],
            "T5": row["temperature_corrupted_B"]["temperature"],
            "B_ece_t1": b["t1"]["ece"]["value"],
            "B_ece_tstar": b["tstar"]["ece"]["value"],
            "B_ece_t5": row["test_B_t5"]["ece"]["value"],
            "B_nll_tstar": b["tstar"]["nll"],
            "B_nll_t5": row["test_B_t5"]["nll"],
            "clean_ece_tstar": clean["tstar"]["ece"]["value"],
            "clean_ece_t5": row["test_clean_with_t5"]["ece"]["value"],
            "clean_nll_tstar": clean["tstar"]["nll"],
            "clean_nll_t5": row["test_clean_with_t5"]["nll"],
        })
    text = (
        "T5 подобрана на val с искажением силы 5 и много больше T* "
        f"(для CNN seeds 1–3: {', '.join(f'{row['T5']:.2f}' for row in rows)}). "
        "Большое T5 отражает сильную переуверенность модели на искажённой val: "
        "NLL на val минимизируется при сильном уменьшении уверенности. "
        "На искажённом test она дополнительно снижает ECE по сравнению с T* "
        f"(ECE: {', '.join(f'{row['B_ece_tstar']:.4f}→{row['B_ece_t5']:.4f}' for row in rows)}), "
        "но на чистом test делает модель слишком неуверенной и увеличивает ECE "
        f"({', '.join(f'{row['clean_ece_tstar']:.4f}→{row['clean_ece_t5']:.4f}' for row in rows)}). "
        "Выигрыш на сдвиге оплачивается потерей на чистых данных."
    )
    return {"text": text, "values": rows, "run_id": e2["run_id"]}


def _q3(e3: dict) -> dict:
    config = load_lab8_config("configs/lab8_e3.yaml")
    train_full, test_full, manifest = load_cifar10_roles(config)
    subset = list(e3["subset"]["indices"])
    label = e3["rows"][0]["label"]
    model, meta, _ = load_lab2_model(e3["rows"][0]["run_id"])
    generator = torch.Generator().manual_seed(20261113)
    correct = 0
    total = 0
    for start in range(0, len(subset), 128):
        batch_indices = subset[start:start + 128]
        batch = [test_full[index] for index in batch_indices]
        images = torch.stack([item[0] for item in batch])
        labels = torch.tensor([item[1] for item in batch])
        sign = torch.sign(torch.randn(images.shape, generator=generator))
        adversarial = torch.clamp(images + (8.0 / 255.0) * sign, 0.0, 1.0)
        with torch.no_grad():
            logits = model(adversarial)
        correct += int((logits.argmax(1) == labels).sum())
        total += labels.numel()
    accuracy = correct / total
    clean = e3["rows"][0]["clean"]["accuracy"]
    fgsm = e3["rows"][0]["fgsm"]["8"]["accuracy"]
    text = (
        f"Случайное возмущение той же нормы (ε=8/255, δ=ε·sign(u), u~N(0,I)) "
        f"на той же подвыборке даёт точность {accuracy:.4f} у {label}, тогда как "
        f"чистая точность {clean:.4f}, а FGSM — {fgsm:.4f}. Направление, "
        "согласованное с градиентом, важнее величины: случайный знак почти не "
        "уменьшает точность."
    )
    return {"text": text, "values": {"accuracy_random_sign": accuracy, "clean": clean,
                                     "fgsm_eps8": fgsm, "label": label}, "run_id": e3["run_id"]}


def _q4(e1: dict, e3: dict) -> dict:
    rows = []
    for e3_row in e3["rows"]:
        label = e3_row["label"]
        e1_row = next(row for row in e1["rows"] if row["label"] == label)
        temperature = e1_row["temperature"]["temperature"]
        payload = load_logits(_run_dir(e3["run_id"]) / "logits" / f"{label}_fgsm_8.npz")
        logits = torch.tensor(payload["logits"])
        labels = torch.tensor(payload["labels"])
        t1 = classification_metrics(logits, labels, M=15, scheme="equal_width")
        tstar = classification_metrics(logits / temperature, labels, M=15, scheme="equal_width")
        rows.append({
            "label": label, "T_star": temperature,
            "accuracy": t1["accuracy"],
            "confidence_t1": t1["mean_confidence"],
            "confidence_tstar": tstar["mean_confidence"],
            "ece_t1": t1["ece"]["value"],
            "ece_tstar": tstar["ece"]["value"],
        })
    text = (
        "Температура меняет уверенность, но не предсказанный класс, поэтому "
        "уверенные ошибки не исчезают. "
        + "; ".join(
            f"{row['label']}: accuracy={row['accuracy']:.4f}, "
            f"conf {row['confidence_t1']:.4f}→{row['confidence_tstar']:.4f}, "
            f"ECE {row['ece_t1']:.4f}→{row['ece_tstar']:.4f}"
            for row in rows
        )
        + ". Исправление возможно только в смысле калибровки уверенности, не в смысле "
        "правильности ответа."
    )
    return {"text": text, "values": rows, "run_id": e3["run_id"]}


def _q5(e1: dict, profiles: dict) -> dict:
    rows = []
    for label, profile in profiles.items():
        t1 = profile["selective"]["test_t1"]["umsp"]
        tstar = profile["selective"]["test_tstar"]["umsp"]
        ood = profile["ood"]["svhn"]
        rows.append({
            "label": label,
            "aurc_t1": t1["aurc"],
            "aurc_tstar": tstar["aurc"],
            "delta_aurc": tstar["aurc"] - t1["aurc"],
            "auroc_t1": ood["t1"]["umsp"]["auroc"],
            "auroc_tstar": ood["tstar"]["umsp"]["auroc"],
            "delta_auroc": ood["tstar"]["umsp"]["auroc"] - ood["t1"]["umsp"]["auroc"],
        })
    text = (
        "В наших данных AURC меры UMSP практически не изменился: температура "
        "меняет уверенность, но порядок объектов почти сохраняется. "
        + "; ".join(
            f"{row['label']}: AURC {row['aurc_t1']:.5f}→{row['aurc_tstar']:.5f}"
            for row in rows
        )
        + ". AUROC UMSP на SVHN изменился слабо: "
        + "; ".join(
            f"{row['label']} {row['auroc_t1']:.4f}→{row['auroc_tstar']:.4f} "
            f"(Δ={row['delta_auroc']:+.4f})"
            for row in rows
        )
        + ". Значит, температура может слегка изменить AUROC: это не фиксированное "
        "строго возрастающее преобразование одной и той же оценки, а преобразование, "
        "зависящее от объекта, поэтому порядок ID и OOD-объектов может немного "
        "перестроиться. Эффект мал по сравнению с разрывом между моделями."
    )
    ood_run_ids = sorted({profile["ood_run_id"] for profile in profiles.values()
                          if profile.get("ood_run_id")})
    return {"text": text, "values": rows,
            "run_ids": ood_run_ids + [e1["run_id"]]}


def main() -> None:
    e1 = _load("E1_summary.json")
    e2 = _load("E2_summary.json")
    e3 = _load("E3_summary.json")
    profiles = {}
    for path in sorted(ANALYSIS.glob("reliability_*.json")):
        profiles[path.stem.replace("reliability_", "")] = json.loads(path.read_text(encoding="utf-8"))
    answers = {
        "Q1": _q1(e1),
        "Q2": _q2(e2),
        "Q3": _q3(e3),
        "Q4": _q4(e1, e3),
        "Q5": _q5(e1, profiles),
    }
    save_json(ANALYSIS / "Q1_Q5_answers.json", answers)
    print(json.dumps(answers, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
