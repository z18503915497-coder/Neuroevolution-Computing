# -*- coding: utf-8 -*-
"""Assemble Lab 8 reliability profiles from saved logits."""
from __future__ import annotations

import torch

from ..reliability.metrics import classification_metrics, confidence_histogram
from ..reliability.ood import detection_metrics, score_histogram
from ..reliability.selective import aurc, oracle_aurc, risk_at_coverage, risk_coverage
from ..reliability.uncertainty import MEASURES


def _tensor(logits) -> torch.Tensor:
    return logits if isinstance(logits, torch.Tensor) else torch.as_tensor(logits, dtype=torch.float32)


def clean_section(logits, labels, *, M: int = 15, scheme: str = "equal_width") -> dict:
    logits = _tensor(logits)
    labels = torch.as_tensor(labels, dtype=torch.long)
    metrics = classification_metrics(logits, labels, M=M, scheme=scheme)
    metrics["confidence_histogram"] = confidence_histogram(logits, bins=M)
    return metrics


def selective_section(logits, labels) -> dict:
    logits = _tensor(logits)
    labels = torch.as_tensor(labels, dtype=torch.long)
    correct = logits.argmax(dim=1) == labels
    result = {}
    for name, measure in MEASURES.items():
        values = measure(logits)
        curve = risk_coverage(values, correct)
        count = len(curve["coverages"])
        sample = torch.linspace(0, count - 1, min(101, count)).long().tolist()
        result[name] = {
            "aurc": aurc(values, correct),
            "oracle_aurc": oracle_aurc(correct),
            "error_rate": float((~correct).to(torch.float64).mean()),
            "risk_at_coverage": {
                f"{coverage:g}": risk_at_coverage(values, correct, coverage)
                for coverage in (0.0, 0.5, 0.8, 0.9, 0.95, 1.0)
            },
            "curve": {
                "coverages": [curve["coverages"][index] for index in sample],
                "risks": [curve["risks"][index] for index in sample],
            },
        }
    return result


def corruption_section(records: dict, *, M: int = 15, scheme: str = "equal_width",
                       temperature: float = 1.0) -> dict:
    """records: {severity: {'logits': ..., 'labels': ...}} for one corruption."""
    output = {}
    for severity in sorted(records, key=int):
        entry = records[severity]
        logits = _tensor(entry["logits"]) / float(temperature)
        labels = torch.as_tensor(entry["labels"], dtype=torch.long)
        metrics = classification_metrics(logits, labels, M=M, scheme=scheme)
        output[str(severity)] = metrics
    return output


def ood_section(id_logits, ood_logits, *, temperature: float = 1.0) -> dict:
    id_logits = _tensor(id_logits) / float(temperature)
    ood_logits = _tensor(ood_logits) / float(temperature)
    result = {}
    for name, measure in MEASURES.items():
        id_scores = measure(id_logits)
        ood_scores = measure(ood_logits)
        scores = torch.cat([id_scores, ood_scores])
        flags = torch.cat([torch.zeros(id_scores.numel()), torch.ones(ood_scores.numel())])
        entry = detection_metrics(scores, flags)
        entry["score_histogram"] = score_histogram(id_scores, ood_scores)
        result[name] = entry
    return result


def undefined_entries(clean_count: int, ood_available: dict[str, bool]) -> list[dict]:
    entries = []
    clean_metrics = ("accuracy", "ece", "nll", "brier")
    for name, available in ood_available.items():
        if not available:
            for metric in ("auroc", "aupr", "fpr_at_95"):
                entries.append({
                    "metric": metric,
                    "data": name,
                    "reason": "OOD data not available (download not approved)",
                })
            continue
        for metric in clean_metrics:
            entries.append({
                "metric": metric,
                "data": name,
                "reason": "no true class for OOD objects",
            })
        entries.append({
            "metric": "selective risk",
            "data": name,
            "reason": "no true class for OOD objects",
        })
    return entries


def build_reliability_profile(*, model: dict, clean_val: dict, clean_test: dict,
                              corruption_t1: dict, corruption_tstar: dict,
                              adversarial_t1: dict | None = None,
                              adversarial_tstar: dict | None = None,
                              ood: dict[str, dict] | None = None,
                              temperature: float = 1.0,
                              ece_M: int = 15, ece_scheme: str = "equal_width") -> dict:
    """Compose one reliability.json for one checkpoint."""
    ood = ood or {}
    profile = {
        "model": model,
        "protocol": {
            "ece_M": int(ece_M),
            "ece_scheme": ece_scheme,
            "temperature": float(temperature),
            "temperature_fitted_on": "val",
            "data_role": {
                "val": "temperature fitting only",
                "test": "final metrics only",
                "cal": "not used (conformal prediction is optional and not implemented)",
            },
        },
        "clean": {
            "val_t1": clean_section(clean_val["logits"], clean_val["labels"], M=ece_M, scheme=ece_scheme),
            "test_t1": clean_section(clean_test["logits"], clean_test["labels"], M=ece_M, scheme=ece_scheme),
            "test_tstar": clean_section(
                torch.as_tensor(clean_test["logits"]) / float(temperature),
                clean_test["labels"], M=ece_M, scheme=ece_scheme,
            ),
        },
        "corruption": {
            "t1": corruption_section(corruption_t1, M=ece_M, scheme=ece_scheme, temperature=1.0),
            "tstar": corruption_section(corruption_tstar, M=ece_M, scheme=ece_scheme,
                                        temperature=temperature),
        },
        "selective": {
            "test_t1": selective_section(clean_test["logits"], clean_test["labels"]),
            "test_tstar": selective_section(
                torch.as_tensor(clean_test["logits"]) / float(temperature), clean_test["labels"]
            ),
        },
        "ood": {},
        "undefined": [],
    }
    if adversarial_t1 is not None:
        profile["adversarial"] = {
            "t1": {
                name: {key: clean_section(entry["logits"], entry["labels"], M=ece_M, scheme=ece_scheme)
                       for key, entry in attacks.items()}
                for name, attacks in adversarial_t1.items()
            },
        }
    if adversarial_tstar is not None:
        profile.setdefault("adversarial", {})["tstar"] = {
            name: {
                key: clean_section(
                    torch.as_tensor(entry["logits"]) / float(temperature),
                    entry["labels"], M=ece_M, scheme=ece_scheme,
                )
                for key, entry in attacks.items()
            }
            for name, attacks in adversarial_tstar.items()
        }
    ood_available = {}
    for name, entry in ood.items():
        available = bool(entry.get("available", entry.get("logits") is not None))
        ood_available[name] = available
        if not available:
            profile["ood"][name] = {"available": False}
            continue
        profile["ood"][name] = {
            "available": True,
            "t1": ood_section(clean_test["logits"], entry["logits"], temperature=1.0),
            "tstar": ood_section(clean_test["logits"], entry["logits"], temperature=temperature),
        }
    profile["undefined"] = undefined_entries(int(clean_test["labels"].__len__()), ood_available)
    return profile
