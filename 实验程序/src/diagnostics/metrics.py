# -*- coding: utf-8 -*-
"""Classification metrics used by Lab 9 (macro-F1, confusion matrix, AUROC)."""
from __future__ import annotations

import numpy as np


def accuracy(prediction, labels) -> float:
    prediction = np.asarray(prediction, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    if prediction.shape != labels.shape:
        raise ValueError("prediction and labels must have the same shape")
    return float((prediction == labels).mean()) if labels.size else 0.0


def confusion_matrix(prediction, labels, num_classes: int | None = None) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    if prediction.shape != labels.shape:
        raise ValueError("prediction and labels must have the same shape")
    if num_classes is None:
        num_classes = int(max(prediction.max(initial=0), labels.max(initial=0))) + 1
    matrix = np.zeros((int(num_classes), int(num_classes)), dtype=np.int64)
    for label, predicted in zip(labels, prediction):
        matrix[int(label), int(predicted)] += 1
    return matrix


def per_class_f1(prediction, labels, num_classes: int | None = None) -> np.ndarray:
    matrix = confusion_matrix(prediction, labels, num_classes=num_classes)
    scores = []
    for index in range(matrix.shape[0]):
        tp = float(matrix[index, index])
        fp = float(matrix[:, index].sum() - tp)
        fn = float(matrix[index, :].sum() - tp)
        denominator = 2.0 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2.0 * tp / denominator)
    return np.asarray(scores, dtype=np.float64)


def macro_f1(prediction, labels, num_classes: int | None = None) -> float:
    scores = per_class_f1(prediction, labels, num_classes=num_classes)
    return float(scores.mean()) if scores.size else 0.0


def majority_class_macro_f1(labels, num_classes: int | None = None) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.size == 0:
        raise ValueError("labels must not be empty")
    if num_classes is None:
        num_classes = int(labels.max()) + 1
    values, counts = np.unique(labels, return_counts=True)
    majority = int(values[int(np.argmax(counts))])
    prediction = np.full_like(labels, majority)
    return {
        "majority_class": majority,
        "prediction": prediction,
        "macro_f1": macro_f1(prediction, labels, num_classes=num_classes),
        "accuracy": accuracy(prediction, labels),
    }


def auroc(scores, labels) -> float:
    """Rank-based AUROC with average ranks for ties; 0.5 is chance."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")
    positives = labels == 1
    n_pos = int(positives.sum())
    n_neg = int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both positive and negative examples")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    rank_sum = float(ranks[positives].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def risk_coverage(prediction, labels, confidence) -> dict:
    """Risk-coverage curve by descending confidence; risk = 1 - accuracy."""
    prediction = np.asarray(prediction, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    confidence = np.asarray(confidence, dtype=np.float64)
    order = np.argsort(-confidence, kind="mergesort")
    correct = (prediction[order] == labels[order]).astype(np.float64)
    coverage = np.arange(1, labels.size + 1) / max(1, labels.size)
    cumulative_accuracy = np.cumsum(correct) / np.arange(1, labels.size + 1)
    return {
        "coverage": coverage.tolist(),
        "risk": (1.0 - cumulative_accuracy).tolist(),
        "aurc": float(np.trapz(1.0 - cumulative_accuracy, coverage)) if labels.size > 1 else None,
    }
