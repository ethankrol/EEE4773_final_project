"""Shared evaluation helpers."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def summarize(labels, predictions):
    """Weighted F1 (graded metric), macro F1, accuracy and confusion matrix."""
    return {
        "weighted_f1": float(f1_score(labels, predictions, average="weighted")),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "accuracy": float(accuracy_score(labels, predictions)),
        "confusion_matrix": confusion_matrix(labels, predictions,
                                             labels=list(range(5))).tolist(),
    }


def fmt(m):
    return f"wF1={m['weighted_f1']:.4f} mF1={m['macro_f1']:.4f} acc={m['accuracy']:.4f}"
