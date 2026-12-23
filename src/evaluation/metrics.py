"""Metric suite for multiclass SER. Macro-F1 and balanced accuracy are the headline numbers.

Deliberately omitted: Hamming loss (equals 1 - accuracy for single-label multiclass, so it adds nothing).
ROC-AUC is one-vs-rest, macro-averaged over classes present in y_true (documented in README).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             log_loss, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
                             top_k_accuracy_score)


def expected_calibration_error(y_true, y_pred, proba, n_bins: int = 10) -> float:
    conf = proba.max(1)
    correct = (y_pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def multiclass_brier(y_true, proba, K: int) -> float:
    onehot = np.eye(K)[y_true]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, class_names: list[str], ece_bins: int = 10,
                    top_k: int = 2) -> dict:
    y_true = np.asarray(y_true)
    K = len(class_names)
    y_pred = proba.argmax(1)
    present = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.arange(K)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    m = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p[present])), "macro_recall": float(np.mean(r[present])),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-12, 1), labels=labels)),
        "brier": multiclass_brier(y_true, proba, K),
        "ece": expected_calibration_error(y_true, y_pred, proba, ece_bins),
        "mean_confidence": float(proba.max(1).mean()),
        "per_class": {class_names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                       "support": int(s[i])} for i in range(K)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    cm = np.asarray(m["confusion_matrix"])
    negatives = cm.sum() - cm.sum(1)
    fp = cm.sum(0) - np.diag(cm)
    m["macro_specificity"] = float(np.mean((negatives - fp) / np.maximum(negatives, 1)))
    m["uar"] = float(np.mean(r[np.unique(y_true)]))     # unweighted average recall, the usual SER headline
    m["pr_auc_macro"] = float(np.mean([average_precision_score(y_true == c, proba[:, c]) for c in np.unique(y_true)]))
    if K > top_k:
        m[f"top{top_k}_accuracy"] = float(top_k_accuracy_score(y_true, proba, k=top_k, labels=labels))
    in_true = np.unique(y_true)
    if len(in_true) >= 2:
        try:
            onehot = np.eye(K)[y_true][:, in_true]
            m["roc_auc_ovr_macro"] = float(roc_auc_score(onehot, proba[:, in_true], average="macro"))
        except ValueError:
            m["roc_auc_ovr_macro"] = None
    return m


def bootstrap_ci(y_true, proba, groups, n_boot: int = 1000, seed: int = 0) -> list[float]:
    """95% CI of macro-F1. Resamples whole speakers (utterances if there are fewer than 5 speakers)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred, groups = np.asarray(y_true), proba.argmax(1), np.asarray(groups)
    ids = np.unique(groups)
    if len(ids) < 5:
        ids = groups = np.arange(len(y_true))
    idx = [np.flatnonzero(groups == g) for g in ids]
    scores = []
    for _ in range(n_boot):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        scores.append(f1_score(y_true[s], y_pred[s], average="macro", zero_division=0))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def grouped_metrics(meta: pd.DataFrame, y_true: np.ndarray, proba: np.ndarray, class_names: list[str],
                    by: str) -> pd.DataFrame:
    rows = []
    for key, idx in meta.groupby(by).indices.items():
        mm = compute_metrics(y_true[idx], proba[idx], class_names)
        rows.append({by: key, "n": mm["n"], "accuracy": mm["accuracy"], "balanced_accuracy": mm["balanced_accuracy"],
                     "macro_f1": mm["macro_f1"]})
    return pd.DataFrame(rows).sort_values("macro_f1")
