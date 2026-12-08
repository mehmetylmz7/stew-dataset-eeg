"""Değerlendirme metrikleri (pencere ve kayıt düzeyinde)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)


def scores_to_proba_like(scores: np.ndarray) -> np.ndarray:
    """Softmax-normalise multiclass decision scores (for multiclass ROC-AUC)."""
    return softmax(scores, axis=1)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None,
                    labels: list[int]) -> dict:
    """Accuracy, balanced accuracy, macro precision/recall/F1, ROC-AUC, per-class recall."""
    m = {
        "n_samples": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=labels, average="macro",
                                           zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=labels, average="macro",
                                     zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
    }
    per_class_recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for lab, r in zip(labels, per_class_recall):
        m[f"recall_class_{lab}"] = float(r)
    present = [l for l in labels if l in set(np.unique(y_true))]
    m["recall_std_across_classes"] = float(np.std(
        [r for l, r in zip(labels, per_class_recall) if l in present]))
    m["roc_auc"] = float("nan")
    m["roc_auc_note"] = ""
    if scores is not None:
        try:
            if len(labels) == 2:
                m["roc_auc"] = roc_auc_score(y_true, scores)
            else:
                if len(present) < len(labels):
                    raise ValueError(f"y_true içinde yalnızca {present} sınıfları var")
                m["roc_auc"] = roc_auc_score(y_true, scores_to_proba_like(scores),
                                             multi_class="ovr", average="macro", labels=labels)
        except ValueError as exc:
            m["roc_auc_note"] = f"ROC-AUC hesaplanamadı: {exc}"
    m["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}


def report_dict(y_true, y_pred, labels, target_names) -> dict:
    return classification_report(y_true, y_pred, labels=labels, target_names=target_names,
                                 output_dict=True, zero_division=0)


def aggregate_by_recording(recording_ids: np.ndarray, y_true: np.ndarray,
                           scores: np.ndarray, labels: list[int]):
    """Average window scores within each recording -> recording-level predictions."""
    df = pd.DataFrame({"rec": recording_ids, "y": y_true})
    s = scores if scores.ndim == 2 else scores[:, None]
    cols = [f"s{i}" for i in range(s.shape[1])]
    df[cols] = s
    g = df.groupby("rec", sort=True)
    y_rec = g["y"].first().to_numpy()
    if g["y"].nunique().max() != 1:
        raise ValueError("Bir kayıt içinde birden fazla etiket var")
    s_rec = g[cols].mean().to_numpy()
    if s_rec.shape[1] == 1:
        s_rec = s_rec[:, 0]
        y_pred = np.where(s_rec > 0, labels[1], labels[0])
    else:
        y_pred = np.asarray(labels)[np.argmax(s_rec, axis=1)]
    return g.size().index.to_numpy(), y_rec, y_pred, s_rec
