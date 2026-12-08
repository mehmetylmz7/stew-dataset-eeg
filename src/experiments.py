"""Deney tanımları ve katılımcıdan bağımsız Train / Validation / Test protokolü.

Protokol (her model ve her deney için aynı):
  1. Hiperparametre + öznitelik kümesi ızgarası: her aday YALNIZCA train
     katılımcılarında eğitilir, YALNIZCA validation katılımcılarında puanlanır.
  2. En iyi aday validation balanced accuracy (eşitlikte macro F1) ile seçilir.
  3. Seçilen yapılandırma train + validation birleşiminde YENİDEN eğitilir
     (StandardScaler da bu birleşimde yeniden fit edilir).
  4. Nihai model, hiç dokunulmamış test katılımcılarında bir kez değerlendirilir.
     Test sonuçlarına göre hiçbir değişiklik yapılmaz.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd

from . import config
from .evaluation import aggregate_by_recording, compute_metrics, report_dict
from .feature_extraction import select_feature_set
from .models import MODEL_NAMES, build_model, decision_scores, param_grid
from .participant_split import ParticipantSplit, assert_window_level_isolation
from .ratings_loader import rating_to_class

logger = logging.getLogger(__name__)


@dataclass
class ExperimentSpec:
    key: str
    title_tr: str
    include: Callable[[pd.DataFrame], pd.Series]
    label: Callable[[pd.DataFrame], np.ndarray]
    class_names: list[str]
    description_tr: str = ""

    @property
    def labels(self) -> list[int]:
        return list(range(len(self.class_names)))


def experiment_specs() -> list[ExperimentSpec]:
    thr = config.HI_ONLY_BINARY_THRESHOLD
    return [
        ExperimentSpec(
            key="exp1_condition",
            title_tr="Deney 1 - Koşul sınıflandırması (lo=0 / hi=1)",
            include=lambda m: pd.Series(True, index=m.index),
            label=lambda m: m["condition_label"].to_numpy(),
            class_names=["lo", "hi"],
            description_tr="Etiket dosya adından (subXX_lo / subXX_hi) alınır."),
        ExperimentSpec(
            key="exp2a_rating_3class",
            title_tr="Deney 2a - Öznel puan sınıflandırması (3 sınıf: düşük 1-3 / orta 4-6 / yüksek 7-9)",
            include=lambda m: m["rating"].notna(),
            label=lambda m: m["rating"].astype(int).map(rating_to_class).to_numpy(),
            class_names=["dusuk(1-3)", "orta(4-6)", "yuksek(7-9)"],
            description_tr="Her kayda, o kaydın koşuluna ait öznel puan atanır "
                           "(lo kaydı -> puan_lo, hi kaydı -> puan_hi)."),
        ExperimentSpec(
            key="exp2b_rating_hi_binary",
            title_tr=f"Deney 2b - Yalnızca SIMKAP (hi) kayıtlarında öznel puan (<= {thr-1} / >= {thr})",
            include=lambda m: m["rating"].notna() & (m["condition"] == "hi"),
            label=lambda m: (m["rating"].astype(int) >= thr).astype(int).to_numpy(),
            class_names=[f"puan<={thr-1}", f"puan>={thr}"],
            description_tr="Koşul sabit tutularak (yalnızca hi kayıtları) öznel puan "
                           "düzeyinin EEG'den ayırt edilip edilemediği incelenir."),
    ]


@dataclass
class ExperimentResult:
    spec_key: str
    selection_table: pd.DataFrame
    summary_rows: list[dict] = field(default_factory=list)
    predictions: dict = field(default_factory=dict)
    reports: dict = field(default_factory=dict)
    audit: dict = field(default_factory=dict)
    distribution: pd.DataFrame | None = None
    error: str | None = None


def _participant_distribution(meta: pd.DataFrame, y: np.ndarray, spec: ExperimentSpec
                              ) -> pd.DataFrame:
    df = meta[["subject_id", "split", "recording_id"]].copy()
    df["y"] = y
    rows = []
    for split_name in ("train", "validation", "test"):
        d = df[df["split"] == split_name]
        row = {"split": split_name, "n_participants": d["subject_id"].nunique(),
               "n_recordings": d["recording_id"].nunique(), "n_windows": len(d)}
        for lab, name in zip(spec.labels, spec.class_names):
            row[f"recordings_{name}"] = d.loc[d["y"] == lab, "recording_id"].nunique()
            row[f"windows_{name}"] = int((d["y"] == lab).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _evaluate(model, X, y, rec_ids, labels):
    scores = decision_scores(model, X)
    y_pred = model.predict(X)
    win = compute_metrics(y, y_pred, scores, labels)
    _, y_rec, y_rec_pred, s_rec = aggregate_by_recording(rec_ids, y, scores, labels)
    rec = compute_metrics(y_rec, y_rec_pred, s_rec, labels)
    return win, rec, y_pred, scores


def run_experiment(spec: ExperimentSpec, X_full: np.ndarray, meta: pd.DataFrame,
                   split: ParticipantSplit, models_dir: Path = config.MODELS_DIR
                   ) -> ExperimentResult:
    mask = spec.include(meta).to_numpy(dtype=bool)
    meta_e = meta.loc[mask].reset_index(drop=True)
    X_e = X_full[mask]
    y = spec.label(meta_e)
    labels = spec.labels

    idx = {s: np.where(meta_e["split"].to_numpy() == s)[0]
           for s in ("train", "validation", "test")}
    subj = meta_e["subject_id"].to_numpy()
    # ---- leakage checks on window level ----
    assert_window_level_isolation({s: subj[i] for s, i in idx.items()})
    assert set(np.unique(subj[idx["train"]])) <= set(split.train)
    assert set(np.unique(subj[idx["validation"]])) <= set(split.validation)
    assert set(np.unique(subj[idx["test"]])) <= set(split.test)
    for s in ("train", "validation"):
        missing = set(labels) - set(np.unique(y[idx[s]]))
        if missing:
            raise ValueError(f"{spec.key}: {s} kümesinde eksik sınıf(lar) {missing}")

    distribution = _participant_distribution(meta_e, y, spec)
    rec_ids = meta_e["recording_id"].to_numpy()
    tr, va, te = idx["train"], idx["validation"], idx["test"]
    trva = np.concatenate([tr, va])

    sel_rows, summary_rows, preds, reports = [], [], {}, {}
    audit = {
        "experiment": spec.key,
        "train_subjects_used_for_fitting_during_search": sorted(map(int, np.unique(subj[tr]))),
        "validation_subjects_used_for_selection": sorted(map(int, np.unique(subj[va]))),
        "subjects_used_for_final_fit": sorted(map(int, np.unique(subj[trva]))),
        "test_subjects_evaluated_once": sorted(map(int, np.unique(subj[te]))),
        "test_used_in_search_or_selection": False,
        "models": {},
    }
    assert not set(audit["subjects_used_for_final_fit"]) & set(audit["test_subjects_evaluated_once"])

    for model_name in MODEL_NAMES:
        t0 = time.time()
        cand = []
        # ---- 1) search: fit on TRAIN, score on VALIDATION ----
        for fs in config.FEATURE_SETS:
            Xfs = select_feature_set(X_e, fs)
            for params in param_grid(model_name):
                model = build_model(model_name, params).fit(Xfs[tr], y[tr])
                tr_m = compute_metrics(y[tr], model.predict(Xfs[tr]), None, labels)
                va_win, va_rec, _, _ = _evaluate(model, Xfs[va], y[va], rec_ids[va], labels)
                row = {"model": model_name, "feature_set": fs,
                       "params": json.dumps(params),
                       "train_balanced_accuracy": tr_m["balanced_accuracy"],
                       "val_accuracy": va_win["accuracy"],
                       "val_balanced_accuracy": va_win["balanced_accuracy"],
                       "val_f1_macro": va_win["f1_macro"],
                       "val_roc_auc": va_win["roc_auc"],
                       "val_recording_balanced_accuracy": va_rec["balanced_accuracy"]}
                sel_rows.append(row)
                cand.append((row, params, fs))
        # ---- 2) selection on VALIDATION only (stable order => deterministic) ----
        best_row, best_params, best_fs = max(
            cand, key=lambda c: (round(c[0]["val_balanced_accuracy"], 10),
                                 round(c[0]["val_f1_macro"], 10)))
        Xfs = select_feature_set(X_e, best_fs)
        # validation metrics of the selected config (trained on train only)
        model_tr = build_model(model_name, best_params).fit(Xfs[tr], y[tr])
        tr_win = compute_metrics(y[tr], model_tr.predict(Xfs[tr]),
                                 decision_scores(model_tr, Xfs[tr]), labels)
        va_win, va_rec, va_pred, va_scores = _evaluate(model_tr, Xfs[va], y[va], rec_ids[va], labels)
        # ---- 3) refit on TRAIN + VALIDATION ----
        final = build_model(model_name, best_params).fit(Xfs[trva], y[trva])
        trva_win = compute_metrics(y[trva], final.predict(Xfs[trva]), None, labels)
        # ---- 4) single evaluation on TEST ----
        te_win, te_rec, te_pred, te_scores = _evaluate(final, Xfs[te], y[te], rec_ids[te], labels)

        joblib.dump({"model": final, "params": best_params, "feature_set": best_fs,
                     "class_names": spec.class_names, "trained_on_subjects":
                     audit["subjects_used_for_final_fit"]},
                    models_dir / f"{spec.key}_{model_name}_final.joblib")
        base = {"experiment": spec.key, "model": model_name, "feature_set": best_fs,
                "params": json.dumps(best_params)}
        for stage, level, met in (("train(fit=train)", "window", tr_win),
                                  ("validation(fit=train)", "window", va_win),
                                  ("validation(fit=train)", "recording", va_rec),
                                  ("train+validation(fit=train+val)", "window", trva_win),
                                  ("test(fit=train+val)", "window", te_win),
                                  ("test(fit=train+val)", "recording", te_rec)):
            summary_rows.append({**base, "stage": stage, "level": level,
                                 **{k: v for k, v in met.items() if k != "confusion_matrix"},
                                 "confusion_matrix": json.dumps(met["confusion_matrix"])})
        preds[model_name] = {
            "val": {"y": y[va], "pred": va_pred, "scores": va_scores},
            "test": {"y": y[te], "pred": te_pred, "scores": te_scores,
                     "subject_id": subj[te], "recording_id": rec_ids[te]},
        }
        reports[model_name] = {
            "validation": report_dict(y[va], va_pred, labels, spec.class_names),
            "test": report_dict(y[te], te_pred, labels, spec.class_names),
        }
        audit["models"][model_name] = {
            "selected_feature_set": best_fs, "selected_params": best_params,
            "n_candidates_evaluated_on_validation": len(cand),
            "n_train_windows": int(len(tr)), "n_validation_windows": int(len(va)),
            "n_final_fit_windows": int(len(trva)), "n_test_windows": int(len(te)),
            "runtime_seconds": round(time.time() - t0, 1),
        }
        logger.info("%s | %s seçildi: %s %s | val BA=%.3f | test BA=%.3f", spec.key, model_name,
                    best_fs, best_params, va_win["balanced_accuracy"], te_win["balanced_accuracy"])

    return ExperimentResult(spec.key, pd.DataFrame(sel_rows), summary_rows, preds,
                            reports, audit, distribution)
