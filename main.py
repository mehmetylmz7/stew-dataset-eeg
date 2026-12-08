"""STEW EEG bilişsel iş yükü sınıflandırması - uçtan uca pipeline.

Kullanım:  python main.py
"""
from __future__ import annotations

import json
import logging
import sys
import time

import numpy as np
import pandas as pd

from src import config
from src.data_loader import discover_recordings
from src.dataset_builder import build_window_dataset
from src.experiments import experiment_specs, run_experiment
from src.feature_extraction import feature_names
from src.inspection import inspect_dataset, write_inspection_report
from src.participant_split import (assert_no_leakage, save_split,
                                   stratified_participant_split)
from src.ratings_loader import load_ratings, ratings_lookup
from src import reporting, visualization as viz


def setup_logging():
    for d in config.ALL_RESULT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(config.LOGS_DIR / "pipeline.log", mode="w", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)])
    return logging.getLogger("main")


def subject_stratum(sid: int, ratings_df: pd.DataFrame) -> str:
    row = ratings_df[ratings_df["subject_id"] == sid]
    if row.empty:
        return "rating_missing"
    r = int(row["rating_hi"].iloc[0])
    return "hi_rating_high(7-9)" if r >= 7 else "hi_rating_moderate(4-6)"


def main() -> int:
    log = setup_logging()
    t0 = time.time()

    # ---------------- PHASE 1: inspection ----------------
    log.info("FAZ 1: Veri seti incelemesi")
    info = inspect_dataset()
    write_inspection_report(info)
    viz.plot_mean_psd(np.array(info["_mean_psd_freqs"]), np.array(info["_mean_psd"]),
                      config.FIGURES_DIR / "dataset_mean_psd.png")
    if info["n_channels"] != config.EXPECTED_N_CHANNELS:
        raise RuntimeError(f"Kanal sayısı beklenenden farklı: {info['n_channels']}")

    recordings = discover_recordings()
    ratings_df, _ = load_ratings()
    ratings_map = ratings_lookup(ratings_df)
    viz.plot_rating_distribution(ratings_df, config.FIGURES_DIR / "rating_distribution.png")
    valid_recs = [r for r in recordings if r.recording_id not in info["invalid_recordings"]]
    subjects = sorted({r.subject_id for r in valid_recs})

    # ---------------- PHASE 2: participant split ----------------
    log.info("FAZ 2: Katılımcı düzeyinde ayrım (seed=%d)", config.RANDOM_SEED)
    strata = {s: subject_stratum(s, ratings_df) for s in subjects}
    split = stratified_participant_split(subjects, strata)
    assert_no_leakage(split, subjects, valid_recs)
    save_split(split, extra={
        "stratification_variable": "katılımcının SIMKAP (hi) puan grubu: 7-9 / 4-6 / puan yok",
        "target_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "leakage_checks_passed": True})
    for name in ("train", "validation", "test"):
        ids = getattr(split, name)
        log.info("%-10s n=%2d : %s", name, len(ids), ids)
    balance = reporting.participant_balance_table(split, ratings_df)
    balance.to_csv(config.TABLES_DIR / "participant_split_balance.csv", index=False)
    viz.plot_split(split, config.FIGURES_DIR / "participant_split.png")
    reporting.write_split_report(split, balance)

    # ---------------- PHASE 3-4: preprocessing + features ----------------
    log.info("FAZ 3-4: Ön işleme (filtre=%s) ve öznitelik çıkarımı", info["filter_decision"])
    X, meta, prep_log, invalid = build_window_dataset(valid_recs, split, ratings_map,
                                                      apply_filter=info["filter_decision"])
    names = feature_names(feature_set="full")
    assert X.shape[1] == len(names)
    np.savez_compressed(config.FEATURES_DIR / "features_full.npz", X=X,
                        feature_names=np.array(names))
    pd.DataFrame(X, columns=names).assign(**{c: meta[c] for c in meta.columns}).to_csv(
        config.FEATURES_DIR / "features_with_metadata.csv", index=False)
    meta.to_csv(config.FEATURES_DIR / "window_metadata.csv", index=False)
    (config.FEATURES_DIR / "feature_names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    prep_log.to_csv(config.TABLES_DIR / "preprocessing_windows_per_recording.csv", index=False)
    art = meta.groupby(["split", "condition"]).agg(
        n_windows=("window_index", "size"),
        n_windows_max_abs_gt_200=("max_abs_amplitude", lambda v: int((v > 200).sum())),
        median_max_abs=("max_abs_amplitude", "median")).reset_index()
    art.to_csv(config.TABLES_DIR / "window_artifact_summary.csv", index=False)
    log.info("Pencereler: %d | atılan örnek toplamı: %d (%d kayıt)", len(meta),
             prep_log["n_discarded_samples"].sum(), len(prep_log))
    viz.plot_train_bandpower_by_condition(X, meta, config.FIGURES_DIR / "train_bandpower_by_condition.png")

    # ---------------- PHASE 5-9: experiments ----------------
    all_summary, results = [], {}
    for spec in experiment_specs():
        log.info("=== %s ===", spec.title_tr)
        try:
            res = run_experiment(spec, X, meta, split)
        except Exception as exc:  # report real errors, never fabricate metrics
            log.exception("Deney başarısız: %s", spec.key)
            results[spec.key] = {"spec": spec, "error": repr(exc)}
            continue
        results[spec.key] = {"spec": spec, "result": res}
        all_summary += res.summary_rows
        res.selection_table.to_csv(config.TABLES_DIR / f"{spec.key}_validation_search.csv", index=False)
        res.distribution.to_csv(config.TABLES_DIR / f"{spec.key}_class_distribution.csv", index=False)
        with open(config.REPORTS_DIR / f"{spec.key}_leakage_audit.json", "w", encoding="utf-8") as fh:
            json.dump(res.audit, fh, indent=2, ensure_ascii=False)
        for model_name, rep in res.reports.items():
            for stage, d in rep.items():
                pd.DataFrame(d).T.to_csv(
                    config.TABLES_DIR / f"{spec.key}_{model_name}_{stage}_classification_report.csv")
        pd.DataFrame(all_summary).to_csv(config.TABLES_DIR / "all_results_summary.csv", index=False)

    summary = pd.DataFrame(all_summary)
    summary.to_csv(config.TABLES_DIR / "all_results_summary.csv", index=False)
    test_tbl = summary[summary["stage"].str.startswith("test")]
    test_tbl.to_csv(config.TABLES_DIR / "test_results.csv", index=False)
    summary[summary["stage"].str.startswith("validation")].to_csv(
        config.TABLES_DIR / "validation_results.csv", index=False)

    # ---------------- figures ----------------
    for key, entry in results.items():
        if "result" not in entry:
            continue
        res, spec = entry["result"], entry["spec"]
        for row in res.summary_rows:
            if row["level"] != "window" or row["stage"].startswith("train"):
                continue
            stage = "validation" if row["stage"].startswith("validation") else "test"
            viz.plot_confusion(json.loads(row["confusion_matrix"]), spec.class_names,
                               f"{key} | {row['model']} | {stage}",
                               config.FIGURES_DIR / f"cm_{key}_{row['model']}_{stage}.png")
        for stage in ("val", "test"):
            viz.plot_roc(res.predictions, stage, spec.class_names, f"{key} ROC ({stage})",
                         config.FIGURES_DIR / f"roc_{key}_{stage}.png")
        viz.plot_model_comparison(summary, key, config.FIGURES_DIR / f"comparison_{key}.png")
        viz.plot_svm_grid(res.selection_table, key, config.FIGURES_DIR / f"svm_grid_{key}.png")
        viz.plot_lda_grid(res.selection_table, key, config.FIGURES_DIR / f"lda_grid_{key}.png")
        viz.plot_per_subject_test(res.predictions, key, config.FIGURES_DIR / f"per_subject_test_{key}.png")

    # ---------------- verification & reports ----------------
    verification = reporting.verify_outputs(results, split, subjects)
    with open(config.REPORTS_DIR / "verification.json", "w", encoding="utf-8") as fh:
        json.dump(verification, fh, indent=2, ensure_ascii=False)
    reporting.write_experiment_report(info, split, balance, prep_log, meta, summary, results,
                                      verification)
    log.info("Tamamlandı (%.1f s). Doğrulama: %s", time.time() - t0,
             "BAŞARILI" if verification["all_passed"] else "BAŞARISIZ")
    return 0 if verification["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
