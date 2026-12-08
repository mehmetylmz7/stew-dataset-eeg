"""Pytest testleri: veri yükleme, ID çıkarımı, puan eşleme, ayrım, sızıntı,
pencereleme, öznitelik çıkarımı, model eğitimi ve değerlendirme."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data_loader import (InvalidRecordingError, discover_recordings,  # noqa: E402
                             load_recording, parse_filename)
from src.evaluation import aggregate_by_recording, compute_metrics  # noqa: E402
from src.experiments import experiment_specs, run_experiment  # noqa: E402
from src.feature_extraction import (band_powers, extract_features, feature_names,  # noqa: E402
                                    hjorth_parameters, select_feature_set, welch_psd)
from src.models import build_lda, build_svm, param_grid  # noqa: E402
from src.participant_split import (ParticipantSplit, assert_no_leakage,  # noqa: E402
                                   assert_window_level_isolation, stratified_participant_split)
from src.preprocessing import bandpass_filter, segment_windows  # noqa: E402
from src.ratings_loader import (load_ratings, missing_rating_subjects,  # noqa: E402
                                rating_to_class, ratings_lookup)

HAS_DATA = config.DATA_DIR.is_dir()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="STEW veri seti yok")
FS = config.SAMPLING_FREQUENCY


# ---------------------------------------------------------------- 1. loading
@needs_data
def test_discover_and_load_real_dataset():
    recs = discover_recordings()
    assert len(recs) == 96
    assert len({r.subject_id for r in recs}) == 48
    x = load_recording(recs[0].path)
    assert x.shape == (19200, 14)
    assert np.isfinite(x).all()


def test_load_rejects_corrupted(tmp_path):
    bad = tmp_path / "sub99_hi.txt"
    bad.write_text("1 2 3\n4 5 6\n")
    with pytest.raises(InvalidRecordingError):
        load_recording(bad)
    nan = tmp_path / "sub98_hi.txt"
    arr = np.random.randn(600, 14)
    arr[10, 3] = np.nan
    np.savetxt(nan, arr)
    with pytest.raises(InvalidRecordingError):
        load_recording(nan)
    short = tmp_path / "sub97_hi.txt"
    np.savetxt(short, np.random.randn(100, 14))
    with pytest.raises(InvalidRecordingError):
        load_recording(short)


# ---------------------------------------------------------- 2. participant id
@pytest.mark.parametrize("name,expected", [
    ("sub01_hi.txt", (1, "hi")), ("sub48_lo.txt", (48, "lo")),
    ("ratings.txt", None), ("sub1_hi.txt", None), ("sub01_mid.txt", None)])
def test_parse_filename(name, expected):
    assert parse_filename(name) == expected


# ------------------------------------------------------------ 3. rating match
def test_ratings_parsing_and_matching(tmp_path):
    f = tmp_path / "ratings.txt"
    f.write_text("1, 2, 8\n2, 1, 5\n4, 12, 5\nabc\n")
    df, problems = load_ratings(f)
    assert df["subject_id"].tolist() == [1, 2]
    assert len(problems) == 2           # out-of-range + malformed reported, not imputed
    lk = ratings_lookup(df)
    assert lk[(1, "lo")] == 2 and lk[(1, "hi")] == 8
    assert missing_rating_subjects(df, [1, 2, 3, 4]) == [3, 4]


@needs_data
def test_real_ratings_missing_subjects():
    df, problems = load_ratings()
    assert not problems
    assert missing_rating_subjects(df, list(range(1, 49))) == [5, 24, 42]
    assert (df["rating_lo"] <= df["rating_hi"]).all()


def test_rating_to_class_boundaries():
    assert [rating_to_class(r) for r in range(1, 10)] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    with pytest.raises(ValueError):
        rating_to_class(0)


# --------------------------------------------------------- 4/5. split/leakage
def _strata(n=48):
    return {s: ("a" if s % 3 else "b") if s % 16 else "missing" for s in range(1, n + 1)}


def test_split_sizes_disjoint_reproducible():
    subjects = list(range(1, 49))
    s1 = stratified_participant_split(subjects, _strata(), seed=42)
    s2 = stratified_participant_split(subjects, _strata(), seed=42)
    assert (s1.train, s1.validation, s1.test) == (s2.train, s2.validation, s2.test)
    assert (len(s1.train), len(s1.validation), len(s1.test)) == (34, 7, 7)
    assert set(s1.train).isdisjoint(s1.test) and set(s1.train).isdisjoint(s1.validation)
    assert set(s1.validation).isdisjoint(s1.test)
    assert set(s1.train) | set(s1.validation) | set(s1.test) == set(subjects)
    s3 = stratified_participant_split(subjects, _strata(), seed=7)
    assert s3.test != s1.test


def test_leakage_check_detects_overlap():
    bad = ParticipantSplit(train=[1, 2, 3], validation=[3, 4], test=[5], seed=0, strata={})
    with pytest.raises(AssertionError):
        assert_no_leakage(bad, [1, 2, 3, 4, 5])
    incomplete = ParticipantSplit(train=[1, 2], validation=[3], test=[4], seed=0, strata={})
    with pytest.raises(AssertionError):
        assert_no_leakage(incomplete, [1, 2, 3, 4, 5])


def test_window_isolation_detects_overlap():
    with pytest.raises(AssertionError):
        assert_window_level_isolation({"train": np.array([1, 1, 2]), "test": np.array([2, 3])})
    assert_window_level_isolation({"train": np.array([1, 2]), "test": np.array([3])})


@needs_data
def test_saved_split_files_consistent():
    d = config.SPLITS_DIR
    if not (d / "split_config.json").exists():
        pytest.skip("Pipeline henüz çalıştırılmadı")
    sets = [set(int(x) for x in (d / f"{n}_subjects.txt").read_text().split())
            for n in ("train", "validation", "test")]
    assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
    assert set().union(*sets) == set(range(1, 49))
    meta_f = config.FEATURES_DIR / "window_metadata.csv"
    if meta_f.exists():
        meta = pd.read_csv(meta_f)
        # each subject (both hi and lo recordings) has exactly one split
        assert (meta.groupby("subject_id")["split"].nunique() == 1).all()
        assert set(meta.loc[meta["split"] == "test", "subject_id"]) == sets[2]


# --------------------------------------------------------------- 6. windowing
def test_segment_windows_discards_tail():
    x = np.arange(19200 * 2, dtype=float).reshape(19200, 2)
    res = segment_windows(x, 512)
    assert res.windows.shape == (37, 512, 2)
    assert res.n_discarded_samples == 19200 - 37 * 512 == 256
    np.testing.assert_array_equal(res.windows[1, 0], x[512])


def test_bandpass_removes_dc_and_out_of_band():
    t = np.arange(FS * 20) / FS
    sig = 4000 + np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 50 * t)
    y = bandpass_filter(np.c_[sig, sig])
    core = y[FS * 2:-FS * 2, 0]
    assert abs(core.mean()) < 0.01
    spec = np.abs(np.fft.rfft(core))
    freqs = np.fft.rfftfreq(core.size, 1 / FS)
    p10 = spec[np.argmin(abs(freqs - 10))]
    p50 = spec[np.argmin(abs(freqs - 50))]
    assert p50 / p10 < 0.01


# ------------------------------------------------------- 7. feature extraction
def test_feature_shapes_and_names():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((3, 512, 14))
    X = extract_features(w)
    assert X.shape == (3, 14 * 4 + 14 * 5)
    assert len(feature_names(feature_set="full")) == X.shape[1]
    assert select_feature_set(X, "bandpower").shape[1] == 56
    assert np.isfinite(X).all()


def test_alpha_band_power_dominates_for_10hz():
    t = np.arange(512) / FS
    w = np.sin(2 * np.pi * 10 * t)[None, :, None].repeat(14, axis=2)
    freqs, psd = welch_psd(w)
    bp = band_powers(freqs, psd)[0, 0]
    assert np.argmax(bp) == 2  # delta, theta, ALPHA, beta


def test_hjorth_mobility_sine():
    t = np.arange(512) / FS
    f = 8.0
    w = np.sin(2 * np.pi * f * t)[None, :, None]
    _, mob, comp = hjorth_parameters(w)
    expected = 2 * np.pi * f / FS  # mobility of a pure sine (per sample)
    assert abs(mob[0, 0] - expected) / expected < 0.05
    assert abs(comp[0, 0] - 1) < 0.05


# ---------------------------------------------------- 8/9. models & evaluation
def _toy(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5))
    y = (X[:, 0] + 0.3 * rng.standard_normal(n) > 0).astype(int)
    return X, y


def test_models_train_and_scaler_fit_on_train_only():
    X, y = _toy()
    Xte = X[:50] * 100 + 1000  # very different distribution
    for model in (build_svm(C=1.0), build_lda("auto")):
        model.fit(X, y)
        mean_before = model.named_steps["scaler"].mean_.copy()
        model.predict(Xte)
        np.testing.assert_allclose(model.named_steps["scaler"].mean_, mean_before)
        np.testing.assert_allclose(mean_before, X.mean(0))
        assert (model.predict(X) == y).mean() > 0.85
    lda = build_lda("auto").named_steps["clf"]
    assert lda.solver == "lsqr" and lda.shrinkage == "auto"
    assert build_svm().named_steps["clf"].kernel == "rbf"
    assert len(param_grid("SVM")) == 20 and len(param_grid("LDA")) == 7


def test_compute_metrics_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    s = np.array([-1.0, 0.2, 0.5, 2.0])
    m = compute_metrics(y, p, s, [0, 1])
    assert m["accuracy"] == 0.75
    assert m["balanced_accuracy"] == 0.75
    assert m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]


def test_multiclass_metrics_and_missing_class_auc():
    y = np.array([0, 1, 2, 0, 1, 2])
    s = np.eye(3)[y] * 2.0
    m = compute_metrics(y, y, s, [0, 1, 2])
    assert m["roc_auc"] == 1.0 and m["f1_macro"] == 1.0
    m2 = compute_metrics(np.array([0, 1]), np.array([0, 1]), np.eye(3)[[0, 1]], [0, 1, 2])
    assert np.isnan(m2["roc_auc"]) and "hesaplanamadı" in m2["roc_auc_note"]


def test_recording_aggregation():
    rec = np.array(["a", "a", "b", "b"])
    y = np.array([0, 0, 1, 1])
    s = np.array([-1.0, 0.5, 1.0, -0.2])
    ids, yr, yp, _ = aggregate_by_recording(rec, y, s, [0, 1])
    assert list(ids) == ["a", "b"] and list(yp) == [0, 1]


def test_run_experiment_end_to_end_synthetic(tmp_path, monkeypatch):
    """Full protocol on synthetic data: checks leakage audit & identical splits."""
    monkeypatch.setattr(config, "SVM_PARAM_GRID", {"C": [1.0], "gamma": ["scale"]})
    monkeypatch.setattr(config, "LDA_PARAM_GRID", {"shrinkage": ["auto"]})
    rng = np.random.default_rng(1)
    subjects = list(range(1, 21))
    split = ParticipantSplit(train=subjects[:12], validation=subjects[12:16],
                             test=subjects[16:], seed=0, strata={})
    rows, X = [], []
    for s in subjects:
        for cond, lab in (("lo", 0), ("hi", 1)):
            for w in range(5):
                rows.append({"subject_id": s, "condition": cond, "condition_label": lab,
                             "recording_id": f"sub{s:02d}_{cond}", "window_index": w,
                             "rating": 2 if lab == 0 else 8, "split": split.split_of(s),
                             "max_abs_amplitude": 1.0})
                X.append(rng.standard_normal(126) + lab * 0.8)
    meta = pd.DataFrame(rows)
    meta["rating"] = meta["rating"].astype("Int64")
    spec = experiment_specs()[0]
    res = run_experiment(spec, np.array(X), meta, split, models_dir=tmp_path)
    a = res.audit
    assert set(a["test_subjects_evaluated_once"]) == set(split.test)
    assert not set(a["subjects_used_for_final_fit"]) & set(split.test)
    assert set(a["train_subjects_used_for_fitting_during_search"]) == set(split.train)
    np.testing.assert_array_equal(res.predictions["SVM"]["test"]["subject_id"],
                                  res.predictions["LDA"]["test"]["subject_id"])
    test_rows = [r for r in res.summary_rows if r["stage"].startswith("test") and r["level"] == "window"]
    assert len(test_rows) == 2 and all(r["balanced_accuracy"] > 0.7 for r in test_rows)
    assert (tmp_path / "exp1_condition_SVM_final.joblib").exists()
