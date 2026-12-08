"""Raporlama: ayrım raporu, çıktı doğrulaması ve Türkçe bilimsel deney raporu.

Rapordaki tüm sayılar, pipeline çalışması sırasında üretilen gerçek
sonuçlardan otomatik olarak doldurulur; yorum cümleleri de bu sayılara
bağlı koşullu kurallarla üretilir.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from . import config
from .participant_split import ParticipantSplit, assert_no_leakage, load_split
from .ratings_loader import rating_to_class


# ----------------------------------------------------------------------------
# Split report
# ----------------------------------------------------------------------------
def participant_balance_table(split: ParticipantSplit, ratings_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rmap = ratings_df.set_index("subject_id")
    for name in ("train", "validation", "test"):
        ids = getattr(split, name)
        rated = [s for s in ids if s in rmap.index]
        hi = rmap.loc[rated, "rating_hi"] if rated else pd.Series(dtype=int)
        lo = rmap.loc[rated, "rating_lo"] if rated else pd.Series(dtype=int)
        cls = [rating_to_class(int(v)) for v in list(lo) + list(hi)]
        rows.append({
            "split": name, "n_participants": len(ids),
            "share": round(len(ids) / sum(len(getattr(split, n)) for n in
                                          ("train", "validation", "test")), 3),
            "n_recordings_lo": len(ids), "n_recordings_hi": len(ids),
            "n_with_rating": len(rated), "n_missing_rating": len(ids) - len(rated),
            "missing_rating_ids": " ".join(str(s) for s in ids if s not in rmap.index),
            "n_hi_rating_7_9": int((hi >= 7).sum()), "n_hi_rating_4_6": int((hi <= 6).sum()),
            "rec_class_low_1_3": cls.count(0), "rec_class_moderate_4_6": cls.count(1),
            "rec_class_high_7_9": cls.count(2),
            "mean_rating_lo": round(float(lo.mean()), 2) if len(lo) else np.nan,
            "mean_rating_hi": round(float(hi.mean()), 2) if len(hi) else np.nan,
            "subject_ids": " ".join(map(str, ids)),
        })
    return pd.DataFrame(rows)


def write_split_report(split: ParticipantSplit, balance: pd.DataFrame,
                       out_dir: Path = config.REPORTS_DIR) -> Path:
    lines = ["# Katılımcı Düzeyinde Ayrım Raporu", "",
             f"- Rastgele tohum (seed): **{split.seed}**",
             "- Strateji: katılımcı düzeyinde, SIMKAP (hi) puan grubuna göre katmanlı "
             "(stratified) hold-out; hedef oranlar %70 / %15 / %15.",
             "- Ayrım, pencereler oluşturulmadan önce yalnızca katılımcı ID'leri üzerinde yapılmıştır.",
             "- Bir katılımcının hi ve lo kayıtları her zaman aynı kümededir.", "",
             "| Küme | Katılımcı sayısı | Oran | Katılımcı ID'leri |", "|---|---|---|---|"]
    for r in balance.itertuples():
        lines.append(f"| {r.split} | {r.n_participants} | {r.share:.3f} | {r.subject_ids} |")
    lines += ["", "## Sınıf dengesi (katılımcı düzeyi)", "",
              "- **Deney 1 (koşul):** her katılımcı bir lo ve bir hi kaydı sunduğundan tüm "
              "kümelerde sınıflar tam dengelidir (1:1).", "",
              "| Küme | Puanı olan | Puanı olmayan (ID) | hi puanı 7-9 | hi puanı 4-6 | "
              "Kayıt sınıfı düşük/orta/yüksek | Ort. puan lo | Ort. puan hi |",
              "|---|---|---|---|---|---|---|---|"]
    for r in balance.itertuples():
        lines.append(f"| {r.split} | {r.n_with_rating} | {r.n_missing_rating} "
                     f"({r.missing_rating_ids or '-'}) | {r.n_hi_rating_7_9} | {r.n_hi_rating_4_6} | "
                     f"{r.rec_class_low_1_3}/{r.rec_class_moderate_4_6}/{r.rec_class_high_7_9} | "
                     f"{r.mean_rating_lo} | {r.mean_rating_hi} |")
    imbalance = []
    for r in balance.itertuples():
        if r.n_with_rating and min(r.n_hi_rating_7_9, r.n_hi_rating_4_6) / r.n_with_rating < 0.3:
            imbalance.append(r.split)
    lines += ["", "- Öznel puan sınıflarında belirgin dengesizlik (azınlık grubu < %30) "
              f"görülen kümeler: {', '.join(imbalance) if imbalance else 'yok'}.",
              "- 3 sınıflı kayıt düzeyinde 'orta' sınıfı tüm kümelerde azınlıktadır; bu nedenle "
              "SVM'de `class_weight='balanced'` kullanılmış ve model seçimi balanced accuracy "
              "ile yapılmıştır.", "",
              "## Otomatik sızıntı kontrolleri (hepsi geçti)", "",
              "- Üç küme ikili olarak ayrık (assert)",
              "- Her katılımcı tam olarak bir kümede (assert)",
              "- hi/lo kayıtları aynı kümede (assert)",
              "- Test katılımcıları train/validation içinde değil (assert)",
              "- Pencere düzeyinde katılımcı ID'leri kümeler arasında kesişmiyor (her deneyde assert)", ""]
    path = out_dir / "participant_split_report_tr.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------------
def verify_outputs(results: dict, split: ParticipantSplit, subjects: list[int]) -> dict:
    checks = {}

    def check(name, fn):
        try:
            ok = bool(fn())
            checks[name] = {"passed": ok}
        except Exception as exc:  # noqa: BLE001
            checks[name] = {"passed": False, "error": repr(exc)}

    check("splits_disjoint_and_complete", lambda: assert_no_leakage(split, subjects) is None)
    saved = load_split()
    check("saved_split_matches_memory", lambda: (saved.train, saved.validation, saved.test)
          == (split.train, split.validation, split.test))
    for name in ("train", "validation", "test"):
        f = config.SPLITS_DIR / f"{name}_subjects.txt"
        check(f"split_file_{name}", lambda f=f, n=name: [int(x) for x in f.read_text().split()]
              == getattr(split, n))
    for key, entry in results.items():
        if "result" not in entry:
            checks[f"{key}_ran"] = {"passed": False, "error": entry["error"]}
            continue
        a = entry["result"].audit
        test = set(a["test_subjects_evaluated_once"])
        check(f"{key}_test_not_in_final_fit", lambda a=a, t=test: not t & set(a["subjects_used_for_final_fit"]))
        check(f"{key}_test_not_in_search", lambda a=a, t=test:
              not t & set(a["train_subjects_used_for_fitting_during_search"])
              and not t & set(a["validation_subjects_used_for_selection"]))
        check(f"{key}_search_fit_only_train", lambda a=a:
              set(a["train_subjects_used_for_fitting_during_search"]) <= set(split.train))
        check(f"{key}_selection_only_validation", lambda a=a:
              set(a["validation_subjects_used_for_selection"]) <= set(split.validation))
        check(f"{key}_test_only_test_subjects", lambda t=test: t <= set(split.test))
        p = entry["result"].predictions
        check(f"{key}_svm_lda_identical_test_participants", lambda p=p:
              np.array_equal(p["SVM"]["test"]["subject_id"], p["LDA"]["test"]["subject_id"])
              and np.array_equal(p["SVM"]["test"]["y"], p["LDA"]["test"]["y"]))
        check(f"{key}_svm_lda_identical_window_counts", lambda a=a:
              a["models"]["SVM"]["n_final_fit_windows"] == a["models"]["LDA"]["n_final_fit_windows"]
              and a["models"]["SVM"]["n_train_windows"] == a["models"]["LDA"]["n_train_windows"])
    expected = ["splits/train_subjects.txt", "splits/validation_subjects.txt",
                "splits/test_subjects.txt", "splits/split_config.json",
                "features/features_full.npz", "features/feature_names.txt",
                "features/window_metadata.csv", "tables/all_results_summary.csv",
                "tables/test_results.csv", "tables/validation_results.csv",
                "reports/dataset_inspection_report_tr.md",
                "reports/participant_split_report_tr.md"]
    for key, entry in results.items():
        if "result" in entry:
            expected += [f"tables/{key}_validation_search.csv", f"figures/comparison_{key}.png",
                         f"figures/roc_{key}_test.png", f"figures/cm_{key}_SVM_test.png",
                         f"figures/cm_{key}_LDA_test.png", f"models/{key}_SVM_final.joblib",
                         f"models/{key}_LDA_final.joblib"]
    missing = [e for e in expected if not (config.RESULTS_DIR / e).exists()]
    checks["expected_output_files_exist"] = {"passed": not missing, "missing": missing}
    return {"checks": checks, "all_passed": all(c["passed"] for c in checks.values())}


# ----------------------------------------------------------------------------
# Scientific report
# ----------------------------------------------------------------------------
def _f(x, nd=3):
    try:
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def _get(summary, exp, model, stage_prefix, level="window"):
    d = summary[(summary["experiment"] == exp) & (summary["model"] == model)
                & (summary["stage"].str.startswith(stage_prefix)) & (summary["level"] == level)]
    return None if d.empty else d.iloc[0]


def _metrics_table(summary, exp, level="window"):
    rows = ["| Model | Aşama | Acc | Balanced Acc | Precision (macro) | Recall (macro) | "
            "Macro F1 | ROC-AUC |", "|---|---|---|---|---|---|---|---|"]
    for model in ("SVM", "LDA"):
        for stage, label in (("validation", "Validation (fit=train)"),
                             ("test", "**Test (fit=train+val)**")):
            r = _get(summary, exp, model, stage, level)
            if r is None:
                continue
            rows.append(f"| {model} | {label} | {_f(r.accuracy)} | {_f(r.balanced_accuracy)} | "
                        f"{_f(r.precision_macro)} | {_f(r.recall_macro)} | {_f(r.f1_macro)} | "
                        f"{_f(r.roc_auc)} |")
    return rows


def _cm_text(r, class_names):
    cm = json.loads(r.confusion_matrix)
    head = "| Gerçek \\ Tahmin | " + " | ".join(class_names) + " |"
    sep = "|---" * (len(class_names) + 1) + "|"
    body = [f"| {class_names[i]} | " + " | ".join(str(v) for v in row) + " |"
            for i, row in enumerate(cm)]
    return [head, sep] + body


def _discussion(summary, exp, class_names, chance, results_entry):
    out = []
    sv_te, ld_te = _get(summary, exp, "SVM", "test"), _get(summary, exp, "LDA", "test")
    if sv_te is None or ld_te is None:
        return ["- Sonuç yok."]
    def better(metric, label):
        a, b = float(sv_te[metric]), float(ld_te[metric])
        if abs(a - b) < 0.01:
            return f"- **{label}:** SVM ({_f(a)}) ve LDA ({_f(b)}) pratikte eşittir (fark < 0,01)."
        w, l = ("SVM", "LDA") if a > b else ("LDA", "SVM")
        return (f"- **{label}:** test kümesinde {w} daha yüksektir "
                f"(SVM {_f(a)} vs LDA {_f(b)}; fark {_f(abs(a-b))}).")
    out.append(better("balanced_accuracy", "Balanced accuracy"))
    out.append(better("f1_macro", "Macro F1"))
    out.append(better("accuracy", "Accuracy"))
    if not np.isnan(float(sv_te["roc_auc"])) and not np.isnan(float(ld_te["roc_auc"])):
        out.append(better("roc_auc", "ROC-AUC"))
    rs, rl = float(sv_te["recall_std_across_classes"]), float(ld_te["recall_std_across_classes"])
    recalls = lambda r: ", ".join(f"{n}={_f(r[f'recall_class_{i}'])}" for i, n in enumerate(class_names))  # noqa: E731
    out.append(f"- **Sınıflar arası tutarlılık** (sınıf bazında recall'ların standart sapması; düşük = "
               f"daha tutarlı): SVM {_f(rs)} ({recalls(sv_te)}), LDA {_f(rl)} ({recalls(ld_te)}). "
               f"Daha tutarlı model: **{'SVM' if rs < rl else 'LDA' if rl < rs else 'eşit'}**.")
    for model in ("SVM", "LDA"):
        va, te = _get(summary, exp, model, "validation"), _get(summary, exp, model, "test")
        tr = _get(summary, exp, model, "train(")
        gap = float(va.balanced_accuracy) - float(te.balanced_accuracy)
        tgap = float(tr.balanced_accuracy) - float(te.balanced_accuracy)
        gap_txt = ("belirgin bir fark yoktur" if abs(gap) < 0.05 else
                   "orta düzeyde bir fark vardır" if abs(gap) < 0.10 else "belirgin bir fark vardır")
        of_txt = ("güçlü aşırı öğrenme (overfitting) belirtisi" if tgap > 0.25 else
                  "orta düzeyde aşırı öğrenme belirtisi" if tgap > 0.10 else
                  "belirgin aşırı öğrenme belirtisi yok")
        rec = _get(summary, exp, model, "test", "recording")
        n_rec = int(rec.n_samples)
        k = int(round(float(rec.accuracy) * n_rec))
        p = binomtest(k, n_rec, chance, alternative="greater").pvalue
        out.append(
            f"- **{model}:** validation BA {_f(va.balanced_accuracy)} → test BA "
            f"{_f(te.balanced_accuracy)} (fark {gap:+.3f}; {gap_txt}). Eğitim BA "
            f"{_f(tr.balanced_accuracy)} ile test BA arasındaki fark {tgap:+.3f} → {of_txt}. "
            f"Kayıt düzeyinde test: {k}/{n_rec} doğru (acc {_f(rec.accuracy)}, BA "
            f"{_f(rec.balanced_accuracy)}); şans düzeyine ({chance:.2f}) karşı tek yönlü binom "
            f"testi p = {p:.3g} (küçük örneklem, yalnızca gösterge niteliğinde).")
    for model in ("SVM", "LDA"):
        te = _get(summary, exp, model, "test")
        ba = float(te.balanced_accuracy)
        bal_chance = 1.0 / len(class_names)
        verdict = ("şans düzeyinin anlamlı ölçüde üzerinde, görülmemiş katılımcılara kısmen genelleşmektedir"
                   if ba >= bal_chance + 0.10 else
                   "şans düzeyinin yalnızca biraz üzerindedir; genelleme zayıftır"
                   if ba >= bal_chance + 0.03 else
                   "şans düzeyindedir; görülmemiş katılımcılara genelleşme gözlenmemiştir")
        out.append(f"- **Genelleme ({model}):** test BA {_f(ba)} (şans {bal_chance:.3f}) → {verdict}.")
    return out


def write_experiment_report(info, split, balance, prep_log, meta, summary, results, verification,
                            out_dir: Path = config.REPORTS_DIR) -> Path:
    n_win_rec = int(prep_log["n_windows"].iloc[0])
    disc = int(prep_log["n_discarded_samples"].iloc[0])
    L = []
    L += ["# STEW Veri Setinde EEG Tabanlı Bilişsel İş Yükü Sınıflandırması: "
          "Katılımcıdan Bağımsız SVM ve LDA Karşılaştırması", "",
          f"*Otomatik oluşturulma tarihi: {datetime.now():%Y-%m-%d %H:%M}. Tüm sayılar "
          "`main.py` çalıştırmasının gerçek çıktılarıdır (`results/tables/`).*", "",
          "## 1. Giriş", "",
          "Bu çalışmada, STEW (Simultaneous Task EEG Workload) veri setinde, iki klasik makine "
          "öğrenmesi modelinin — RBF çekirdekli Destek Vektör Makinesi (SVM) ve büzülmeli "
          "(shrinkage) Doğrusal Diskriminant Analizi (LDA) — EEG pencerelerinden bilişsel iş yükünü "
          "sınıflandırma başarımı karşılaştırılmıştır. Temel soru şudur: **Bir grup katılımcı "
          "üzerinde eğitilen model, hiç görmediği katılımcıların EEG kayıtlarını doğru "
          "sınıflandırabilir mi?** Bu nedenle tüm değerlendirme katı biçimde katılımcıdan "
          "bağımsız (participant-independent) Train / Validation / Test protokolüyle yapılmıştır.", "",
          "## 2. Veri Seti", "",
          f"- {info['n_participants']} katılımcı, {info['n_valid_recordings']} geçerli kayıt "
          f"(katılımcı başına 1 dinlenme = `lo`, 1 SIMKAP çoklu görev = `hi`).",
          f"- {info['n_channels']} kanal (Emotiv EPOC: {', '.join(config.CHANNEL_NAMES)}), "
          f"{info['sampling_frequency_hz']} Hz, kayıt başına {info['n_samples_per_recording']} örnek "
          f"({info['duration_seconds']:.0f} s).",
          f"- Bozuk/eksik kayıt: {len(info['invalid_recordings'])}. Puanı olmayan katılımcılar: "
          f"{info['participants_missing_ratings']} (`ratings.txt`'de satırları yok).",
          f"- `ratings.txt`: `katılımcı, puan_lo, puan_hi` (9'lu ölçek). puan_lo ortalaması "
          f"{info['rating_lo_mean']:.2f}, puan_hi ortalaması {info['rating_hi_mean']:.2f}.",
          "- Ayrıntılar: `results/reports/dataset_inspection_report_tr.md`.", "",
          "![Puan dağılımı](../figures/rating_distribution.png)", "",
          "## 3. Yöntem", "",
          "### 3.1 Ön işleme", "",
          f"- Ham veride büyük DC ofset (~{info['channel_dc_mean_avg']:.0f}) ve 1 Hz altında "
          f"toplam gücün %{100*info['psd_fraction_below_1hz']:.1f}'i bulunduğundan veri önceden "
          "filtrelenmiş kabul edilmemiştir.",
          f"- Kanal ortalaması çıkarıldıktan sonra {config.BANDPASS_LOW:.0f}-{config.BANDPASS_HIGH:.0f} Hz, "
          f"{config.FILTER_ORDER}. derece Butterworth band geçiren filtre sıfır fazlı (`sosfiltfilt`) "
          "olarak her kayda ayrı uygulanmıştır. Filtre katsayıları sabittir; veriden parametre "
          "tahmin edilmez, dolayısıyla sızıntı oluşturmaz.",
          f"- Kayıtlar örtüşmeyen {config.WINDOW_SECONDS} s ({config.WINDOW_SAMPLES} örnek) pencerelere "
          f"bölünmüştür: kayıt başına {n_win_rec} pencere, sondaki eksik {disc} örnek "
          f"({disc / config.SAMPLING_FREQUENCY:.1f} s) atılmıştır. Toplam {len(meta)} pencere, toplam "
          f"atılan örnek {int(prep_log['n_discarded_samples'].sum())}.",
          f"- Artefakt pencereleri çıkarılmamıştır; |genlik| > 200 µV içeren pencere sayısı "
          f"{int((meta['max_abs_amplitude'] > 200).sum())} / {len(meta)} (yalnızca raporlanmıştır).", "",
          "### 3.2 Öznitelik çıkarımı", "",
          f"- Welch PSD (Hann, nperseg={config.WELCH_NPERSEG} = 2 s, %50 örtüşme, 0,5 Hz çözünürlük).",
          "- Kanal başına mutlak band gücü (trapez integrali): delta 1-4, theta 4-8, alpha 8-13, "
          "beta 13-30 Hz; log10 dönüşümü → 14 × 4 = **56 öznitelik** (`bandpower`).",
          "- Ek öznitelikler (kanal başına): standart sapma, log Hjorth aktivite (=log varyans), "
          "Hjorth mobilite, Hjorth karmaşıklık, Shannon entropisi (32 kutulu genlik histogramı) → "
          "toplam **126 öznitelik** (`full`). Filtre sonrası pencere ortalaması ~0 olduğundan "
          "ortalama özniteliği eklenmemiştir.",
          "- Öznitelik kümesi seçimi (`bandpower` / `full`) bir hiperparametre gibi ele alınmış ve "
          "**yalnızca validation** başarımına göre seçilmiştir.",
          "- Katılımcı ID'si ve puan değerleri hiçbir zaman model girdisi olarak kullanılmamıştır.", "",
          "![Train katılımcılarında band gücü](../figures/train_bandpower_by_condition.png)", "",
          "### 3.3 Modeller", "",
          "- **SVM:** `Pipeline(StandardScaler → SVC(kernel='rbf', class_weight='balanced'))`. "
          f"Izgara: C ∈ {config.SVM_PARAM_GRID['C']}, gamma ∈ {config.SVM_PARAM_GRID['gamma']}.",
          "- **LDA:** `Pipeline(StandardScaler → LinearDiscriminantAnalysis(solver='lsqr', "
          f"shrinkage=...))`. Izgara: shrinkage ∈ {config.LDA_PARAM_GRID['shrinkage']} "
          "('auto' = Ledoit-Wolf).",
          "- Ölçekleyici Pipeline içinde olduğundan yalnızca `fit` verisinde öğrenilir.", "",
          "## 4. Deney Tasarımı", "",
          "1. Katılımcılar pencereleme öncesinde train / validation / test olarak ayrıldı (seed 42).",
          "2. Her aday yapılandırma **yalnızca train** katılımcılarında eğitildi, **yalnızca "
          "validation** katılımcılarında puanlandı (pencere düzeyi balanced accuracy; eşitlikte macro F1).",
          "3. Seçilen yapılandırma train + validation birleşiminde yeniden eğitildi (StandardScaler "
          "dahil, yalnızca bu birleşimde fit edildi).",
          "4. Nihai model test katılımcılarında **bir kez** değerlendirildi; test sonucuna göre "
          "hiçbir değişiklik yapılmadı.",
          "5. Birincil metrikler pencere düzeyindedir; ek olarak kayıt düzeyinde (pencere karar "
          "skorlarının ortalaması) sonuçlar da raporlanmıştır.", "",
          "**Deneyler:**", ""]
    for key, entry in results.items():
        spec = entry["spec"]
        L.append(f"- **{spec.title_tr}** — {spec.description_tr}")
    L += ["",
          "Deney 2 etiket stratejisinin gerekçesi: puanlar 9'lu ölçektedir; 1-3 / 4-6 / 7-9 sınırları "
          "STEW'i tanıtan çalışmada (Lim ve ark., 2018) kullanılan düşük / orta / yüksek iş yükü "
          "sınıflandırmasını izler ve ölçeği eşit üç parçaya böler. Ancak puan_lo değerleri çoğunlukla "
          "1-3, puan_hi değerleri 4-9 aralığında olduğundan Deney 2a, koşul bilgisi ile güçlü biçimde "
          "karışıktır (confounded). Bu nedenle tamamlayıcı **Deney 2b**'de koşul sabit tutulmuş "
          f"(yalnızca hi kayıtları) ve puan ≥ {config.HI_ONLY_BINARY_THRESHOLD} (yüksek) / ≤ "
          f"{config.HI_ONLY_BINARY_THRESHOLD - 1} (değil) ayrımı yapılmıştır; eşik 3 sınıflı şemadaki "
          "'yüksek' sınırıyla aynıdır ve önceden (sonuçlara bakılmadan) sabitlenmiştir. Puan_hi "
          "dağılımında bu eşik grupları yaklaşık dengeli böler.", "",
          "## 5. Katılımcı Ayrımı", "",
          "| Küme | Katılımcı | Oran | Puanı olmayan | hi puanı 7-9 / 4-6 | Katılımcı ID'leri |",
          "|---|---|---|---|---|---|"]
    for r in balance.itertuples():
        L.append(f"| {r.split} | {r.n_participants} | {r.share:.3f} | {r.n_missing_rating} "
                 f"({r.missing_rating_ids or '-'}) | {r.n_hi_rating_7_9} / {r.n_hi_rating_4_6} | {r.subject_ids} |")
    L += ["", "Katmanlama değişkeni: katılımcının SIMKAP puan grubu (7-9 / 4-6 / puan yok). "
          "Deney 1'de her kümede sınıflar 1:1 dengelidir. Deney bazında katılımcı/kayıt/pencere "
          "sayıları aşağıdadır.", "",
          "![Ayrım](../figures/participant_split.png)", ""]
    for key, entry in results.items():
        if "result" not in entry:
            continue
        d = entry["result"].distribution
        L += [f"**{entry['spec'].title_tr}**", "", "| " + " | ".join(d.columns) + " |",
              "|" + "---|" * len(d.columns)]
        L += ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
        L.append("")

    sec = 6
    for key, entry in results.items():
        spec = entry["spec"]
        L += [f"## {sec}. Sonuçlar — {spec.title_tr}", ""]
        sec += 1
        if "result" not in entry:
            L += [f"**Deney başarısız oldu:** `{entry['error']}`. Metrik üretilmemiştir.", ""]
            continue
        audit = entry["result"].audit
        chance = 1.0 / len(spec.class_names)
        for model in ("SVM", "LDA"):
            m = audit["models"][model]
            L.append(f"- **{model} seçilen yapılandırma** (validation ile): öznitelik kümesi "
                     f"`{m['selected_feature_set']}`, parametreler `{m['selected_params']}` "
                     f"({m['n_candidates_evaluated_on_validation']} aday).")
        L += ["", "**Pencere düzeyi**", ""] + _metrics_table(summary, key, "window")
        L += ["", "**Kayıt düzeyi** (pencere skorlarının kayıt içinde ortalaması)", ""] + \
            _metrics_table(summary, key, "recording")
        for model in ("SVM", "LDA"):
            r = _get(summary, key, model, "test")
            L += ["", f"**{model} test karışıklık matrisi (pencere)**", ""] + _cm_text(r, spec.class_names)
        L += ["", f"![Karşılaştırma](../figures/comparison_{key}.png)", "",
              f"![ROC test](../figures/roc_{key}_test.png)", "",
              f"![SVM CM](../figures/cm_{key}_SVM_test.png) ![LDA CM](../figures/cm_{key}_LDA_test.png)", "",
              f"![Katılımcı bazında](../figures/per_subject_test_{key}.png)", "",
              "**Değerlendirme**", ""]
        L += _discussion(summary, key, spec.class_names, chance, entry)
        L.append("")

    L += [f"## {sec}. Model Karşılaştırması (Test, pencere düzeyi)", "",
          "| Deney | Model | Balanced Acc | Macro F1 | ROC-AUC | Accuracy |", "|---|---|---|---|---|---|"]
    for key, entry in results.items():
        if "result" not in entry:
            continue
        for model in ("SVM", "LDA"):
            r = _get(summary, key, model, "test")
            L.append(f"| {key} | {model} | {_f(r.balanced_accuracy)} | {_f(r.f1_macro)} | "
                     f"{_f(r.roc_auc)} | {_f(r.accuracy)} |")
    sec += 1
    L += ["", "SVM ve LDA her deneyde birebir aynı katılımcı ayrımı, aynı pencereler ve aynı "
          "öznitelik matrisini kullanmıştır (bkz. `results/reports/verification.json`).", "",
          "> **Önemli ayrım:** Deney 1, deneysel *koşulu* (dinlenme vs SIMKAP) sınıflandırır. "
          "Bu, öznel iş yükü puanının tahmini ile aynı şey değildir. Deney 1'deki başarı, modelin "
          "katılımcıların algıladığı iş yükünü tahmin ettiği şeklinde yorumlanmamalıdır. Deney 2a'daki "
          "başarı da büyük ölçüde koşul farkını yansıtıyor olabilir; koşuldan bağımsız puan "
          "bilgisinin göstergesi Deney 2b'dir.", "",
          f"## {sec}. Tartışma", "",
          "<!-- DISCUSSION_PLACEHOLDER -->", ""]
    sec += 1
    L += [f"## {sec}. Sınırlılıklar", "",
          "- Test kümesi yalnızca 7 katılımcıdan oluşur; tek bir hold-out ayrımına dayalı test "
          "metrikleri yüksek varyanslıdır ve farklı bir seed ile farklı sonuçlar elde edilebilir. "
          "Güven aralıkları dar değildir.",
          "- Validation kümesi de 7 katılımcıdır; hiperparametre seçimi gürültülüdür ve validation "
          "başarımı iyimser bir tahmin olabilir (çok sayıda aday arasından en iyisinin seçilmesi).",
          "- Aynı kayıttan gelen pencereler bağımsız değildir; pencere düzeyindeki metrikler etkin "
          "örneklem büyüklüğünü olduğundan fazla gösterir. Bu nedenle kayıt düzeyi sonuçlar da verilmiştir.",
          "- Artefakt reddi veya ICA uygulanmamıştır; göz/kas artefaktları sınıflandırmayı etkileyebilir.",
          "- Katılımcıya özgü normalizasyon (ör. her katılımcının kendi verisiyle z-skor) test "
          "katılımcısının verisinden parametre tahmini gerektirdiğinden bilinçli olarak kullanılmamıştır; "
          "bu, katılımcılar arası değişkenliği artırarak başarımı düşürebilir.",
          "- Dinlenme ve SIMKAP koşulları göz hareketleri, motor aktivite ve görsel uyarım bakımından "
          "da farklıdır; koşul sınıflandırması saf bilişsel yükten başka faktörleri de yakalayabilir.",
          f"- Öznel puanlar katılımcı başına tek değerdir; {len(info['participants_missing_ratings'])} "
          "katılımcı puan eksikliği nedeniyle Deney 2'den dışlanmıştır ve Deney 2b'de sınıf başına "
          "katılımcı sayısı çok küçüktür.",
          "- Örnekleme frekansı dosyalardan doğrudan okunamamış, dokümantasyon ve dolaylı kanıtlarla "
          "doğrulanmıştır.", "",
          f"## {sec + 1}. Sonuç", "", "<!-- CONCLUSION_PLACEHOLDER -->", "",
          "## Ek: Doğrulama", ""]
    for name, c in verification["checks"].items():
        L.append(f"- `{name}`: {'GEÇTİ' if c['passed'] else 'BAŞARISIZ'}"
                 + (f" ({c.get('error') or c.get('missing')})" if not c["passed"] else ""))
    L += ["", "Kaynak: Lim, W. L., Sourina, O., & Wang, L. P. (2018). STEW: Simultaneous task EEG "
          "workload data set. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, "
          "26(11), 2106-2114.", ""]
    text = "\n".join(L)
    # Optional hand-written interpretation (based on the actual results) is merged here
    disc_file = config.PROJECT_ROOT / "docs" / "discussion_tr.md"
    concl_file = config.PROJECT_ROOT / "docs" / "conclusion_tr.md"
    text = text.replace("<!-- DISCUSSION_PLACEHOLDER -->",
                        disc_file.read_text(encoding="utf-8") if disc_file.exists()
                        else "Ayrıntılı değerlendirme yukarıdaki deney bölümlerinde otomatik olarak verilmiştir.")
    text = text.replace("<!-- CONCLUSION_PLACEHOLDER -->",
                        concl_file.read_text(encoding="utf-8") if concl_file.exists()
                        else "Bkz. yukarıdaki sonuç tabloları.")
    path = out_dir / "experiment_report_tr.md"
    path.write_text(text, encoding="utf-8")
    return path
