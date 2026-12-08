"""Görselleştirmeler (matplotlib, Agg backend)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402
from sklearn.preprocessing import label_binarize  # noqa: E402

from . import config  # noqa: E402
from .evaluation import scores_to_proba_like  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_mean_psd(freqs, psd, path: Path):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.semilogy(freqs, psd)
    for f in (1, 30):
        ax.axvline(f, color="r", ls="--", lw=0.8)
    ax.set_xlabel("Frekans (Hz)")
    ax.set_ylabel("PSD (birim²/Hz)")
    ax.set_title("Ham veri: tüm kayıt ve kanalların ortalama PSD'si (DC çıkarılmış)")
    _save(fig, path)


def plot_rating_distribution(ratings_df: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.arange(0.5, 10.5, 1)
    ax.hist([ratings_df["rating_lo"], ratings_df["rating_hi"]], bins=bins,
            label=["lo (dinlenme)", "hi (SIMKAP)"], color=["tab:blue", "tab:red"])
    for b in (3.5, 6.5):
        ax.axvline(b, color="k", ls="--", lw=0.8)
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("Öznel iş yükü puanı (1-9)")
    ax.set_ylabel("Katılımcı sayısı")
    ax.set_title("Öznel puan dağılımı (kesikli çizgiler: 3 sınıf sınırları)")
    ax.legend()
    _save(fig, path)


def plot_split(split, path: Path):
    fig, ax = plt.subplots(figsize=(10, 1.8))
    colors = {"train": "tab:blue", "validation": "tab:orange", "test": "tab:green"}
    for name in colors:
        ids = getattr(split, name)
        ax.scatter(ids, [0] * len(ids), c=colors[name], s=60, marker="s",
                   label=f"{name} (n={len(ids)})")
    ax.set_yticks([])
    ax.set_xticks(range(1, 49))
    ax.set_xlabel("Katılımcı ID")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.6))
    ax.set_title("Katılımcı düzeyinde ayrım", pad=30)
    _save(fig, path)


def plot_train_bandpower_by_condition(X, meta, path: Path):
    """Descriptive plot using TRAIN participants only (no peeking at val/test)."""
    tr = (meta["split"] == "train").to_numpy()
    n_ch, n_b = len(config.CHANNEL_NAMES), len(config.FREQ_BANDS)
    bp = X[tr, : n_ch * n_b].reshape(-1, n_ch, n_b)
    cond = meta.loc[tr, "condition"].to_numpy()
    fig, axes = plt.subplots(1, n_b, figsize=(14, 3.2), sharey=False)
    x = np.arange(n_ch)
    for b, (band, ax) in enumerate(zip(config.FREQ_BANDS, axes)):
        for c, col, off in (("lo", "tab:blue", -0.2), ("hi", "tab:red", 0.2)):
            v = bp[cond == c, :, b]
            ax.bar(x + off, v.mean(0), 0.4, yerr=v.std(0) / np.sqrt(len(v)), color=col, label=c)
        ax.set_xticks(x)
        ax.set_xticklabels(config.CHANNEL_NAMES, rotation=90)
        ax.set_title(f"{band}")
        ax.set_ylim(bp[..., b].mean() - 1.0, bp[..., b].mean() + 0.8)
    axes[0].set_ylabel("log10 band gücü")
    axes[0].legend()
    fig.suptitle("Train katılımcıları: koşula göre ortalama log band gücü (±SE)")
    _save(fig, path)


def plot_confusion(cm, class_names, title, path: Path, normalize=True):
    cm = np.asarray(cm, dtype=float)
    disp = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    fig, ax = plt.subplots(figsize=(3.6 + 0.5 * len(class_names), 3.2 + 0.4 * len(class_names)))
    im = ax.imshow(disp, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{int(cm[i, j])}\n({disp[i, j]:.2f})", ha="center", va="center",
                    color="white" if disp[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30)
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, path)


def plot_roc(preds: dict, stage: str, class_names, title, path: Path):
    """ROC curves for both models; binary -> one curve each, multiclass -> OvR."""
    labels = list(range(len(class_names)))
    if len(labels) == 2:
        fig, ax = plt.subplots(figsize=(4.5, 4.2))
        for model_name, p in preds.items():
            y, s = p[stage]["y"], p[stage]["scores"]
            if len(np.unique(y)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y, s)
            ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("Yanlış pozitif oranı")
        ax.set_ylabel("Doğru pozitif oranı")
        ax.legend(loc="lower right")
        ax.set_title(title, fontsize=9)
    else:
        fig, axes = plt.subplots(1, len(preds), figsize=(4.5 * len(preds), 4.2))
        for ax, (model_name, p) in zip(np.atleast_1d(axes), preds.items()):
            y, s = p[stage]["y"], scores_to_proba_like(p[stage]["scores"])
            yb = label_binarize(y, classes=labels)
            for k, name in enumerate(class_names):
                if yb[:, k].min() == yb[:, k].max():
                    continue
                fpr, tpr, _ = roc_curve(yb[:, k], s[:, k])
                ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax.set_title(f"{model_name} - {title} (OvR)", fontsize=9)
            ax.set_xlabel("Yanlış pozitif oranı")
            ax.set_ylabel("Doğru pozitif oranı")
            ax.legend(loc="lower right", fontsize=7)
    _save(fig, path)


def plot_model_comparison(summary: pd.DataFrame, experiment: str, path: Path):
    metrics = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
               "f1_macro", "roc_auc"]
    d = summary[(summary["experiment"] == experiment) & (summary["level"] == "window")]
    stages = ["validation(fit=train)", "test(fit=train+val)"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, stage in zip(axes, stages):
        x = np.arange(len(metrics))
        for i, model in enumerate(["SVM", "LDA"]):
            row = d[(d["stage"] == stage) & (d["model"] == model)]
            if row.empty:
                continue
            vals = row.iloc[0][metrics].astype(float).to_numpy()
            bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=model)
            ax.bar_label(bars, fmt="%.2f", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=20)
        ax.set_ylim(0, 1.05)
        ax.axhline(0.5 if "exp1" in experiment or "binary" in experiment else 1 / 3,
                   color="gray", ls=":", lw=0.8)
        ax.set_title(stage)
        ax.legend()
    fig.suptitle(f"{experiment}: SVM vs LDA (pencere düzeyi)")
    _save(fig, path)


def plot_svm_grid(selection: pd.DataFrame, experiment: str, path: Path):
    d = selection[selection["model"] == "SVM"].copy()
    d["C"] = d["params"].map(lambda s: json.loads(s)["C"])
    d["gamma"] = d["params"].map(lambda s: str(json.loads(s)["gamma"]))
    fsets = list(d["feature_set"].unique())
    fig, axes = plt.subplots(1, len(fsets), figsize=(5 * len(fsets), 3.4))
    for ax, fs in zip(np.atleast_1d(axes), fsets):
        piv = d[d["feature_set"] == fs].pivot(index="C", columns="gamma",
                                              values="val_balanced_accuracy")
        im = ax.imshow(piv.to_numpy(), cmap="viridis", aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.iat[i, j]:.3f}", ha="center", va="center",
                        color="w", fontsize=7)
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(piv.shape[0]))
        ax.set_yticklabels(piv.index)
        ax.set_xlabel("gamma")
        ax.set_ylabel("C")
        ax.set_title(f"SVM validation BA - {fs}")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(experiment)
    _save(fig, path)


def plot_lda_grid(selection: pd.DataFrame, experiment: str, path: Path):
    d = selection[selection["model"] == "LDA"].copy()
    d["shrinkage"] = d["params"].map(lambda s: str(json.loads(s)["shrinkage"]))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for fs, g in d.groupby("feature_set"):
        ax.plot(g["shrinkage"], g["val_balanced_accuracy"], marker="o", label=fs)
    ax.set_xlabel("shrinkage")
    ax.set_ylabel("validation balanced accuracy")
    ax.set_title(f"LDA düzenlileştirme araması - {experiment}")
    ax.legend()
    _save(fig, path)


def plot_per_subject_test(preds: dict, experiment: str, path: Path):
    """Test balanced accuracy per unseen participant (window level)."""
    import warnings
    from sklearn.metrics import balanced_accuracy_score, accuracy_score
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    subjects = None
    for i, (model, p) in enumerate(preds.items()):
        t = p["test"]
        df = pd.DataFrame({"s": t["subject_id"], "y": t["y"], "p": t["pred"]})
        vals = df.groupby("s").apply(
            lambda g: balanced_accuracy_score(g["y"], g["p"]) if g["y"].nunique() > 1
            else accuracy_score(g["y"], g["p"]), include_groups=False)
        subjects = vals.index.to_numpy()
        ax.bar(np.arange(len(vals)) + (i - 0.5) * 0.38, vals.to_numpy(), 0.38, label=model)
    ax.set_xticks(range(len(subjects)))
    ax.set_xticklabels([f"sub{s:02d}" for s in subjects])
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title(f"{experiment}: test katılımcısı bazında başarım")
    ax.legend()
    _save(fig, path)
