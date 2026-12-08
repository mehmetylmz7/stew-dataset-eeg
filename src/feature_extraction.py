"""Pencere başına EEG öznitelik çıkarımı.

Öznitelik grupları
- bandpower (56): her kanal için log10 mutlak band gücü (delta/theta/alpha/beta),
  Welch PSD'nin ilgili frekans aralığında trapez integrali.
- full (126): bandpower + kanal başına std, log Hjorth aktivite, Hjorth
  mobilite, Hjorth karmaşıklık ve Shannon entropisi.

Ortalama (mean) özniteliği eklenmedi: 1-30 Hz filtreden sonra her pencerenin
ortalaması ~0'dır ve bilgi taşımaz. Varyans, Hjorth aktivitesine eşittir;
tekrarı önlemek için ayrıca eklenmedi.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch

from . import config

EXTRA_FEATURES = ["std", "log_hjorth_activity", "hjorth_mobility",
                  "hjorth_complexity", "shannon_entropy"]


def welch_psd(windows: np.ndarray, fs: float = config.SAMPLING_FREQUENCY):
    """windows: (n_windows, n_samples, n_channels) -> freqs, psd (n_w, n_ch, n_f)."""
    freqs, psd = welch(windows, fs=fs, nperseg=config.WELCH_NPERSEG,
                       noverlap=config.WELCH_NOVERLAP, axis=1, detrend="constant")
    # welch returns (n_windows, n_freqs, n_channels) -> move freq to last axis
    return freqs, np.moveaxis(psd, 1, -1)


def band_powers(freqs: np.ndarray, psd: np.ndarray, bands=config.FREQ_BANDS) -> np.ndarray:
    """Absolute band power per channel -> (n_windows, n_channels, n_bands)."""
    out = []
    for lo, hi in bands.values():
        mask = (freqs >= lo) & (freqs <= hi)
        out.append(trapezoid(psd[..., mask], freqs[mask], axis=-1))
    return np.stack(out, axis=-1)


def hjorth_parameters(windows: np.ndarray):
    """Hjorth activity, mobility, complexity per channel -> 3 x (n_w, n_ch)."""
    d1 = np.diff(windows, axis=1)
    d2 = np.diff(d1, axis=1)
    var0 = np.var(windows, axis=1)
    var1 = np.var(d1, axis=1)
    var2 = np.var(d2, axis=1)
    mobility = np.sqrt(var1 / (var0 + config.LOG_EPS))
    mobility_d1 = np.sqrt(var2 / (var1 + config.LOG_EPS))
    complexity = mobility_d1 / (mobility + config.LOG_EPS)
    return var0, mobility, complexity


def shannon_entropy(windows: np.ndarray, bins: int = config.ENTROPY_BINS) -> np.ndarray:
    """Amplitude-histogram Shannon entropy (bits) per window/channel."""
    n_w, _, n_ch = windows.shape
    out = np.empty((n_w, n_ch))
    for i in range(n_w):
        for c in range(n_ch):
            counts, _ = np.histogram(windows[i, :, c], bins=bins)
            p = counts[counts > 0] / counts.sum()
            out[i, c] = -np.sum(p * np.log2(p))
    return out


def feature_names(channels=config.CHANNEL_NAMES, feature_set: str = "full") -> list[str]:
    names = [f"{ch}_{band}_logpow" for ch in channels for band in config.FREQ_BANDS]
    if feature_set == "full":
        names += [f"{ch}_{feat}" for feat in EXTRA_FEATURES for ch in channels]
    return names


def extract_features(windows: np.ndarray) -> np.ndarray:
    """Return the FULL feature matrix (n_windows, 126); 'bandpower' = first 56 cols."""
    freqs, psd = welch_psd(windows)
    bp = np.log10(band_powers(freqs, psd) + config.LOG_EPS)      # (n, ch, band)
    bp_flat = bp.reshape(bp.shape[0], -1)                         # ch-major order
    activity, mobility, complexity = hjorth_parameters(windows)
    std = np.sqrt(activity)
    ent = shannon_entropy(windows)
    extra = np.concatenate([std, np.log10(activity + config.LOG_EPS), mobility,
                            complexity, ent], axis=1)
    feats = np.concatenate([bp_flat, extra], axis=1)
    if not np.all(np.isfinite(feats)):
        raise ValueError("Öznitelik matrisinde sonlu olmayan değer var")
    return feats


def select_feature_set(X: np.ndarray, feature_set: str) -> np.ndarray:
    n_bp = len(config.CHANNEL_NAMES) * len(config.FREQ_BANDS)
    if feature_set == "bandpower":
        return X[:, :n_bp]
    if feature_set == "full":
        return X
    raise ValueError(f"Bilinmeyen öznitelik kümesi: {feature_set}")
