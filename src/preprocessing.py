"""EEG ön işleme: band geçiren filtre ve sabit uzunlukta pencereleme.

Not: Filtre katsayıları sabittir (veriden tahmin edilmez); her kayda ayrı
ayrı uygulanır. Bu nedenle filtreleme katılımcılar arasında bilgi taşımaz.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import config


def design_bandpass(low: float = config.BANDPASS_LOW, high: float = config.BANDPASS_HIGH,
                    fs: float = config.SAMPLING_FREQUENCY, order: int = config.FILTER_ORDER):
    """Butterworth band-pass filter in second-order sections form."""
    return butter(order, [low, high], btype="bandpass", fs=fs, output="sos")


def bandpass_filter(data: np.ndarray, sos=None) -> np.ndarray:
    """Zero-phase band-pass filter along time axis. data: (n_samples, n_channels)."""
    if sos is None:
        sos = design_bandpass()
    # Remove per-channel DC (Emotiv offset ~4000 µV) before filtering to
    # minimise edge transients; the band-pass would remove it anyway.
    centered = data - data.mean(axis=0, keepdims=True)
    return sosfiltfilt(sos, centered, axis=0)


@dataclass
class WindowingResult:
    windows: np.ndarray        # (n_windows, window_samples, n_channels)
    n_discarded_samples: int


def segment_windows(data: np.ndarray, window_samples: int = config.WINDOW_SAMPLES
                    ) -> WindowingResult:
    """Split a recording into non-overlapping windows; drop the incomplete tail."""
    n_samples, n_channels = data.shape
    n_windows = n_samples // window_samples
    if n_windows == 0:
        raise ValueError("Kayıt, bir pencereden daha kısa")
    used = n_windows * window_samples
    windows = data[:used].reshape(n_windows, window_samples, n_channels)
    return WindowingResult(windows, n_samples - used)


def preprocess_recording(data: np.ndarray, apply_filter: bool = True) -> WindowingResult:
    """Full per-recording preprocessing: (optional) filtering + windowing."""
    x = bandpass_filter(data) if apply_filter else data
    return segment_windows(x)
