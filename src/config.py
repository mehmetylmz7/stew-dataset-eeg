"""Merkezi proje yapılandırması (Central project configuration).

Tüm yollar, sabitler ve hiperparametre ızgaraları burada tanımlanır.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "STEW Dataset"
RATINGS_FILE = DATA_DIR / "ratings.txt"

RESULTS_DIR = PROJECT_ROOT / "results"
SPLITS_DIR = RESULTS_DIR / "splits"
FEATURES_DIR = RESULTS_DIR / "features"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"
REPORTS_DIR = RESULTS_DIR / "reports"
LOGS_DIR = RESULTS_DIR / "logs"

ALL_RESULT_DIRS = [SPLITS_DIR, FEATURES_DIR, TABLES_DIR, FIGURES_DIR,
                   MODELS_DIR, REPORTS_DIR, LOGS_DIR]

# --------------------------------------------------------------------------
# Dataset constants (verified against files by src/inspection.py)
# --------------------------------------------------------------------------
EXPECTED_N_SUBJECTS = 48
EXPECTED_N_CHANNELS = 14
SAMPLING_FREQUENCY = 128  # Hz (STEW / Emotiv EPOC documentation)
# Emotiv EPOC 14-channel montage in the column order of the STEW files
CHANNEL_NAMES = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
                 "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
CONDITIONS = {"lo": 0, "hi": 1}
FILENAME_PATTERN = r"^sub(\d{2})_(hi|lo)\.txt$"

# --------------------------------------------------------------------------
# Reproducibility & splitting
# --------------------------------------------------------------------------
RANDOM_SEED = 42
N_TEST_SUBJECTS = 7
N_VAL_SUBJECTS = 7  # remaining (34) -> train

# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
BANDPASS_LOW = 1.0   # Hz
BANDPASS_HIGH = 30.0  # Hz
FILTER_ORDER = 4      # Butterworth order (applied zero-phase -> effective 8)
WINDOW_SECONDS = 4
WINDOW_SAMPLES = WINDOW_SECONDS * SAMPLING_FREQUENCY  # 512

# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------
WELCH_NPERSEG = 256   # 2 s segments -> 0.5 Hz resolution
WELCH_NOVERLAP = 128  # 50 % overlap
FREQ_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
ENTROPY_BINS = 32
LOG_EPS = 1e-12

# Feature sets evaluated as part of model selection (on VALIDATION only)
FEATURE_SETS = ["bandpower", "full"]

# --------------------------------------------------------------------------
# Subjective rating classification (Experiment 2)
# --------------------------------------------------------------------------
# 9-point scale; 3-class boundaries following Lim et al. (2018), STEW paper
RATING_CLASS_BOUNDS = {"low": (1, 3), "moderate": (4, 6), "high": (7, 9)}
RATING_CLASS_LABELS = {"low": 0, "moderate": 1, "high": 2}
# Supplementary binary experiment on SIMKAP (hi) recordings only
HI_ONLY_BINARY_THRESHOLD = 7  # rating >= 7 -> "high" (1), <= 6 -> "not high" (0)

# --------------------------------------------------------------------------
# Hyperparameter grids (searched on VALIDATION participants only)
# --------------------------------------------------------------------------
SVM_PARAM_GRID = {
    "C": [0.01, 0.1, 1.0, 10.0, 100.0],
    "gamma": ["scale", 0.001, 0.01, 0.1],
}
LDA_PARAM_GRID = {
    "shrinkage": ["auto", 0.01, 0.1, 0.3, 0.5, 0.7, 0.9],
}
SELECTION_METRIC = "balanced_accuracy"  # tie-break: macro_f1
