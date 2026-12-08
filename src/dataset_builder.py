"""Kayıtlardan pencere düzeyinde öznitelik veri setinin oluşturulması.

Her pencere; katılımcı ID, koşul, kayıt ID, pencere sırası, öznel puan ve
katılımcının ait olduğu küme (train/validation/test) bilgisini taşır.
Katılımcı ID'si ve puan, model girdisi olarak KULLANILMAZ (yalnızca meta veri).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config
from .data_loader import RecordingInfo, load_recording, InvalidRecordingError
from .feature_extraction import extract_features
from .participant_split import ParticipantSplit
from .preprocessing import preprocess_recording

logger = logging.getLogger(__name__)

ARTIFACT_THRESHOLD_UV = 200.0  # only reported, windows are NOT removed


def build_window_dataset(recordings: list[RecordingInfo], split: ParticipantSplit,
                         ratings: dict[tuple[int, str], int], apply_filter: bool = True):
    """Return (X_full, meta_df, preprocessing_log_df, invalid_dict)."""
    X_parts, meta_rows, log_rows, invalid = [], [], [], {}
    for rec in recordings:
        try:
            raw = load_recording(rec.path)
        except InvalidRecordingError as exc:
            invalid[rec.recording_id] = str(exc)
            logger.warning("Atlandı: %s", exc)
            continue
        wres = preprocess_recording(raw, apply_filter=apply_filter)
        feats = extract_features(wres.windows)
        max_abs = np.abs(wres.windows).max(axis=(1, 2))
        X_parts.append(feats)
        rating = ratings.get((rec.subject_id, rec.condition))
        for w in range(wres.windows.shape[0]):
            meta_rows.append({
                "subject_id": rec.subject_id,
                "condition": rec.condition,
                "condition_label": rec.label,
                "recording_id": rec.recording_id,
                "window_index": w,
                "rating": np.nan if rating is None else rating,
                "split": split.split_of(rec.subject_id),
                "max_abs_amplitude": float(max_abs[w]),
            })
        log_rows.append({
            "recording_id": rec.recording_id,
            "n_samples": raw.shape[0],
            "n_windows": wres.windows.shape[0],
            "n_discarded_samples": wres.n_discarded_samples,
            "discarded_seconds": wres.n_discarded_samples / config.SAMPLING_FREQUENCY,
            "n_windows_max_abs_gt_200uV": int((max_abs > ARTIFACT_THRESHOLD_UV).sum()),
        })
    X = np.vstack(X_parts)
    meta = pd.DataFrame(meta_rows)
    meta["rating"] = meta["rating"].astype("Int64")
    return X, meta, pd.DataFrame(log_rows), invalid
