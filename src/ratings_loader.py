"""ratings.txt okuma ve kayıtlarla eşleştirme (subjective rating loading).

Gözlemlenen biçim (inspection ile doğrulandı): başlıksız, virgülle ayrılmış
3 sütun -> `subject_id, rating_lo, rating_hi`. STEW dokümantasyonuna göre
2. sütun dinlenme (lo) koşulu, 3. sütun SIMKAP çoklu görev (hi) koşulu için
9'lu ölçekte öznel iş yükü puanıdır. Bu yorum, tüm satırlarda
rating_lo <= rating_hi olması ile de tutarlıdır (inspection raporunda
kontrol edilir).
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from . import config

logger = logging.getLogger(__name__)

RATING_MIN, RATING_MAX = 1, 9


def load_ratings(path: Path = config.RATINGS_FILE) -> tuple[pd.DataFrame, list[str]]:
    """Parse ratings.txt -> DataFrame[subject_id, rating_lo, rating_hi].

    Rows that are malformed or out of the 1-9 range are dropped and reported
    (never imputed). Returns (dataframe, list_of_problem_messages).
    """
    problems: list[str] = []
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 3:
                problems.append(f"Satır {lineno}: 3 sütun bekleniyordu -> '{line}'")
                continue
            try:
                sid, r_lo, r_hi = (int(float(p)) for p in parts)
            except ValueError:
                problems.append(f"Satır {lineno}: sayısal değil -> '{line}'")
                continue
            if not all(RATING_MIN <= r <= RATING_MAX for r in (r_lo, r_hi)):
                problems.append(f"Satır {lineno}: 1-9 aralığı dışında -> '{line}'")
                continue
            rows.append((sid, r_lo, r_hi))
    df = pd.DataFrame(rows, columns=["subject_id", "rating_lo", "rating_hi"])
    dup = df["subject_id"].duplicated(keep=False)
    if dup.any():
        problems.append(f"Tekrarlanan katılımcı ID: {sorted(df.loc[dup, 'subject_id'].unique())}"
                        " -> bu katılımcılar dışlandı")
        df = df[~dup]
    return df.sort_values("subject_id").reset_index(drop=True), problems


def ratings_lookup(df: pd.DataFrame) -> dict[tuple[int, str], int]:
    """Map (subject_id, condition) -> rating."""
    out: dict[tuple[int, str], int] = {}
    for r in df.itertuples(index=False):
        out[(int(r.subject_id), "lo")] = int(r.rating_lo)
        out[(int(r.subject_id), "hi")] = int(r.rating_hi)
    return out


def rating_to_class(rating: int) -> int:
    """Map a 1-9 rating to the 3-class label (low=0, moderate=1, high=2)."""
    for name, (lo, hi) in config.RATING_CLASS_BOUNDS.items():
        if lo <= rating <= hi:
            return config.RATING_CLASS_LABELS[name]
    raise ValueError(f"Geçersiz puan: {rating}")


def missing_rating_subjects(df: pd.DataFrame, subject_ids: list[int]) -> list[int]:
    """Subjects with EEG recordings but no valid rating."""
    rated = set(df["subject_id"].astype(int))
    return sorted(s for s in subject_ids if s not in rated)
