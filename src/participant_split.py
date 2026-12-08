"""Katılımcı düzeyinde Train / Validation / Test ayrımı ve sızıntı kontrolleri.

Ayrım, EEG pencereleri oluşturulmadan ÖNCE yalnızca katılımcı ID'leri
üzerinde yapılır. Bir katılımcının hi ve lo kayıtlarının tamamı tek bir
kümeye düşer.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from . import config

logger = logging.getLogger(__name__)


@dataclass
class ParticipantSplit:
    train: list[int]
    validation: list[int]
    test: list[int]
    seed: int
    strata: dict[int, str]

    def as_dict(self) -> dict:
        return asdict(self)

    def split_of(self, subject_id: int) -> str:
        for name in ("train", "validation", "test"):
            if subject_id in getattr(self, name):
                return name
        raise KeyError(subject_id)


def _largest_remainder(counts: dict[str, int], total_target: int, n_total: int
                       ) -> dict[str, int]:
    """Proportionally allocate `total_target` slots over strata."""
    quotas = {k: c * total_target / n_total for k, c in counts.items()}
    alloc = {k: int(np.floor(q)) for k, q in quotas.items()}
    rest = total_target - sum(alloc.values())
    order = sorted(quotas, key=lambda k: (quotas[k] - alloc[k], counts[k]), reverse=True)
    for k in order[:rest]:
        alloc[k] += 1
    return alloc


def stratified_participant_split(subject_ids: list[int], strata: dict[int, str],
                                 n_val: int = config.N_VAL_SUBJECTS,
                                 n_test: int = config.N_TEST_SUBJECTS,
                                 seed: int = config.RANDOM_SEED) -> ParticipantSplit:
    """Split participants into disjoint train/validation/test sets.

    Stratification is performed on a participant-level stratum (e.g. the
    subjective SIMKAP rating group) so that the rating-based experiment keeps
    a reasonable class distribution in every split. Condition classes (hi/lo)
    are automatically balanced because every participant contributes one
    recording of each condition.
    """
    subject_ids = sorted(int(s) for s in subject_ids)
    if len(set(subject_ids)) != len(subject_ids):
        raise ValueError("Tekrarlanan katılımcı ID'leri")
    if n_val + n_test >= len(subject_ids):
        raise ValueError("Train için yeterli katılımcı kalmıyor")
    rng = np.random.default_rng(seed)

    groups: dict[str, list[int]] = {}
    for s in subject_ids:
        groups.setdefault(strata[s], []).append(s)
    groups = {k: list(rng.permutation(v)) for k, v in sorted(groups.items())}
    counts = {k: len(v) for k, v in groups.items()}
    n = len(subject_ids)

    test_alloc = _largest_remainder(counts, n_test, n)
    remaining = {k: counts[k] - test_alloc[k] for k in counts}
    val_alloc = _largest_remainder(remaining, n_val, n - n_test)

    train, val, test = [], [], []
    for k, members in groups.items():
        t, v = test_alloc[k], val_alloc[k]
        test += members[:t]
        val += members[t:t + v]
        train += members[t + v:]
    split = ParticipantSplit(sorted(map(int, train)), sorted(map(int, val)),
                             sorted(map(int, test)), seed,
                             {int(s): strata[s] for s in subject_ids})
    assert_no_leakage(split, subject_ids)
    return split


def assert_no_leakage(split: ParticipantSplit, all_subjects: list[int],
                      recordings: list | None = None) -> None:
    """Automatic leakage checks (raise AssertionError on any violation)."""
    tr, va, te = set(split.train), set(split.validation), set(split.test)
    assert tr.isdisjoint(va), f"Train/Validation kesişiyor: {tr & va}"
    assert tr.isdisjoint(te), f"Train/Test kesişiyor: {tr & te}"
    assert va.isdisjoint(te), f"Validation/Test kesişiyor: {va & te}"
    assert not (te & (tr | va)), "Test katılımcısı train/validation içinde!"
    union = tr | va | te
    assert union == set(all_subjects), (
        f"Her katılımcı tam olarak bir kümede olmalı. Eksik: {set(all_subjects) - union}, "
        f"Fazla: {union - set(all_subjects)}")
    assert len(tr) + len(va) + len(te) == len(set(all_subjects))
    if recordings is not None:
        by_subject: dict[int, set[str]] = {}
        for rec in recordings:
            by_subject.setdefault(rec.subject_id, set()).add(split.split_of(rec.subject_id))
        for sid, sets in by_subject.items():
            assert len(sets) == 1, f"sub{sid:02d} hi/lo kayıtları farklı kümelerde: {sets}"


def assert_window_level_isolation(subject_ids_per_set: dict[str, np.ndarray]) -> None:
    """Check that subject IDs attached to windows never cross splits."""
    names = list(subject_ids_per_set)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(np.unique(subject_ids_per_set[a])) & set(np.unique(subject_ids_per_set[b]))
            assert not inter, f"Pencere düzeyinde sızıntı {a}/{b}: {sorted(inter)}"


def save_split(split: ParticipantSplit, out_dir: Path = config.SPLITS_DIR,
               extra: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in (("train", split.train), ("validation", split.validation),
                      ("test", split.test)):
        with open(out_dir / f"{name}_subjects.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(str(i) for i in ids) + "\n")
    payload = {
        "strategy": "participant-independent stratified hold-out (train/validation/test)",
        "random_seed": split.seed,
        "n_train": len(split.train), "n_validation": len(split.validation),
        "n_test": len(split.test),
        "train_subjects": split.train, "validation_subjects": split.validation,
        "test_subjects": split.test,
        "stratum_per_subject": {str(k): v for k, v in split.strata.items()},
    }
    if extra:
        payload.update(extra)
    with open(out_dir / "split_config.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def load_split(out_dir: Path = config.SPLITS_DIR) -> ParticipantSplit:
    with open(out_dir / "split_config.json", "r", encoding="utf-8") as fh:
        p = json.load(fh)
    return ParticipantSplit(p["train_subjects"], p["validation_subjects"],
                            p["test_subjects"], p["random_seed"],
                            {int(k): v for k, v in p["stratum_per_subject"].items()})
