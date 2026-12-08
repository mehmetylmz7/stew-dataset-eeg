"""EEG kayıtlarını bulma, yükleme ve doğrulama (EEG file discovery / loading)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config

logger = logging.getLogger(__name__)
_PATTERN = re.compile(config.FILENAME_PATTERN)


@dataclass
class RecordingInfo:
    """Metadata for a single EEG recording file."""
    subject_id: int
    condition: str          # "lo" | "hi"
    path: Path
    label: int = field(init=False)

    def __post_init__(self) -> None:
        self.label = config.CONDITIONS[self.condition]

    @property
    def recording_id(self) -> str:
        return f"sub{self.subject_id:02d}_{self.condition}"


def parse_filename(name: str) -> tuple[int, str] | None:
    """Return (subject_id, condition) for valid STEW filenames, else None."""
    m = _PATTERN.match(name)
    if m is None:
        return None
    return int(m.group(1)), m.group(2)


def discover_recordings(data_dir: Path = config.DATA_DIR) -> list[RecordingInfo]:
    """List all EEG recording files following the subXX_(hi|lo).txt pattern."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Veri klasörü bulunamadı: {data_dir}")
    recs: list[RecordingInfo] = []
    for p in sorted(data_dir.iterdir()):
        parsed = parse_filename(p.name)
        if parsed is None:
            continue
        sid, cond = parsed
        recs.append(RecordingInfo(sid, cond, p))
    return recs


class InvalidRecordingError(ValueError):
    """Raised when an EEG file cannot be used."""


def load_recording(path: Path, n_channels: int = config.EXPECTED_N_CHANNELS,
                   min_samples: int = config.WINDOW_SAMPLES) -> np.ndarray:
    """Load a whitespace-delimited EEG text file -> array (n_samples, n_channels).

    Raises InvalidRecordingError on empty/corrupted/non-finite/ill-shaped data.
    The original file is opened read-only and never modified.
    """
    try:
        data = np.loadtxt(path, dtype=np.float64)
    except Exception as exc:  # noqa: BLE001
        raise InvalidRecordingError(f"{path.name}: okunamadı ({exc})") from exc
    if data.ndim != 2:
        raise InvalidRecordingError(f"{path.name}: 2B değil (shape={data.shape})")
    if data.shape[1] != n_channels:
        raise InvalidRecordingError(
            f"{path.name}: {data.shape[1]} kanal (beklenen {n_channels})")
    if data.shape[0] < min_samples:
        raise InvalidRecordingError(
            f"{path.name}: yalnızca {data.shape[0]} örnek (< {min_samples})")
    if not np.all(np.isfinite(data)):
        raise InvalidRecordingError(f"{path.name}: NaN/Inf değer içeriyor")
    if np.any(np.std(data, axis=0) == 0):
        raise InvalidRecordingError(f"{path.name}: sabit (düz) kanal içeriyor")
    return data


def load_all_recordings(recordings: list[RecordingInfo]
                        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load all recordings; return (valid data dict, invalid reasons dict)."""
    data: dict[str, np.ndarray] = {}
    invalid: dict[str, str] = {}
    for rec in recordings:
        try:
            data[rec.recording_id] = load_recording(rec.path)
        except InvalidRecordingError as exc:
            logger.warning("Geçersiz kayıt atlandı: %s", exc)
            invalid[rec.recording_id] = str(exc)
    return data, invalid
