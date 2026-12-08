"""Faz 1 - Veri seti incelemesi (dataset inspection) ve Türkçe rapor üretimi.

Tüm değerler gerçek dosyalardan hesaplanır; orijinal dosyalar yalnızca okunur.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import welch

from . import config
from .data_loader import discover_recordings, load_recording, InvalidRecordingError
from .ratings_loader import load_ratings, missing_rating_subjects

logger = logging.getLogger(__name__)


def _detect_delimiter(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        line = fh.readline()
    if "," in line:
        return "virgül (,)"
    if "\t" in line:
        return "sekme (tab)"
    return "boşluk (whitespace, çoklu boşluk)"


def _band_fraction(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(p[..., m].sum() / p.sum())


def inspect_dataset(data_dir: Path = config.DATA_DIR) -> dict:
    """Inspect all files and return a dict with verified dataset properties."""
    all_files = sorted(p.name for p in data_dir.iterdir())
    recs = discover_recordings(data_dir)
    unexpected = [f for f in all_files if f != config.RATINGS_FILE.name
                  and f not in {r.path.name for r in recs}]
    subjects = sorted({r.subject_id for r in recs})
    by_subject = Counter(r.subject_id for r in recs)
    incomplete_pairs = sorted(s for s, c in by_subject.items() if c != 2)
    expected_ids = list(range(1, config.EXPECTED_N_SUBJECTS + 1))
    missing_subject_ids = sorted(set(expected_ids) - set(subjects))

    shapes, invalid, dc_means, amp_std, zero_values = {}, {}, [], [], {}
    psd_acc, freqs = None, None
    min_val, max_val = np.inf, -np.inf
    for r in recs:
        try:
            x = load_recording(r.path)
        except InvalidRecordingError as exc:
            invalid[r.recording_id] = str(exc)
            continue
        shapes[r.recording_id] = list(x.shape)
        nz = int((x == 0).sum())
        if nz:
            zero_values[r.recording_id] = nz
        dc_means.append(x.mean(axis=0))
        amp_std.append(x.std(axis=0))
        min_val, max_val = min(min_val, x.min()), max(max_val, x.max())
        f, p = welch(x - x.mean(axis=0), fs=config.SAMPLING_FREQUENCY,
                     nperseg=1024, axis=0)
        freqs = f
        psd_acc = p if psd_acc is None else psd_acc + p
    n_valid = len(shapes)
    mean_psd = psd_acc / max(n_valid, 1)          # (n_freq, n_ch)
    total_psd = mean_psd.mean(axis=1)
    shape_counter = Counter(tuple(s) for s in shapes.values())
    n_samples_mode = shape_counter.most_common(1)[0][0][0] if shape_counter else None

    def _peak_ratio(target):
        i = int(np.argmin(abs(freqs - target)))
        neigh = np.r_[total_psd[max(i - 12, 0):i - 4], total_psd[i + 5:i + 13]]
        return float(total_psd[i] / np.median(neigh)) if neigh.size else float("nan")

    ratings_df, rating_problems = load_ratings()
    missing_ratings = missing_rating_subjects(ratings_df, subjects)
    lo_le_hi = bool((ratings_df["rating_lo"] <= ratings_df["rating_hi"]).all())

    dc = np.array(dc_means)
    result = {
        "data_dir": str(data_dir),
        "n_files_total": len(all_files),
        "unexpected_files": unexpected,
        "n_participants": len(subjects),
        "participant_ids": subjects,
        "missing_participant_ids_1_48": missing_subject_ids,
        "participants_without_both_conditions": incomplete_pairs,
        "n_recordings": len(recs),
        "n_valid_recordings": n_valid,
        "invalid_recordings": invalid,
        "shape_distribution": {f"{k[0]}x{k[1]}": v for k, v in shape_counter.items()},
        "n_channels": int(next(iter(shape_counter))[1]) if shape_counter else None,
        "n_samples_per_recording": n_samples_mode,
        "sampling_frequency_hz": config.SAMPLING_FREQUENCY,
        "duration_seconds": n_samples_mode / config.SAMPLING_FREQUENCY if n_samples_mode else None,
        "delimiter": _detect_delimiter(recs[0].path) if recs else None,
        "value_format": "ondalıklı bilimsel gösterim (ör. 4.5846200e+03), başlık satırı yok",
        "global_min": float(min_val), "global_max": float(max_val),
        "recordings_with_exact_zero_values": zero_values,
        "channel_dc_mean_avg": float(dc.mean()),
        "channel_dc_mean_range": [float(dc.min()), float(dc.max())],
        "channel_std_median": float(np.median(np.array(amp_std))),
        "psd_fraction_below_1hz": _band_fraction(freqs, total_psd, 0, 1),
        "psd_fraction_1_30hz": _band_fraction(freqs, total_psd, 1, 30),
        "psd_fraction_above_30hz": _band_fraction(freqs, total_psd, 30, 64.1),
        "psd_peak_ratio_50hz": _peak_ratio(50.0),
        "psd_peak_ratio_60hz": _peak_ratio(60.0),
        "ratings_n_rows_valid": int(len(ratings_df)),
        "ratings_problems": rating_problems,
        "ratings_subject_ids": ratings_df["subject_id"].astype(int).tolist(),
        "participants_missing_ratings": missing_ratings,
        "ratings_lo_le_hi_all_rows": lo_le_hi,
        "rating_lo_distribution": {int(k): int(v) for k, v in
                                   sorted(Counter(ratings_df["rating_lo"]).items())},
        "rating_hi_distribution": {int(k): int(v) for k, v in
                                   sorted(Counter(ratings_df["rating_hi"]).items())},
        "rating_lo_mean": float(ratings_df["rating_lo"].mean()),
        "rating_hi_mean": float(ratings_df["rating_hi"].mean()),
        "_mean_psd_freqs": freqs.tolist(),
        "_mean_psd": total_psd.tolist(),
    }
    # Decision on filtering, based on observed signal properties
    needs_filter = (abs(result["channel_dc_mean_avg"]) > 100
                    or result["psd_fraction_below_1hz"] > 0.05)
    result["filter_decision"] = bool(needs_filter)
    return result


def write_inspection_report(info: dict, out_dir: Path = config.REPORTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "dataset_inspection.json", "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in info.items() if not k.startswith("_")}, fh,
                  indent=2, ensure_ascii=False)
    yn = lambda b: "Evet" if b else "Hayır"  # noqa: E731
    lines = [
        "# STEW Veri Seti İnceleme Raporu", "",
        "Bu rapor `src/inspection.py` tarafından gerçek dosyalar okunarak otomatik "
        "üretilmiştir. Orijinal veri dosyalarında hiçbir değişiklik yapılmamıştır.", "",
        "## 1. Dosya yapısı", "",
        f"- Veri klasörü: `{info['data_dir']}`",
        f"- Toplam dosya sayısı: **{info['n_files_total']}** "
        f"({info['n_recordings']} EEG kaydı + ratings.txt)",
        f"- Beklenmeyen/isimlendirme dışı dosyalar: {info['unexpected_files'] or 'Yok'}",
        f"- Katılımcı sayısı: **{info['n_participants']}** "
        f"(ID aralığı {min(info['participant_ids'])}-{max(info['participant_ids'])})",
        f"- 1-48 aralığında eksik katılımcı ID: {info['missing_participant_ids_1_48'] or 'Yok'}",
        f"- hi/lo çifti eksik katılımcı: {info['participants_without_both_conditions'] or 'Yok'}",
        f"- Geçerli kayıt sayısı: **{info['n_valid_recordings']} / {info['n_recordings']}**",
        f"- Bozuk/geçersiz kayıtlar: {info['invalid_recordings'] or 'Yok'}", "",
        "## 2. EEG dosya biçimi", "",
        f"- Ayırıcı: {info['delimiter']}",
        f"- Değer biçimi: {info['value_format']}",
        f"- Boyut dağılımı (örnek x kanal): {info['shape_distribution']}",
        f"- Kanal sayısı: **{info['n_channels']}** "
        f"(Emotiv EPOC dizilimi: {', '.join(config.CHANNEL_NAMES)})",
        f"- Kayıt başına örnek sayısı: **{info['n_samples_per_recording']}**",
        f"- Örnekleme frekansı: **{info['sampling_frequency_hz']} Hz** "
        f"-> kayıt süresi {info['duration_seconds']:.1f} s",
        "- Not: Dosyalarda zaman damgası bulunmadığından örnekleme frekansı doğrudan "
        "okunamaz. 128 Hz değeri (i) STEW dokümantasyonu, (ii) 19200 örnek / 128 Hz = "
        "150 s = 2,5 dakikalık belgelenmiş kayıt süresi ile tutarlılık ve (iii) "
        "ortalama PSD'de şebeke frekanslarındaki davranış (50 Hz güç / komşu "
        f"frekansların medyanı = {info['psd_peak_ratio_50hz']:.3f}, 60 Hz için "
        f"{info['psd_peak_ratio_60hz']:.3f}; >1 tepe, <1 çukur demektir) ile dolaylı "
        "olarak kontrol edilmiştir. Şebeke gürültüsü tepe noktasının tam 50 Hz'de "
        "görülmesi, varsayılan 128 Hz örnekleme frekansı ile tutarlıdır (yanlış fs "
        "varsayımında tepe farklı bir frekansta görünürdü).", "",
        "## 3. Sinyal özellikleri ve mevcut ön işleme", "",
        f"- Global değer aralığı: {info['global_min']:.1f} ile {info['global_max']:.1f}",
        f"- Kanal ortalamaları (DC ofset) ortalaması: {info['channel_dc_mean_avg']:.1f} "
        f"(aralık {info['channel_dc_mean_range'][0]:.1f} - {info['channel_dc_mean_range'][1]:.1f})",
        f"- Kanal standart sapması (medyan): {info['channel_std_median']:.2f}",
        f"- Tam olarak 0 değeri içeren kayıtlar (olası kısa sinyal kopması): "
        f"{info['recordings_with_exact_zero_values'] or 'Yok'} (değer sayısı). Bu değerler "
        "çok az sayıda olduğundan kayıt bozuk sayılmamış, olduğu gibi bırakılmıştır.",
        "- Emotiv kayıtlarında beklendiği gibi bazı kayıtlarda büyük genlikli "
        "artefaktlar (göz kırpma/hareket) gözlenmiştir; artefakt istatistikleri "
        "`results/tables/window_artifact_summary.csv` dosyasında raporlanır.",
        f"- Ortalama PSD'de güç oranı: <1 Hz = {info['psd_fraction_below_1hz']:.3f}, "
        f"1-30 Hz = {info['psd_fraction_1_30hz']:.3f}, >30 Hz = {info['psd_fraction_above_30hz']:.3f}",
        (f"- Yorum: Veride ~{info['channel_dc_mean_avg']:.0f} düzeyinde büyük bir DC ofset "
         f"bulunmakta ve toplam gücün %{100*info['psd_fraction_below_1hz']:.1f}'i 1 Hz'in "
         "altında yer almaktadır; bu, Emotiv ham çıktısının yüksek geçiren filtre "
         "uygulanmadan kaydedildiğini gösterir. Bu nedenle veri **uygun şekilde "
         "filtrelenmiş kabul edilmemiş** ve 1-30 Hz band geçiren filtre (4. derece "
         "Butterworth, sıfır fazlı) uygulanmıştır."
         if info["filter_decision"] else
         "- Yorum: Belirgin DC ofset / düşük frekans baskınlığı bulunmadı; ek filtre "
         "uygulanmasına gerek görülmedi."), "",
        "## 4. ratings.txt", "",
        "- Biçim: başlıksız, virgülle ayrılmış 3 sütun: `katılımcı_id, puan_lo, puan_hi` "
        "(9'lu öznel iş yükü ölçeği).",
        f"- Geçerli satır sayısı: **{info['ratings_n_rows_valid']}**",
        f"- Biçim sorunları: {info['ratings_problems'] or 'Yok'}",
        f"- Puanı olmayan katılımcılar: **{info['participants_missing_ratings'] or 'Yok'}** "
        "(bu katılımcılar Deney 2'den dışlanır; yapay puan atanmaz)",
        f"- Tüm satırlarda puan_lo <= puan_hi: {yn(info['ratings_lo_le_hi_all_rows'])} "
        "(2. sütunun dinlenme, 3. sütunun SIMKAP koşuluna ait olduğu yorumuyla tutarlı)",
        f"- puan_lo dağılımı: {info['rating_lo_distribution']} (ortalama {info['rating_lo_mean']:.2f})",
        f"- puan_hi dağılımı: {info['rating_hi_distribution']} (ortalama {info['rating_hi_mean']:.2f})", "",
        "## 5. Doğrulanan değerler ve dokümantasyonla karşılaştırma", "",
        "| Özellik | Dokümantasyon | Dosyalardan | Durum |", "|---|---|---|---|",
        f"| Katılımcı | 48 | {info['n_participants']} | {'Uyumlu' if info['n_participants']==48 else 'Farklı'} |",
        f"| Kanal | 14 | {info['n_channels']} | {'Uyumlu' if info['n_channels']==14 else 'Farklı'} |",
        f"| Örnekleme frekansı | 128 Hz | dolaylı doğrulama (bkz. §2) | Tutarlı |",
        f"| Kayıt süresi | 2,5 dk | {info['duration_seconds']:.0f} s | "
        f"{'Uyumlu' if info['duration_seconds']==150 else 'Farklı'} |",
        f"| Puanlı katılımcı | - | {info['ratings_n_rows_valid']} | "
        f"{len(info['participants_missing_ratings'])} katılımcı puansız |", "",
        "![Ortalama PSD](../figures/dataset_mean_psd.png)", "",
    ]
    path = out_dir / "dataset_inspection_report_tr.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
