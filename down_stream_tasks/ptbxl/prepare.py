"""Read PTB-XL WFDB and preserve each benchmark's distinct signal processing."""

from __future__ import annotations

import ast
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, decimate, filtfilt, iirnotch

from omnicardio.contracts import LEADS, SIGNAL_LENGTH, STORAGE_SCALE

CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
RAW_RATE = 500
RAW_LENGTH = 5000
SAMPLE_RATE = RATE = 125
WINDOW_SIZE = 500
ACCEPTED_QUALITY = ("Excellent", "Barely acceptable")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        return dict(cache)


def write_cache(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez(file, **arrays)
    temporary.replace(path)


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def assert_patient_folds(patients: np.ndarray, folds: np.ndarray) -> None:
    if np.any((folds < 1) | (folds > 10)):
        raise ValueError("PTB-XL strat_fold must be in 1..10.")
    patient_folds = np.unique(np.column_stack((patients, folds)), axis=0)
    if len(patient_folds) != len(np.unique(patients)):
        raise ValueError("A PTB-XL patient appears in multiple official folds.")


def minmax(waveform: np.ndarray) -> np.ndarray:
    minimum = waveform.min()
    return (2 * (waveform - minimum) / (waveform.max() - minimum) - 1).astype(
        np.float32
    )


def process_waveform(waveform: np.ndarray) -> tuple[str, np.ndarray | None]:
    import neurokit2 as nk
    from scipy.signal import decimate

    if waveform.shape != (5000,):
        raise ValueError(f"Expected 5,000 samples at 500 Hz, got {waveform.shape}.")
    if not np.isfinite(waveform).all():
        return "nonfinite", None
    if np.ptp(waveform) == 0:
        return "flat", None

    signal = decimate(waveform, q=4)
    signal = nk.ecg_clean(signal, sampling_rate=SAMPLE_RATE, method="neurokit", powerline=50)
    scale = signal.std()
    if not np.isfinite(scale) or scale <= 0:
        return "invalid_cleaned", None
    signal = (signal - signal.mean()) / scale
    signal, _ = nk.ecg_invert(signal, sampling_rate=SAMPLE_RATE)
    windows = signal[:2 * WINDOW_SIZE].reshape(2, WINDOW_SIZE)
    if not np.isfinite(signal).all() or np.any(np.ptp(windows, axis=1) == 0):
        return "invalid_window", None

    quality = nk.ecg_quality(minmax(signal), sampling_rate=SAMPLE_RATE, method="zhao2018")
    if quality == "Unacceptable":
        return quality, None
    if quality not in ACCEPTED_QUALITY:
        raise ValueError(f"Unexpected Zhao2018 quality category {quality!r}.")
    return quality, np.stack([minmax(window) for window in windows])


LOW_BANDPASS = butter(3, [0.05 / (RATE / 2), 40 / (RATE / 2)], btype="bandpass")
HIGH_BANDPASS = butter(3, [0.5 / (RATE / 2), 40 / (RATE / 2)], btype="bandpass")
NOTCH = iirnotch(60, 30, fs=RATE)


def normalize(waveforms: np.ndarray) -> np.ndarray:
    """Scale each finite, nonconstant FP32 waveform using its own endpoints."""
    waveforms = np.asarray(waveforms, dtype=np.float32)
    require(waveforms.ndim >= 1 and waveforms.shape[-1] > 0 and np.isfinite(waveforms).all(),
            "Expected finite waveforms with a nonempty time axis.")
    minimum = waveforms.min(axis=-1, keepdims=True)
    span = waveforms.max(axis=-1, keepdims=True) - minimum
    require(np.all(np.isfinite(span) & (span > 0)), "Cannot normalize a constant or overflowing waveform.")
    normalized = 2.0 * (waveforms - minimum) / span - 1.0
    require(np.isfinite(normalized).all(), "Waveform normalization overflowed.")
    return normalized


def preprocess(raw: np.ndarray) -> np.ndarray:
    """Decimate one 500 Hz Lead II record, then replay both training filter stages."""
    raw = np.asarray(raw, dtype=np.float64)
    require(raw.shape == (10 * RAW_RATE,) and np.isfinite(raw).all(), "Invalid raw 10-second Lead II record.")
    downsampled = decimate(raw, q=4, ftype="iir", zero_phase=True).astype(np.float32)
    first = filtfilt(*LOW_BANDPASS, downsampled.astype(np.float64)).astype(np.float32)
    first = normalize(filtfilt(*NOTCH, first.astype(np.float64)).astype(np.float32))
    second = filtfilt(*HIGH_BANDPASS, first.astype(np.float64))
    return normalize(filtfilt(*NOTCH, second).astype(np.float32))


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def encode_waveform(raw, fields):
    """Return [12,1250] int16 or an explicit minimal-QC rejection reason."""
    from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (RAW_LENGTH, len(LEADS)) or fields.get("fs") != RAW_RATE:
        return None, "invalid_shape_or_rate"
    names = [str(name).strip().upper() for name in fields.get("sig_name", [])]
    wanted = [name.upper() for name in LEADS]
    if len(names) != len(LEADS) or len(set(names)) != len(LEADS) or set(names) != set(wanted):
        return None, "invalid_lead_names"
    order = [names.index(name) for name in wanted]
    values = raw[:, order].copy()
    units = fields.get("units", [])
    if len(units) != len(LEADS):
        return None, "invalid_units"
    factors = {"mv": 1000.0, "uv": 1.0, "µv": 1.0, "μv": 1.0, "v": 1000000.0}
    for column, source in enumerate(order):
        unit = str(units[source]).strip().lower()
        if unit not in factors:
            return None, "invalid_units"
        values[:, column] *= factors[unit]
    if not np.isfinite(values).all():
        return None, "non_finite_raw"
    if np.any(np.ptp(values, axis=0) <= 0):
        return None, "constant_raw_lead"
    values = resample_poly(values, 1, 4, axis=0)
    if values.shape != (SIGNAL_LENGTH, len(LEADS)):
        return None, "invalid_resampled_shape"
    nyquist = SAMPLE_RATE / 2.0
    sos = butter(3, [0.5 / nyquist, 40.0 / nyquist], btype="bandpass", output="sos")
    values = sosfiltfilt(sos, values, axis=0)
    b, a = iirnotch(60.0, 30.0, fs=float(SAMPLE_RATE))
    values = np.asarray(filtfilt(b, a, values, axis=0), dtype=np.float32)
    if not np.isfinite(values).all():
        return None, "non_finite_filtered"
    minimum = values.min(axis=0, keepdims=True)
    spans = values.max(axis=0, keepdims=True) - minimum
    if np.any(spans <= 0):
        return None, "constant_filtered_lead"
    normalized = 2.0 * (values - minimum) / spans - 1.0
    encoded = np.rint(np.clip(normalized, -1.0, 1.0) * STORAGE_SCALE).astype(np.int16).T
    return np.ascontiguousarray(encoded), None


def metadata(root):
    statements = read_csv(root / "scp_statements.csv")
    code_key = next(iter(statements[0]))
    diagnostic = {
        row[code_key]: row["diagnostic_class"] for row in statements
        if row["diagnostic"] and float(row["diagnostic"]) == 1 and row["diagnostic_class"] in CLASSES
    }
    require(set(diagnostic.values()) == set(CLASSES), "Incomplete diagnostic superclass mapping")
    records = sorted(read_csv(root / "ptbxl_database.csv"), key=lambda row: int(row["ecg_id"]))
    ids = [int(row["ecg_id"]) for row in records]
    patients = np.asarray([int(float(row["patient_id"])) for row in records], dtype=np.int64)
    folds = np.asarray([int(row["strat_fold"]) for row in records])
    assert_patient_folds(patients, folds)
    require(len(set(ids)) == len(ids), "Duplicate PTB-XL ecg_id")
    return records, diagnostic, patients, folds


def prepare(root, output, protocol):
    import wfdb

    records, diagnostic, patients, folds = metadata(root)
    counts = Counter()
    waveforms, labels, accepted, windows = [], [], [], []
    for i, row in enumerate(records):
        classes = {diagnostic[code] for code in ast.literal_eval(row["scp_codes"]) if code in diagnostic}
        if not classes:
            counts["no_diagnostic_superclass"] += 1
            continue
        path = (root / row["filename_hr"]).resolve()
        require(path.is_relative_to(root.resolve()), "Unexpected WFDB filename")
        if protocol == "12lead":
            raw, fields = wfdb.rdsamp(str(path))
            signal, reason = encode_waveform(raw, fields)
            if reason:
                counts[reason] += 1
                continue
            group = [signal]
            counts["accepted"] += 1
        else:
            raw, fields = wfdb.rdsamp(str(path), channel_names=["II"])
            require(raw.shape == (RAW_LENGTH, 1) and fields["fs"] == RAW_RATE and fields["sig_name"] == ["II"],
                    f"Invalid Lead II record: {path}")
            if protocol == "4s":
                quality, group = process_waveform(raw[:, 0])
                counts[quality] += 1
                if group is None:
                    continue
            elif protocol == "10s":
                group = [preprocess(raw[:, 0])]
                counts["accepted"] += 1
            else:
                raise ValueError(f"Unknown protocol: {protocol}")
        for index, wave in enumerate(group):
            accepted.append(i)
            windows.append(index)
            waveforms.append(wave)
            labels.append([name in classes for name in CLASSES])
        if (i + 1) % 1000 == 0:
            print(f"Processed {i + 1}/{len(records)} records", flush=True)

    require(accepted, "No eligible records")
    data = {"ecg_id": np.asarray([int(records[i]["ecg_id"]) for i in accepted]),
            "patient_id": patients[accepted], "fold": folds[accepted],
            "window": np.asarray(windows, dtype=np.uint8), "labels": np.asarray(labels, dtype=np.uint8),
            "waveforms": np.stack(waveforms), "protocol": np.array(protocol)}
    report = {"protocol": protocol, "classes": CLASSES, "records": len(records),
              "counts": dict(counts), "splits": {}}
    for split, keep in (("train", data["fold"] <= 8), ("validation", data["fold"] == 9),
                        ("test", data["fold"] == 10)):
        positives = data["labels"][keep].sum(axis=0)
        require(np.all((positives > 0) & (positives < keep.sum())), f"{split} lacks one or more label values")
        report["splits"][split] = {"records": len(np.unique(data["ecg_id"][keep])),
                                   "patients": len(np.unique(data["patient_id"][keep])),
                                   "windows": int(keep.sum()), "positives": dict(zip(CLASSES, positives.tolist()))}
    output.mkdir(parents=True, exist_ok=True)
    write_cache(output / "clean.npz", **data)
    write_json(output / "cohort.json", report)
    print(json.dumps(report, indent=2))
