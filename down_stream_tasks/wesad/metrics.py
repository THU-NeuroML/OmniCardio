"""Heart rate and heart-rate variability on 120-second WESAD blocks."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from down_stream_tasks.signal_utils import FS, SIGNAL_ERRORS, WINDOW, parallel_map

METRICS = ("HR_bpm", "RMSSD_ms", "SDNN_ms", "pNN50_pp")
ECG_FILTER = butter(3, (0.5, 40), btype="bandpass", fs=FS, output="sos")
PADDING = 2 * FS


def interpolate_missing(values, missing):
    observed = np.flatnonzero(~missing)
    if not observed.size:
        raise ValueError("Linear interpolation requires at least one observation")
    return np.interp(np.arange(len(values)), observed, values[observed])


def peaks(x, modality, *, clean=False, continuation=False):
    import neurokit2 as nk

    x = np.asarray(x, dtype=np.float64)
    if clean:
        padded = np.pad(x, PADDING, mode="reflect")
        if modality == "ppg":
            filtered = nk.ppg_clean(padded, sampling_rate=FS, method="elgendi")
        else:
            filtered = sosfiltfilt(ECG_FILTER, padded)
        x = filtered[PADDING:PADDING + WINDOW]
    if not np.isfinite(x).all() or x.std() <= np.finfo(float).eps:
        if continuation:
            raise ValueError("No usable peaks in the continuation")
        return np.empty(0, dtype=int)
    x = (x - x.mean()) / x.std()
    if not clean:
        x = 2.0 * (x - x.min()) / np.ptp(x) - 1.0
    if continuation:
        if modality == "ppg":
            _, info = nk.ppg_peaks(x, sampling_rate=FS, method="elgendi", correct_artifacts=True)
            return np.asarray(info["PPG_Peaks"], dtype=int)
        _, info = nk.ecg_peaks(x, sampling_rate=FS, method="nabian2018", correct_artifacts=True)
        return np.asarray(info["ECG_R_Peaks"], dtype=int)
    if modality == "ppg":
        try:
            indices = nk.ppg_findpeaks(x, sampling_rate=FS, method="elgendi")["PPG_Peaks"]
        except IndexError:
            return np.empty(0, dtype=int)
    else:
        indices = nk.ecg_findpeaks(x, sampling_rate=FS, method="nabian2018")["ECG_R_Peaks"]
    if len(indices) >= 2:
        _, indices = nk.signal_fixpeaks(indices, sampling_rate=FS, method="Kubios")
    indices = np.asarray(indices, dtype=int)
    if np.any(np.diff(indices) <= 0) or np.any(indices < 0) or np.any(indices >= len(x)):
        raise ValueError("Invalid corrected peaks")
    return indices


def repair_intervals(rr, *, compact=False):
    """Apply the 11-interval median rule separately inside each 10-second window."""
    rr = np.asarray(rr, dtype=float)
    valid = (rr >= 300) & (rr <= 2000)
    kept = rr[valid]
    if kept.size:
        local = np.array([np.median(kept[max(0, i - 5):i + 6]) for i in range(len(kept))])
        bad = np.abs(kept - local) > 0.2 * local
        kept[bad] = local[bad]
    if compact:
        return kept, np.diff(kept)
    corrected = rr.copy()
    corrected[valid] = kept
    return kept, np.diff(corrected)[valid[1:] & valid[:-1]]


def measure(job):
    wave, modality, continuation = job
    if wave.shape != (120 * FS,):
        raise ValueError("Expected one 120-second block")
    try:
        hr = len(peaks(wave, modality, continuation=continuation)) / 2.0
    except SIGNAL_ERRORS:
        hr = np.nan
    intervals, differences = [], []
    for window in wave.reshape(12, WINDOW):
        try:
            points = peaks(window, modality, clean=True, continuation=continuation)
        except SIGNAL_ERRORS:
            if continuation:
                return hr, np.nan, np.nan, np.nan
            continue
        points = points[(points >= 63) & (points < 1187)]
        rr, change = repair_intervals(np.diff(points) * (1000.0 / FS), compact=continuation)
        intervals.extend(rr)
        differences.extend(change)
    if continuation and len(intervals) < 2:
        return hr, np.nan, np.nan, np.nan
    delta = np.asarray(differences)
    return (
        hr,
        np.sqrt(np.mean(delta**2)) if delta.size else np.nan,
        np.std(intervals, ddof=1) if len(intervals) > 1 else np.nan,
        100 * np.mean(np.abs(delta) > 50) if delta.size else np.nan,
    )


def score_blocks(waves, modality, pool, *, continuation=False):
    jobs = ((wave, modality, continuation) for wave in waves)
    return np.asarray(list(parallel_map(pool, measure, jobs, chunksize=4)))


def summarize(name, measured, truth, subjects, *, by_block=False):
    rows = []
    for metric, errors in zip(METRICS, np.abs(measured - truth).T):
        valid = np.isfinite(errors)
        averages = [errors[valid & (subjects == s)].mean() for s in np.unique(subjects[valid])]
        rows.append({
            "waveform": name, "metric": metric, "valid_blocks": int(valid.sum()),
            "subjects": len(averages), "averaging": "block" if by_block else "subject",
            "mae": float(np.mean(errors[valid] if by_block else averages)) if averages else None,
            "subject_sd": float(np.std(averages)) if averages else None,
            "subject_sem": float(np.std(averages, ddof=1) / np.sqrt(len(averages))) if len(averages) > 1 else None,
        })
    return rows
