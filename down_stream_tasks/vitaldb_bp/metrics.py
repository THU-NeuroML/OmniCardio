"""Beat-wise readouts and patient-weighted blood pressure forecast metrics."""

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.metrics import average_precision_score, f1_score

from down_stream_tasks.signal_utils import CUT, FS, FUTURE, WINDOW, parallel_map

LEVELS = ("SBP", "DBP", "MAP")


def beat_cycles(windows):
    filtered = sosfiltfilt(butter(4, 8, fs=FS, output="sos"), windows, axis=-1)
    for trace in filtered:
        troughs, _ = find_peaks(-trace, distance=38, prominence=5)
        yield [(a, b) for a, b in zip(troughs[:-1], troughs[1:]) if 38 <= b - a <= 250]


def read_bp(x, *, trend=False):
    """Segment-local independent troughs. Return means (SBP, DBP, MAP), beat counts and linear forecasts.

    Both extrema use the original trace, including both troughs. Beat MAP uses [left, right).
    """
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] not in (CUT, FUTURE) or not np.isfinite(x).all():
        raise ValueError("Expected finite ABP windows of 4 or 6 seconds")
    if trend and x.shape[1] != CUT:
        raise ValueError("Trends must be fitted on measured context")
    levels = np.full((len(x), 3), np.nan)
    levels[:, 2] = x.mean(1, dtype=np.float64)
    counts = np.zeros(len(x), dtype=np.int16)
    linear = levels.copy() if trend else None
    for i, bounds in enumerate(beat_cycles(x)):
        counts[i] = len(bounds)
        if not bounds:
            continue
        beats = [x[i, a:b + 1] for a, b in bounds]
        hi = [beat.max() for beat in beats]
        lo = [beat.min() for beat in beats]
        levels[i, :2] = sum(map(float, hi)) / len(hi), sum(map(float, lo)) / len(lo)
        if trend:
            if len(bounds) < 2:
                linear[i] = levels[i]
                continue
            t = np.array([(a + b) / (2 * FS) for a, b in bounds])
            y = np.column_stack((hi, lo, [b[:-1].mean(dtype=np.float64) for b in beats]))
            dt = t - t.mean()
            horizon = (CUT + WINDOW) / (2 * FS)
            linear[i] = y.mean(0) + (horizon - t.mean()) * (dt @ y) / (dt @ dt)
    return levels, counts, linear


def aggregate(draws, pool=None):
    """Estimate BP per draw, then average valid estimates separately for each endpoint."""
    n, samples, length = draws.shape
    flat = draws.reshape(-1, length)
    chunks = (flat[i:i + 128] for i in range(0, len(flat), 128))
    levels = np.concatenate([x[0] for x in parallel_map(pool, read_bp, chunks)]).reshape(n, samples, 3)
    count = np.isfinite(levels).sum(axis=1)
    means = np.divide(np.nansum(levels, axis=1), count, where=count > 0, out=np.full((n, 3), np.nan))
    return means, (levels[:, :, 2] < 65).mean(axis=1)


def patient_weights(patient):
    _, inverse, counts = np.unique(patient, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def direction(diff):
    return np.where(diff <= -5, -1, np.where(diff >= 5, 1, 0))


def summarize(patients, before, truth, predictions, low_fraction, valid_beats):
    rows = []

    def add(method, metric, valid, score):
        rows.append({
            "method": method, "metric": metric, "windows": int(valid.sum()),
            "patients": len(np.unique(patients[valid])), "value": score,
        })

    for method, values in predictions.items():
        for column, label in enumerate(LEVELS):
            valid = valid_beats if column < 2 else np.ones(len(patients), dtype=bool)
            error = np.abs(truth[valid, column] - values[valid, column])
            mae = np.average(error, weights=patient_weights(patients[valid])) if valid.any() else None
            add(method, f"{label}_mae_mmHg", valid, mae)
        base = before[valid_beats, 0]
        actual = direction(truth[valid_beats, 0] - base)
        predicted = direction(values[valid_beats, 0] - base)
        f1 = f1_score(actual, predicted, labels=[-1, 0, 1], average="macro", zero_division=0,
                      sample_weight=patient_weights(patients[valid_beats])) if len(base) else None
        add(method, "SBP_direction_macro_f1", valid_beats, f1)
        score = low_fraction if method == "extra" else -values[:, 2]
        for label, valid in (("low_MAP", np.ones(len(patients), dtype=bool)),
                             ("low_MAP_initial_ge65", before[:, 2] >= 65)):
            y = truth[valid, 2] < 65
            ap = average_precision_score(y, score[valid], sample_weight=patient_weights(patients[valid])) if y.any() else None
            add(method, f"{label}_auprc", valid, ap)
    return rows
