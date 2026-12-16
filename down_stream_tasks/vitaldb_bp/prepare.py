"""Prepare a patient-balanced ABP forecasting cohort from PulseDB v2 VitalDB MAT files."""

from __future__ import annotations

from itertools import groupby

import h5py
import numpy as np

from down_stream_tasks.signal_utils import CUT, WINDOW, options, parallel_map, process_pool, pulsedb_windows


def signal_flags(rows: np.ndarray, std_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(rows).all(axis=1)
    safe = np.where(finite[:, None], rows, 0.0)
    span = safe.max(axis=1) - safe.min(axis=1)
    saturated = (np.abs(safe) >= 0.995).mean(axis=1)
    still = (np.abs(np.diff(safe, axis=1)) <= np.maximum(span, 1e-6)[:, None] * 1e-4).mean(axis=1)
    return ~finite, (safe.std(axis=1) < std_threshold) | (saturated > 0.20) | (still > 0.98)


def waveform_flags(ppg, ecg, bp, sbp, dbp) -> dict[str, np.ndarray]:
    ppg_nonfinite, ppg_flat = signal_flags(ppg, 0.05)
    ecg_nonfinite, ecg_flat = signal_flags(ecg, 0.03)
    bp_finite = np.isfinite(bp).all(axis=1)
    safe = np.where(bp_finite[:, None], bp, 0.0)
    low, high = safe.min(axis=1), safe.max(axis=1)
    pulse = sbp - dbp
    return {
        "label_range": (sbp < 60.0) | (sbp > 200.0) | (dbp < 30.0) | (dbp > 120.0) | (dbp >= sbp),
        "pulse_pressure": (pulse < 15.0) | (pulse > 100.0),
        "bp_wave_range": ((high - low) < 10.0) | ((high - low) > 180.0),
        "label_wave_mismatch": (np.abs(high - sbp) > 35.0) | (np.abs(low - dbp) > 35.0),
        "bp_nonfinite": ~bp_finite,
        "ppg_nonfinite": ppg_nonfinite,
        "ecg_nonfinite": ecg_nonfinite,
        "ppg_flat_or_saturated": ppg_flat,
        "ecg_flat_or_saturated": ecg_flat,
        "bp_out_of_range": (low < 20.0) | (high > 250.0),
        "bp_min": low.astype(np.float32),
        "bp_max": high.astype(np.float32),
    }


def beat_flags(abp, ppg, ecg, context, future) -> dict[str, np.ndarray]:
    return {
        "heart_rate": (abp < 5) | (abp > 30),
        "ppg_beat_mismatch": np.abs(ppg - abp) > 1,
        "ecg_beat_mismatch": np.abs(ecg - abp) > 1,
        "too_few_beats": (context < 2) | (future < 3),
    }


def _positions(values: np.ndarray) -> np.ndarray:
    """PulseDB peak positions are 1-based samples; return them 0-based, sorted and in range."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = np.sort(values[np.isfinite(values)]).astype(np.int64) - 1
    return values[(values >= 0) & (values < WINDOW)]


def balanced_quota(available: np.ndarray, total: int, rng: np.random.Generator) -> np.ndarray:
    """Per-subject counts that are as equal as the available windows allow and sum to ``total``."""
    available = np.asarray(available, dtype=np.int64)
    if available.sum() < total:
        raise ValueError(f"only {int(available.sum())} windows are available, {total} were requested")
    quota = np.zeros_like(available)
    remaining = total
    while remaining:
        free = np.flatnonzero(quota < available)
        share = remaining // len(free)
        if share == 0:
            quota[rng.choice(free, size=remaining, replace=False)] += 1
            break
        add = np.minimum(share, available[free] - quota[free])
        quota[free] += add
        remaining -= int(add.sum())
    return quota


def pick_balanced(patients: np.ndarray, total: int, seed: int) -> np.ndarray:
    """Positions into ``patients`` (ordered in time within a subject): evenly spaced per subject."""
    counts = np.unique(patients, return_counts=True)[1]
    order = np.argsort(patients, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)])
    quota = balanced_quota(counts, total, np.random.default_rng(seed))
    chosen = [order[starts[i] + np.floor((np.arange(k) + 0.5) * counts[i] / k).astype(np.int64)]
              for i, k in enumerate(quota) if k]
    return np.sort(np.concatenate(chosen))


def _text(values: np.ndarray) -> str:
    if values.dtype.kind in "iu":
        return bytes(values.astype(np.uint8).tolist()).decode("utf-8", errors="ignore").strip("\x00")
    if values.dtype.kind == "f":
        return "_".join(str(int(v)) if float(v).is_integer() else str(float(v)) for v in values)
    return "".join(v.decode() if isinstance(v, bytes) else str(v) for v in values).strip("\x00")


def count_windows(fields):
    dataset = fields["ABP_Raw"]
    return int(dataset.size) if h5py.check_dtype(ref=dataset.dtype) is not None else 1


def entry(handle, dataset, i):
    """A single-window MAT file may store fields directly instead of by reference."""
    if h5py.check_dtype(ref=dataset.dtype) is None:
        if i:
            raise ValueError(f"Missing segment {i} for {dataset.name}")
        values = dataset
    else:
        ref = dataset[np.unravel_index(i, dataset.shape)]
        values = handle[ref]
        if isinstance(values, h5py.Group) and "MATLAB_empty" not in values.attrs:
            raise ValueError(f"Expected a numeric field for {dataset.name}")
    if "MATLAB_empty" in values.attrs and np.asarray(values.attrs["MATLAB_empty"]).any():
        return np.empty(0)
    return np.asarray(values).reshape(-1)


def screen_file(path):
    with h5py.File(path, "r") as handle:
        fields = handle["Subj_Wins"]
        n = count_windows(fields)

        def read(name, i):
            return entry(handle, fields[name], i)

        pairs = []
        for start in range(0, n, 1024):
            indices = range(start, min(n, start + 1024))

            def stack(name):
                return np.stack([read(name, i) for i in indices]).astype(np.float32)

            ppg, ecg, bp = (stack(name) for name in ("PPG_Record", "ECG_Record", "ABP_Raw"))
            if any(x.shape[1] != WINDOW for x in (ppg, ecg, bp)):
                raise ValueError(f"{path} contains a segment other than 1250 samples")
            finite = np.isfinite(ppg).all(1) & np.isfinite(ecg).all(1) & np.isfinite(bp).all(1)
            ppg[~finite] = ecg[~finite] = 0
            ppg, ecg = pulsedb_windows(ppg, ecg)
            sbp, dbp = (np.asarray([float(read(name, i)[0]) for i in indices])
                        for name in ("SegSBP", "SegDBP"))
            flags = waveform_flags(ppg, ecg, bp, sbp, dbp)
            valid = finite & np.isfinite(sbp) & np.isfinite(dbp)
            for key, rejected in flags.items():
                if key not in ("bp_min", "bp_max"):
                    valid &= ~rejected
            for offset in np.flatnonzero(valid):
                i = start + int(offset)
                peaks = _positions(read("ABP_SPeaks", i))
                p = _positions(read("PPG_SPeaks", i))
                e = _positions(read("ECG_RPeaks", i))
                ctx = int((peaks < CUT).sum())
                if not any(beat_flags(len(peaks), len(p), len(e), ctx, len(peaks) - ctx).values()):
                    pairs.append((_text(read("SubjectID", i)), i))
    return pairs


def read_abp(job):
    path, indices = job
    with h5py.File(path, "r") as handle:
        abp = handle["Subj_Wins"]["ABP_Raw"]
        return np.stack([entry(handle, abp, i) for i in indices]).astype(np.float32)


def main():
    args = options("vitaldb_bp", "prepare", __doc__, extra=lambda p: p.add_argument("--count", type=int))
    files = sorted(args.data.rglob("*.mat"))
    if not files or args.count < 1:
        raise ValueError("Supply a directory with PulseDB-VitalDB .mat files and a positive --count")
    patients, files_by_window, windows = [], [], []
    with process_pool(args.workers) as pool:
        for source, accepted in enumerate(parallel_map(pool, screen_file, files)):
            for subject, i in accepted:
                patients.append(subject)
                files_by_window.append(source)
                windows.append(i)
            if (source + 1) % 100 == 0:
                print(f"Screened {source + 1}/{len(files)} files", flush=True)
        patients = np.asarray(patients)
        selected = pick_balanced(patients, args.count, args.seed)
        groups = groupby(selected, key=lambda i: files_by_window[i])
        jobs = ((files[f], [windows[i] for i in group]) for f, group in groups)
        abp = np.concatenate(list(parallel_map(pool, read_abp, jobs)))
    _, codes = np.unique(patients[selected], return_inverse=True)
    np.savez(args.output / "windows.npz", abp=abp, patient=codes)
    print(f"Selected {len(abp)} windows from {len(np.unique(codes))} patients")


if __name__ == "__main__":
    main()
