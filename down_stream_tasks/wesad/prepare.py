"""Resample the original WESAD recordings and retain complete 120-second blocks."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from down_stream_tasks.signal_utils import (
    FS, cuffless_window, mask_ecg, options, parallel_map, process_pool, pulsedb_windows,
)

BLOCK = 120 * FS


def read_subject(path: Path):
    """Read only trusted WESAD pickle files from the original distribution."""
    with path.open("rb") as stream:
        signals = pickle.load(stream, encoding="latin1")["signal"]
    bvp = np.asarray(signals["wrist"]["BVP"], dtype=np.float64).squeeze()
    ecg = np.asarray(signals["chest"]["ECG"], dtype=np.float64).squeeze()
    if bvp.ndim != 1 or ecg.ndim != 1 or not np.isfinite(bvp).all() or not np.isfinite(ecg).all():
        raise ValueError(f"Expected two finite, single-channel signals in {path}")
    common = min(len(bvp) * FS // 64, len(ecg) * FS // 700)
    stop = common // BLOCK * BLOCK
    if stop == 0:
        raise ValueError(f"No complete block in {path}")
    ppg = resample_poly(bvp[:common * 64 // FS], 125, 64, padtype="line")[:stop]
    ecg = resample_poly(ecg[:common * 700 // FS], 5, 28, padtype="line")[:stop]
    return ppg, ecg


def prepare_subject(job):
    path, seed = job
    subject = int(path.stem[1:])
    ppg, ecg = read_subject(path)
    result = {
        "subject": np.full(len(ecg) // BLOCK, subject, dtype=np.int16),
        "ppg": ppg.reshape(-1, BLOCK).astype(np.float32),
        "ecg": ecg.reshape(-1, BLOCK).astype(np.float32),
    }
    for seconds in (4, 10):
        width = seconds * FS
        p, e = ppg.reshape(-1, width), ecg.reshape(-1, width)
        if seconds == 4:
            clean = [cuffless_window(x, y) for x, y in zip(p, e)]
            p, e = (np.stack(rows) for rows in zip(*clean))
        else:
            p, e = pulsedb_windows(p, e)
        starts = np.arange(0, len(ecg), width)
        _, mask = mask_ecg(e, np.full(len(e), subject), starts, seed)
        result[f"ppg_{seconds}s"] = p
        result[f"ecg_{seconds}s"] = e
        result[f"mask_{seconds}s"] = mask
    return result


def main():
    args = options("wesad", "prepare", __doc__)
    files = sorted((p for p in args.data.glob("S*/S*.pkl") if p.stem[1:].isdigit()
                    and p.parent.name == p.stem), key=lambda p: int(p.stem[1:]))
    if not files:
        raise FileNotFoundError(f"Expected S2/S2.pkl and other WESAD recordings under {args.data}")
    with process_pool(args.workers) as pool:
        records = list(parallel_map(pool, prepare_subject, ((p, args.seed) for p in files)))
    combined = {key: np.concatenate([r[key] for r in records]) for key in records[0]}
    np.savez(args.output / "blocks.npz", **combined)
    print(f"{len(files)} subjects, {len(combined['subject'])} complete blocks")


if __name__ == "__main__":
    main()
