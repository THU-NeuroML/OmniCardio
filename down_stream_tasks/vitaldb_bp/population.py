"""Recompute the population baseline on the PulseDB-MIMIC training split."""

import json

import numpy as np

from down_stream_tasks.signal_utils import CUT, WINDOW, options, process_pool, parallel_map
from .metrics import LEVELS, read_bp


def chunks(root):
    with np.load(root / "dataset_shards_BP_minmax.npz") as data:
        train = np.sort(data["train_indices"])
        offsets = data["part_offsets"]
        held_out = np.concatenate((data["val_indices"], data["test_indices"]))
    if np.intersect1d(train, held_out).size or len(np.unique(train)) != len(train):
        raise ValueError("Overlapping training samples")
    if not train.size or train.min() < 0 or train.max() >= offsets[-1]:
        raise ValueError("Invalid training indices")
    for part, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:]), 1):
        path = root / f"part{part}_seg_bp.npy"
        rows = train[(train >= start) & (train < stop)] - start
        if np.load(path, mmap_mode="r").shape != (stop - start, WINDOW):
            raise ValueError(f"Inconsistent ABP shard: {path}")
        for i in range(0, len(rows), 1024):
            yield path, rows[i:i + 1024]


def statistics(job):
    path, rows = job
    bp = np.load(path, mmap_mode="r")
    levels, _, _ = read_bp(bp[rows, CUT:])
    return np.nansum(levels, axis=0), np.isfinite(levels).sum(axis=0)


def main():
    args = options("vitaldb_bp", "population", __doc__)
    total, count = np.zeros(3), np.zeros(3, dtype=np.int64)
    with process_pool(args.workers) as pool:
        for sums, valid in parallel_map(pool, statistics, chunks(args.data)):
            total += sums
            count += valid
    if np.any(count == 0):
        raise ValueError("No valid pressure estimates in the training split")
    summary = {"levels": LEVELS, "population_mean": (total / count).tolist(), "valid": count.tolist()}
    (args.output / "population.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
