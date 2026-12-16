"""Prepare native 4 s and 10 s MIMIC PERform AF windows and patient-level splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import periodogram
from sklearn.model_selection import StratifiedKFold

from down_stream_tasks.signal_utils import (
    FS, SIGNAL_ERRORS, cuffless_window, minmax, options, parallel_map,
    process_pool, pulsedb_windows, standardize,
)

SOURCES = (("mimic_perform_af_data.mat", 1), ("mimic_perform_non_af_data.mat", 0))
ROLES = ("train", "validation", "test")


def screen(ppg, ecg, seconds):
    import neurokit2 as nk

    if any(not np.isfinite(x).all() or np.ptp(x) == 0 for x in (ppg, ecg)):
        return None
    if seconds == 4:
        ppg, ecg = cuffless_window(ppg, ecg)
        try:
            quality = nk.ecg_quality(ecg, sampling_rate=FS, method="zhao2018")
        except SIGNAL_ERRORS:
            quality = None
        if quality == "Unacceptable":
            return None
        centered = ppg - ppg.mean()
        frequencies, power = periodogram(centered, fs=FS)
        if centered.var() < 0.08 and frequencies[power.argmax()] < 0.75:
            return None
        return ppg, ecg

    ppg, ecg = standardize(ppg, 60), standardize(ecg, 60)
    entropies = np.asarray([nk.entropy_sample(x)[0] for x in (ppg, ecg)])
    if not np.isfinite(entropies).all() or np.any(entropies > [0.3, 0.4]):
        return None
    ecg, _ = nk.ecg_invert(ecg, sampling_rate=FS)
    quality = nk.ecg_quality(minmax(ecg), sampling_rate=FS, method="zhao2018")
    if quality not in ("Excellent", "Barely acceptable"):
        return None
    return pulsedb_windows(ppg, ecg)


def read_records(root, seed):
    seen = set()
    for filename, label in SOURCES:
        source = loadmat(root / filename, variable_names=["data"], squeeze_me=True, struct_as_record=False)
        for record in np.atleast_1d(source["data"]).reshape(-1):
            key = str(record.fix.subj_id)
            if key in seen or record.fix.af_status != label:
                raise ValueError("Expected one record per patient with a consistent rhythm label")
            if record.ppg.fs != FS or record.ekg.fs != FS:
                raise ValueError("The AF protocol requires 125 Hz recordings")
            seen.add(key)
            pair = np.stack([np.asarray(x.v, dtype=float).reshape(-1) for x in (record.ppg, record.ekg)])
            yield len(seen) - 1, label, pair, key, seed


def prepare_record(record):
    index, label, pair, subject, seed = record
    windows = {}
    for seconds in (4, 10):
        width = seconds * FS
        accepted = []
        for start in range(0, pair.shape[1] - width + 1, width):
            try:
                processed = screen(*pair[:, start:start + width], seconds)
            except SIGNAL_ERRORS:
                continue
            if processed is not None:
                key = f"{seed}:{subject}_{start:06d}".encode()
                digest = hashlib.sha256(key).digest()
                rng = np.random.default_rng(int.from_bytes(digest, "big"))
                offset = rng.integers(0, width - width * 3 // 10 + 1)
                accepted.append((index, label, start, offset, *processed))
        windows[seconds] = accepted
    return windows


def make_folds(labels, seed, n_splits=10, train_only=7):
    """Generate alternative folds for cohorts with different eligibility."""
    rng = np.random.default_rng(seed)
    groups = [np.array([i for i in sorted(labels) if labels[i] == y], dtype=int) for y in (0, 1)]
    if min(map(len, groups)) < n_splits or len(labels) < 2 * n_splits + train_only:
        raise ValueError("Not enough retained patients for ten class-balanced folds and seven training-only patients")
    # Keep both classes in each held-out fold before selecting the training-only group.
    holdout_pool = np.concatenate([rng.permutation(g)[n_splits:] for g in groups])
    protected = set(rng.choice(holdout_pool, train_only, replace=False).tolist())
    eligible = np.array(sorted(set(labels) - protected))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    buckets = [eligible[test].tolist() for _, test in splitter.split(eligible, [labels[i] for i in eligible])]
    folds = []
    for i, test in enumerate(buckets):
        validation = buckets[(i + 1) % n_splits]
        train = sorted(set(labels) - set(test) - set(validation))
        folds.append(dict(train=train, validation=validation, test=test))
    return folds


def validate_folds(folds, labels):
    if len(folds) != 10:
        raise ValueError("Expected ten folds")
    all_patients = set()
    tested, training_only = set(), set(labels)
    for fold in folds:
        members = [p for role in ROLES for p in fold[role]]
        if len(members) != len(set(members)) or not set(members) <= set(labels):
            raise ValueError("Duplicate, unrecognized or overlapping patient indices")
        if all_patients and set(members) != all_patients:
            raise ValueError("All folds must cover the same patients")
        all_patients = set(members)
        if any({labels[p] for p in fold[k]} != {0, 1} for k in ROLES):
            raise ValueError("Both classes are required in each partition")
        if tested.intersection(fold["test"]):
            raise ValueError("A patient is held out for testing more than once")
        tested.update(fold["test"])
        training_only.intersection_update(fold["train"])
    if all_patients - tested != training_only:
        raise ValueError("Every patient outside the fixed training group must be tested exactly once")
    return sorted(all_patients)


def main():
    def arguments(parser):
        parser.add_argument("--folds", type=Path, help="Ten patient partitions, indexed by MAT row with the AF file first")
    args = options("mimic_perform_af", "prepare", __doc__, extra=arguments)
    with process_pool(args.workers) as pool:
        records = list(parallel_map(pool, prepare_record, read_records(args.data, args.seed)))
    labels = {r[4][0][0]: r[4][0][1] for r in records if r[4] and r[10]}
    if args.folds is None:
        print("Using regenerated patient folds. These differ from the paper's original split.")
        folds = make_folds(labels, args.seed)
    else:
        folds = json.loads(args.folds.read_text(encoding="utf-8"))
    cohort = validate_folds(folds, labels)
    for seconds in (4, 10):
        rows = [row for r in records for row in r[seconds] if row[0] in cohort]
        subject, label, start, offset, ppg, ecg = (np.stack(column) for column in zip(*rows))
        position = np.arange(seconds * FS) - offset[:, None]
        mask = (position >= 0) & (position < seconds * FS * 3 // 10)
        np.savez(args.output / f"windows_{seconds}s.npz", subject=subject, label=label,
                 start=start, ppg=ppg, ecg=ecg, mask=mask)
        print(f"{seconds} s: {len(label)} windows from {len(cohort)} subjects")
    (args.output / "folds.json").write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
