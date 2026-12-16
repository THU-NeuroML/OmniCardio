"""Train fold-specific AF classifiers using only recorded signals."""

import hashlib
import json
from functools import partial

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from down_stream_tasks.signal_utils import FS, options, parallel_map, process_pool
from .prepare import validate_folds


def interval_features(peaks):
    rr = np.diff(peaks) / FS
    median = float(np.median(rr)) if len(rr) else 0.0
    sd = float(np.std(rr)) if len(rr) >= 2 else 0.0
    diff = float(np.mean(np.abs(np.diff(rr)))) if len(rr) >= 2 else 0.0
    return len(peaks), median, sd, diff, sd / median if median else 0.0, int(len(peaks) >= 3)


def features(wave, modality):
    import neurokit2 as nk

    try:
        if modality == "ppg":
            peaks = nk.ppg_findpeaks(wave, sampling_rate=FS, method="elgendi")["PPG_Peaks"]
        else:
            peaks = nk.ecg_findpeaks(wave, sampling_rate=FS, method="neurokit")["ECG_R_Peaks"]
        if np.any(np.diff(peaks) <= 0):
            peaks = []
    except (IndexError, ValueError, FloatingPointError):
        peaks = []
    return interval_features(peaks)


def extract(waves, modality, pool):
    func = partial(features, modality=modality)
    return np.asarray(list(parallel_map(pool, func, waves, chunksize=32)), dtype=np.float64)


def load_data(root, seconds):
    with np.load(root / f"windows_{seconds}s.npz") as archive:
        data = dict(archive)
    folds = json.loads((root / "folds.json").read_text(encoding="utf-8"))
    labels = dict(zip(data["subject"], data["label"]))
    validate_folds(folds, labels)
    fingerprint = hashlib.sha256(json.dumps(folds, sort_keys=True).encode())
    assignments = np.full(len(data["label"]), -1, dtype=int)
    for i, fold in enumerate(folds):
        assignments[np.isin(data["subject"], fold["test"])] = i
    for key in ("subject", "label", "start", "ppg", "ecg"):
        fingerprint.update(data[key].tobytes())
    return data, folds, assignments, fingerprint.hexdigest()


def fit(data, folds, pool):
    heads = {}
    for modality in ("ppg", "ecg"):
        matrix = extract(data[modality], modality, pool)
        weights = []
        for fold in folds:
            train = np.isin(data["subject"], fold["train"])
            scaler = StandardScaler().fit(matrix[train])
            model = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=300, tol=1e-4)
            model.fit(scaler.transform(matrix[train]), data["label"][train])
            weights.append(np.r_[scaler.mean_, scaler.scale_, model.coef_[0], model.intercept_])
        heads[modality] = np.stack(weights)
    return heads


def probabilities(matrix, assignment, weights):
    if np.any(assignment < 0) or np.any(assignment >= len(weights)):
        raise ValueError("Prediction requires the held-out fold of each window")
    head = weights[assignment]
    z = (matrix - head[:, :6]) / head[:, 6:12]
    return expit(np.sum(z * head[:, 12:18], axis=1) + head[:, 18])


def main():
    args = options("mimic_perform_af", "fit", __doc__)
    with process_pool(args.workers) as pool:
        for seconds in (4, 10):
            data, folds, _, fingerprint = load_data(args.data, seconds)
            heads = fit(data, folds, pool)
            path = args.output / f"heads_{seconds}s.npz"
            np.savez(path, fingerprint=fingerprint, **heads)
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
