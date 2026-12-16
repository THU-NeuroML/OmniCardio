"""Compute waveform metrics from one saved prediction file per task."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from scipy.stats import ks_2samp


FS = 125
METRIC_NAMES = ("rmse", "shifted_rmse", "mae", "shifted_mae", "pcc", "shifted_pcc", "ks")
SHIFT_NAMES = ("rmse_shift", "mae_shift", "pcc_shift")
CONTINUATION_FIELDS = (
    "condition_end_sample", "prediction_start_sample", "prediction_end_sample",
    "target_history_visible",
)


def waveform_bands() -> dict[str, np.ndarray]:
    return {
        "PPG": butter(4, (0.5, 20), btype="bandpass", fs=FS, output="sos"),
        "ECG": butter(3, (0.5, 40), btype="bandpass", fs=FS, output="sos"),
    }


def _constant_rows(waveforms: np.ndarray) -> np.ndarray:
    return np.all(waveforms == waveforms[:, :1], axis=1)


def _waveform_scores_per_window(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    lag_radius: int,
) -> dict[str, np.ndarray]:
    difference = prediction - reference
    zero_rmse = np.sqrt(np.mean(np.square(difference), axis=1))
    zero_mae = np.mean(np.abs(difference), axis=1)
    ks = np.array([
        ks_2samp(pred, ref, method="asymp").statistic
        for pred, ref in zip(prediction, reference)
    ])

    pred_centered = prediction - prediction.mean(axis=1, keepdims=True)
    ref_centered = reference - reference.mean(axis=1, keepdims=True)
    pred_energy = np.sum(np.square(pred_centered), axis=1)
    ref_energy = np.sum(np.square(ref_centered), axis=1)
    denominator = np.sqrt(pred_energy * ref_energy)
    zero_r = np.divide(
        np.sum(pred_centered * ref_centered, axis=1), denominator,
        out=np.full(len(prediction), np.nan), where=denominator > 0,
    )
    min_rmse = zero_rmse.copy()
    min_mae = zero_mae.copy()
    best_r = np.full(len(prediction), -np.inf)
    best_lag = np.zeros(len(prediction), dtype=int)

    rmse_lag = np.zeros(len(prediction), dtype=int)
    mae_lag = np.zeros(len(prediction), dtype=int)

    # Equal Pearson scores keep the smallest absolute lag, then the negative lag.
    lag_radius = min(lag_radius, prediction.shape[1] - 1)
    lags = sorted(range(-lag_radius, lag_radius + 1), key=lambda lag: (abs(lag), lag))
    for lag in lags:
        overlap = prediction.shape[1] - abs(lag)
        pred_start, ref_start = max(lag, 0), max(-lag, 0)
        pred_slice = slice(pred_start, pred_start + overlap)
        ref_slice = slice(ref_start, ref_start + overlap)
        if lag:
            difference = prediction[:, pred_slice] - reference[:, ref_slice]
            mean_square = np.einsum("ij,ij->i", difference, difference) / overlap
            rmse = np.sqrt(mean_square)
            rmse_lag[rmse < min_rmse] = lag
            np.minimum(min_rmse, rmse, out=min_rmse)
            np.abs(difference, out=difference)
            mae = difference.mean(axis=1)
            mae_lag[mae < min_mae] = lag
            np.minimum(min_mae, mae, out=min_mae)

        # The overlap changes with lag, so remove its own mean in Pearson r.
        x, y = pred_centered[:, pred_slice], ref_centered[:, ref_slice]
        sx, sy = x.sum(axis=1), y.sum(axis=1)
        xx = np.einsum("ij,ij->i", x, x) - sx * sx / overlap
        yy = np.einsum("ij,ij->i", y, y) - sy * sy / overlap
        xy = np.einsum("ij,ij->i", x, y) - sx * sy / overlap
        denominator = np.sqrt(np.maximum(xx, 0) * np.maximum(yy, 0))
        r = np.divide(xy, denominator, out=np.full(len(x), -np.inf), where=denominator > 0)
        better = r > best_r
        best_r[better] = r[better]
        best_lag[better] = lag

    constant = _constant_rows(prediction) | _constant_rows(reference)
    zero_r[constant] = np.nan
    best_r[constant | ~np.isfinite(best_r)] = np.nan
    return {
        "rmse": zero_rmse, "shifted_rmse": min_rmse, "mae": zero_mae, "shifted_mae": min_mae,
        "ks": ks, "pcc": np.clip(zero_r, -1, 1), "shifted_pcc": np.clip(best_r, -1, 1),
        "rmse_shift": rmse_lag, "mae_shift": mae_lag,
        "pcc_shift": np.where(np.isfinite(best_r), best_lag, np.nan),
    }


def compute_task_metrics(result: dict, max_shift_samples: int = 10, *,
                         protocol: str = "generation") -> dict[str, torch.Tensor]:
    """Score on gaps or full segments. Continuation files contain only the future."""
    if protocol not in ("generation", "full_segment"):
        raise ValueError("protocol must be generation or full_segment.")
    task, target = result["task"], result["target_modality"]
    bands = waveform_bands()
    full = protocol == "full_segment"
    filtered = (full and target in bands and task not in ("continue", "reconstruct")) or (
        task == "translate" and target == "ECG"
    )
    shift = 0 if task in ("continue", "reconstruct") else max_shift_samples
    scale = result["normalization"]["BP"]["scale"] if target == "BP" else 1.0
    count = len(result["sample_id"])
    metrics = {name: torch.empty(count, dtype=torch.float64) for name in (*METRIC_NAMES, *SHIFT_NAMES)}
    for start in range(0, count, 512):
        rows = slice(start, start + 512)
        prediction, reference = (result[key][rows].double().cpu().numpy() for key in ("prediction", "truth"))
        if prediction.shape != reference.shape or not (np.isfinite(prediction).all() and np.isfinite(reference).all()):
            raise ValueError("Expected matching, finite predicted and recorded waveforms.")
        if task == "impute" and not full:
            mask = result["missing_mask"][rows].cpu().numpy()
            widths = mask.sum(axis=1)
            if not (widths[0] and np.all(widths == widths[0])):
                raise ValueError("All imputation masks must select equally sized, nonempty gaps.")
            prediction = prediction[mask].reshape(len(mask), -1)
            reference = reference[mask].reshape(len(mask), -1)
        if filtered:
            prediction = sosfiltfilt(bands[target], prediction, axis=-1)
            reference = sosfiltfilt(bands[target], reference, axis=-1)
        values = _waveform_scores_per_window(prediction, reference, lag_radius=shift)
        for name in ("rmse", "shifted_rmse", "mae", "shifted_mae"):
            values[name] *= scale
        for name, samples in values.items():
            metrics[name][rows] = torch.from_numpy(samples)
    return metrics


def evaluate_saved_tasks(
    paths: list[Path], output_dir: Path, max_shift_samples: int = 10, *, protocol: str = "generation",
) -> dict:
    """Score complete saved waveforms, one task file at a time."""
    if type(max_shift_samples) is not int or max_shift_samples < 0:
        raise ValueError("max_shift_samples must be a nonnegative integer.")
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "sample_id", "task", "condition_modality", "target_modality", "unit",
        *CONTINUATION_FIELDS,
        *METRIC_NAMES, *SHIFT_NAMES,
    ]
    summary = {
        "num_examples": 0,
        "protocol": protocol,
        "metrics": list(METRIC_NAMES),
        "shift_search": {
            "tasks": ["denoise", "impute", "translate"],
            "other_tasks": "zero_lag",
            "max_shift_samples": max_shift_samples,
            "positive_shift": "prediction_index_equals_reference_index_plus_shift",
            "alignment": "overlap_only_no_wrap_no_padding",
            "objectives": "independent_min_rmse_min_mae_max_signed_pcc",
            "tie_break": "smallest_abs_shift_then_negative",
            "boundary_hit_rate_when_zero_range": None,
        },
        "tasks": {},
    }
    has_continuation = False

    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for path in paths:
            result = torch.load(path, map_location="cpu", weights_only=True)
            if result["task"] == "continue":
                has_continuation = True
            metrics = compute_task_metrics(result, max_shift_samples, protocol=protocol)
            count = len(result["sample_id"])
            task = {name: result[name] for name in (
                "task", "condition_modality", "target_modality"
            )}
            task["unit"] = "mmHg" if result["target_modality"] == "BP" else "normalized"
            if result["task"] == "continue":
                task.update({name: result[name] for name in CONTINUATION_FIELDS})
                task["target_history_visible"] = int(result["target_history_visible"])

            for index in range(count):
                values = {name: metrics[name][index].item() for name in (*METRIC_NAMES, *SHIFT_NAMES)}
                row = {}
                for name, value in values.items():
                    if math.isnan(value):
                        row[name] = None
                    else:
                        row[name] = int(value) if name in SHIFT_NAMES else value
                writer.writerow({"sample_id": int(result["sample_id"][index]), **task, **row})

            task_max_shift = 0 if result["task"] in ("continue", "reconstruct") else max_shift_samples
            task_summary = {
                **task, "count": count, "max_shift_samples": task_max_shift,
                "metrics": {}, "shifts": {},
            }
            for name in METRIC_NAMES:
                values = metrics[name]
                valid = values[~torch.isnan(values)]
                task_summary["metrics"][name] = {
                    "mean": valid.mean().item() if len(valid) else None,
                    "std": valid.std(unbiased=False).item() if len(valid) else None,
                    "valid_count": len(valid),
                }
            for name in SHIFT_NAMES:
                values = metrics[name]
                valid = values[~torch.isnan(values)].long()
                shifts, counts = valid.unique(sorted=True, return_counts=True)
                task_summary["shifts"][name] = {
                    "distribution": {str(s): n for s, n in zip(shifts.tolist(), counts.tolist())},
                    "valid_count": len(valid),
                    "boundary_hit_rate": (valid.abs() == task_max_shift).double().mean().item()
                    if len(valid) and task_max_shift > 0 else None,
                }
            summary["tasks"][path.stem] = task_summary
            summary["num_examples"] += count
            del result, metrics

    if has_continuation:
        summary["continuation_domain"] = "preprocessed_waveforms"
        summary["continuation_score_interval"] = "[prediction_start_sample,prediction_end_sample)"

    temporary = output_dir / "summary.json.tmp"
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    temporary.replace(output_dir / "summary.json")
    return summary
