"""Shared preprocessing, generation and command-line options for the downstream tasks."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import butter, filtfilt, iirnotch

FS = 125
CUT = 4 * FS
FUTURE = 6 * FS
WINDOW = CUT + FUTURE
SIGNAL_ERRORS = (ValueError, IndexError, FloatingPointError, ZeroDivisionError, RuntimeError)


def options(task, stage, description, *, models=(), extra=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path("configs/downstream") / f"{task}.yaml")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    if models:
        parser.add_argument("--model", choices=models)
        parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
        parser.add_argument("--device", default="cuda")
        parser.add_argument("--draws", type=int, default=50)
        parser.add_argument("--draw-batch", type=int, default=1)
        parser.add_argument("--batch-size", type=int, default=32)
    if extra is not None:
        extra(parser)
    config = parser.parse_known_args()[0].config
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))[stage]
    parser.set_defaults(**settings)
    args = parser.parse_args()
    if args.data is None or args.output is None:
        parser.error("Provide --data and --output or set them in the config.")
    for name in ("workers", "draws", "draw_batch", "batch_size"):
        if getattr(args, name, 1) <= 0:
            parser.error(f"{name} must be positive.")
    if models and args.model not in models:
        parser.error(f"Choose a model from {models}.")
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def process_pool(workers):
    if workers == 1:
        return nullcontext(None)
    return ProcessPoolExecutor(workers, mp_context=get_context("spawn"))


def parallel_map(pool, function, items, chunksize=1):
    if pool is None:
        return map(function, items)
    return pool.map(function, items, chunksize=chunksize)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def minmax(rows):
    rows = np.asarray(rows)
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite waveform")
    low = rows.min(axis=-1, keepdims=True)
    span = rows.max(axis=-1, keepdims=True) - low
    scaled = 2 * (rows - low) / np.where(span > 0, span, 1.0) - 1
    return np.where(span > 0, scaled, 0).astype(np.float32)


def standardize(values, powerline=50):
    import neurokit2 as nk

    filtered = nk.ecg_clean(values, sampling_rate=FS, method="neurokit", powerline=powerline)
    scale = filtered.std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot standardize a non-finite or constant window")
    return (filtered - filtered.mean()) / scale


def cuffless_window(ppg, ecg):
    import neurokit2 as nk

    oriented, _ = nk.ecg_invert(standardize(ecg), sampling_rate=FS)
    return minmax(standardize(ppg)), minmax(oriented)


def pulsedb_windows(ppg, ecg):
    """Apply the two PulseDB filters with intermediate per-window normalization."""
    ppg = np.asarray(ppg, dtype=np.float32)
    ecg = np.asarray(ecg, dtype=np.float32)
    notch = iirnotch(60.0, 30.0, fs=FS)
    for low in (0.05, 0.5):
        ppg = filtfilt(*butter(3, (low, 20), btype="bandpass", fs=FS), ppg.astype(np.float64))
        ecg = filtfilt(*butter(3, (low, 40), btype="bandpass", fs=FS), ecg.astype(np.float64))
        ppg = minmax(ppg.astype(np.float32))
        ecg = minmax(filtfilt(*notch, ecg.astype(np.float32).astype(np.float64)).astype(np.float32))
    return ppg, ecg


def mask_ecg(rows, subjects, starts, seed):
    """A deterministic contiguous gap covering 30% of each native ECG window."""
    missing = rows.shape[1] * 3 // 10
    mask = np.zeros_like(rows, dtype=bool)
    for i, (subject, start) in enumerate(zip(subjects, starts)):
        rng = np.random.default_rng([seed, int(subject), int(start), 0])
        first = int(rng.integers(rows.shape[1] - missing + 1))
        mask[i, first:first + missing] = True
    return np.where(mask, -1.0, rows), mask


def repeat_last_cycle(context, length=FUTURE):
    """Tile the shortest strong peak in the lagged Pearson correlation."""
    x = np.asarray(context, dtype=np.float64)
    n = x.shape[1]
    lags = np.arange(38, min(188, n - 50) + 1)
    if not lags.size:
        raise ValueError("At least 88 observed samples are needed")
    ac = np.empty((x.shape[0], len(lags)))
    for j, lag in enumerate(lags):
        a, b = x[:, :-lag], x[:, lag:]
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
        ac[:, j] = np.divide((a * b).sum(1), den, out=np.zeros(len(x)), where=den > 0)
    best = ac.max(1, keepdims=True)
    local = np.ones_like(ac, dtype=bool)
    local[:, 1:] &= ac[:, 1:] >= ac[:, :-1]
    local[:, :-1] &= ac[:, :-1] >= ac[:, 1:]
    ok = local & (ac >= 0.9 * best) & (best > 0)
    first = np.where(ok.any(1), ok.argmax(1), ac.argmax(1))
    lag = lags[first, None]
    index = n - lag + np.arange(length) % lag
    return np.take_along_axis(x, index, axis=1)


def splice(context, future):
    """Join measured prefixes and continuations before min–max normalization."""
    context = np.asarray(context, dtype=np.float64)
    if future.ndim == context.ndim + 1:
        context = context[..., None, :]
    context = np.broadcast_to(context, future.shape[:-1] + (CUT,))
    return minmax(np.concatenate((context, future), axis=-1))


class Generator:
    def __init__(self, args):
        from omnicardio.inference import OmniCardio

        self.model = OmniCardio.from_pretrained(args.model, checkpoint_dir=args.checkpoints, device=args.device)
        self.args = args
        self.rng = np.random.default_rng(args.seed)

    def __call__(self, values, source, task, *, draws=None, individual=False):
        import torch

        target = source if task == "continue" else "ecg"
        outputs = []
        for i in range(0, len(values), self.args.batch_size):
            batch = np.ascontiguousarray(values[i:i + self.args.batch_size], dtype=np.float32)
            result = self.model.generate(
                {source: torch.from_numpy(batch).to(self.args.device)}, target, task,
                draws=self.args.draws if draws is None else draws,
                seed=int(self.rng.integers(2**31)), draw_batch=self.args.draw_batch,
                return_draws=individual,
            )
            outputs.append(result.detach().cpu().numpy())
        return np.concatenate(outputs)

    def restore(self, ppg, ecg, mask):
        translated = minmax(self(ppg, "ppg", "translate"))
        incomplete = np.where(mask, -1.0, ecg)
        predicted = minmax(self(incomplete, "ecg", "impute"))
        return translated, np.where(mask, predicted, ecg)
