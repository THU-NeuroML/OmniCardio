"""Forecast 6 s of ABP from a 4 s prefix and score SBP, DBP, MAP, SBP direction and low MAP."""

import json
from pathlib import Path

import numpy as np

from omnicardio.contracts import denormalize_bp, normalize_bp
from down_stream_tasks.signal_utils import CUT, Generator, options, process_pool, write_csv
from .metrics import aggregate, read_bp, summarize


def evaluate(args):
    with np.load(args.data / "windows.npz") as windows:
        abp, patients = windows["abp"], windows["patient"]
    baseline = args.population_mean
    if args.population is not None:
        baseline = json.loads(args.population.read_text(encoding="utf-8"))["population_mean"]
    if np.shape(baseline) != (3,) or not np.isfinite(baseline).all():
        raise ValueError("Set the MIMIC training means for SBP, DBP and MAP in mmHg")
    generator = Generator(args)
    levels, fractions, controls = [], [], []
    with process_pool(args.workers) as pool:
        for start in range(0, len(abp), args.batch_size):
            context = normalize_bp(abp[start:start + args.batch_size, :CUT])
            draws = generator(context, "abp", "continue", individual=True)
            draws = denormalize_bp(draws.astype(np.float64))
            mean, low = aggregate(draws, pool)
            levels.append(mean)
            fractions.append(low)

            # Use the same valid-beat intersection for all methods, including both decoding controls.
            greedy = generator(context, "abp", "continue", draws=1)
            greedy = denormalize_bp(greedy.astype(np.float64))
            controls.append((read_bp(greedy)[1] > 0) & (read_bp(draws.mean(axis=1))[1] > 0))

    before, initial_beats, linear = read_bp(abp[:, :CUT], trend=True)
    truth, future_beats, _ = read_bp(abp[:, CUT:])
    valid = (initial_beats > 0) & (future_beats > 0) & np.concatenate(controls)
    predictions = {"population_mean": np.broadcast_to(baseline, truth.shape),
                   "linear": linear, "extra": np.concatenate(levels)}
    for prediction in predictions.values():
        valid &= np.isfinite(prediction[:, :2]).all(axis=1)
    scores = summarize(patients, before, truth, predictions, np.concatenate(fractions), valid)
    write_csv(args.output / "forecast.csv", scores)


if __name__ == "__main__":
    evaluate(options(
        "vitaldb_bp", "evaluate", __doc__, models=("extra",),
        extra=lambda p: p.add_argument("--population", type=Path, help="Optional population.json from population"),
    ))
