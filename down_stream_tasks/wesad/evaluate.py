"""Evaluate wrist PPG translation, ECG imputation or 4-to-10-second continuation."""

import numpy as np

from down_stream_tasks.signal_utils import (
    CUT, FS, WINDOW, Generator, options, process_pool, repeat_last_cycle, splice, write_csv,
)
from .metrics import interpolate_missing, score_blocks, summarize

BLOCK = 120 * FS


def interpolate_blocks(windows, mask):
    pairs = zip(windows.reshape(-1, BLOCK), mask.reshape(-1, BLOCK))
    return np.stack([interpolate_missing(wave, missing) for wave, missing in pairs])


def continuation_scores(windows, modality, generator, pool):
    """Each draw's 12 windows form one uninterrupted block for scoring."""
    per_batch = max(1, generator.args.batch_size // 12)
    estimates = []
    for first in range(0, len(windows), 12 * per_batch):
        context = windows[first:first + 12 * per_batch, :CUT]
        samples = generator(context, modality, "continue", individual=True).astype(np.float16)
        joined = splice(context, samples).reshape(-1, 12, samples.shape[1], WINDOW)
        blocks = joined.transpose(0, 2, 1, 3).reshape(-1, BLOCK)
        features = score_blocks(blocks, modality, pool, continuation=True)
        estimates.append(np.nanmedian(features.reshape(-1, samples.shape[1], 4), axis=1))
    return np.concatenate(estimates)


def evaluate(args):
    generator = Generator(args)
    extra = args.model == "extra"
    duration = 4 if args.model in ("small", "medium") else 10
    rows = []
    with np.load(args.data / "blocks.npz") as data, process_pool(args.workers) as pool:
        subjects = data["subject"]
        truth = score_blocks(data["ecg"], "ecg", pool, continuation=extra)

        def add(name, values, modality="ecg"):
            metrics = score_blocks(values.reshape(-1, BLOCK), modality, pool, continuation=extra)
            rows.extend(summarize(name, metrics, truth, subjects, by_block=extra))

        add("real_ppg", data["ppg"], "ppg")
        ppg, ecg = data[f"ppg_{duration}s"], data[f"ecg_{duration}s"]
        if extra:
            for modality, values in (("ppg", ppg), ("ecg", ecg)):
                context = values[:, :CUT]
                mask = np.zeros_like(values, dtype=bool)
                mask[:, CUT:] = True
                add(f"{modality}_linear_fill", interpolate_blocks(values, mask), modality)
                repeat = repeat_last_cycle(context)
                add(f"{modality}_repeat", splice(context, repeat), modality)
                estimates = continuation_scores(values, modality, generator, pool)
                rows.extend(summarize(f"{modality}_extra", estimates, truth, subjects, by_block=True))
        else:
            mask = data[f"mask_{duration}s"]
            add("linear_interpolation", interpolate_blocks(ecg, mask))
            translated, imputed = generator.restore(ppg, ecg, mask)
            add("ppg_to_ecg", translated)
            add("imputed_ecg", imputed)
    write_csv(args.output / f"{args.model}.csv", rows)


if __name__ == "__main__":
    evaluate(options("wesad", "evaluate", __doc__, models=("small", "medium", "large", "extra")))
