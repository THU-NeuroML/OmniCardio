"""AF detection after PPG translation, ECG imputation or waveform continuation."""

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from down_stream_tasks.signal_utils import (
    CUT, WINDOW, Generator, options, process_pool, repeat_last_cycle, splice, write_csv,
)
from .fit import extract, fit, load_data, probabilities


def fold_metrics(name, labels, scores, assignment):
    rows = []
    for fold in np.unique(assignment):
        take = assignment == fold
        y, prob = labels[take], scores[take]
        prediction = prob >= 0.5
        rows.append({
            "waveform": name, "fold": int(fold), "n": len(y),
            "accuracy": (prediction == y).mean(),
            "auroc": roc_auc_score(y, prob),
            "sensitivity": prediction[y == 1].mean(),
            "specificity": (~prediction[y == 0]).mean(),
        })
    return rows


def continue_and_predict(windows, modality, assignment, weights, generator, pool):
    predictions = []
    size = generator.args.batch_size
    for start in range(0, len(windows), size):
        context = windows[start:start + size, :CUT]
        draws = generator(context, modality, "continue", individual=True).astype(np.float16)
        completed = splice(context, draws).reshape(-1, WINDOW)
        matrix = extract(completed, modality, pool)
        folds = np.repeat(assignment[start:start + size], draws.shape[1])
        predicted = probabilities(matrix, folds, weights)
        predictions.append(predicted.reshape(len(context), -1).mean(axis=1))
    return np.concatenate(predictions)


def evaluate(args):
    seconds = 4 if args.model in ("small", "medium") else 10
    data, folds, assignment, fingerprint = load_data(args.data, seconds)
    test = assignment >= 0
    assignment = assignment[test]
    labels = data["label"][test]
    rows, summary = [], []

    def add(name, scores):
        batch = fold_metrics(name, labels, scores, assignment)
        rows.extend(batch)
        summary.append({"waveform": name, "n": len(labels), **{
            k: np.mean([r[k] for r in batch]) for k in ("accuracy", "auroc", "sensitivity", "specificity")
        }})

    generator = Generator(args)
    with process_pool(args.workers) as pool:
        if args.heads is None:
            heads = fit(data, folds, pool)
        else:
            with np.load(args.heads / f"heads_{seconds}s.npz") as archive:
                if str(archive["fingerprint"]) != fingerprint:
                    raise ValueError("These heads were fitted to different records or folds.")
                heads = dict(archive)

        def predict(name, waves, modality="ecg"):
            add(name, probabilities(extract(waves, modality, pool), assignment, heads[modality]))

        ppg, ecg = data["ppg"][test], data["ecg"][test]
        predict("real_ppg", ppg, "ppg")
        predict("real_ecg", ecg)
        if args.model == "extra":
            for modality, windows in (("ppg", ppg), ("ecg", ecg)):
                prefix = windows[:, :CUT]
                observed = np.full_like(windows, -1)
                observed[:, :CUT] = prefix
                predict(f"{modality}_4s_only", observed, modality)
                predict(f"{modality}_repeat", splice(prefix, repeat_last_cycle(prefix)), modality)
                add(f"{modality}_extra", continue_and_predict(
                    windows, modality, assignment, heads[modality], generator, pool,
                ))
        else:
            mask = data["mask"][test]
            predict("incomplete_ecg", np.where(mask, -1.0, ecg))
            translated, imputed = generator.restore(ppg, ecg, mask)
            predict("ppg_to_ecg", translated)
            predict("imputed_ecg", imputed)
    write_csv(args.output / f"{args.model}_folds.csv", rows)
    write_csv(args.output / f"{args.model}.csv", summary)


if __name__ == "__main__":
    evaluate(options(
        "mimic_perform_af", "evaluate", __doc__, models=("small", "medium", "large", "extra"),
        extra=lambda parser: parser.add_argument("--heads", type=Path, help="Directory written by fit"),
    ))
