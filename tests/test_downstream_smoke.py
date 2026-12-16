"""Run downstream pipelines on synthetic recordings. Use --fake to skip loading models."""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from down_stream_tasks.signal_utils import CUT, FS, WINDOW, Generator, repeat_last_cycle

AF = "mimic_perform_af"
VITAL = "vitaldb_bp"
CONFIG = ROOT / "configs" / "downstream"


def run(root, task, stage, source, dest, *args):
    module = f"down_stream_tasks.{task}.{stage}"
    argv = [module, "--config", CONFIG / f"{task}.yaml", "--workers", 1,
            "--data", root / task / source, "--output", root / task / dest, *args]
    with patch.object(sys, "argv", list(map(str, argv))):
        runpy.run_module(module, run_name="__main__")


def signals(seconds, fs, bpm):
    t = np.arange(seconds * fs) / fs
    phase = (t * bpm / 60 + 0.02 * np.sin(2 * np.pi * t / 7)) % 1

    def pulse(center, width):
        return np.exp(-0.5 * ((phase - center) / width) ** 2)

    ecg = pulse(0.25, 0.017) - 0.18 * pulse(0.29, 0.02) + 0.15 * pulse(0.56, 0.06)
    ppg = pulse(0.46, 0.09) + 0.25 * pulse(0.7, 0.08)
    return ppg, ecg


def prepare_wesad(root):
    folder = root / "wesad/raw/S2"
    folder.mkdir(parents=True)
    wrist, _ = signals(120, 64, 75)
    _, chest = signals(120, 700, 75)
    with (folder / "S2.pkl").open("wb") as stream:
        pickle.dump({"signal": {"wrist": {"BVP": wrist}, "chest": {"ECG": chest}}}, stream)
    run(root, "wesad", "prepare", "raw", "data")
    with np.load(root / "wesad/data/blocks.npz") as data:
        assert data["ecg"].shape == (1, 120 * FS)
        for seconds in (4, 10):
            mask = data[f"mask_{seconds}s"]
            assert mask.shape == (120 // seconds, seconds * FS)
            assert np.all(mask.sum(axis=1) == 0.3 * seconds * FS)


def prepare_af(root):
    folder = root / AF / "raw"
    folder.mkdir(parents=True)
    # Folds refer to positions in the concatenated MAT files before screening.
    for name, rows, label in (("af", range(19), 1), ("non_af", range(19, 35), 0)):
        records = np.empty(len(rows), dtype=[("fix", "O"), ("ppg", "O"), ("ekg", "O")])
        for i, subject in enumerate(rows):
            ppg, ecg = signals(10, FS, 75 if label else 60)
            records[i] = ({"subj_id": f"s{subject}", "af_status": label},
                          {"v": ppg, "fs": FS}, {"v": ecg, "fs": FS})
        savemat(folder / f"mimic_perform_{name}_data.mat", {"data": records})
    partitions = CONFIG / "af_folds.json"
    run(root, AF, "prepare", "raw", "data", "--folds", partitions)
    folds = json.loads(partitions.read_text())
    assert json.loads((root / AF / "data/folds.json").read_text()) == folds
    run(root, AF, "fit", "data", "heads")
    for seconds in (4, 10):
        with np.load(root / AF / f"data/windows_{seconds}s.npz") as data:
            assert len(np.unique(data["subject"])) == 33
            np.testing.assert_array_equal(data["label"], data["subject"] < 19)
        with np.load(root / AF / f"heads/heads_{seconds}s.npz") as heads:
            for modality in ("ppg", "ecg"):
                assert heads[modality].shape == (10, 19) and np.isfinite(heads[modality]).all()


def prepare_vitaldb(root):
    folder = root / VITAL / "raw"
    folder.mkdir(parents=True)
    pulse = np.sin(2 * np.pi * np.arange(WINDOW) / FS)
    # Three windows for A and one for B, with falling, stable and rising SBP.
    for i, (patient, start, end) in enumerate([("A", 90, 60), ("A", 85, 85),
                                                ("A", 60, 60), ("B", 80, 105)]):
        bp = np.where(np.arange(WINDOW) < CUT, start, end) + 20 * pulse
        with h5py.File(folder / f"{i}.mat", "w") as handle:
            fields = handle.create_group("Subj_Wins")
            fields["SubjectID"] = [ord(patient)]
            fields["ECG_Record"] = fields["PPG_Record"] = pulse
            fields["ABP_Raw"] = bp
            fields["SegSBP"], fields["SegDBP"] = [bp.max()], [bp.min()]
            for key in ("ABP_SPeaks", "ECG_RPeaks", "PPG_SPeaks"):
                fields[key] = np.arange(32, WINDOW, FS)
    run(root, VITAL, "prepare", "raw", "data", "--count", 4)
    with np.load(root / VITAL / "data/windows.npz") as data:
        np.testing.assert_array_equal(data["patient"], [0, 0, 0, 1])

    train = root / VITAL / "population"
    train.mkdir()
    np.save(train / "part1_seg_bp.npy", np.array([90, 100, 70, 65])[:, None] + 20 * pulse)
    np.savez(train / "dataset_shards_BP_minmax.npz", part_offsets=[0, 4],
             train_indices=[0, 1], val_indices=[2], test_indices=[3])
    run(root, VITAL, "population", "population", "data")
    baseline = json.loads((root / VITAL / "data/population.json").read_text())
    np.testing.assert_allclose(baseline["population_mean"], [115, 75, 95], atol=0.01)


class FakeGenerator(Generator):
    def __init__(self, args):
        self.args = args

    def __call__(self, values, source, task, *, draws=None, individual=False):
        output = repeat_last_cycle(values) if task == "continue" else values
        if individual:
            return np.repeat(output[:, None], draws or self.args.draws, axis=1)
        return output


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_forecast(path, fake):
    rows = {(r["method"], r["metric"]): r for r in read_csv(path)}
    assert len(rows) == 18
    for method in ("population_mean", "linear", "extra"):
        row = rows[method, "MAP_mae_mmHg"]
        assert (row["windows"], row["patients"]) == ("4", "2")
        assert np.isfinite(float(row["value"]))
        for metric in ("low_MAP_auprc", "low_MAP_initial_ge65_auprc", "SBP_direction_macro_f1"):
            row = rows[method, metric]
            assert int(row["windows"]) > 0 and 0 <= float(row["value"]) <= 1
    # Constant scores yield patient-weighted prevalence, including after the MAP filter.
    for metric, expected in (("MAP_mae_mmHg", ((35 + 10 + 35) / 3 + 10) / 2),
                             ("low_MAP_auprc", 1 / 3), ("low_MAP_initial_ge65_auprc", 1 / 4)):
        np.testing.assert_allclose(float(rows["population_mean", metric]["value"]), expected, atol=1e-5)
    if fake:
        np.testing.assert_allclose(float(rows["extra", "SBP_direction_macro_f1"]["value"]), 1 / 6)


def evaluate(root, args, model):
    generator = None

    def load_once(settings):
        nonlocal generator
        if generator is None:
            generator = (FakeGenerator if args.fake else Generator)(settings)
        return generator

    common = ("--model", model, "--device", args.device, "--checkpoints", args.checkpoints,
              "--draws", args.draws, "--draw-batch", args.draws, "--batch-size", 32)
    with patch("down_stream_tasks.signal_utils.Generator", load_once):
        run(root, "wesad", "evaluate", "data", "results", *common)
        run(root, AF, "evaluate", "data", "results", *common, "--heads", root / AF / "heads")
        if model == "extra":
            run(root, VITAL, "evaluate", "data", "results", *common,
                "--population", root / VITAL / "data/population.json")
            check_forecast(root / VITAL / "results/forecast.csv", args.fake)

    wesad = read_csv(root / "wesad/results" / f"{model}.csv")
    assert len(wesad) == (28 if model == "extra" else 16)
    assert any(r["metric"] == "HR_bpm" and r["waveform"] == "real_ppg"
               and r["valid_blocks"] == "1" and np.isfinite(float(r["mae"])) for r in wesad)
    rows = read_csv(root / AF / "results" / f"{model}_folds.csv")
    summary = read_csv(root / AF / "results" / f"{model}.csv")
    assert len(summary) == (8 if model == "extra" else 5)
    for row in summary:
        folds = [r for r in rows if r["waveform"] == row["waveform"]]
        assert {int(r["fold"]) for r in folds} == set(range(10))
        assert sum(int(r["n"]) for r in folds) == int(row["n"]) >= 26
        for metric in ("accuracy", "auroc", "sensitivity", "specificity"):
            assert 0 <= float(row[metric]) <= 1
            np.testing.assert_allclose(float(row[metric]), np.mean([float(r[metric]) for r in folds]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--fake", action="store_true", help="Use deterministic stand-ins for generation")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="omnicardio-downstream-") as tmp:
        root = Path(tmp)
        prepare_wesad(root)
        prepare_af(root)
        prepare_vitaldb(root)
        for model in ("small", "extra"):
            evaluate(root, args, model)
    print("Downstream smoke checks passed", "(fake)" if args.fake else "(small, extra)")


if __name__ == "__main__":
    main()
