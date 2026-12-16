"""Exercise PTB-XL on generated WFDB records and one epoch of each real classifier."""

import csv
import json
import os
import sys

import numpy as np
import pytest
import wfdb

from down_stream_tasks.ptbxl.__main__ import main
from down_stream_tasks.ptbxl.prepare import CLASSES, LEADS, assert_patient_folds, read_cache


def write_records(root):
    with (root / "scp_statements.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["code", "diagnostic", "diagnostic_class"])
        writer.writerows((name, 1, name) for name in CLASSES)
    with (root / "ptbxl_database.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ecg_id", "patient_id", "strat_fold", "scp_codes", "filename_hr"])
        t = np.arange(5000)[:, None] / 500
        for i, fold in enumerate([1, 2, 9, 9, 10, 10]):
            name = f"record{i}"
            classes = CLASSES[:2] if i % 2 else CLASSES[2:]
            writer.writerow([i + 1, i + 1, fold, {c: 100 for c in classes}, name])
            phase = t * (1 + i / 20) + np.arange(12)[None, :] / 200
            signals = np.sin(2 * np.pi * phase) + np.exp(-2000 * (phase % 1 - 0.5) ** 2)
            wfdb.wrsamp(name, fs=500, units=["mV"] * 12, sig_name=list(LEADS), p_signal=signals,
                        fmt=["16"] * 12, write_dir=str(root))


def stub_generation(monkeypatch):
    from down_stream_tasks.ptbxl import generate

    class Restore:
        def generate(self, inputs, *, draws, draw_batch, draw_seeds, **kwargs):
            assert draws == 50 and len(draw_seeds) == len(range(0, 50, draw_batch))
            assert len(set(draw_seeds)) == len(draw_seeds)
            return inputs["ecg"].flip(-1)

    def load_model(root, device, *, checkpoint):
        assert checkpoint is None
        return None, None

    def complete(model, codec, lead, first, draws, seed, draw_batch):
        assert draws == 1
        return lead[:, None].expand(-1, 12, -1)

    monkeypatch.setattr(generate.OmniCardio, "from_pretrained", lambda *a, **kw: Restore())
    monkeypatch.setattr(generate, "load_generator", load_model)
    monkeypatch.setattr(generate, "complete", complete)


PROTOCOLS = [("4s", (12, 500)), ("10s", (6, 1250)), ("12lead", (6, 12, 1250))]


@pytest.fixture(params=PROTOCOLS, ids=[p for p, _ in PROTOCOLS])
def cohort(tmp_path, monkeypatch, request):
    protocol, shape = request.param
    import neurokit2 as nk

    def run(stage, *args):
        monkeypatch.setattr(sys, "argv", ["ptbxl", stage, "--protocol", protocol,
                                          "--workdir", str(tmp_path), *map(str, args)])
        main()

    write_records(tmp_path)
    monkeypatch.setattr(nk, "ecg_quality", lambda *a, **kw: "Excellent")
    run("prepare", "--data", tmp_path)
    work = tmp_path / protocol
    cache = read_cache(work / "clean.npz")
    return protocol, shape, cache, run, work


def test_prepare(cohort):
    _, shape, cache, _, _ = cohort
    assert cache["waveforms"].shape == shape
    assert np.isfinite(cache["waveforms"]).all()
    assert np.count_nonzero(cache["fold"] == 10) == shape[0] // 3


def test_ptbxl(tmp_path, monkeypatch, cohort):
    import torch

    protocol, _, _, run, work = cohort
    checkpoints = os.environ.get("OMNICARDIO_PTBXL_CHECKPOINTS")
    if not checkpoints:
        stub_generation(monkeypatch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    common = ["--device", device, "--batch-size", 4]
    run("train", *common, "--epochs", 1, "--seeds", 42)
    run("generate", "--device", device, "--checkpoint-dir", checkpoints or tmp_path)
    report = json.loads((work / "generation.json").read_text())
    assert report["draws"] == (1 if protocol == "12lead" else 50)
    if protocol == "12lead":
        assert set(report["generation_batches"]) == {"12lead"}
    run("evaluate", *common, "--seeds", 42)
    with (work / "metrics.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["class"] == "macro"]
    real = "real12" if protocol == "12lead" else "clean"
    assert {r["condition"] for r in rows} == {real, *report["conditions"]}
    assert all(0 <= float(r["auroc"]) <= 1 for r in rows)
    if protocol == "4s":
        results = read_cache(work / "generated.npz")
        keep = results["incomplete"] != -1
        np.testing.assert_array_equal(results["small_impute"][keep], results["incomplete"][keep])


def test_patient_overlap():
    with pytest.raises(ValueError, match="multiple official folds"):
        assert_patient_folds(np.array([7, 7]), np.array([1, 10]))


def test_ptbxl_generation_seeds():
    from down_stream_tasks.ptbxl import generate

    assert generate.GENERATION_BATCHES == {"small": (32, 5), "medium": (16, 10), "large": (32, 4)}
    assert generate.sampling_seed(42, "small", "denoise", 0, 0) == 16587603880558776296
    assert generate.sampling_seed(42, "medium", "impute", 1, 10) == 17908579324553120716
    assert generate.sampling_seed(42, "large", "denoise", 0, 4) == 14130349854131058838
