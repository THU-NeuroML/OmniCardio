"""Run the Lead II workflow with a small randomly initialized backbone and synthetic ECG."""

from dataclasses import asdict
import json
import shutil
import sys

import numpy as np
import pytest
import torch

from omnicardio.cardiocodec.config import CodecConfig
from omnicardio.cardiocodec.model import CardioCodec
from omnicardio.cardiolm.config import LMConfig
from omnicardio.cardiolm.model import CardioLM
from omnicardio.contracts import BP_MEAN, BP_SCALE
from omnicardio.workflow import lead_ii_q0 as flow
from omnicardio.workflow.lead_ii_q0_data import TokenCache, as_float


def make_weights(root):
    torch.manual_seed(7)
    codec = CardioCodec(CodecConfig(branch_channels=16, kernel_sizes=(3, 5), strides=(2, 5),
                                   rvq_kmeans_init=False))
    lm = CardioLM(LMConfig(num_codebooks=1, d_model=32, nhead=4, global_layers=1, local_layers=0))
    (root / "cardiocodec").mkdir(parents=True)
    (root / "cardiolm").mkdir()
    torch.save({"codec_config": asdict(codec.config), "model_state_dict": codec.state_dict(),
                "normalization": {"BP": {"mean": BP_MEAN, "scale": BP_SCALE}}},
               root / "cardiocodec/large.pt")
    torch.save({"lm_config": asdict(lm.config), "model_state_dict": lm.state_dict()},
               root / "cardiolm/large.pt")


def test_training_and_generation(tmp_path, monkeypatch):
    def run(stage, *args):
        monkeypatch.setattr(sys, "argv", ["lead_ii_q0", stage, "--device", "cpu",
                                          "--checkpoint-dir", str(weights), *map(str, args)])
        flow.main()

    weights = tmp_path / "weights"
    make_weights(weights)
    root, tokens, run_dir = (tmp_path / name for name in ("data", "tokens", "run"))
    (root / "train").mkdir(parents=True)
    waves = np.random.default_rng(11).uniform(-1, 1, (5, 12, 1250)).astype(np.float32)
    np.save(root / "train/a.npy", waves[:1])
    np.savez(root / "train/b.npz", waveforms=waves[1:2])
    torch.save({"waveforms": torch.from_numpy(waves[2:3])}, root / "val.pt")
    test = np.rint(waves[3:] * 32767).astype(np.int16)
    np.save(root / "test.npy", test)
    np.save(root / "observed.npy", test[:, 1])
    np.save(root / "patients.npy", ["a", "a"])
    run("tokenize", "--data", root, "--tokens", tokens, "--batch-size", 1)
    cache = TokenCache(tokens)
    assert cache.shard_lengths("train") == [1, 1]
    expected = torch.cat([cache.read("train", [i]) for i in (1, 0, 1)])
    assert torch.equal(cache.read("train", [1, 0, 1]), expected)
    assert json.loads((tokens / "affine.json").read_text())["samples"] == 2500

    train_args = ["--tokens", tokens, "--output", run_dir, "--global-batch", 3, "--micro-batch", 1,
                  "--epochs", 2]
    last = run_dir / "last.pt"
    save = flow._atomic_save

    def save_first(path, state):
        save(path, state)
        if path == last and len(state["history"]) == 1:
            shutil.copyfile(path, run_dir / "first.pt")

    with monkeypatch.context() as patch:
        patch.setattr(flow, "_atomic_save", save_first)
        run("train", *train_args)
    original = torch.load(last, map_location="cpu", weights_only=True)
    assert len(original["rng_states"]) == 1
    training = original["contract"]["training"]
    assert (training["backbone_lr"], training["new_module_lr"]) == (1e-4, 5e-4)
    shutil.copyfile(run_dir / "first.pt", last)
    run("train", *train_args, "--resume")
    resumed = torch.load(last, map_location="cpu", weights_only=True)
    for name, value in original["model_state_dict"].items():
        torch.testing.assert_close(resumed["model_state_dict"][name], value, rtol=0, atol=0)
    history = json.loads((run_dir / "metrics.json").read_text())
    assert len(history) == 2 and history[0]["tokens"] == 11 * 125
    assert np.isfinite([history[0]["train_ce"], history[0]["ce"]]).all()
    checkpoint = run_dir / "12lead.pt"
    (weights / "finetuned").mkdir()
    shutil.copyfile(checkpoint, weights / "finetuned/12lead.pt")
    run("generate", "--input", root / "observed.npy", "--output", root / "pred.npy")
    pred = np.load(root / "pred.npy")
    assert pred.shape == (2, 12, 1250) and np.isfinite(pred).all()
    np.testing.assert_array_equal(pred[:, 1], as_float(test[:, 1]))
    run("evaluate", "--data", root, "--output", root / "metrics.json",
        "--affine", tokens / "affine.json", "--patient-ids", root / "patients.npy")
    report = json.loads((root / "metrics.json").read_text())
    assert (report["windows"], report["patients"], report["draws"]) == (2, 1, 1)
    assert report["checkpoint"] == "12lead.pt"
    assert set(report["window_macro"]) == {"affine", "generated"}
    assert len(report["patient_macro"]["generated"]["by_lead"]) == 11
    np.savez(root / "clean.npz", protocol="12lead", fold=[1, 9, 10], patient_id=[1, 2, 3],
             waveforms=waves[:3])
    run("evaluate", "--ptbxl-cache", root / "clean.npz", "--output", root / "ptbxl.json",
        "--checkpoint", checkpoint)
    ptbxl = json.loads((root / "ptbxl.json").read_text())
    assert ptbxl["windows"] == ptbxl["patients"] == 1
    assert "shifted_pcc" in ptbxl["window_macro"]["generated"]["macro"]
    run("evaluate", "--data", root, "--output", root / "mean50.json",
        "--draws", 50, "--draw-batch", 50, "--patient-ids", root / "patients.npy")
    report = json.loads((root / "mean50.json").read_text())
    assert (report["checkpoint"], report["draws"], report["patients"]) == ("12lead.pt", 50, 1)
    assert np.isfinite(report["patient_macro"]["generated"]["macro"]["pcc"])
    damaged = tokens / "train_00000.npy"
    damaged.replace(tokens / "original.npy")
    damaged.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Token shard changed"):
        TokenCache(tokens)


def test_lead_metrics_and_padding():
    ids, valid = flow.update_batch(np.arange(5), 4, 1, 2, 2)
    np.testing.assert_array_equal(ids[valid], [4])
    perfect = torch.arange(1250, dtype=torch.float32).view(1, 1, -1)
    scores, valid = flow.waveform_scores(perfect, perfect)
    assert valid.all()
    np.testing.assert_allclose(scores[0, 0, :4], [0, 0, 0, 1], atol=1e-6)
    waveform = torch.randn(1, 1, 1250)
    scores, _ = flow.waveform_scores(waveform.roll(10, dims=-1), waveform)
    assert scores[0, 0, 3] < 0.9
    np.testing.assert_allclose(scores[0, 0, 4], 1, atol=1e-6)


def test_patient_mean_gives_each_patient_equal_weight():
    values = np.zeros((3, 11, len(flow.METRICS)), np.float32)
    values[:, :, 3] = np.array([0.2, 0.4, 0.9])[:, None]
    ids = np.array(["A/7", "A/7", "B/7"])
    patient = flow.summarize_scores(values, ids)
    assert patient["macro"]["pcc"] == pytest.approx(0.6)
    assert patient["by_lead"]["I"]["pcc"] == pytest.approx(0.6)
    assert flow.summarize_scores(values)["macro"]["pcc"] == pytest.approx(0.5)
