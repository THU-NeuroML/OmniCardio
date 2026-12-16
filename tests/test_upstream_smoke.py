"""Run on one CUDA GPU. Uses generated data and temporary outputs only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CUFFLESS, PULSEDB, EXTRA = "cuffless4s", "pulsedb10s", "continuation"


def fixture(work: Path, folder: str) -> dict:
    data = read_config(folder, "train_codec_small" if folder == CUFFLESS else "train_codec")["data"]
    home = work / folder
    home.mkdir()
    rng = np.random.default_rng(423)
    signals = rng.uniform(-1, 1, (4, 3, data["signal_length"])).astype(np.float32)
    signals[:, 1] = 100 + signals[:, 1] * 40
    data["split_path"] = str(home / "split.npz")
    if folder == CUFFLESS:
        data["signal_path"] = str(home / "signals.npy")
        np.save(data["signal_path"], signals)
        run(work, "prepare_4s", {"data": data, "split": {"test_size": 1, "validation_size": 1}})
    else:
        data["parts_path"] = str(home)
        for part, signal in enumerate(signals, 1):
            for index, name in enumerate(("ppg_with_resp", "bp", "ecg_with_resp")):
                np.save(home / f"part{part}_seg_{name}.npy", signal[None, index])
        np.savez(data["split_path"], train_indices=[0, 2], val_indices=[1], test_indices=[3])
    return data


def read_config(folder: str, name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / folder / f"{name}.yaml").read_text(encoding="utf-8"))


def run(work: Path, task: str, config: dict):
    path = work / f"{task}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    cmd = [sys.executable, "-m"]
    if task in ("train_lm", "finetune"):
        cmd.extend(["torch.distributed.run", "--standalone", "--nproc_per_node=1", "--module"])
    cmd.extend([f"omnicardio.workflow.{task}", "--config", str(path)])
    print(f"Running {task} {config.get('output', {})}", flush=True)
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def inference_checkpoint(home: Path, state: dict) -> Path:
    """Keep only fields included with the distributed weights."""
    import torch

    fields = ["model_state_dict"]
    if "codec_config" in state:
        fields.extend(["codec_config", "normalization"])
    else:
        fields.append("lm_config")
    if "completed_epochs" in state:
        fields.append("completed_epochs")
    path = home / "weights.pt"
    torch.save({key: state[key] for key in fields}, path)
    return path


def exercise_codec(work: Path, data: dict, folder: str, suffix: str):
    import torch

    cfg = read_config(folder, "train_codec" + suffix)
    cfg.update(data=data)
    cfg["training"].update(batch_size=6, num_workers=0, num_epochs=2, validation_samples_per_epoch=1)
    home = work / folder / "codec"
    cfg["output"].update(dir=str(home), checkpoint_save_interval=1)
    run(work, "train_codec", cfg)
    checkpoint = home / "checkpoints" / "codec_last.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["epoch"] == 2 and state["optimizer_state_dict"]["state"]
    # Restart from the archived first epoch with the same two-epoch cosine schedule.
    cfg["resume"] = str(checkpoint.with_name("codec_1.pt"))
    cfg["output"]["dir"] = str(home / "resume")
    run(work, "train_codec", cfg)
    restored = torch.load(home / "resume/checkpoints/codec_last.pt", map_location="cpu", weights_only=True)
    assert restored["epoch"] == restored["scheduler_state_dict"]["last_epoch"] == 2
    for key, value in state["model_state_dict"].items():
        torch.testing.assert_close(value, restored["model_state_dict"][key], rtol=1e-4, atol=1e-5)
    checkpoint = inference_checkpoint(home, state)
    del state, restored
    for name in ("tokenize", "eval_codec"):
        cfg = read_config(folder, name + suffix)
        cfg["data"].update(data)
        cfg["codec_checkpoint"] = str(checkpoint)
        if name == "tokenize":
            cfg["inference"].update(num_workers=0, batch_size=2)
            cfg["output"]["path"] = str(home / "tokens.pt")
        else:
            cfg["evaluation"].update(num_workers=0, batch_size=1)
            cfg["output"]["dir"] = str(home / "reconstruction")
        run(work, name, cfg)
    tokens = torch.load(home / "tokens.pt", map_location="cpu", weights_only=True)["codes"]
    assert tokens.shape == (4, 3, 100 if folder == CUFFLESS else 125, 3)
    return str(checkpoint)


def exercise_lm(work, folder, data, size, codec, parent=None):
    import torch

    suffix = "_" + size if folder == CUFFLESS else ""
    cfg = read_config(folder, "train_lm" + suffix)
    cfg.update(data=data, codec_checkpoint=codec, init_checkpoint=parent)
    cfg["training"].update(
        batch_size=2, num_workers=0, smoke_test=True, train_epoch_limit=1,
        max_train_batches=1, max_val_batches=1, validation_samples_per_epoch=1,
    )
    home = work / size
    cfg["output"]["dir"] = str(home)
    checkpoint = home / "checkpoints" / "last.pt"
    run(work, "train_lm", cfg)
    cfg.update(resume=str(checkpoint), init_checkpoint=None)
    cfg["training"]["train_epoch_limit"] = 2
    run(work, "train_lm", cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["completed_epochs"] == state["scheduler_state_dict"]["last_epoch"] == 2
    assert state["optimizer_state_dict"]["state"]
    checkpoint = inference_checkpoint(home, state)
    del state
    cfg = read_config(folder, "eval_lm" + suffix)
    cfg.update(lm_checkpoint=str(checkpoint), codec_checkpoint=codec)
    cfg["data"].update(data)
    cfg["evaluation"].update(batch_size=1, num_workers=0, max_samples=1)
    if folder == EXTRA:
        cfg["evaluation"].update(routes=["continue_ppg_to_ecg"], continuation_prefix_tokens=[100])
    else:
        cfg["evaluation"].update(routes=["impute_ecg"])
    cfg["output"]["dir"] = str(home / "eval")
    run(work, "eval_lm", cfg)
    report = json.loads((home / "eval/summary.json").read_text())
    assert report["num_examples"] == 1 and "mae" in report["metrics"]
    if size == "small":
        cfg = read_config(folder, "rescore_small")
        cfg["predictions_dir"] = str(home / "eval")
        cfg["output"]["dir"] = str(home / "rescore")
        run(work, "eval_metrics", cfg)
        assert json.loads((home / "rescore/summary.json").read_text())["protocol"] == "full_segment"
    return str(checkpoint)


def exercise_finetuning(work, data, codec, parent, tasks):
    import torch

    for key in tasks:
        cfg = read_config(CUFFLESS, "finetune_" + key)
        home = work / key
        cfg.update(data=data, codec_checkpoint=codec, init_checkpoint=parent)
        cfg["training"].update(global_batch_size=2, num_epochs=1)
        cfg["output"]["dir"] = str(home)
        run(work, "finetune", cfg)
        checkpoint = home / "checkpoints/best.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["completed_epochs"] == 1 and state["protocol"]["route"] == cfg["route"]
        assert state["optimizer_state_dict"]["state"]
        if key != tasks[0]:
            del state
            continue
        checkpoint = inference_checkpoint(home, state)
        del state
        cfg = read_config(CUFFLESS, "eval_medium_" + key)
        cfg.update(lm_checkpoint=str(checkpoint), codec_checkpoint=codec)
        cfg["data"].update(data)
        cfg["evaluation"].update(batch_size=1, draw_batch=25, num_workers=0)
        cfg["output"]["dir"] = str(home / "eval")
        run(work, "eval_lm", cfg)
        assert json.loads((home / "eval/summary.json").read_text())["num_examples"] == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", "4s", "10s"], default="all")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="omnicardio-smoke-") as tmp:
        work = Path(tmp)
        if args.suite in ("all", "4s"):
            data = fixture(work, CUFFLESS)
            codec = exercise_codec(work, data, CUFFLESS, "_small")
            exercise_lm(work, CUFFLESS, data, "small", codec)
            medium = exercise_lm(work, CUFFLESS, data, "medium", codec)
            exercise_finetuning(work, data, codec, medium, [
                "ecg_imputation", "ppg_imputation", "ppg_to_ecg", "ppg_to_abp",
            ])
        if args.suite in ("all", "10s"):
            data = fixture(work, PULSEDB)
            codec = exercise_codec(work, data, PULSEDB, "")
            large = exercise_lm(work, PULSEDB, data, "large", codec)
            exercise_lm(work, EXTRA, data, "extra", codec, large)
    print("Upstream smoke checks passed:", args.suite)


if __name__ == "__main__":
    main()
