"""Prepare, train, generate and evaluate on the official PTB-XL folds."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from omnicardio.workflow.lm_checkpoint import file_sha256
from .prepare import assert_patient_folds, prepare, read_cache, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "train", "generate", "evaluate"):
        cmd = commands.add_parser(stage)
        cmd.add_argument("--protocol", choices=("4s", "10s", "12lead"), required=True)
        cmd.add_argument("--workdir", type=Path, default=Path("runs/ptbxl"))
        if stage == "prepare":
            cmd.add_argument("--data", type=Path, required=True)
            continue
        cmd.add_argument("--device", default=None)
        cmd.add_argument("--config", type=Path, default=Path("configs/downstream/ptbxl.yaml"))
        cmd.add_argument("--batch-size", type=int)
        if stage in ("train", "evaluate"):
            cmd.add_argument("--seeds", nargs="+", type=int)
        if stage == "train":
            cmd.add_argument("--epochs", type=int)
        if stage == "evaluate":
            cmd.add_argument("--clean-only", action="store_true")
        if stage == "generate":
            cmd.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
            cmd.add_argument("--checkpoint", type=Path, help="Optional 12-lead weights")
            cmd.add_argument("--models", nargs="+", choices=("small", "medium", "large"))
            cmd.add_argument("--tasks", nargs="+", choices=("impute", "denoise"))
            cmd.add_argument("--draws", type=int)
            cmd.add_argument("--draw-batch", type=int)
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--affine", type=Path, help="HEEDB train-only affine.json for the 12-lead reference")
    args = parser.parse_args()
    out = args.workdir / args.protocol
    if args.stage == "prepare":
        prepare(args.data, out, args.protocol)
        return
    settings = yaml.safe_load(args.config.read_text())[args.protocol]
    import torch
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    digest = file_sha256(out / "clean.npz")
    data = read_cache(out / "clean.npz")
    require(data["protocol"].item() == args.protocol, "Clean dataset protocol differs")
    assert_patient_folds(data["patient_id"], data["fold"])
    if args.batch_size is not None:
        require(args.batch_size > 0, "Positive batch size required")
        settings["batch_size"] = args.batch_size
    if args.stage == "generate":
        from .generate import generate
        generate(args, settings, data, device, out, digest)
        return
    from .classify import evaluate, fit_seed

    seeds = args.seeds or settings["seeds"]
    require(seeds and len(seeds) == len(set(seeds)), "Specify distinct classifier seeds")
    if args.stage == "train":
        if args.epochs is not None:
            require(args.epochs > 0, "Positive epoch count required")
            settings["epochs"] = args.epochs
        dest = out / "classifiers"
        dest.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            fit_seed(seed, data, dest, device, args.protocol, settings, digest)
    else:
        args.batch_size = args.batch_size or 64
        evaluate(args, data, device, out, digest, seeds)


if __name__ == "__main__":
    main()
