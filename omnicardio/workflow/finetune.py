"""Task-specific 4-second fine-tuning of OmniCardio-Medium."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

from omnicardio.cardiocodec.data import build_multimodal_dataset, load_split_ids
from omnicardio.cardiocodec.inference import load_frozen_codec
from omnicardio.cardiolm.config import LMConfig
from omnicardio.cardiolm.data import CardioLMDataset, collate_lm_examples
from omnicardio.cardiolm.loss import compute_lm_loss
from omnicardio.cardiolm.model import CardioLM
from omnicardio.cardiolm.tasks import TaskConfig, all_task_specs
from omnicardio.workflow.decoding import route_name
from omnicardio.workflow.lm_checkpoint import file_sha256, publish_last
from omnicardio.workflow.train_lm import (
    forward_lm_batch, initialize_lm_weights, run_on_rank_zero, setup_distributed,
)


ROUTES = ("impute_ppg", "impute_ecg", "translate_ppg_to_ecg", "translate_ppg_to_bp")


def datasets(config: dict) -> tuple[CardioLMDataset, CardioLMDataset]:
    route = config["route"]
    if route not in ROUTES:
        raise ValueError(f"Expected a single Medium-F task in {ROUTES}.")
    spec = next(s for s in all_task_specs(1) if route_name(s) == route)
    data = config["data"]
    if (data["signal_length"], data["sampling_rate_hz"]) != (500, 125):
        raise ValueError("Medium-F requires 4 s windows at 125 Hz.")
    ids = {k: load_split_ids(data["split_path"], k + "_indices") for k in ("train", "val", "test")}
    joined = np.concatenate(list(ids.values()))
    if any(not len(v) for v in ids.values()) or len(np.unique(joined)) != len(joined):
        raise ValueError("Expected nonempty, disjoint partitions without duplicate sample IDs.")

    def build(split: str) -> CardioLMDataset:
        return CardioLMDataset(
            build_multimodal_dataset(data, ids[split]), TaskConfig(**config["tasks"]),
            training=split == "train", seed=config["training"]["seed"], specs=(spec,),
        )

    return build("train"), build("val")


def epoch_pass(model, codec, dataset, settings, device, epoch, optimizer=None):
    training = optimizer is not None
    model.train(training)
    size = settings["global_batch_size"]
    seed = settings["seed"]
    rank, world = dist.get_rank(), dist.get_world_size()
    if training:
        dataset.set_epoch(epoch - 1)
        sequence = np.random.SeedSequence([seed, epoch, rank])
        torch.manual_seed(int(sequence.generate_state(1, dtype=np.uint64)[0]))
        order = np.random.default_rng([seed, epoch]).permutation(len(dataset))
    else:
        order = np.arange(len(dataset))

    total = torch.zeros(2, device=device, dtype=torch.float64)
    with torch.set_grad_enabled(training):
        for start in range(0, len(order), size):
            rows = order[start:start + size]
            local = rows[rank::world]
            # All ranks need a backward pass even for a tail shorter than world size.
            used = local if len(local) else rows[:1]
            # An explicit path keeps the canonical corruption seed after subsetting.
            batch = collate_lm_examples([dataset[int(i), 0] for i in used])
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, inputs = forward_lm_batch(
                model if training else model.module, codec, batch, device, settings["use_bf16"],
            )
            loss = compute_lm_loss(logits, inputs["target_codes"], inputs["loss_mask"])
            if training:
                # DDP averages rank means. Correct the weight of the final partial batch.
                (loss * (world * len(local) / len(rows))).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
                optimizer.step()
            total[0] += loss.detach().double() * len(local)
            total[1] += len(local)
    dist.all_reduce(total)
    ce = (total[0] / total[1]).item()
    if total[1].item() != len(dataset) or not math.isfinite(ce):
        raise RuntimeError("Incomplete pass or non-finite cross entropy.")
    return ce


def train(config, device, rank):
    settings = config["training"]
    if settings["global_batch_size"] <= 0 or settings["num_epochs"] <= 0:
        raise ValueError("Expected a positive global batch size and epoch count.")
    torch.manual_seed(settings["seed"])
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if settings["deterministic"]:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    train_set, val_set = datasets(config)
    codec = load_frozen_codec(config["codec_checkpoint"], device)
    model = CardioLM(LMConfig(**config["model"]))
    model.config.assert_codec_compatible(codec.config)
    if (model.config.global_layers, model.config.d_model, model.config.num_codebooks,
            codec.config.compression_factor) != (7, 512, 1, 5):
        raise ValueError("Expected the Medium LM and a 5-fold codec.")
    resume = config.get("resume")
    if not resume:
        initialize_lm_weights(config["init_checkpoint"], model)
    model = DDP(model.to(device), device_ids=[device.index], broadcast_buffers=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings["num_epochs"], eta_min=settings["lr_min"],
    )
    output = Path(config["output"]["dir"])
    directory = output / "checkpoints"
    last = directory / "last.pt"
    protocol = {
        "route": config["route"], "tasks": config["tasks"], "training": settings,
        "world_size": dist.get_world_size(), "data": config["data"],
        "codec_sha256": file_sha256(config["codec_checkpoint"]),
        "split_sha256": file_sha256(config["data"]["split_path"]),
    }
    completed, best = 0, math.inf
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state.get("protocol") != protocol or state["lm_config"] != asdict(model.module.config):
            raise ValueError("Resume requires a matching Medium-F training checkpoint.")
        model.module.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        completed, best = state["completed_epochs"], state["best_val_loss"]
        del state

    def prepare():
        if not resume and last.exists():
            raise FileExistsError(f"Set resume or choose a fresh output directory: {last}")
        directory.mkdir(parents=True, exist_ok=True)

    run_on_rank_zero(rank, prepare)
    for epoch in range(completed + 1, settings["num_epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_ce = epoch_pass(model, codec, train_set, settings, device, epoch, optimizer)
        val_ce = epoch_pass(model, codec, val_set, settings, device, epoch)
        scheduler.step()
        improved = val_ce < best
        best = min(best, val_ce)

        def save():
            record = {"epoch": epoch, "train_ce": train_ce, "validation_ce": val_ce, "lr": lr}
            checkpoint = {
                "lm_config": asdict(model.module.config), "model_state_dict": model.module.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                "completed_epochs": epoch, "best_val_loss": best, "protocol": protocol, "metrics": record,
            }
            temp = last.with_suffix(".pt.tmp")
            torch.save(checkpoint, temp)
            temp.replace(last)
            if improved:
                publish_last(last, directory / "best.pt")
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            print(config["route"], record, flush=True)

        run_on_rank_zero(rank, save)


def main(config: dict):
    if config["training"]["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device, rank = setup_distributed(config["training"]["distributed_timeout_minutes"])
    try:
        train(config, device, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    main(yaml.safe_load(args.config.read_text(encoding="utf-8")))
