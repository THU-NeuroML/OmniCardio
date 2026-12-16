"""Evaluate codec reconstruction, saving one prediction file per modality."""
from __future__ import annotations

import argparse
import logging
import os
from datetime import timedelta
from math import ceil
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Subset

from omnicardio.contracts import BP_MEAN, BP_SCALE, Modality
from omnicardio.cardiocodec.data import build_codec_dataset, load_split_ids
from omnicardio.cardiocodec.inference import load_frozen_codec
from omnicardio.workflow.evaluation import evaluate_saved_tasks


@torch.no_grad()
def evaluate_codec_batch(codec, batch, device) -> dict:
    """Reconstruct [B,L] waveforms; return CPU tensors for collection."""
    prediction = codec(
        batch["waveform"].to(device), batch["modality_id"].to(device),
    )["decoder_out"]
    return {
        "truth": batch["waveform"].float().cpu(),
        "prediction": prediction.float().cpu(),
        "sample_id": batch["sample_id"].cpu(),
    }


def evaluate_modality(codec, dataset, modality_position, config, device) -> dict | None:
    """Collect one modality in split order; rank 0 holds the full CPU result."""
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    evaluation = config["evaluation"]
    batch_size = evaluation["batch_size"]
    num_records = len(dataset.sample_ids)
    signal_length = config["data"]["signal_length"]
    modality = Modality(modality_position)

    # Dataset indices interleave modalities. Assign consecutive record batches
    # to successive ranks without padding or repeating the final records.
    indices = [
        record * dataset.num_modalities + modality_position
        for start in range(rank * batch_size, num_records, batch_size * world_size)
        for record in range(start, min(start + batch_size, num_records))
    ]
    loader = DataLoader(
        Subset(dataset, indices), batch_size=batch_size,
        num_workers=evaluation["num_workers"], shuffle=False,
    )
    batches = iter(loader)
    codec.eval()
    # Match LM evaluation precision across different batch shapes.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    result = None
    if rank == 0:
        result = {
            "truth": torch.empty(num_records, signal_length, dtype=torch.float32),
            "prediction": torch.empty(num_records, signal_length, dtype=torch.float32),
            "sample_id": torch.empty(num_records, dtype=torch.long),
            "missing_mask": None,
            "task": "reconstruct",
            "condition_modality": modality.name,
            "target_modality": modality.name,
            "normalization": {"BP": {"mean": BP_MEAN, "scale": BP_SCALE}},
            "config": config,
            "precision": {"dtype": "float32", "cudnn_tf32": False, "matmul_tf32": False},
        }

    offset = 0
    for step in range(ceil(num_records / (batch_size * world_size))):
        batch = next(batches, None)
        local = evaluate_codec_batch(codec, batch, device) if batch is not None else None
        received = [None] * world_size if rank == 0 else None
        if distributed:
            dist.gather_object(local, received, dst=0)
        else:
            received = [local]
        if rank == 0:
            for part in received:
                if part is None:
                    continue
                end = offset + len(part["sample_id"])
                for key in ("truth", "prediction", "sample_id"):
                    result[key][offset:end] = part[key]
                offset = end
            if (step + 1) % evaluation["log_every_batches"] == 0:
                logging.info("modality=%s | collected=%d/%d", modality.name, offset, num_records)
    return result


def main(config: dict) -> None:
    data, evaluation = config["data"], config["evaluation"]
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(evaluation["device"])
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
    torch.manual_seed(evaluation["seed"])

    sample_ids = load_split_ids(data["split_path"], data["split_key"])
    limit = evaluation["max_samples"]
    if limit is not None and limit <= 0:
        raise ValueError("max_samples must be positive or null.")
    sample_ids = sample_ids[:limit]
    if len(sample_ids) == 0 or evaluation["log_every_batches"] <= 0:
        raise ValueError("Evaluation requires records and a positive logging interval.")
    dataset = build_codec_dataset(data, sample_ids)
    # Load before initializing communication, so RVQ does not enable training
    # synchronization. Each rank reconstructs independently with frozen weights.
    codec = load_frozen_codec(config["codec_checkpoint"], device)
    if world_size > 1:
        dist.init_process_group(
            "gloo", timeout=timedelta(minutes=evaluation["distributed_timeout_minutes"]),
        )

    output_dir = Path(config["output"]["dir"])
    paths = []
    try:
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=False)
            logging.basicConfig(
                level=logging.INFO, format="%(asctime)s | %(message)s", force=True,
                handlers=[
                    logging.StreamHandler(),
                    logging.FileHandler(output_dir / "eval.log", encoding="utf-8"),
                ],
            )
            logging.info("records=%d | modalities=%d | world_size=%d",
                         len(sample_ids), dataset.num_modalities, world_size)
        if world_size > 1:
            dist.barrier()
        for modality_position in range(dataset.num_modalities):
            result = evaluate_modality(codec, dataset, modality_position, config, device)
            if rank == 0:
                path = output_dir / f"reconstruct_{result['target_modality'].lower()}.pt"
                temporary = path.with_suffix(".pt.tmp")
                torch.save(result, temporary)
                temporary.replace(path)
                paths.append(path)
                logging.info("Saved %s | records=%d", path.name, len(sample_ids))
            del result
        if world_size > 1:
            dist.barrier()
    finally:
        if world_size > 1:
            dist.destroy_process_group()

    del codec
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if rank == 0:
        summary = evaluate_saved_tasks(paths, output_dir)
        logging.info("Evaluation complete | examples=%d", summary["num_examples"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save and evaluate codec reconstruction per modality.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        main(yaml.safe_load(file))
