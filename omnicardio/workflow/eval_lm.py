"""Evaluate LM tasks with one or more conditions; save one file per task path."""
from __future__ import annotations

import argparse
import logging
import os
from datetime import timedelta
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Subset

from omnicardio.contracts import BP_MEAN, BP_SCALE, Modality
from omnicardio.cardiocodec.data import build_multimodal_dataset, load_split_ids
from omnicardio.cardiocodec.inference import load_frozen_codec
from omnicardio.cardiolm.data import CardioLMDataset, collate_lm_examples
from omnicardio.cardiolm.inference import (
    generate_waveforms, load_frozen_lm, prepare_condition_layout,
)
from omnicardio.cardiolm.tasks import (
    TaskConfig, Task, TaskSpec, all_task_specs, continuation_task_specs,
)
from omnicardio.workflow.evaluation import evaluate_saved_tasks
from omnicardio.workflow.decoding import mean50, route_name


def evaluation_cases(
    evaluation: dict, compression_factor: int,
) -> tuple[tuple[TaskSpec, ...], list[tuple[int, int]]]:
    """Return modality paths and their (path index, prefix samples) cases."""
    tasks = evaluation.get("tasks", ["denoise", "impute", "translate"])
    if not tasks or set(tasks) - {task.name.lower() for task in Task}:
        raise ValueError("evaluation.tasks must select denoise, impute, translate or continue.")
    counts = evaluation.get("condition_counts", [1])
    specs = tuple(
        spec for spec in all_task_specs() + continuation_task_specs()
        if spec.task.name.lower() in tasks and len(spec.condition_modalities) in counts
    )
    routes = evaluation.get("routes")
    if routes is not None:
        unknown = set(routes) - {route_name(spec) for spec in specs}
        if unknown:
            raise ValueError(f"Unknown routes for the selected tasks and condition counts: {sorted(unknown)}")
        specs = tuple(spec for spec in specs if route_name(spec) in routes)
    if not specs:
        raise ValueError("Evaluation requires at least one task path.")
    cuts = evaluation.get("continuation_prefix_tokens", [25, 50, 75, 100])
    if any(spec.task == Task.CONTINUE for spec in specs):
        if (not cuts or len(cuts) != len(set(cuts))
                or any(type(cut) is not int or not 25 <= cut <= 100 for cut in cuts)):
            raise ValueError("continuation_prefix_tokens must be unique integers between 25 and 100.")
    cases = [
        (index, cut * compression_factor)
        for index, spec in enumerate(specs)
        for cut in (cuts if spec.task == Task.CONTINUE else (0,))
    ]
    return specs, cases


def select_test_ids(sample_ids: np.ndarray, limit: int | None, seed: int, random_subset: bool,
                    *, sort_before_sampling: bool = False) -> np.ndarray:
    """The fixed 10 s benchmark samples sorted IDs. Continuation samples the stored split order."""
    if limit is not None and limit <= 0:
        raise ValueError("max_samples must be positive or null.")
    if random_subset and limit is not None and limit < len(sample_ids):
        if sort_before_sampling:
            sample_ids = np.sort(sample_ids)
        return np.sort(np.random.default_rng(seed).choice(sample_ids, size=limit, replace=False))
    return sample_ids[:limit]


@torch.no_grad()
def evaluate_lm_batch(model, codec, batch, signal_length, device, prefix_samples=0, *,
                      evaluation=None, route=None, batch_index=0) -> dict:
    """Generate from conditions only; return CPU tensors for collection."""
    token_length = codec.config.token_length(signal_length)
    layout = prepare_condition_layout(
        batch["conditions"], codec, [token_length] * len(batch["conditions"]), device,
        num_codebooks=model.config.num_codebooks,
    )
    evaluation = evaluation or {}
    targets = batch["target_modality"].to(device)
    tasks = batch["task_id"].to(device)
    starts = batch["target_start_sample"].to(device)
    length = codec.config.token_length(signal_length - prefix_samples)
    decoding = evaluation.get("decoding", "greedy")
    if decoding == "mean50":
        prediction = mean50(
            model, codec, layout, targets, tasks, starts, length, evaluation, route, batch_index,
        )
    elif decoding == "greedy":
        prediction = generate_waveforms(
            model, codec, layout, targets, tasks, starts, length, sample=False,
        )["waveforms"]
    else:
        raise ValueError("evaluation.decoding must be greedy or mean50.")
    saved = {
        "truth": torch.stack(batch["target_waveforms"]).float().cpu(),
        "prediction": prediction.float().cpu(),
        "sample_id": batch["sample_id"].cpu(),
        "missing_mask": torch.stack(batch["missing_masks"]).cpu(),
    }
    if prefix_samples:
        saved["conditions"] = torch.stack([
            torch.stack([segment["waveform"] for segment in conditions])
            for conditions in batch["conditions"]
        ]).float().cpu()
    return saved


def evaluate_task(model, codec, dataset, task_index, config, device, prefix_samples=0, *,
                  batch_evaluator=evaluate_lm_batch) -> dict | None:
    """Collect one task in split order; only rank 0 holds the full CPU result."""
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    evaluation = config["evaluation"]
    batch_size = evaluation["batch_size"]
    num_records = len(dataset.waveform_dataset)
    signal_length = config["data"]["signal_length"]
    target_length = signal_length - prefix_samples
    spec = dataset.specs[task_index]

    # Consecutive batches go to successive ranks. Preserve the original task
    # index so corruption is identical to CardioLMDataset's evaluation examples.
    indices = [
        (record, task_index, prefix_samples)
        for start in range(rank * batch_size, num_records, batch_size * world_size)
        for record in range(start, min(start + batch_size, num_records))
    ]
    loader = DataLoader(
        Subset(dataset, indices), batch_size=batch_size,
        num_workers=evaluation["num_workers"], shuffle=False,
        collate_fn=collate_lm_examples,
    )
    batches = iter(loader)
    model.eval()
    codec.eval()
    # TF32 convolution can change decoded values with the batch shape.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    result = None
    if rank == 0:
        result = {
            "truth": torch.empty(num_records, target_length, dtype=torch.float32),
            "prediction": torch.empty(num_records, target_length, dtype=torch.float32),
            "sample_id": torch.empty(num_records, dtype=torch.long),
            "missing_mask": torch.empty(num_records, signal_length, dtype=torch.bool)
            if spec.task == Task.IMPUTE else None,
            "task": spec.task.name.lower(),
            "condition_modality": "+".join(Modality(m).name for m in spec.condition_modalities),
            "target_modality": Modality(spec.target_modality).name,
            "normalization": {"BP": {"mean": BP_MEAN, "scale": BP_SCALE}},
            "config": config,
            "precision": {"dtype": "float32", "cudnn_tf32": False, "matmul_tf32": False},
        }
        if spec.task == Task.CONTINUE:
            result.update(
                conditions=torch.empty(
                    num_records, len(spec.condition_modalities), prefix_samples, dtype=torch.float32,
                ),
                condition_end_sample=prefix_samples,
                prediction_start_sample=prefix_samples,
                prediction_end_sample=signal_length,
                target_history_visible=spec.target_modality in spec.condition_modalities,
                sampling_rate_hz=config["data"]["sampling_rate_hz"],
            )

    offset = 0
    for step in range(ceil(num_records / (batch_size * world_size))):
        batch = next(batches, None)
        local = None
        if batch is not None:
            options = {}
            if batch_evaluator is evaluate_lm_batch:
                options = dict(evaluation=evaluation, route=route_name(spec, prefix_samples),
                               batch_index=step * world_size + rank)
            local = batch_evaluator(model, codec, batch, signal_length, device, prefix_samples, **options)
        received = [None] * world_size if rank == 0 else None
        if distributed:
            # Send only the current CPU batch, including None from empty ranks.
            dist.gather_object(local, received, dst=0)
        else:
            received = [local]
        if rank == 0:
            for part in received:
                if part is None:
                    continue
                end = offset + len(part["sample_id"])
                keys = ("truth", "prediction", "sample_id", "missing_mask")
                if spec.task == Task.CONTINUE:
                    keys += ("conditions",)
                for key in keys:
                    if result[key] is not None:
                        result[key][offset:end] = part[key]
                offset = end
            if (step + 1) % evaluation["log_every_batches"] == 0:
                logging.info("path=%d/%d | prefix_samples=%d | collected=%d/%d",
                             task_index + 1, len(dataset.specs), prefix_samples, offset, num_records)
    return result


def main(config: dict) -> None:
    data, evaluation = config["data"], config["evaluation"]
    rank, world_size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(evaluation["device"])
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
    torch.manual_seed(evaluation["seed"])

    continuation = "continue" in evaluation.get("tasks", [])
    sample_ids = select_test_ids(
        load_split_ids(data["split_path"], data["split_key"]),
        evaluation["max_samples"], evaluation["seed"], evaluation.get("random_subset", continuation),
        sort_before_sampling=evaluation.get("sort_before_sampling", False),
    )
    if len(sample_ids) == 0 or evaluation["log_every_batches"] <= 0:
        raise ValueError("Evaluation requires records and a positive logging interval.")
    # Load before initializing communication, keeping frozen RVQ ranks independent.
    codec = load_frozen_codec(config["codec_checkpoint"], device)
    model = load_frozen_lm(config["lm_checkpoint"], device)
    model.config.assert_codec_compatible(codec.config)
    if continuation and (
        model.config.num_tasks != 4
        or (data["signal_length"], data["sampling_rate_hz"], codec.config.compression_factor) != (1250, 125, 10)
    ):
        raise ValueError("Continuation evaluation requires a four-task LM and 1250 samples at 125 Hz, compressed by 10.")
    specs, cases = evaluation_cases(evaluation, codec.config.compression_factor)
    dataset = CardioLMDataset(
        build_multimodal_dataset(data, sample_ids),
        TaskConfig(**config["tasks"]), training=False, seed=evaluation["seed"], specs=specs,
    )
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
            np.save(output_dir / "sample_ids.npy", sample_ids, allow_pickle=False)
            logging.info("records=%d | task_cases=%d | world_size=%d",
                         len(sample_ids), len(cases), world_size)
        if world_size > 1:
            dist.barrier()
        for task_index, prefix_samples in cases:
            result = evaluate_task(model, codec, dataset, task_index, config, device, prefix_samples)
            if rank == 0:
                name = route_name(dataset.specs[task_index], prefix_samples)
                path = output_dir / f"{name}.pt"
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

    # Generation is finished on all GPUs. Score saved tasks on CPU independently.
    del model, codec
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if rank == 0:
        summary = evaluate_saved_tasks(
            paths, output_dir, evaluation["max_shift_samples"], protocol=evaluation.get("protocol", "generation"),
        )
        logging.info("Evaluation complete | examples=%d", summary["num_examples"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save and evaluate one prediction file per LM task path.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        main(yaml.safe_load(file))
