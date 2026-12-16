# Author: Zheyu Wang
"""Distributed CardioLM training with a frozen codec."""

from __future__ import annotations

import os
import argparse
import yaml
import json
import logging
from contextlib import nullcontext
from time import perf_counter
from datetime import timedelta, datetime
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
from math import isfinite
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from omnicardio.contracts import BP_SCALE, Modality
from omnicardio.cardiocodec.model import CardioCodec
from omnicardio.cardiocodec.data import build_multimodal_dataset, load_split_ids, sample_validation_ids
from omnicardio.cardiocodec.inference import load_frozen_codec
from omnicardio.cardiolm.config import LMConfig
from omnicardio.cardiolm.model import CardioLM
from omnicardio.cardiolm.tasks import (
    Task,
    TaskConfig,
    all_task_specs,
    continuation_task_specs,
    get_training_stage,
)
from omnicardio.cardiolm.loss import compute_lm_loss
from omnicardio.cardiolm.sequence import build_condition_layout
from omnicardio.cardiolm.data import (
    CardioLMDataset,
    CurriculumBatchSampler,
    build_lm_validation_dataset,
    collate_lm_examples,
    prepare_lm_batch,
)
from omnicardio.workflow.lm_checkpoint import (
    file_sha256,
    publish_last,
    recover_epoch_metrics,
    resolve_journal_resume,
    write_epoch_metrics,
)

STAGE_VALIDATION_PROTOCOL = "fixed_cumulative_conditions_v1"
ORIGINAL_VALIDATION_TASKS = (Task.DENOISE, Task.IMPUTE, Task.TRANSLATE)


def setup_distributed(timeout_minutes: int) -> tuple[torch.device, int]:
    """Initialize the process group launched by torchrun."""
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(minutes=timeout_minutes),
    )

    return device, dist.get_rank()


def build_train_loader(
    dataset: CardioLMDataset,
    batch_size: int,
    num_workers: int,
    seed: int,
    curriculum: list[dict] | None = None,
    compression_factor: int = 1,
) -> tuple[DataLoader, DistributedSampler | CurriculumBatchSampler]:
    sampler = DistributedSampler(dataset, shuffle=True, seed=seed)
    if curriculum is not None:
        batch_sampler = CurriculumBatchSampler(
            sampler, batch_size, curriculum, seed, compression_factor,
        )
        dataloader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=collate_lm_examples,
        )
        return dataloader, batch_sampler

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_lm_examples,
    )
    return dataloader, sampler


def build_validation_loader(
    dataset: CardioLMDataset,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    indices = range(rank, len(dataset), world_size)
    local_dataset = Subset(dataset, indices)
    dataloader = DataLoader(
        local_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        collate_fn=collate_lm_examples,
    )
    return dataloader


def prepare_lm_inputs(
    lm: CardioLM,
    codec: CardioCodec,
    batch: dict[str, object],
    device: str | torch.device,
) -> tuple[dict, dict]:
    """Encode observation and target segments once per batch."""
    num_codebooks = lm.config.num_codebooks
    lm_batch = prepare_lm_batch(batch, codec, device, num_codebooks)
    compression_factor = codec.config.compression_factor
    condition_layout = build_condition_layout(
        conditions=lm_batch["conditions"],
        reference_token_lengths=lm_batch['reference_token_lengths'],
        compression_factor=compression_factor,
        num_codebooks=num_codebooks,
        num_modalities=codec.config.num_modalities,
        device=device,
    )
    return lm_batch, condition_layout


def make_rollout_generator(device: torch.device, seed: int, epoch: int, rank: int) -> torch.Generator:
    """Use an independent stream that is reproducible at epoch boundaries."""
    sequence = np.random.SeedSequence([seed, epoch, rank], spawn_key=(0,))
    rollout_seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
    return torch.Generator(device=device).manual_seed(rollout_seed)


def generate_lm_history(
    lm: CardioLM,
    lm_batch: dict,
    condition_layout: dict,
    compression_factor: int,
    rollout_batch_size: int | None = None,
    *,
    rollout_feedback_probability: float | None = None,
    rollout_temperature: float | None = None,
    rollout_generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Build detached greedy or scheduled-sampling q0 history."""
    loss_mask = lm_batch["loss_mask"]
    batch_size, prediction_length = loss_mask.shape
    generation_options = {}
    feedback_mask = None
    if rollout_feedback_probability is not None:
        if not 0.0 <= rollout_feedback_probability <= 1.0:
            raise ValueError("The rollout feedback probability must be in [0, 1].")
        if rollout_feedback_probability == 0.0:
            return lm_batch["target_codes"]
        if rollout_temperature is None or rollout_generator is None:
            raise ValueError("Sampled training feedback requires a temperature and independent generator.")
        generation_options.update(sample=True, temperature=rollout_temperature, generator=rollout_generator)
        if rollout_feedback_probability < 1.0:
            draws = torch.rand(loss_mask.shape, device=loss_mask.device, generator=rollout_generator)
            feedback_mask = (draws < rollout_feedback_probability) & loss_mask

    chunk = min(batch_size, rollout_batch_size or batch_size)
    histories = []
    for start in range(0, batch_size, chunk):
        rows = slice(start, start + chunk)
        layout = {
            name: value[rows] if isinstance(value, torch.Tensor) else value
            for name, value in condition_layout.items()
        }
        options = generation_options
        if feedback_mask is not None:
            options = {
                **generation_options,
                "teacher_codes": lm_batch["target_codes"][rows],
                "use_model_feedback": feedback_mask[rows],
            }
        histories.append(lm.generate_cached(
            layout, lm_batch["target_modality"][rows], lm_batch["task_id"][rows],
            lm_batch["target_start_sample"][rows], prediction_length, compression_factor,
            **options,
        ))
    return torch.cat(histories, dim=0) if len(histories) > 1 else histories[0]


def score_lm_batch(model, lm_batch, condition_layout, compression_factor, use_bf16, history_codes=None):
    """Run the differentiable scoring pass through the caller's model wrapper."""
    with torch.autocast(
        device_type=lm_batch["target_codes"].device.type, dtype=torch.bfloat16, enabled=use_bf16,
    ):
        if history_codes is None:
            logits = model(lm_batch, condition_layout, compression_factor)
        else:
            logits = model(lm_batch, condition_layout, compression_factor, history_codes=history_codes)
    return logits.float()


def forward_lm_batch(
    model: nn.Module,
    codec: CardioCodec,
    batch: dict[str, object],
    device: str | torch.device,
    use_bf16: bool = False,
    *,
    history_mode: str = "teacher_forced",
    rollout_batch_size: int | None = None,
    rollout_feedback_probability: float | None = None,
    rollout_temperature: float | None = None,
    rollout_generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Score one batch using teacher or detached model feedback as target history."""
    lm = model.module if isinstance(model, DDP) else model
    lm_batch, layout = prepare_lm_inputs(lm, codec, batch, device)
    compression = codec.config.compression_factor
    logits = score_prepared_lm_batch(
        model, lm_batch, layout, compression, use_bf16,
        history_mode=history_mode, rollout_batch_size=rollout_batch_size,
        rollout_feedback_probability=rollout_feedback_probability,
        rollout_temperature=rollout_temperature, rollout_generator=rollout_generator,
    )
    return logits, lm_batch


def score_prepared_lm_batch(
    model, lm_batch, layout, compression, use_bf16, *, history_mode, rollout_batch_size,
    rollout_feedback_probability, rollout_temperature, rollout_generator,
):
    history = None
    if history_mode == "fullroll" and rollout_feedback_probability != 0.0:
        lm = model.module if isinstance(model, DDP) else model
        history = generate_lm_history(
            lm, lm_batch, layout, compression, rollout_batch_size,
            rollout_feedback_probability=rollout_feedback_probability,
            rollout_temperature=rollout_temperature, rollout_generator=rollout_generator,
        )
    return score_lm_batch(model, lm_batch, layout, compression, use_bf16, history)


def train_lm_step(
    model: nn.Module,
    codec: CardioCodec,
    batch: dict[str, object],
    device: str | torch.device,
    use_bf16: bool = False,
    *,
    history_mode: str = "teacher_forced",
    rollout_batch_size: int | None = None,
    rollout_feedback_probability: float | None = None,
    rollout_temperature: float | None = None,
    rollout_generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one batch and return its loss and valid target count."""
    logits, lm_batch = forward_lm_batch(
        model, codec, batch, device, use_bf16,
        history_mode=history_mode, rollout_batch_size=rollout_batch_size,
        rollout_feedback_probability=rollout_feedback_probability,
        rollout_temperature=rollout_temperature, rollout_generator=rollout_generator,
    )
    loss = compute_lm_loss(logits.float(), target_codes=lm_batch["target_codes"], loss_mask=lm_batch["loss_mask"])

    valid_cnt = lm_batch["loss_mask"].sum()

    return loss, valid_cnt


def optimize_lm_step(
    model: nn.Module,
    codec: CardioCodec,
    batch: dict[str, object],
    optimizer: torch.optim.Optimizer,
    device: str | torch.device,
    use_bf16: bool = False,
    *,
    history_mode: str = "teacher_forced",
    rollout_batch_size: int | None = None,
    rollout_feedback_probability: float | None = None,
    rollout_temperature: float | None = None,
    rollout_generator: torch.Generator | None = None,
    check_finite: bool = False,
    gradient_accumulation_steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """run one optimization step and return the detached loss"""
    optimizer.zero_grad()
    if gradient_accumulation_steps > 1:
        return optimize_accumulated_lm_step(
            model, codec, batch, optimizer, device, use_bf16,
            gradient_accumulation_steps=gradient_accumulation_steps, check_finite=check_finite,
            history_mode=history_mode, rollout_batch_size=rollout_batch_size,
            rollout_feedback_probability=rollout_feedback_probability,
            rollout_temperature=rollout_temperature, rollout_generator=rollout_generator,
        )
    loss, valid_cnt = train_lm_step(
        model, codec, batch, device, use_bf16=use_bf16,
        history_mode=history_mode, rollout_batch_size=rollout_batch_size,
        rollout_feedback_probability=rollout_feedback_probability,
        rollout_temperature=rollout_temperature, rollout_generator=rollout_generator,
    )

    if isinstance(model, DDP):
        totals = valid_cnt.detach().clone()
        if check_finite:
            totals = torch.stack((totals, (~loss.detach().isfinite()).long()))
        dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=model.process_group)
        if check_finite:
            global_count, nonfinite_ranks = totals.unbind()
            if nonfinite_ranks:
                raise FloatingPointError("Nonfinite training loss on at least one rank.")
        else:
            global_count = totals
        world_size = dist.get_world_size(group=model.process_group)
        backward_loss = loss * (world_size * valid_cnt / global_count)
    else:
        if check_finite and not loss.detach().isfinite():
            raise FloatingPointError("Nonfinite training loss.")
        backward_loss = loss

    backward_loss.backward()
    if check_finite:
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    optimizer.step()

    return loss.detach(), valid_cnt.detach()


def optimize_accumulated_lm_step(
    model, codec, batch, optimizer, device, use_bf16, *, gradient_accumulation_steps, check_finite,
    **feedback_options,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split one logical batch while preserving its valid-token mean and single DDP update."""
    distributed = isinstance(model, DDP)
    lm = model.module if distributed else model
    batch_size = len(batch["sample_id"])
    micro_size = (batch_size + gradient_accumulation_steps - 1) // gradient_accumulation_steps
    prepared = []
    for start in range(0, batch_size, micro_size):
        rows = slice(start, start + micro_size)
        micro_batch = {key: values[rows] for key, values in batch.items()}
        lm_batch, layout = prepare_lm_inputs(lm, codec, micro_batch, device)
        prepared.append((lm_batch, layout, lm_batch["loss_mask"].sum()))

    valid_count = torch.stack([count for _, _, count in prepared]).sum()
    global_count = valid_count.clone()
    world_size = 1
    if distributed:
        dist.all_reduce(global_count, group=model.process_group)
        world_size = dist.get_world_size(group=model.process_group)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    for index, (lm_batch, layout, count) in enumerate(prepared):
        sync = model.no_sync() if distributed and index + 1 < len(prepared) else nullcontext()
        with sync:
            logits = score_prepared_lm_batch(
                model, lm_batch, layout, codec.config.compression_factor, use_bf16, **feedback_options,
            )
            loss = compute_lm_loss(logits, lm_batch["target_codes"], lm_batch["loss_mask"])
            (loss * (world_size * count / global_count)).backward()
        loss_sum += loss.detach().double() * count

    loss = loss_sum / valid_count
    if check_finite:
        nonfinite = (~loss.isfinite()).long()
        if distributed:
            dist.all_reduce(nonfinite, group=model.process_group)
        if nonfinite:
            raise FloatingPointError("Nonfinite accumulated training loss on at least one rank.")
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    optimizer.step()
    return loss, valid_count


def train_lm_epoch(
    model: nn.Module,
    codec: CardioCodec,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str | torch.device,
    use_bf16: bool = False,
    *,
    epoch: int = 1,
    logger: logging.Logger | None = None,
    log_every_steps: int = 100,
    history_mode: str = "teacher_forced",
    rollout_batch_size: int | None = None,
    rollout_feedback_probability: float | None = None,
    rollout_temperature: float | None = None,
    rollout_generator: torch.Generator | None = None,
    max_batches: int | None = None,
    check_finite: bool = False,
    gradient_accumulation_steps: int = 1,
) -> float:
    """train one epoch and return mean loss over valid time positions"""
    model.train()

    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    valid_cnt = torch.zeros((), dtype=torch.long, device=device)

    started = perf_counter()
    records = 0
    world_size = dist.get_world_size() if isinstance(model, DDP) else 1
    steps = len(dataloader) if max_batches is None else min(max_batches, len(dataloader))
    for step, batch in enumerate(islice(dataloader, steps), start=1):
        loss, batch_cnt = optimize_lm_step(
            model, codec, batch, optimizer, device, use_bf16=use_bf16,
            history_mode=history_mode, rollout_batch_size=rollout_batch_size, check_finite=check_finite,
            rollout_feedback_probability=rollout_feedback_probability,
            rollout_temperature=rollout_temperature, rollout_generator=rollout_generator,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        loss_sum += loss.to(torch.float64) * batch_cnt
        valid_cnt += batch_cnt
        records += len(batch["sample_id"])
        if logger is not None and log_every_steps > 0 and (step % log_every_steps == 0 or step == steps):
            average_loss = (loss_sum / valid_cnt).item()
            elapsed = perf_counter() - started
            logger.info(
                "[TRAIN] epoch=%d step=%d/%d local_avg_loss=%.6f records_per_second=%.1f lr=%.6g",
                epoch, step, steps, average_loss,
                records * world_size / elapsed, optimizer.param_groups[0]["lr"],
            )

    if isinstance(model, DDP):
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM, group=model.process_group)
        dist.all_reduce(valid_cnt, op=dist.ReduceOp.SUM, group=model.process_group)
    if valid_cnt == 0:
        raise ValueError("No valid time positions found in the entire epoch.")

    return (loss_sum / valid_cnt).item()


@torch.no_grad()
def validate_lm_epoch(
    model: nn.Module,
    codec: CardioCodec,
    dataloader: DataLoader,
    device: str | torch.device,
    use_bf16: bool = False,
    *,
    max_batches: int | None = None,
    grouped: bool = False,
) -> dict[str, float | int | None]:
    """Return token-weighted CE, optionally grouped by condition count and task."""
    model.eval()
    if grouped:
        return _validate_lm_groups(model, codec, dataloader, device, use_bf16, max_batches)
    validation_model = model.module if isinstance(model, DDP) else model

    loss_sum = torch.zeros(2, dtype=torch.float64, device=device)
    valid_cnt = torch.zeros(2, dtype=torch.long, device=device)

    for batch in islice(dataloader, max_batches):
        logits, lm_batch = forward_lm_batch(validation_model, codec, batch, device, use_bf16)
        continuation = lm_batch["task_id"] == Task.CONTINUE
        for group in range(2):
            mask = lm_batch["loss_mask"] & (continuation == bool(group))[:, None]
            count = mask.sum()
            if count > 0:
                loss = compute_lm_loss(logits, lm_batch["target_codes"], mask)
                loss_sum[group] += loss.to(torch.float64) * count
                valid_cnt[group] += count

    if isinstance(model, DDP):
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM, group=model.process_group)
        dist.all_reduce(valid_cnt, op=dist.ReduceOp.SUM, group=model.process_group)
    if valid_cnt.sum() == 0:
        raise ValueError("No valid time positions found in the entire epoch.")

    return {
        "val_loss": (loss_sum.sum() / valid_cnt.sum()).item(),
        "val_original_loss": (loss_sum[0] / valid_cnt[0]).item() if valid_cnt[0] > 0 else None,
        "val_continuation_loss": (loss_sum[1] / valid_cnt[1]).item() if valid_cnt[1] > 0 else None,
    }


def _validate_lm_groups(
    model: nn.Module,
    codec: CardioCodec,
    dataloader: DataLoader,
    device: str | torch.device,
    use_bf16: bool,
    max_batches: int | None,
) -> dict[str, float | int | None]:
    validation_model = model.module if isinstance(model, DDP) else model
    task_count = len(ORIGINAL_VALIDATION_TASKS)
    continuation_group = len(Modality) * task_count
    loss_sum = torch.zeros(continuation_group + 1, dtype=torch.float64, device=device)
    token_count = torch.zeros_like(loss_sum, dtype=torch.long)

    for batch in islice(dataloader, max_batches):
        logits, lm_batch = forward_lm_batch(validation_model, codec, batch, device, use_bf16)
        targets, task_ids = lm_batch["target_codes"], lm_batch["task_id"]
        valid = lm_batch["loss_mask"].unsqueeze(-1).expand_as(targets)
        token_ce = torch.nn.functional.cross_entropy(
            logits.flatten(0, 2), targets.flatten(), reduction="none",
        ).reshape_as(targets)
        condition_counts = torch.tensor(
            [len({segment["modality"] for segment in conditions}) for conditions in batch["conditions"]],
            dtype=torch.long, device=device,
        )
        group_ids = (condition_counts - 1) * task_count + task_ids
        group_ids.masked_fill_(task_ids == Task.CONTINUE, continuation_group)
        loss_sum.index_add_(0, group_ids, token_ce.masked_fill(~valid, 0).sum(dim=(1, 2), dtype=torch.float64))
        token_count.index_add_(0, group_ids, valid.sum(dim=(1, 2)))

    if isinstance(model, DDP):
        for values in (loss_sum, token_count):
            dist.all_reduce(values, op=dist.ReduceOp.SUM, group=model.process_group)
    losses, counts = loss_sum.tolist(), token_count.tolist()
    if not sum(counts):
        raise ValueError("No valid time positions found in the entire epoch.")

    def ce(loss: float, count: int) -> float | None:
        return loss / count if count else None

    metrics = {
        "val_loss": ce(sum(losses), sum(counts)),
        "val_original_loss": ce(sum(losses[:-1]), sum(counts[:-1])),
        "val_continuation_loss": ce(losses[-1], counts[-1]),
    }
    for n_conditions in range(1, len(Modality) + 1):
        label = f"{n_conditions}cond"
        start = (n_conditions - 1) * task_count
        end = start + task_count
        count = sum(counts[start:end])
        metrics[f"val_ce_{label}"] = ce(sum(losses[start:end]), count)
        metrics[f"val_tokens_{label}"] = count
        for index, task in enumerate(ORIGINAL_VALIDATION_TASKS, start):
            task_label = f"{label}_{task.name.lower()}"
            metrics[f"val_ce_{task_label}"] = ce(losses[index], counts[index])
            metrics[f"val_tokens_{task_label}"] = counts[index]
    return metrics


def active_validation_condition_counts(curriculum: list[dict], stage: int) -> tuple[int, ...]:
    """Include conditions introduced by the current stage or any earlier stage."""
    return tuple(sorted({
        count for settings in curriculum[:stage]
        for count, probability in enumerate(settings["condition_probs"], start=1)
        if probability > 0
    }))


def stage_validation_metrics(
    stage: int,
    active_condition_counts: tuple[int, ...],
) -> dict:
    """Describe which validation cohort was used to compare the stage's checkpoints."""
    return {
        "validation_stage": stage,
        "validation_protocol": STAGE_VALIDATION_PROTOCOL,
        "validation_condition_counts": list(active_condition_counts),
        "validation_path_count": sum(len(all_task_specs(count)) for count in active_condition_counts),
    }


@torch.no_grad()
def validate_fullroll_epoch(
    model: nn.Module,
    codec: CardioCodec,
    dataloader: DataLoader,
    device: str | torch.device,
    use_bf16: bool = False,
    *,
    rollout_batch_size: int | None = None,
    max_batches: int | None = None,
) -> dict:
    """Measure TF and generated-history CE plus greedy code and waveform scores."""
    model.eval()
    lm = model.module if isinstance(model, DDP) else model
    compression = codec.config.compression_factor
    token_totals = torch.zeros(4, device=device, dtype=torch.float64)
    groups = 3 * len(Modality)
    wave_totals = torch.zeros(groups, 4, device=device, dtype=torch.float64)
    for batch in islice(dataloader, max_batches):
        lm_batch, layout = prepare_lm_inputs(lm, codec, batch, device)
        history = generate_lm_history(lm, lm_batch, layout, compression, rollout_batch_size)
        labels, valid = lm_batch["target_codes"], lm_batch["loss_mask"]
        count = valid.sum()
        tf_logits = score_lm_batch(lm, lm_batch, layout, compression, use_bf16)
        tf_loss = compute_lm_loss(tf_logits, labels, valid)
        del tf_logits
        fr_logits = score_lm_batch(lm, lm_batch, layout, compression, use_bf16, history)
        fr_loss = compute_lm_loss(fr_logits, labels, valid)
        correct = ((history[..., 0] == labels[..., 0]) & valid).sum()
        token_totals += torch.stack((tf_loss.double() * count, fr_loss.double() * count, correct, count))

        modality, task = lm_batch["target_modality"], lm_batch["task_id"]
        pred = codec.decode_codes(history, modality).double()
        truth = torch.stack(batch["target_waveforms"]).to(device=device, dtype=torch.float64)
        missing = torch.stack(batch["missing_masks"]).to(device)
        wave_mask = (task[:, None] != Task.IMPUTE) | missing
        mask_count = wave_mask.sum(dim=-1)
        rmse = ((pred - truth).square().masked_fill(~wave_mask, 0).sum(dim=-1) / mask_count).sqrt()
        rmse *= torch.where(modality == Modality.BP, BP_SCALE, 1.0)

        pred_centered = pred - pred.masked_fill(~wave_mask, 0).sum(dim=-1, keepdim=True) / mask_count[:, None]
        truth_centered = truth - truth.masked_fill(~wave_mask, 0).sum(dim=-1, keepdim=True) / mask_count[:, None]
        pred_centered = pred_centered.masked_fill(~wave_mask, 0)
        truth_centered = truth_centered.masked_fill(~wave_mask, 0)
        norm = pred_centered.norm(dim=-1) * truth_centered.norm(dim=-1)
        pcc = ((pred_centered * truth_centered).sum(dim=-1) / norm).clamp(-1.0, 1.0)
        has_pcc = pcc.isfinite() & (norm > 0)
        wave_totals.index_add_(0, task * len(Modality) + modality, torch.stack(
            (rmse, pcc.masked_fill(~has_pcc, 0), torch.ones_like(rmse), has_pcc), dim=-1,
        ))

    if isinstance(model, DDP):
        dist.all_reduce(token_totals, group=model.process_group)
        dist.all_reduce(wave_totals, group=model.process_group)
    tf_sum, fr_sum, correct, count = token_totals.tolist()
    if count == 0 or not all(isfinite(value) for value in (tf_sum, fr_sum)):
        raise FloatingPointError("FullRoll validation did not produce finite token losses.")
    waveforms = {}
    for index, (rmse_sum, pcc_sum, records, pcc_records) in enumerate(wave_totals.tolist()):
        if not records:
            continue
        if not isfinite(rmse_sum):
            raise FloatingPointError("FullRoll validation produced nonfinite waveform RMSE.")
        task_id, modality_id = divmod(index, len(Modality))
        task_name, modality_name = Task(task_id).name.lower(), Modality(modality_id).name
        waveforms[f"{task_name}/{modality_name}"] = {
            "count": int(records),
            "rmse_mean": rmse_sum / records,
            "rmse_unit": "mmHg" if modality_id == Modality.BP else "normalized",
            "pcc_mean": pcc_sum / pcc_records if pcc_records else None,
            "pcc_count": int(pcc_records),
        }
    return {
        "val_loss": fr_sum / count,
        "val_tf_loss": tf_sum / count,
        "val_fr_loss": fr_sum / count,
        "val_q0_accuracy": correct / count,
        "val_target_tokens": int(count),
        "val_waveforms": waveforms,
    }


def run_on_rank_zero(rank: int, action):
    """Share a rank-zero filesystem result or failure with every DDP worker."""
    result = [None, None]
    if rank == 0:
        try:
            result[0] = action()
        except Exception as exc:
            result[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(result, src=0)
    if result[1] is not None:
        raise RuntimeError(result[1])
    return result[0]


def verify_training_inputs(config: dict, provenance: dict, init_checkpoint: str | None) -> None:
    """Bind stable input bytes independently of node-local staging paths."""
    checks = [
        ("codec_sha256", config["codec_checkpoint"]),
        ("split_sha256", config["data"]["split_path"]),
    ]
    if init_checkpoint is not None:
        checks.append(("init_checkpoint_sha256", init_checkpoint))
    for field, path in checks:
        if provenance.get(field) != file_sha256(path):
            raise ValueError(f"Training input does not match {field}: {path}")
    training = config["training"]
    if init_checkpoint is not None and (training.get("history_mode") == "fullroll" or training.get("rollout_validation")):
        saved = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        saved_plan = saved.get("training_plan") or {}
        saved_provenance = saved_plan.get("provenance") or {}
        parent_codec_sha = saved_provenance.get("codec_sha256")
        if parent_codec_sha is None:
            parent_codec = saved.get("codec_checkpoint")
            if not parent_codec:
                raise ValueError("FullRoll initialization checkpoint does not identify its codec.")
            parent_codec_sha = (
                provenance["codec_sha256"] if Path(parent_codec).resolve() == Path(config["codec_checkpoint"]).resolve()
                else file_sha256(parent_codec)
            )
        if parent_codec_sha != provenance["codec_sha256"]:
            raise ValueError("FullRoll initialization and configured codec fingerprints differ.")
        expected_epoch = provenance.get("init_checkpoint_epoch")
        if expected_epoch is not None and saved.get("completed_epochs") != expected_epoch:
            raise ValueError("FullRoll initialization checkpoint has the wrong completed epoch.")


def gather_rng_states(device: torch.device) -> list[dict]:
    local_state = {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device),
    }

    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, local_state)
    return states


def save_lm_checkpoint(
    path: Path,
    model: DDP,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineAnnealingLR,
    completed_epochs: int,
    best_val_loss: float,
    codec_checkpoint: str,
    rng_states: list[dict],
    training_plan: dict | None = None,
    epoch_metrics: dict | None = None,
    best_val_basis: dict | None = None,
) -> None:
    """Save training state; called by rank 0."""
    temp_path = path.with_name(path.name + ".tmp")
    checkpoint = {
        "model_state_dict": model.module.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "lm_config": asdict(model.module.config),
        "completed_epochs": completed_epochs,
        "best_val_loss": best_val_loss,
        "codec_checkpoint": codec_checkpoint,
        "rng_states": rng_states,
        "world_size": len(rng_states),
        "training_plan": training_plan,
    }
    if epoch_metrics is not None:
        checkpoint["epoch_metrics"] = epoch_metrics
    if best_val_basis is not None:
        checkpoint["best_val_basis"] = best_val_basis
    torch.save(checkpoint, temp_path)
    temp_path.replace(path)


def load_lm_checkpoint(
    path: str | Path,
    model: DDP,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineAnnealingLR,
    codec_checkpoint: str,
    device: torch.device,
    training_plan: dict | None = None,
) -> tuple[int, float]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "optimizer_state_dict" not in checkpoint or "scheduler_state_dict" not in checkpoint:
        raise ValueError(
            "Resume requires a training checkpoint with optimizer and scheduler state. "
            "Use init_checkpoint to start a new run from released LM weights."
        )
    if checkpoint["lm_config"] != asdict(model.module.config):
        raise ValueError("LM configuration differs from the checkpoint.")
    saved_plan = checkpoint.get("training_plan") or {}
    current_plan = training_plan or {}
    strict = "provenance" in saved_plan or "provenance" in current_plan
    if not strict and checkpoint["codec_checkpoint"] != codec_checkpoint:
        raise ValueError("Codec checkpoint differs from the saved training run.")
    if checkpoint["world_size"] != dist.get_world_size():
        raise ValueError("Resume requires the same world size.")

    # The current YAML controls task sampling. A changed plan starts a new best score.
    best_val_loss = checkpoint["best_val_loss"]
    if strict and saved_plan != current_plan:
        raise ValueError("Resume requires the same training protocol and input fingerprints.")
    if not strict and checkpoint.get("training_plan") != training_plan:
        best_val_loss = float("inf")
    scheduler_state = checkpoint["scheduler_state_dict"]
    if (
        scheduler_state["base_lrs"] != scheduler.base_lrs
        or scheduler_state["T_max"] != scheduler.T_max
        or scheduler_state["eta_min"] != scheduler.eta_min
    ):
        raise ValueError("Resume requires the same lr, num_epochs, and lr_min.")
    if strict and (
        checkpoint["completed_epochs"] != scheduler_state["last_epoch"]
        or not 1 <= checkpoint["completed_epochs"] <= scheduler.T_max
    ):
        raise ValueError("Checkpoint training and scheduler epochs disagree.")

    if "stage_aware_validation" in current_plan and isfinite(best_val_loss):
        completed = checkpoint["completed_epochs"]
        expected_basis = {
            "protocol": current_plan["stage_aware_validation"]["protocol"],
            "stage": get_training_stage(completed - 1, current_plan["curriculum"]) if completed else None,
        }
        if completed < 1 or checkpoint.get("best_val_basis") != expected_basis:
            best_val_loss = float("inf")

    model.module.load_state_dict(checkpoint["model_state_dict"], strict=True,)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(scheduler_state)

    # Restore RNG last, after model, optimizer, and scheduler state loading.
    rng_state = checkpoint["rng_states"][dist.get_rank()]
    torch.set_rng_state(rng_state["torch_cpu"])
    torch.cuda.set_rng_state(rng_state["torch_cuda"], device)

    return checkpoint["completed_epochs"], best_val_loss


def initialize_lm_weights(path: str | Path, model: CardioLM) -> None:
    """Start a new run from LM weights, optionally expanding three task rows to four."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved_config = dict(checkpoint["lm_config"])
    current_config = asdict(model.config)
    saved_tasks = saved_config.pop("num_tasks")
    current_tasks = current_config.pop("num_tasks")
    if saved_config != current_config or (saved_tasks, current_tasks) not in ((3, 3), (3, 4), (4, 4)):
        raise ValueError("Initialization requires matching LM configuration, allowing only 3-to-4 task expansion.")

    state = checkpoint["model_state_dict"]
    if saved_tasks != current_tasks:
        embeddings = model.task_embeddings.weight.detach().clone()
        embeddings[:saved_tasks].copy_(state["task_embeddings.weight"])
        state["task_embeddings.weight"] = embeddings
    model.load_state_dict(state, strict=True)


def main(config: dict) -> None:
    training = config['training']
    use_bf16 = training.get("use_bf16", False)
    history_mode = training.get("history_mode", "teacher_forced")
    if history_mode not in ("teacher_forced", "fullroll"):
        raise ValueError("training.history_mode must be teacher_forced or fullroll.")
    fullroll = history_mode == "fullroll"
    rollout_validation = training.get("rollout_validation", fullroll)
    if type(rollout_validation) is not bool:
        raise ValueError("training.rollout_validation must be a boolean.")
    output = config["output"]
    checkpoint_strategy = output.get("checkpoint_strategy", "legacy")
    if checkpoint_strategy not in ("legacy", "journaled"):
        raise ValueError("output.checkpoint_strategy must be legacy or journaled.")
    journaled = checkpoint_strategy == "journaled"
    checkpoint_save_interval = output.get("checkpoint_save_interval", 5)
    validation_every = training.get("fullroll_validation_every", 5)
    rollout_batch_size = training.get("rollout_batch_size")
    fixed_validation = training.get("fixed_validation_samples", fullroll or rollout_validation)
    validation_samples = training.get("validation_samples_per_epoch")
    batch_size = training["batch_size"]
    accumulation_steps = training.get("gradient_accumulation_steps", 1)
    if type(accumulation_steps) is not int or not 1 <= accumulation_steps <= batch_size:
        raise ValueError("gradient_accumulation_steps must be an integer from 1 to batch_size.")
    if accumulation_steps > 1 and not journaled:
        raise ValueError("Gradient accumulation requires journaled checkpoints.")
    validation_batch_size = (batch_size + accumulation_steps - 1) // accumulation_steps
    stop_after_epoch = training.get("stop_after_epoch")
    feedback_probabilities = training.get("rollout_feedback_probabilities")
    rollout_temperature = training.get("rollout_temperature")
    stage_aware_validation = training.get("stage_aware_validation", False)
    smoke = training.get("smoke_test", False)
    smoke_options = {
        key: training.get(key) for key in (
            "train_epoch_limit", "max_train_batches", "max_val_batches", "fail_after_archive_epoch",
        )
    }
    for field, value in (
        *smoke_options.items(), ("rollout_batch_size", rollout_batch_size), ("stop_after_epoch", stop_after_epoch),
        ("validation_samples_per_epoch", validation_samples),
    ):
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"{field} must be a positive integer.")
    for field, value in (("checkpoint_save_interval", checkpoint_save_interval),
                         ("fullroll_validation_every", validation_every)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{field} must be a positive integer.")
    if not smoke and any(value is not None for value in smoke_options.values()):
        raise ValueError("Training limits and fault injection require training.smoke_test=true.")
    if stop_after_epoch is not None and (not journaled or stop_after_epoch > training["num_epochs"]):
        raise ValueError("stop_after_epoch requires journaled checkpoints and cannot exceed num_epochs.")
    planned_epochs = stop_after_epoch or training["num_epochs"]
    if feedback_probabilities is not None:
        if (not fullroll or not isinstance(feedback_probabilities, list)
            or len(feedback_probabilities) != planned_epochs
            or any(type(p) not in (float, int) or not 0.0 <= p <= 1.0 for p in feedback_probabilities)):
            raise ValueError("FullRoll feedback requires one probability in [0, 1] for each planned training epoch.")
        if type(rollout_temperature) not in (float, int) or not isfinite(rollout_temperature) or rollout_temperature <= 0:
            raise ValueError("Scheduled feedback requires a positive finite rollout_temperature.")
    elif rollout_temperature is not None:
        raise ValueError("rollout_temperature requires rollout_feedback_probabilities.")
    max_train_batches = smoke_options["max_train_batches"]
    max_val_batches = smoke_options["max_val_batches"]
    epoch_limit = smoke_options["train_epoch_limit"] or planned_epochs
    if epoch_limit > planned_epochs:
        raise ValueError("train_epoch_limit cannot exceed the planned training endpoint.")
    fail_after_archive = smoke_options["fail_after_archive_epoch"]
    if fail_after_archive is not None and (
        not journaled or fail_after_archive > epoch_limit
        or (fail_after_archive % checkpoint_save_interval and fail_after_archive != planned_epochs)
    ):
        raise ValueError("Fault injection must select an archive epoch inside the journaled run.")

    provenance = config.get("provenance")
    if journaled and not isinstance(provenance, dict):
        raise ValueError("Journaled training requires input fingerprints in provenance.")
    curriculum = config.get("curriculum")
    init_checkpoint = config.get("init_checkpoint")
    resume = config.get("resume")
    if init_checkpoint is not None and resume is not None:
        raise ValueError("Use either init_checkpoint for a new run or resume for restoring a run.")
    if curriculum is not None:
        if sum(stage["epochs"] for stage in curriculum) != training["num_epochs"]:
            raise ValueError("Curriculum stage epochs must sum to training.num_epochs.")
        if any(not 0.0 <= stage.get("continuation_prob", 0.0) <= 1.0 for stage in curriculum):
            raise ValueError("continuation_prob must be between 0 and 1.")

    task_config = TaskConfig(**config['tasks'])
    continuation_enabled = curriculum is not None and any(
        stage.get("continuation_prob", 0.0) > 0 for stage in curriculum
    )
    original_enabled = curriculum is None or any(
        stage.get("continuation_prob", 0.0) < 1 for stage in curriculum
    )
    lm_config = LMConfig(**config["model"])
    if continuation_enabled and lm_config.num_tasks != 4:
        raise ValueError("Continuation requires model.num_tasks=4.")
    if (fullroll or rollout_validation) and (
        not journaled or not fixed_validation or validation_samples is None or lm_config.num_codebooks != 1
        or lm_config.num_tasks != 3 or continuation_enabled
        or (not smoke and init_checkpoint is None and resume is None)
    ):
        raise ValueError("FullRoll training or validation requires q0, three tasks, fixed validation, "
                         "journaled checkpoints and pretrained weights.")
    if type(stage_aware_validation) is not bool:
        raise ValueError("training.stage_aware_validation must be a boolean.")
    if stage_aware_validation and (
        fullroll or rollout_validation or continuation_enabled or not curriculum or not fixed_validation
        or validation_samples is None
    ):
        raise ValueError("Stage-aware validation requires a teacher-forced curriculum and a fixed original-task cohort.")
    validation_condition_counts = training.get("validation_condition_counts")
    training_plan = {
        "curriculum": curriculum,
        "seed": training["seed"],
        "batch_size": training["batch_size"],
        "tasks": asdict(task_config),
    }
    if validation_condition_counts is not None:
        training_plan["validation_condition_counts"] = validation_condition_counts
    if not continuation_enabled:
        # A default for an unused feature must not change old resume plans.
        training_plan["tasks"].pop("continuation_prefix_token_range")
    if journaled:
        training_plan.update({
            "history_mode": history_mode,
            "checkpoint_strategy": checkpoint_strategy,
            "checkpoint_save_interval": checkpoint_save_interval,
            "rollout_batch_size": rollout_batch_size,
            "fullroll_validation_every": validation_every,
            "fixed_validation_samples": fixed_validation,
            "use_bf16": use_bf16,
            "weight_decay": training["weight_decay"],
            "num_workers": training["num_workers"],
            "smoke_test": smoke,
            "max_train_batches": max_train_batches,
            "max_val_batches": max_val_batches,
            "provenance": provenance,
            "data": {
                key: value for key, value in config["data"].items()
                if key not in ("signal_path", "parts_path", "split_path")
            },
        })
        if stop_after_epoch is not None:
            training_plan["stop_after_epoch"] = stop_after_epoch
        if "rollout_validation" in training:
            training_plan["rollout_validation"] = rollout_validation
        if feedback_probabilities is not None:
            training_plan["rollout_feedback_probabilities"] = feedback_probabilities
            training_plan["rollout_temperature"] = rollout_temperature
        if accumulation_steps > 1:
            training_plan["gradient_accumulation_steps"] = accumulation_steps
    device, rank = setup_distributed(training['distributed_timeout_minutes'])
    try:
        seed = training['seed']
        if journaled:
            run_on_rank_zero(rank, lambda: verify_training_inputs(config, provenance, init_checkpoint))
        torch.manual_seed(seed)

        codec = load_frozen_codec(config['codec_checkpoint'], device)
        if continuation_enabled:
            data = config["data"]
            if (data["signal_length"], data["sampling_rate_hz"], codec.config.compression_factor) != (1250, 125, 10):
                raise ValueError("Continuation currently uses 1250 samples at 125 Hz with compression factor 10.")
            if task_config.continuation_prefix_token_range[1] >= 125:
                raise ValueError("Continuation prefix must leave at least one future token.")

        data = config['data']
        train_waveforms = build_multimodal_dataset(
            data, load_split_ids(data['split_path'], 'train_indices'),
        )
        val_ids = load_split_ids(data["split_path"], "val_indices")
        initial_val_ids = val_ids
        if validation_samples is not None:
            if fixed_validation:
                initial_val_ids = np.sort(
                    np.random.default_rng(seed).choice(val_ids, size=validation_samples, replace=False)
                )
            else:
                initial_val_ids = sample_validation_ids(val_ids, validation_samples, seed, 1)
            training_plan["validation_samples_per_epoch"] = validation_samples
        if stage_aware_validation:
            training_plan["stage_aware_validation"] = {
                "protocol": STAGE_VALIDATION_PROTOCOL,
                "fixed_ids_int64_sha256": sha256(initial_val_ids.astype("<i8", copy=False).tobytes()).hexdigest(),
            }
        val_waveforms = build_multimodal_dataset(data, initial_val_ids)
        # Canonical path IDs preserve validation corruption as the active paths expand.
        original_specs = all_task_specs() if curriculum is not None else all_task_specs(1)
        if not original_enabled:
            original_specs = ()
        specs = original_specs + (continuation_task_specs() if continuation_enabled else ())
        train_dataset = CardioLMDataset(
            train_waveforms, task_config,
            training=True, seed=seed, specs=specs,
        )
        active_condition_counts = (
            active_validation_condition_counts(curriculum, 1) if stage_aware_validation else None
        )
        val_specs = original_specs if active_condition_counts is None else tuple(
            spec for spec in original_specs if len(spec.condition_modalities) in active_condition_counts
        )
        val_dataset = build_lm_validation_dataset(
            val_waveforms, task_config, val_specs, seed,
            codec.config.compression_factor, continuation_enabled,
            continuation_condition_counts=validation_condition_counts,
        )

        train_loader, train_sampler = build_train_loader(
            train_dataset,
            batch_size=training["batch_size"],
            num_workers=training["num_workers"],
            seed=seed,
            curriculum=curriculum,
            compression_factor=codec.config.compression_factor,
        )
        val_loader = build_validation_loader(
            val_dataset,
            batch_size=validation_batch_size,
            num_workers=training["num_workers"],
        )

        lm_config.assert_codec_compatible(codec.config)
        model = CardioLM(lm_config).to(device)
        if init_checkpoint is not None:
            initialize_lm_weights(init_checkpoint, model)
        model = DDP(model, device_ids=[device.index])
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=training["lr"],
            weight_decay=training["weight_decay"],
        )

        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=training["num_epochs"],
            eta_min=training["lr_min"],
        )

        logger = logging.getLogger('cardiolm')
        run_dir = Path(output["dir"])
        checkpoint_dir = run_dir / output.get("checkpoint_subdir", "checkpoints")
        metrics_path = run_dir / "metrics.jsonl"
        journal_records = []
        if journaled or stage_aware_validation:
            def prepare_checkpoints():
                if resume is None and (
                    (checkpoint_dir / "last.pt").exists() or any(checkpoint_dir.glob("epoch_*.pt"))
                    or (stage_aware_validation and metrics_path.exists())
                ):
                    raise FileExistsError(f"Existing checkpoints require an explicit resume: {checkpoint_dir}")
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                if fixed_validation:
                    ids_dir = run_dir / "validation_ids"
                    ids_dir.mkdir(parents=True, exist_ok=True)
                    path = ids_dir / "fixed.npy"
                    if path.exists():
                        if not np.array_equal(np.load(path, allow_pickle=False), initial_val_ids):
                            raise ValueError("Fixed validation record IDs differ from the original run.")
                    else:
                        temporary = ids_dir / "fixed.npy.tmp"
                        with temporary.open("wb") as stream:
                            np.save(stream, initial_val_ids, allow_pickle=False)
                        temporary.replace(path)
            run_on_rank_zero(rank, prepare_checkpoints)
        if rank == 0:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s | %(levelname)s | %(message)s",
                handlers=[
                    logging.StreamHandler(),
                    logging.FileHandler(
                        run_dir / "train.log",
                        mode="a",
                        encoding="utf-8",
                    ),
                ],
                force=True,
            )

            logger.info(
                "world_size=%d, batch_size_per_rank=%d, train_samples=%d, "
                "validation_examples=%d",
                dist.get_world_size(), training["batch_size"],
                len(train_dataset), len(val_dataset),
            )
            if accumulation_steps > 1:
                logger.info("Gradient accumulation | steps=%d | micro_batch_size=%d",
                            accumulation_steps, validation_batch_size)
            logger.info(
                "Task sampling=%s; curriculum=%s; validation_paths=%d",
                "curriculum_batch" if curriculum is not None else "stage1_per_sample",
                curriculum, len(val_specs) + (4 if continuation_enabled else 0),
            )
            if init_checkpoint is not None:
                logger.info("Initialized model weights from %s; optimizer, scheduler and progress start fresh.", init_checkpoint)

        start_ep = 0
        best_val_loss = float("inf")
        best_val_stage = None
        if resume is not None:
            if journaled:
                resume = run_on_rank_zero(rank, lambda: resolve_journal_resume(
                    checkpoint_dir, resume, lambda path: torch.load(path, map_location="cpu", weights_only=True),
                ))
            start_ep, best_val_loss = load_lm_checkpoint(
                resume,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                codec_checkpoint=config["codec_checkpoint"],
                device=device,
                training_plan=training_plan,
            )
            if start_ep > planned_epochs:
                raise ValueError("The restored epoch exceeds the planned training endpoint.")
            if stage_aware_validation and isfinite(best_val_loss):
                best_val_stage = get_training_stage(start_ep - 1, curriculum)
            if journaled:
                def restore_journal():
                    saved = torch.load(resume, map_location="cpu", weights_only=True)
                    journal_records.extend(recover_epoch_metrics(metrics_path, saved, include_baseline=rollout_validation))
                    last = checkpoint_dir / "last.pt"
                    if Path(resume) != last:
                        publish_last(Path(resume), last)
                run_on_rank_zero(rank, restore_journal)
        if rank == 0:
            logger.info(
                "Training starts at epoch %d; target epochs=%d; resume=%s; history=%s; precision=%s",
                start_ep + 1, planned_epochs, resume, history_mode,
                "bf16" if use_bf16 else "fp32",
            )
        if rollout_validation and not start_ep:
            baseline = validate_fullroll_epoch(
                model, codec, val_loader, device, use_bf16,
                rollout_batch_size=rollout_batch_size, max_batches=max_val_batches,
            )
            def write_baseline():
                journal_records.append({"epoch": 0, "history_mode": history_mode, **baseline})
                write_epoch_metrics(metrics_path, journal_records)
                logger.info("Epoch 0 validation | TF CE=%.6f | FR CE=%.6f | q0 accuracy=%.6f",
                            baseline["val_tf_loss"], baseline["val_fr_loss"], baseline["val_q0_accuracy"])
            run_on_rank_zero(rank, write_baseline)
        for epoch in range(start_ep, epoch_limit):
            completed = epoch + 1
            epoch_start = perf_counter()
            epoch_lr = optimizer.param_groups[0]["lr"]
            train_dataset.set_epoch(epoch)
            train_sampler.set_epoch(epoch)
            stage = train_sampler.stage if curriculum is not None else 1
            condition_probs = train_sampler.condition_probs if curriculum is not None else (1.0, 0.0, 0.0)
            continuation_prob = train_sampler.continuation_prob if curriculum is not None else 0.0
            feedback_probability = None if feedback_probabilities is None else feedback_probabilities[epoch]
            rollout_generator = None
            if feedback_probability is not None and feedback_probability > 0.0:
                rollout_generator = make_rollout_generator(device, seed, completed, rank)
            if rank == 0:
                logger.info(
                    "Epoch %d starts | stage=%d | condition_count_probs=%s | continuation_prob=%.3f | lr=%.6g",
                    epoch + 1, stage, condition_probs, continuation_prob, epoch_lr,
                )
                if feedback_probability is not None:
                    logger.info("Scheduled feedback | probability=%.3g | temperature=%.3g",
                                feedback_probability, rollout_temperature)

            train_loss = train_lm_epoch(
                model, codec, train_loader, optimizer, device, use_bf16=use_bf16,
                epoch=completed, logger=logger if rank == 0 else None,
                log_every_steps=output.get("log_every_steps", 100),
                history_mode=history_mode, rollout_batch_size=rollout_batch_size,
                max_batches=max_train_batches, check_finite=journaled,
                rollout_feedback_probability=feedback_probability,
                rollout_temperature=rollout_temperature, rollout_generator=rollout_generator,
                gradient_accumulation_steps=accumulation_steps,
            )
            train_seconds = perf_counter() - epoch_start
            if validation_samples is not None and not fixed_validation:
                epoch_ids = sample_validation_ids(val_ids, validation_samples, seed, completed)
                val_waveforms.sample_ids = epoch_ids
                val_dataset = build_lm_validation_dataset(
                    val_waveforms, task_config, original_specs, seed,
                    codec.config.compression_factor, continuation_enabled,
                    continuation_condition_counts=validation_condition_counts,
                )
                # Subset holds a fixed range, so rebuild it after changing record IDs.
                val_loader = build_validation_loader(val_dataset, validation_batch_size, training["num_workers"])
                if rank == 0:
                    ids_dir = run_dir / "validation_ids"
                    ids_dir.mkdir(exist_ok=True)
                    np.save(ids_dir / f"epoch_{completed}.npy", epoch_ids, allow_pickle=False)
                    logger.info("Validation selection: seed=%d epoch=%d records=%d", seed, completed, len(epoch_ids))
            if stage_aware_validation:
                stage_counts = active_validation_condition_counts(curriculum, stage)
                if stage_counts != active_condition_counts:
                    active_condition_counts = stage_counts
                    val_specs = tuple(
                        spec for spec in original_specs if len(spec.condition_modalities) in active_condition_counts
                    )
                    val_dataset = build_lm_validation_dataset(
                        val_waveforms, task_config, val_specs, seed, codec.config.compression_factor,
                    )
                    val_loader = build_validation_loader(
                        val_dataset, validation_batch_size, training["num_workers"],
                    )
            final_epoch = completed == planned_epochs
            if not rollout_validation:
                val_metrics = validate_lm_epoch(
                    model, codec, val_loader, device, use_bf16, max_batches=max_val_batches,
                    grouped=stage_aware_validation,
                )
                if stage_aware_validation:
                    val_metrics.update(stage_validation_metrics(stage, active_condition_counts))
            elif completed % validation_every == 0 or final_epoch:
                val_metrics = validate_fullroll_epoch(
                    model, codec, val_loader, device, use_bf16,
                    rollout_batch_size=rollout_batch_size, max_batches=max_val_batches,
                )
            else:
                val_metrics = {"val_loss": None}
            val_loss = val_metrics["val_loss"]
            if (journaled or stage_aware_validation) and (
                not isfinite(train_loss) or (val_loss is not None and not isfinite(val_loss))
            ):
                raise FloatingPointError("Nonfinite epoch loss; checkpoint will not be written.")
            scheduler.step()  # Every rank prepares the LR for the next epoch.

            if stage_aware_validation and best_val_stage != stage:
                best_val_stage = stage
                best_val_loss = float("inf")
            is_best = val_loss is not None and val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
            rng_states = gather_rng_states(device)
            archive_epoch = completed % checkpoint_save_interval == 0 or final_epoch

            def finish_epoch():
                epoch_seconds = perf_counter() - epoch_start
                record = {
                    "timestamp": datetime.now().astimezone().isoformat(),
                    "epoch": completed,
                    "stage": stage,
                    "condition_count_probs": condition_probs,
                    "continuation_prob": continuation_prob,
                    "train_loss": train_loss,
                    **val_metrics,
                    "best_val_loss": None if journaled and not isfinite(best_val_loss) else best_val_loss,
                    "lr": epoch_lr,
                    "precision": "bf16" if use_bf16 else "fp32",
                    "epoch_seconds": epoch_seconds,
                }
                checkpoint_args = {
                    "model": model,
                    "optimizer": optimizer,
                    "scheduler": scheduler,
                    "completed_epochs": completed,
                    "best_val_loss": best_val_loss,
                    "codec_checkpoint": config["codec_checkpoint"],
                    "rng_states": rng_states,
                    "training_plan": training_plan,
                }
                if stage_aware_validation:
                    record["best_val_stage"] = best_val_stage
                    record["best_val_protocol"] = STAGE_VALIDATION_PROTOCOL
                    checkpoint_args["best_val_basis"] = {
                        "stage": best_val_stage, "protocol": STAGE_VALIDATION_PROTOCOL,
                    }
                last = checkpoint_dir / "last.pt"
                archive = checkpoint_dir / f"epoch_{completed}.pt"
                checkpoint_start = perf_counter()
                if journaled:
                    record["history_mode"] = history_mode
                    record["train_seconds"] = train_seconds
                    if feedback_probability is not None:
                        record["rollout_feedback_probability"] = feedback_probability
                        record["rollout_temperature"] = rollout_temperature
                    checkpoint_args["epoch_metrics"] = record
                    if archive_epoch:
                        if archive.exists():
                            raise FileExistsError(f"Refusing to replace an epoch archive: {archive}")
                        save_lm_checkpoint(archive, **checkpoint_args)
                        if completed == fail_after_archive:
                            raise RuntimeError(f"Injected failure after publishing {archive.name}.")
                        publish_last(archive, last)
                    else:
                        save_lm_checkpoint(last, **checkpoint_args)
                    journal_records.append(record)
                    write_epoch_metrics(metrics_path, journal_records)
                else:
                    save_lm_checkpoint(last, **checkpoint_args)
                    if archive_epoch:
                        save_lm_checkpoint(archive, **checkpoint_args)
                    if is_best:
                        save_lm_checkpoint(checkpoint_dir / "best.pt", **checkpoint_args)
                    record["epoch_seconds"] = perf_counter() - epoch_start
                    with metrics_path.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(record) + "\n")
                if journaled:
                    logger.info(
                        "Epoch %d/%d | train_loss=%.6f | val_loss=%s | best_val_loss=%s | "
                        "lr=%.6g | seconds=%.1f | checkpoint_seconds=%.1f",
                        completed, planned_epochs, train_loss, val_loss, record["best_val_loss"],
                        epoch_lr, perf_counter() - epoch_start, perf_counter() - checkpoint_start,
                    )
                else:
                    logger.info(
                        "Epoch %d/%d | train_loss=%.6f | val_loss=%.6f | best_val_loss=%.6f | lr=%.6g | seconds=%.1f",
                        completed, training["num_epochs"], train_loss, val_loss, best_val_loss,
                        epoch_lr, record["epoch_seconds"],
                    )
                if rollout_validation and val_loss is not None:
                    logger.info("Validation CE | TF=%.6f | FR=%.6f | q0 accuracy=%.6f",
                                val_metrics["val_tf_loss"], val_metrics["val_fr_loss"], val_metrics["val_q0_accuracy"])
                if not rollout_validation:
                    logger.info("Validation CE | original=%s | continuation=%s",
                                val_metrics["val_original_loss"], val_metrics["val_continuation_loss"])
                if stage_aware_validation:
                    logger.info(
                        "Stage %d validation | paths=%d | conditions=%s | CE by condition=%s",
                        stage, val_metrics["validation_path_count"], active_condition_counts,
                        [val_metrics[f"val_ce_{count}cond"] for count in active_condition_counts],
                    )

            if journaled:
                run_on_rank_zero(rank, finish_epoch)
            elif rank == 0:
                finish_epoch()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    main(config)
