# Author: Zheyu Wang
"""Train CardioCodec on individual waveform channels."""

from __future__ import annotations
from time import perf_counter
from pathlib import Path
from dataclasses import asdict

import os
import yaml
import logging
import json
import argparse
import random
import numpy as np
from datetime import timedelta
from math import log2

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from omnicardio.contracts import BP_MEAN, BP_SCALE, Modality
from omnicardio.cardiocodec.losses import codec_losses
from omnicardio.cardiocodec.data import build_codec_dataset, load_split_ids, sample_validation_ids
from omnicardio.cardiocodec.config import CodecConfig
from omnicardio.cardiocodec.model import CardioCodec
from omnicardio.cardiocodec.metrics import (
    get_rmse_per_sample,
    get_mae_per_sample,
    get_ks_per_sample,
    get_pearson_per_sample,
    get_codebook_counts,
    get_codebook_entropy,
)


def setup_distributed(device_name: str, timeout: int) -> tuple[torch.device, int, int]:
    device = torch.device(device_name)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if world_size == 1:
        return device, 0, 1
    if device.type != "cuda":
        raise ValueError(f"Distributed training requires a CUDA device, got {device.type}.")

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=timeout))

    return device, rank, world_size


def unwrap_model(model):
    return model.module if isinstance(model, DDP) else model


def reduce_epoch_metrics(
    loss_summary: dict[str, float],
    sample_count: int,
    device: torch.device,
) -> dict[str, float]:
    """Reduce sample-weighted losses across ranks."""
    loss_names = sorted(loss_summary)
    total = torch.tensor(
        [loss_summary[name] for name in loss_names] + [sample_count],
        dtype = torch.float64,
        device = device
    )

    if dist.is_initialized():
        dist.all_reduce(total, op=dist.ReduceOp.SUM)

    values = total.cpu().tolist()
    global_count = values[-1]

    global_avg_summary = {
        name: values[idx] / global_count
        for idx, name in enumerate(loss_names)
    }

    return global_avg_summary


def gather_rng_states(local_state: dict) -> list[dict] | None:
    """Collect the RNG state of each rank for epoch-boundary recovery."""
    if not dist.is_initialized():
        return [local_state]

    states = (
        [None] * dist.get_world_size()
        if dist.get_rank() == 0
        else None
    )

    dist.gather_object(
        local_state,
        object_gather_list = states,
        dst = 0,
    )

    return states


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def append_metrics(path: str | Path, record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    with Path(path).open("a", encoding="utf-8") as file:
        file.write(line+"\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng_state(device: torch.device) -> dict:
    algorithm, keys, position, has_gauss, cached_gaussain = np.random.get_state()
    result = {
        "python": random.getstate(),
        "numpy": {
            "algorithm": algorithm,
            "keys": keys.tolist(),
            "position": position,
            "has_gauss": has_gauss,
            "cached_gaussain": cached_gaussain,
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    }

    return result


def restore_rng_state(state: dict, device: torch.device):
    numpy_state = state["numpy"]
    np.random.set_state((
        numpy_state["algorithm"],
        np.asarray(numpy_state["keys"], dtype=np.uint32),
        numpy_state["position"],
        numpy_state["has_gauss"],
        numpy_state["cached_gaussain"],
    ))

    random.setstate(state["python"])

    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def save_codec_checkpoint(path, codec, optimizer, scheduler, epoch, best_val_loss, diff_weight, rng_states):
    codec = unwrap_model(codec)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": codec.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),

        "codec_config": asdict(codec.config),
        "normalization": {"BP":{"mean": BP_MEAN, "scale": BP_SCALE}},
        "best_val_loss": best_val_loss,
        "diff_weight": diff_weight,

        "rng_states": rng_states,
    }

    path = Path(path)
    temp_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temp_path)
    temp_path.replace(path)


def load_codec_checkpoint(path, codec, optimizer, scheduler):
    """Resume codec, optimizer and learning-rate schedule."""
    codec = unwrap_model(codec)

    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if "optimizer_state_dict" not in checkpoint or "scheduler_state_dict" not in checkpoint:
        raise ValueError("Resume requires a codec training checkpoint with optimizer and scheduler state.")
    codec_state = checkpoint["model_state_dict"]
    optimizer_state = checkpoint["optimizer_state_dict"]
    scheduler_state = checkpoint["scheduler_state_dict"]
    expected_norm = {"BP":{"mean":BP_MEAN,"scale":BP_SCALE}}

    if checkpoint['codec_config'] != asdict(codec.config):
        raise ValueError("Resumed checkpoint and current CodecConfig doesn't match.")
    if checkpoint['normalization'] != expected_norm:
        raise ValueError('Resumed checkpoint and current normalization do not match.')
    if (
        scheduler_state["base_lrs"] != scheduler.base_lrs
        or scheduler_state["T_max"] != scheduler.T_max
        or scheduler_state["eta_min"] != scheduler.eta_min
    ):
        raise ValueError("Resume requires the same lr, num_epochs, and lr_min.")

    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if 'rng_states' in checkpoint:
        rng_states = checkpoint['rng_states']
        if len(rng_states) != world_size:
            raise ValueError(f"Resuming rng state length={len(rng_states)}, but current world size = {world_size}")
        rng_state = rng_states[rank]
    else:
        raise ValueError("DDP resume requires per-rank RNG states.")
    if rng_state is None:
        logging.getLogger(__name__).warning("CKPT has no RNG state, exact continuation is unavailable.")

    codec.load_state_dict(codec_state, strict=True)
    optimizer.load_state_dict(optimizer_state)
    scheduler.load_state_dict(scheduler_state)

    return {
        "start_epoch": checkpoint['epoch'],
        "best_val_loss": checkpoint['best_val_loss'],
        "diff_weight": checkpoint['diff_weight'],
        "rng_state": rng_state
    }


def train_codec_step(
    codec,
    batch,
    optimizer,
    device,
    diff_weight: float = 0.5
) -> dict[str, float]:
    codec.train() #Training mode enables EMA codebook updates.

    waveform = batch["waveform"].to(device)
    modality_id = batch["modality_id"].to(device)

    optimizer.zero_grad(set_to_none=True)
    output = codec(waveform, modality_id)
    losses = codec_losses(output=output, target=waveform, diff_weight=diff_weight)
    losses["total"].backward()
    optimizer.step()

    return {
        name: value.detach().item()
        for name, value in losses.items()
    }


def train_codec_epoch(
    codec,
    train_loader,
    optimizer,
    device,
    diff_weight,
    *,
    epoch: int = 1,
    logger: logging.Logger | None = None,
    log_every_steps: int = 100,
) -> dict[str, float]:
    if logger is None:
        logger = logging.getLogger(__name__)

    loss_summary = {}
    sample_count = 0
    total_steps = len(train_loader)
    started = perf_counter()
    logger.info(f"[EPOCH TRAIN] epoch={epoch}, total_step={total_steps}")

    for step, batch in enumerate(train_loader, start=1):
        metrics = train_codec_step(codec, batch, optimizer, device, diff_weight)

        batch_size = batch["waveform"].shape[0]
        sample_count += batch_size
        for name, val in metrics.items():
            loss_summary[name] = loss_summary.get(name, 0.0) + val * batch_size
        if log_every_steps > 0 and (step % log_every_steps == 0 or step == total_steps):
            message = (
                f"epoch={epoch} | "
                f"step={step}/{total_steps} | "
                f"local_avg_total_loss={loss_summary['total']/sample_count:.4f} | "
                f"epoch_train_elapsed={perf_counter() - started}"
            )
            logger.info(message)

    if sample_count == 0:
        raise ValueError("Dataloader contains no samples.")

    return reduce_epoch_metrics(loss_summary, sample_count, device)


@torch.no_grad()
def validate_codec_epoch(
    codec,
    val_loader,
    device,
    diff_weight,
    *,
    epoch: int = 1,
    logger: logging.Logger | None = None,
    log_every_steps: int = 100,
) -> dict[str, float | int | None]:
    codec.eval()
    if logger is None:
        logger = logging.getLogger(__name__)

    loss_summary = {}
    sample_count = 0

    rmse_sums = {modal: 0.0 for modal in Modality}
    mae_sums = {modal: 0.0 for modal in Modality}
    pearson_sums = {modal: 0.0 for modal in Modality}
    ks_sums = {modal: 0.0 for modal in Modality}
    modal_counts = {modal: 0 for modal in Modality}
    pearson_counts = {modal: 0 for modal in Modality}

    codebook_size = codec.config.codebook_size
    num_codebooks = codec.config.num_codebooks
    codebook_counts = torch.zeros(num_codebooks, codebook_size, dtype=torch.long, device=device)
    modality_codebook_counts = {
        modal: torch.zeros_like(codebook_counts)
        for modal in Modality
    }
    max_entropy = log2(codebook_size)

    started = perf_counter()
    total_steps = len(val_loader)
    logger.info(f"[EPOCH VALIDATION] epoch={epoch}, total_steps={total_steps}")

    for step, batch in enumerate(val_loader, start=1):
        batch_size = batch["waveform"].shape[0]
        waveform = batch["waveform"].to(device)
        modality_id = batch["modality_id"].to(device)
        sample_count += batch_size

        output = codec(waveform, modality_id)
        losses = codec_losses(output, waveform, diff_weight)

        rmse_per_sample = get_rmse_per_sample(output["decoder_out"], waveform)
        mae_per_sample = get_mae_per_sample(output["decoder_out"], waveform)
        pearson_per_sample = get_pearson_per_sample(output["decoder_out"], waveform)
        ks_per_sample = get_ks_per_sample(output["decoder_out"], waveform)
        for modal in Modality:
            rmse_values = rmse_per_sample[modality_id == modal]
            mae_values = mae_per_sample[modality_id == modal]
            ks_values = ks_per_sample[modality_id == modal]
            if modal == Modality.BP:
                rmse_values = rmse_values * BP_SCALE # Only the scale affects pressure differences.
                mae_values = mae_values * BP_SCALE
            rmse_sums[modal] += rmse_values.sum().item()
            mae_sums[modal] += mae_values.sum().item()
            ks_sums[modal] += ks_values.sum().item()
            modal_counts[modal] += rmse_values.numel()

            pearson_vals = pearson_per_sample[modality_id == modal]
            valid_vals = pearson_vals[torch.isfinite(pearson_vals)]
            pearson_sums[modal] += valid_vals.sum().item()
            pearson_counts[modal] += valid_vals.numel()

            modality_codes = output['codes'][modality_id == modal]
            modality_codebook_counts[modal] += get_codebook_counts(modality_codes, codebook_size)

        codebook_counts += get_codebook_counts(output['codes'], codebook_size)

        for name, val in losses.items():
            loss_summary[name] = loss_summary.get(name, 0.0) + val.item() * batch_size
        if log_every_steps > 0 and (step % log_every_steps == 0 or step == total_steps):
            message = (
                f"epoch={epoch} | "
                f"step={step} | "
                f"avg_val_loss_per_sample={loss_summary['total']/sample_count:.4f} | "
                f"epoch_val_elapsed={perf_counter() - started}"
            )
            logger.info(message)

    if sample_count == 0:
        raise ValueError("Validation dataloader contains no samples...")

    result =  {
        name: value / sample_count
        for name, value in loss_summary.items()
    }

    for mod in Modality:
        cnt = modal_counts[mod]
        if cnt > 0:
            prefix = mod.name.lower()
            result[f"{prefix}_rmse"] = rmse_sums[mod] / cnt
            result[f"{prefix}_mae"] = mae_sums[mod] / cnt
            result[f"{prefix}_ks"] = ks_sums[mod] / cnt

            valid_cnt = pearson_counts[mod]
            result[f"{prefix}_pearson"] = (
                pearson_sums[mod] / valid_cnt
                if valid_cnt > 0
                else None
            )
            result[f"{prefix}_pearson_valid_cnt"] = valid_cnt
            result[f"{prefix}_pearson_invalid_cnt"] = cnt - valid_cnt

            counts = modality_codebook_counts[mod]
            modal_used_codes = (counts > 0).sum(dim=-1).tolist()
            modal_entropies = get_codebook_entropy(counts).tolist()

            for layer, unique in enumerate(modal_used_codes):
                entropy = modal_entropies[layer]
                utilization = entropy / max_entropy if max_entropy > 0 else None

                result[f"{prefix}_rvq_layer{layer}_unique"] = unique
                result[f"{prefix}_rvq_layer{layer}_entropy"] = entropy
                result[f"{prefix}_rvq_layer{layer}_utilization"] = utilization

                util_log = f"{utilization:.4f}" if utilization is not None else "N/A"
                logger.info(
                    f"[VALIDATION {mod.name} RVQ] ep={epoch} | "
                    f"layer={layer} | unique={unique}/{codebook_size} | "
                    f"entropy={entropy:.4f} | utilization={util_log}"
                )

            pearson = result[f"{prefix}_pearson"]
            pearson_log = "N/A" if pearson is None else f"{pearson:.4f}"
            logger.info(
                f"[VALIDATION {mod.name}] ep={epoch} | "
                f"rmse={result[f'{prefix}_rmse']:.4f} | "
                f"mae={result[f'{prefix}_mae']:.4f} | "
                f"ks={result[f'{prefix}_ks']:.4f} | "
                f"pearson={pearson_log} | "
                f"pearson_valid_count={valid_cnt}/{cnt}"
            )

    used_codes = (codebook_counts > 0).sum(dim=-1).tolist()
    entropies = get_codebook_entropy(codebook_counts).tolist()
    for layer, unique in enumerate(used_codes):
        utilization = entropies[layer] / max_entropy if max_entropy > 0 else None
        result[f'rvq_layer{layer}_unique'] = unique
        result[f'rvq_layer{layer}_entropy'] = entropies[layer]
        result[f'rvq_layer{layer}_utilization'] = utilization

        util_log = f"{utilization:.4f}" if utilization is not None else "N/A"
        logger.info(
            f"[VALIDATION RVQ] ep={epoch} | "
            f"layer={layer} | unique={unique}/{codebook_size} | "
            f"entropy={entropies[layer]:.4f} | utilization={util_log}"
        )

    return result


def train_codec(
    codec,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    device,
    num_epochs,
    diff_weight,

    logger: logging.Logger | None = None,
    log_every_steps: int = 100,
    metric_path: str | Path | None = None,
    checkpoint_save_dir: str | Path | None = None,
    checkpoint_save_interval: int = 20,
    start_epoch: int = 0,
    best_val_loss: float = float('inf'),
    checkpoint_prefix: str = "",
    validation_samples_per_epoch: int | None = None,
    validation_seed: int = 42,
):
    is_distributed = dist.is_initialized()
    is_main = not is_distributed or dist.get_rank() == 0

    if logger is None:
        logger = logging.getLogger(__name__)
    if metric_path is not None:
        metric_path = Path(metric_path)
        metric_path.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint_save_dir is not None:
        checkpoint_save_dir = Path(checkpoint_save_dir)
        checkpoint_save_dir.mkdir(parents=True, exist_ok=True)
        if checkpoint_save_interval <= 0:
            raise ValueError(f"Unexpected save interval: checkpoint_save_interval={checkpoint_save_interval}")

    validation_pool = None
    if validation_samples_per_epoch is not None:
        validation_pool = val_loader.dataset.sample_ids.copy()
        sample_validation_ids(validation_pool, validation_samples_per_epoch, validation_seed, start_epoch + 1)

    history = []
    for epoch in range(start_epoch, num_epochs):
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        started = perf_counter()
        epoch_lr = optimizer.param_groups[0]['lr']

        train_metrics_epoch = train_codec_epoch(
            codec, train_loader, optimizer, device, diff_weight,
            epoch=epoch+1,
            logger=logger,
            log_every_steps=log_every_steps,
        )

        if validation_pool is not None:
            epoch_ids = sample_validation_ids(validation_pool, validation_samples_per_epoch, validation_seed, epoch + 1)
            val_loader.dataset.sample_ids = epoch_ids
            if is_main:
                logger.info("Validation selection: seed=%d epoch=%d records=%d", validation_seed, epoch + 1, len(epoch_ids))
                if metric_path is not None:
                    ids_dir = metric_path.parent / "validation_ids"
                    ids_dir.mkdir(exist_ok=True)
                    np.save(ids_dir / f"epoch_{epoch + 1}.npy", epoch_ids, allow_pickle=False)

        codec.eval()
        val_result = [None]
        if is_main:
            val_result[0] = validate_codec_epoch(
                unwrap_model(codec),
                val_loader=val_loader,
                device=device,
                diff_weight=diff_weight,
                epoch=epoch+1,
                logger=logger,
                log_every_steps=log_every_steps,
            )
        if is_distributed:
            dist.broadcast_object_list(val_result, src=0, device=device)
        val_metrics_epoch = val_result[0]
        scheduler.step()

        record = {
            "epoch": epoch + 1,
            "train": train_metrics_epoch,
            "val": val_metrics_epoch,
            "lr": epoch_lr,
            "seconds": perf_counter() - started
        }
        if metric_path is not None:
            append_metrics(metric_path, record)

        message = (
            "[EPOCH END] "
            f"epoch={epoch+1}/{num_epochs} | "
            f"train_total={train_metrics_epoch['total']:.4f} | "
            f"val_total={val_metrics_epoch['total']:.4f} | "
            f"lr={epoch_lr:.6g} | "
            f"epoch_seconds={record['seconds']:.1f}"
        )
        logger.info(message)

        current_val_loss = val_metrics_epoch['total']
        is_best = current_val_loss < best_val_loss
        if is_best:
            best_val_loss = current_val_loss
            logger.info(f"[BEST VALIDATION LOSS] current best val loss is {best_val_loss} | epoch={epoch+1}")

        rng_states = gather_rng_states(capture_rng_state(device=device))
        save_args = {
            "codec": codec,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "epoch": epoch+1,
            "best_val_loss": best_val_loss,
            "diff_weight": diff_weight,
            "rng_states": rng_states,
        }
        if checkpoint_save_dir is not None:
            curr_path = checkpoint_save_dir / f"{checkpoint_prefix}last.pt"
            save_codec_checkpoint(curr_path, **save_args)

            if (epoch+1) % checkpoint_save_interval == 0 or (epoch+1) == num_epochs:
                curr_path = checkpoint_save_dir / f"{checkpoint_prefix}{epoch+1}.pt"
                save_codec_checkpoint(curr_path, **save_args)

            if is_best:
                curr_path = checkpoint_save_dir / f"{checkpoint_prefix}best.pt"
                save_codec_checkpoint(curr_path, **save_args)

            logger.info(f"[SAVE CKPT] Checkpoints are saved in {checkpoint_save_dir} | epoch={epoch+1}")

        history.append(record)

    return history


def parse_args():
    parser = argparse.ArgumentParser(description="Train CardioCodec")
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def load_train_config(path):
    with Path(path).open("r", encoding='utf-8') as file:
        config = yaml.safe_load(file)
    return config


def main():
    args = parse_args()
    config = load_train_config(args.config)
    device, rank, world_size = setup_distributed(
        config["training"]["device"],
        config["training"]["ddp_timeout_minutes"]
    )

    try:
        is_main = rank==0

        run_dir = Path(config["output"]["dir"])
        if is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
        metric_path = run_dir / "metrics.jsonl"
        checkpoint_save_dir = run_dir / config["output"].get("checkpoint_subdir", "checkpoints")

        handlers = [logging.StreamHandler()]
        if is_main:
            handlers.append(logging.FileHandler(
                run_dir / "train.log",
                mode='a',
                encoding='utf-8',
            ))
        logging.basicConfig(
            level=logging.INFO if is_main else logging.WARNING,
            format=f"%(asctime)s | %(levelname)s | %(message)s | rank={rank}",
            handlers=handlers,
            force=True,
        )
        logger = logging.getLogger(__name__)
        logger.info(f"Config file: {args.config}")
        logger.info(f"Output directory: {run_dir.resolve()}")

        data_config = config["data"]
        train_config = config["training"]
        seed = train_config["seed"]
        set_seed(seed=seed)
        logger.info(f"Initialization seed: {seed}")

        train_ids = load_split_ids(data_config["split_path"], "train_indices")
        val_ids = load_split_ids(data_config["split_path"], "val_indices")
        train_dataset = build_codec_dataset(data_config, train_ids)
        val_dataset = build_codec_dataset(data_config, val_ids)

        train_sampler = None
        if world_size > 1:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=seed,
                drop_last=False
            )

        train_loader = DataLoader(
            train_dataset,
            batch_size = train_config["batch_size"],
            sampler = train_sampler,
            shuffle = (train_sampler is None),
            num_workers = train_config["num_workers"],
            drop_last = False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size = train_config["batch_size"],
            shuffle = False,
            num_workers = train_config["num_workers"],
            drop_last = False,
        )
        logger.info(f"Train: records={len(train_ids)}, waveforms={len(train_dataset)}, batches={len(train_loader)}")
        logger.info("Validation pool: records=%d; records per epoch=%d", len(val_ids),
                    train_config.get("validation_samples_per_epoch", len(val_ids)))

        resume_path = config['resume']
        model_config = dict(config['model'])
        for name in model_config:
            if name in ('kernel_sizes', 'strides'):
                model_config[name] = tuple(model_config[name])

        codec_config = CodecConfig(**model_config)
        token_length = codec_config.token_length(data_config["signal_length"])
        codec = CardioCodec(codec_config).to(device)
        optimizer = torch.optim.AdamW(
            codec.parameters(),
            lr=train_config['lr'],
            weight_decay=train_config['weight_decay'],
        )
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=train_config['num_epochs'],
            eta_min=train_config['lr_min']
        )

        logger.info(f"Device: {device}")
        logger.info(f"Codec configuration: {asdict(codec_config)}")
        logger.info(f"Signal length={data_config['signal_length']}, token_length={token_length}")

        if resume_path is None:
            state = { "start_epoch": 0, "best_val_loss": float("inf"), "diff_weight": train_config["diff_weight"], }
        else:
            state = load_codec_checkpoint(resume_path, codec, optimizer, scheduler)
            logger.info(f"Restored model and optimizer from: {resume_path}")
        logger.info(f"Training state: completed_epochs={state['start_epoch']}, target_epochs={train_config['num_epochs']}")

        if world_size > 1:
            codec = DDP(codec, device_ids=[device.index], find_unused_parameters=True)
        rng_state = state.pop('rng_state', None)
        if rng_state is not None:
            restore_rng_state(rng_state, device=device)

        history = train_codec(
            codec=codec,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            num_epochs=train_config['num_epochs'],
            logger=logger,
            log_every_steps=config['output']['log_every_steps'],
            metric_path=metric_path if is_main else None,
            checkpoint_save_dir=checkpoint_save_dir if is_main else None,
            checkpoint_save_interval=config['output']['checkpoint_save_interval'],
            checkpoint_prefix=config['output'].get('checkpoint_prefix', ''),
            validation_samples_per_epoch=train_config.get('validation_samples_per_epoch'),
            validation_seed=seed,
            **state,
        )
        logger.info(f"Training finished: epochs executed in this run: {len(history)}")

    finally:
        cleanup_distributed()


if __name__ == '__main__':
    main()
