"""Adapt CardioLM-Large to jointly predict eleven ECG leads from Lead II."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
from typing import NamedTuple

import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
import yaml

from ..cardiolm.config import LMConfig
from ..cardiolm.lead_ii_q0 import (
    CONDITION_INDEX,
    LEADS,
    SIGNAL_LENGTH,
    TARGET_INDICES,
    TOKEN_LENGTH,
    LeadIIQ0CardioLM,
    generate_waveforms,
)

from ..cardiocodec.inference import load_frozen_codec
from ..cardiocodec.metrics import get_pearson_per_sample
from ..cardiolm.lead_ii_q0_sampling import generate_mean50_waveforms
from .lead_ii_q0_data import TokenCache, affine_predict, as_float, read_waveforms, shards, tokenize
from .lm_checkpoint import file_sha256

MODEL_VARIANT = "cardiolm_large_lead_ii_12lead_q0_r16"
CHECKPOINT_NAME = "12lead.pt"
TARGET_TOKENS = TOKEN_LENGTH * len(TARGET_INDICES)
NEW_PARAMETER_ROOTS = {
    "history_projection", "lead_embeddings", "multi_lead_ecg_bos", "q0_down", "q0_up",
}


class Runtime(NamedTuple):
    device: torch.device
    rank: int
    world: int


@contextmanager
def launch_context(device_name):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= rank < world or local_rank < 0:
        raise ValueError("Invalid process ranks for this run.")
    use_cuda = device_name == "cuda" or (device_name == "auto" and torch.cuda.is_available())
    if use_cuda:
        torch.cuda.set_device(local_rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo", timeout=timedelta(minutes=30))
    try:
        yield Runtime(device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


def _sum(value, runtime):
    if runtime.world > 1:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def _distributed_model(model, runtime):
    if runtime.world == 1:
        return model
    device_ids = [runtime.device.index] if runtime.device.type == "cuda" else None
    return DistributedDataParallel(model, device_ids=device_ids, broadcast_buffers=False)


def epoch_order(lengths, seed, epoch):
    """Shuffle shards and their rows while keeping most batch reads local."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    offsets = np.cumsum([0, *lengths], dtype=np.int64)
    order = np.empty(offsets[-1], dtype=np.int64)
    cursor = 0
    for shard in rng.permutation(len(lengths)):
        count = lengths[shard]
        order[cursor:cursor + count] = offsets[shard] + rng.permutation(count)
        cursor += count
    return order


def update_batch(order, offset, micro_batch, accumulation, world):
    shape = (accumulation, world, micro_batch)
    size = math.prod(shape)
    active = order[offset:offset + size]
    ids = np.zeros(size, dtype=np.int64)
    ids[:len(active)] = active
    valid = np.arange(size) < len(active)
    return ids.reshape(shape), valid.reshape(shape)


def model_inputs(codes, device):
    codes = codes.to(device, dtype=torch.long, non_blocking=True)
    return codes[:, CONDITION_INDEX], codes[:, TARGET_INDICES].transpose(1, 2).contiguous()


def token_loss(logits, targets, valid_rows):
    """Return the sum of valid q0 cross-entropies and its exact token count."""
    ce = F.cross_entropy(logits.flatten(0, -2).float(), targets.flatten(), reduction="none")
    row_ce = ce.reshape(len(targets), -1).sum(dim=1)
    return row_ce.masked_fill(~valid_rows, 0).sum(), valid_rows.sum() * TARGET_TOKENS


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _optimizer(model, options):
    backbone, added = [], []
    found = set()
    for name, parameter in model.named_parameters():
        root = name.split(".")[0]
        if root in NEW_PARAMETER_ROOTS:
            added.append(parameter)
            found.add(root)
        else:
            backbone.append(parameter)
    if found != NEW_PARAMETER_ROOTS or not backbone:
        raise ValueError("Unexpected backbone or multi-lead parameter groups.")
    return torch.optim.AdamW([
        {"params": backbone, "name": "backbone", "lr": options["backbone_lr"]},
        {"params": added, "name": "multi_lead", "lr": options["new_module_lr"]},
    ], weight_decay=options["weight_decay"])


@torch.inference_mode()
def _validate_ce(model, config, cache, runtime):
    """Measure teacher-forced CE over all validation records."""
    model.eval()
    ce_totals = torch.zeros(2, dtype=torch.float64, device=runtime.device)
    val_rows = cache.split_size("val")
    batch_size = config["validation"]["ce_batch_size"]
    for start in range(runtime.rank, val_rows, runtime.world * batch_size):
        rows = np.arange(start, min(start + runtime.world * batch_size, val_rows), runtime.world)
        condition, targets = model_inputs(cache.read("val", rows), runtime.device)
        valid = torch.ones(len(rows), dtype=torch.bool, device=runtime.device)
        loss, count = token_loss(model(condition, targets), targets, valid)
        ce_totals[0] += loss
        ce_totals[1] += count
    _sum(ce_totals, runtime)
    if int(ce_totals[1]) != val_rows * TARGET_TOKENS or not torch.isfinite(ce_totals).all():
        raise ValueError("Full validation CE did not cover all valid tokens.")
    return {"ce": float(ce_totals[0] / ce_totals[1]), "tokens": int(ce_totals[1])}


def _atomic_save(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _weights(model, contract):
    return {"model_variant": MODEL_VARIANT, "lm_config": asdict(model.config),
            "model_state_dict": model.state_dict(), "contract": contract}


METRICS = ("rmse", "mae", "ks", "pcc", "shifted_pcc")
MAX_SHIFT = 10


def _ks_same_length(prediction, target):
    """Exact two-sided empirical amplitude KS D. Equal lengths share one denominator."""
    left = prediction.sort(dim=-1).values.contiguous()
    right = target.sort(dim=-1).values.contiguous()
    length = left.shape[-1]
    own_counts = torch.arange(1, length + 1, device=left.device)

    def maximum(own, other):
        last_at_value = torch.cat((own[..., 1:] != own[..., :-1],
                                   torch.ones_like(own[..., -1:], dtype=torch.bool)), dim=-1)
        difference = (own_counts - torch.searchsorted(other, own, right=True)).abs()
        return difference.masked_fill(~last_at_value, 0).amax(dim=-1)

    return torch.maximum(maximum(left, right), maximum(right, left)).float() / length


def waveform_scores(prediction, target):
    """Return per-record lead scores and a mask for undefined PCC."""
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("Expected paired waveforms shaped [B,lead,time]")
    if not (torch.isfinite(prediction).all() and torch.isfinite(target).all()):
        raise ValueError("Nonfinite prediction or target")

    error = prediction - target
    pc = prediction - prediction.mean(dim=-1, keepdim=True)
    tc = target - target.mean(dim=-1, keepdim=True)
    denominator = (pc.square().mean(dim=-1) * tc.square().mean(dim=-1)).sqrt()
    pcc_valid = denominator > 1.0e-12
    pcc = torch.where(pcc_valid, (pc * tc).mean(dim=-1) / denominator.clamp_min(1.0e-12), 0).clamp(-1, 1)
    left, right = prediction.flatten(0, 1), target.flatten(0, 1)
    best = pcc.masked_fill(~pcc_valid, -torch.inf).flatten()
    for lag in range(1, min(MAX_SHIFT + 1, left.shape[-1] - 1)):
        for x, y in ((left[:, lag:], right[:, :-lag]), (left[:, :-lag], right[:, lag:])):
            overlap = get_pearson_per_sample(x, y)
            best = torch.maximum(best, overlap.nan_to_num(nan=-torch.inf))
    best = best.nan_to_num(neginf=0.0).view_as(pcc_valid)
    values = torch.stack((error.square().mean(dim=-1).sqrt(), error.abs().mean(dim=-1),
                          _ks_same_length(prediction, target), pcc, best), dim=-1)
    return values.cpu().numpy(), pcc_valid.cpu().numpy()


def train(args, runtime):
    from .train_codec import capture_rng_state, gather_rng_states, restore_rng_state

    config = yaml.safe_load(args.config.read_text())
    options = config["training"]
    for k in ("epochs", "micro_batch", "global_batch"):
        if getattr(args, k) is not None:
            options[k] = getattr(args, k)
    micro = options["micro_batch"]
    size = options["global_batch"]
    if micro < 1 or size < 1 or size % (micro * runtime.world) or options["epochs"] < 1:
        raise ValueError("Use positive epochs and a global batch divisible by micro_batch × world_size")
    accumulation = size // (micro * runtime.world)
    _seed(options["seed"])
    cache = TokenCache(args.tokens)
    initial = args.checkpoint_dir / "cardiolm/large.pt"
    contract = {"initial_profile": "pretrain_e100", "initial_lm_sha256": file_sha256(initial),
                "codec_sha256": file_sha256(args.checkpoint_dir / "cardiocodec/large.pt"),
                "training": options,
                "token_manifest_sha256": file_sha256(args.tokens / "manifest.json")}
    if cache.manifest["codec_sha256"] != contract["codec_sha256"]:
        raise ValueError("Token cache and training codec differ. Tokenize with the selected codec first.")
    state = torch.load(initial, map_location="cpu", weights_only=True)
    model = LeadIIQ0CardioLM(LMConfig(**state["lm_config"]))
    model.initialize_from_backbone(state["model_state_dict"])
    del state
    model.to(runtime.device)
    optimizer = _optimizer(model, options)
    ddp = _distributed_model(model, runtime)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    best, best_epoch, start = math.inf, 0, 0
    history = []
    if args.resume:
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        if state["contract"] != contract:
            raise ValueError("Resume requires unchanged cache, checkpoints and training parameters")
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        start = len(history)
        states = state.get("rng_states")
        if states is None:
            _seed(options["seed"] + start * runtime.world + runtime.rank)
        else:
            if len(states) != runtime.world:
                raise ValueError("Resume requires the original number of training processes")
            restore_rng_state(states[runtime.rank], runtime.device)
        del state
    else:
        _seed(options["seed"] + runtime.rank)
    bf16 = runtime.device.type == "cuda" and options["use_bf16"] and torch.cuda.is_bf16_supported()
    for epoch in range(start, options["epochs"]):
        if epoch - best_epoch >= options["early_stop_patience"]:
            break
        order = epoch_order(cache.shard_lengths("train"), options["seed"], epoch)
        ddp.train()
        loss = torch.zeros((), dtype=torch.float64, device=runtime.device)
        for offset in range(0, len(order), size):
            ids, valid = update_batch(order, offset, micro, accumulation, runtime.world)
            active = min(size, len(order) - offset)
            scale = runtime.world / (active * TARGET_TOKENS)
            optimizer.zero_grad(set_to_none=True)
            for step in range(accumulation):
                rows = cache.read("train", ids[step, runtime.rank])
                condition, targets = model_inputs(rows, runtime.device)
                valid_rows = torch.from_numpy(valid[step, runtime.rank]).to(runtime.device)
                synchronize = runtime.world == 1 or step + 1 == accumulation
                with nullcontext() if synchronize else ddp.no_sync():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                        logits = ddp(condition, targets)
                    summed, _ = token_loss(logits, targets, valid_rows)
                    (summed * scale).backward()
                loss += summed.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        row = _validate_ce(model, config, cache, runtime)
        row.update(epoch=epoch + 1, train_ce=float(_sum(loss, runtime)) / (len(order) * TARGET_TOKENS))
        history.append(row)
        if row["ce"] < best:
            best, best_epoch = row["ce"], epoch + 1
            if runtime.rank == 0:
                _atomic_save(out / CHECKPOINT_NAME, _weights(model, contract))
        states = gather_rng_states(capture_rng_state(runtime.device))
        if runtime.rank == 0:
            _atomic_save(out / "last.pt", {**_weights(model, contract), "optimizer": optimizer.state_dict(),
                                          "rng_states": states, "history": history,
                                          "best": best, "best_epoch": best_epoch})
            _write_json(out / "metrics.json", history)
            print(json.dumps(row), flush=True)
        if runtime.world > 1:
            dist.barrier()


def load_generator(checkpoint_dir, device, *, checkpoint=None):
    """Load release weights or the best checkpoint saved by train."""
    root = Path(checkpoint_dir)
    weights = checkpoint or root / "finetuned" / CHECKPOINT_NAME
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if state.get("model_variant") != MODEL_VARIANT:
        raise ValueError("Expected a twelve-lead q0 checkpoint")
    model = LeadIIQ0CardioLM(LMConfig(**state["lm_config"]))
    model.load_state_dict(state["model_state_dict"], strict=True)
    codec = load_frozen_codec(root / "cardiocodec/large.pt", device)
    model.config.assert_codec_compatible(codec.config)
    return model.to(device).eval(), codec


@torch.inference_mode()
def complete(model, codec, lead_ii, first, draws, seed, draw_batch):
    if draws == 1:
        prediction = generate_waveforms(model, codec, lead_ii)
    elif draws == 50:
        prediction = generate_mean50_waveforms(model, codec, lead_ii, range(first, first + len(lead_ii)),
                                               seed=seed, draw_batch_size=draw_batch)
    else:
        raise ValueError("Choose greedy (1) or waveform Mean50 (50)")
    if not torch.equal(prediction[:, CONDITION_INDEX], lead_ii) or not torch.isfinite(prediction).all():
        raise ValueError("Invalid generation or changed measured Lead II")
    return prediction


def generate(args, device):
    waves = read_waveforms(args.input, lead_only=True)
    model, codec = load_generator(args.checkpoint_dir, device, checkpoint=args.checkpoint)
    if args.output.suffix != ".npy" or args.input.resolve() == args.output.resolve():
        raise ValueError("Use a separate .npy output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".npy.tmp")
    result = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(waves), 12, SIGNAL_LENGTH))
    for first in range(0, len(waves), args.batch_size):
        batch = torch.from_numpy(as_float(waves[first:first + args.batch_size])).to(device)
        pred = complete(model, codec, batch, first, args.draws, args.seed, args.draw_batch)
        result[first:first + len(batch)] = pred.cpu().numpy()
    result.flush()
    del result
    temp.replace(args.output)


def summarize_scores(values, patients=None):
    """Average within each patient first when source-qualified patient IDs are supplied."""
    if patients is not None:
        keys, inverse = np.unique(patients, return_inverse=True)
        sums = np.zeros((len(keys), *values.shape[1:]), dtype=np.float64)
        np.add.at(sums, inverse, values)
        values = sums / np.bincount(inverse)[:, None, None]
    means = values.mean(axis=0, dtype=np.float64)
    return {"macro": dict(zip(METRICS, means.mean(axis=0).tolist())),
            "by_lead": {LEADS[k]: dict(zip(METRICS, row.tolist())) for k, row in zip(TARGET_INDICES, means)}}


def evaluation_data(args):
    if args.ptbxl_cache is None:
        patients = np.load(args.patient_ids, allow_pickle=False) if args.patient_ids else None
        return (read_waveforms(path) for path in shards(args.data, "test")), patients
    if args.patient_ids:
        raise ValueError("The PTB-XL cache already contains patient IDs")
    with np.load(args.ptbxl_cache, allow_pickle=False) as cache:
        if cache["protocol"].item() != "12lead":
            raise ValueError("Prepare the PTB-XL 12lead protocol first")
        keep = cache["fold"] == 10
        patients = cache["patient_id"]
        if not keep.any() or np.intersect1d(patients[keep], patients[~keep]).size:
            raise ValueError("Expected a nonempty, patient-disjoint fold 10")
        return [cache["waveforms"][keep]], patients[keep]


@torch.inference_mode()
def evaluate(args, device):
    model, codec = load_generator(args.checkpoint_dir, device, checkpoint=args.checkpoint)
    fit = json.loads(args.affine.read_text()) if args.affine else None
    scores = {"generated": []}
    if fit is not None:
        scores["affine"] = []
    undefined = dict.fromkeys(scores, 0)
    offset = 0
    inputs, patients = evaluation_data(args)
    if patients is not None:
        if patients.ndim != 1 or patients.dtype.kind not in "iuUS" or np.any(patients.astype(str) == ""):
            raise ValueError("Supply one source-qualified integer or string patient ID per test window")
    for waves in inputs:
        for first in range(0, len(waves), args.batch_size):
            truth = torch.from_numpy(as_float(waves[first:first + args.batch_size])).to(device)
            observed = truth[:, CONDITION_INDEX]
            predictions = {"generated": complete(model, codec, observed, offset, args.draws, args.seed, args.draw_batch)}
            if fit is not None:
                predictions["affine"] = torch.from_numpy(affine_predict(observed.cpu().numpy(), fit)).to(device)
            for name, pred in predictions.items():
                values, valid = waveform_scores(pred[:, TARGET_INDICES], truth[:, TARGET_INDICES])
                undefined[name] += int((~valid).sum())
                scores[name].append(values)
            offset += len(truth)
    report = {"windows": offset, "draws": args.draws, "seed": args.seed,
              "checkpoint": args.checkpoint.name if args.checkpoint else CHECKPOINT_NAME,
              "batch_size": args.batch_size, "draw_batch": args.draw_batch, "max_shift_samples": MAX_SHIFT,
              "undefined_pcc_set_to_zero": undefined, "window_macro": {}}
    if patients is not None:
        if patients.shape != (offset,):
            raise ValueError("Supply one source-qualified integer or string patient ID per test window")
        report.update(patients=len(np.unique(patients)), patient_macro={})
    for name, batches in scores.items():
        values = np.concatenate(batches)
        report["window_macro"][name] = summarize_scores(values)
        if patients is not None:
            report["patient_macro"][name] = summarize_scores(values, patients)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output, report)
    for key in ("window_macro", "patient_macro"):
        if key in report:
            print(json.dumps({key: report[key]["generated"]["macro"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parts = parser.add_subparsers(dest="stage", required=True)
    for name in ("tokenize", "train", "generate", "evaluate"):
        cmd = parts.add_parser(name)
        cmd.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        cmd.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
        if name == "tokenize":
            cmd.add_argument("--data", type=Path, required=True)
        if name == "evaluate":
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--data", type=Path, help="Root directory containing the test shards")
            source.add_argument("--ptbxl-cache", type=Path, help="PTB-XL 12lead clean.npz for fold 10 scoring")
        if name in ("tokenize", "train"):
            cmd.add_argument("--tokens", type=Path, required=True)
        if name != "train":
            cmd.add_argument("--batch-size", type=int, default=16)
        if name != "tokenize":
            cmd.add_argument("--output", type=Path, required=True)
        if name == "train":
            cmd.add_argument("--config", type=Path, default=Path("configs/lead_ii/q0.yaml"))
            cmd.add_argument("--epochs", type=int)
            cmd.add_argument("--global-batch", type=int)
            cmd.add_argument("--micro-batch", type=int)
            cmd.add_argument("--resume", action="store_true")
        if name in ("generate", "evaluate"):
            cmd.add_argument("--checkpoint", type=Path, help=f"Override finetuned/{CHECKPOINT_NAME}")
            cmd.add_argument("--draws", type=int, choices=(1, 50), default=1)
            cmd.add_argument("--draw-batch", type=int, choices=range(1, 51), default=10)
            cmd.add_argument("--seed", type=int, default=42)
        if name == "generate":
            cmd.add_argument("--input", type=Path, required=True)
        if name == "evaluate":
            cmd.add_argument("--affine", type=Path)
            cmd.add_argument("--patient-ids", type=Path)
    args = parser.parse_args()
    if getattr(args, "batch_size", 1) < 1:
        parser.error("batch-size must be positive")
    if args.stage != "train" and int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use torchrun only for train")
    with launch_context(args.device) as runtime:
        if args.stage == "tokenize":
            tokenize(args.data, args.tokens, args.checkpoint_dir / "cardiocodec/large.pt", runtime.device,
                     args.batch_size)
        elif args.stage == "train":
            train(args, runtime)
        elif args.stage == "generate":
            generate(args, runtime.device)
        else:
            evaluate(args, runtime.device)


if __name__ == "__main__":
    main()
