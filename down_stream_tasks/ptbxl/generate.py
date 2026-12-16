"""Build fold-10 test inputs and predictions without training classifiers."""

from __future__ import annotations

import hashlib
import json
import numpy as np
import torch

from omnicardio.cardiolm.tasks import Task, add_gaussian_noise, mask_contiguous
from omnicardio.inference import OmniCardio
from omnicardio.workflow.lead_ii_q0 import CONDITION_INDEX, complete, load_generator
from omnicardio.workflow.lead_ii_q0_data import affine_predict, as_float
from .prepare import require, write_cache, write_json

NOISE_SEED = 20261110
MASK30_SEED = 20261111
SNR_DB = 15.0
SEED = 42
GENERATION_BATCHES = {"small": (32, 5), "medium": (16, 10), "large": (32, 4)}


def sampling_seed(seed, model, task, batch, offset):
    """Reproduce the original per-batch, per-draw-block random streams."""
    if model == "large":
        route = "denoised" if task == "denoise" else "imputed30"
        key = ["ptbxl-g12-t1-mean50-v1", seed, route, "fold10", batch, offset]
    else:
        key = ["wesad-peer-mean50", seed, model, f"{task}_ecg", "full", batch, offset]
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def noisy_waveforms(clean: np.ndarray) -> np.ndarray:
    """Add independent 15 dB noise in sorted test record order."""
    channel = clean[:, None, :]
    power = np.mean(channel.astype(np.float64) ** 2, axis=-1, keepdims=True)
    scale = np.sqrt(power / 10 ** (SNR_DB / 10))
    noise = np.random.RandomState(NOISE_SEED).normal(0, scale, size=channel.shape).astype(np.float32)
    return clean + noise[:, 0, :]


def normalize_output(waves: np.ndarray) -> np.ndarray:
    """Apply one min–max transform to each complete decoded waveform."""
    require(waves.ndim == 2 and waves.size and waves.dtype == np.float32 and np.isfinite(waves).all(),
            "Normalization requires a nonempty, finite float32 waveform matrix.")
    low = waves.min(axis=1, keepdims=True)
    span = waves.max(axis=1, keepdims=True) - low
    require(np.isfinite(span).all() and (span > 0).all(),
            "Cannot normalize a constant or nonfinite decoded waveform.")
    normalized = np.float32(-1.0) + np.float32(2.0) * (waves - low) / span
    require(np.isfinite(normalized).all(), "Decoded waveform normalization overflowed.")
    return normalized


def splice(restored: np.ndarray, observed: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace only masked samples, preserving the observed FP32 values."""
    require(restored.shape == observed.shape == mask.shape and mask.dtype == np.bool_
            and restored.dtype == observed.dtype == np.float32, "Misaligned restoration inputs.")
    return np.where(mask, restored, observed)


def corrupt(clean, ids, windows):
    """Replay the native-length noise and contiguous gap protocols."""
    if clean.shape[1] == 1250:
        noisy = noisy_waveforms(clean)
        starts = np.random.RandomState(MASK30_SEED).randint(0, 1250 - 375 + 1, size=len(clean))
        time = np.arange(1250)
        missing = (time >= starts[:, None]) & (time < starts[:, None] + 375)
        return noisy, np.where(missing, np.float32(-1), clean), missing
    require(clean.shape[1] == 500, "Expected 4- or 10-second ECG")
    noisy, incomplete = np.empty_like(clean), np.empty_like(clean)
    missing = np.empty_like(clean, dtype=bool)
    for i, (ecg_id, window) in enumerate(zip(ids, windows)):
        wave = torch.from_numpy(clean[i])
        noise_rng = np.random.default_rng([SEED, int(ecg_id), int(window), int(Task.DENOISE)])
        mask_rng = np.random.default_rng([SEED, int(ecg_id), int(window), int(Task.IMPUTE)])
        noisy[i] = add_gaussian_noise(wave, noise_rng, SNR_DB).numpy()
        corrupted, mask = mask_contiguous(wave, mask_rng, 0.3, -1.0)
        incomplete[i], missing[i] = corrupted.numpy(), mask.numpy()
    return noisy, incomplete, missing


def restore(args, settings, clean, ids, windows, device):
    noisy, incomplete, mask = corrupt(clean, ids, windows)
    tasks = args.tasks or settings["tasks"]
    models = args.models or settings["models"]
    require(set(models) <= set(settings["models"]), "Model length does not match the selected protocol")
    inputs = {"denoise": ("noisy", noisy), "impute": ("incomplete", incomplete)}
    conditions = {inputs[task][0]: inputs[task][1] for task in tasks}
    batches = {}
    for name in models:
        size, chunk = GENERATION_BATCHES[name]
        size, chunk = args.batch_size or size, args.draw_batch or chunk
        batches[name] = {"batch_size": size, "draw_batch": chunk}
        generator = OmniCardio.from_pretrained(name, checkpoint_dir=args.checkpoint_dir, device=device)
        for task in tasks:
            waves = inputs[task][1]
            output = np.empty_like(waves)
            for index, i in enumerate(range(0, len(waves), size)):
                batch = torch.from_numpy(waves[i:i + size])
                seeds = [sampling_seed(args.seed, name, task, index, offset)
                         for offset in range(0, args.draws, chunk)] if args.draws > 1 else None
                result = generator.generate({"ecg": batch}, target="ecg", task=task, draws=args.draws,
                                            seed=args.seed, draw_batch=chunk, draw_seeds=seeds)
                norm = normalize_output(result.numpy())
                if task == "impute":
                    norm = splice(norm, batch.numpy(), mask[i:i + len(batch)])
                output[i:i + len(norm)] = norm
            conditions[f"{name}_{task}"] = output
        del generator
    return conditions, batches


def reconstruct(args, clean, device):
    require(not args.tasks and not args.models, "Use --models and --tasks only for single-lead restoration")
    require(args.draws in (1, 50), "Choose greedy (1) or Mean50 (50) for twelve-lead inference")
    lead = clean[:, CONDITION_INDEX].copy()
    zero = np.zeros_like(clean)
    zero[:, CONDITION_INDEX] = lead
    conditions = {"lead2_zero": zero}
    if args.affine:
        conditions["affine12"] = affine_predict(lead, json.loads(args.affine.read_text()))
    model, codec = load_generator(args.checkpoint_dir, device, checkpoint=args.checkpoint)
    generated = np.empty_like(clean)
    for i in range(0, len(lead), args.batch_size):
        batch = torch.from_numpy(lead[i:i + args.batch_size]).to(device)
        pred = complete(model, codec, batch, i, args.draws, args.seed, args.draw_batch)
        generated[i:i + len(batch)] = pred.cpu().numpy()
    conditions["generated12"] = generated
    return conditions


def generate(args, settings, data, device, out, digest):
    test = data["fold"] == 10
    keys = {k: data[k][test] for k in ("ecg_id", "patient_id", "window")}
    clean = as_float(data["waveforms"][test])
    args.draws = args.draws if args.draws is not None else settings["draws"]
    require(args.draws > 0 and (args.draw_batch is None or args.draw_batch > 0),
            "Use positive draws and draw_batch")
    if args.protocol == "12lead":
        args.batch_size = args.batch_size or 16
        args.draw_batch = args.draw_batch or 4
        conditions = reconstruct(args, clean, device)
        batches = {"12lead": {"batch_size": args.batch_size, "draw_batch": args.draw_batch}}
    else:
        require(not args.affine and not args.checkpoint, "Use --checkpoint-dir for single-lead restoration")
        conditions, batches = restore(args, settings, clean, keys["ecg_id"], keys["window"], device)
    write_cache(out / "generated.npz", **keys, **conditions, clean_sha256=digest)
    report = {"protocol": args.protocol, "test_windows": len(clean), "conditions": list(conditions),
              "draws": args.draws, "seed": args.seed, "generation_batches": batches, "clean_sha256": digest}
    write_json(out / "generation.json", report)
    print(json.dumps(report, indent=2))
