"""Public twelve-lead waveform input, q0 token cache, and linear reference."""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
import torch

from ..cardiolm.lead_ii_q0 import CONDITION_INDEX, LEADS, SIGNAL_LENGTH, TOKEN_LENGTH, TARGET_INDICES
from ..contracts import STORAGE_SCALE, Modality
from .lm_checkpoint import file_sha256

TOKEN_SHAPE = (len(LEADS), TOKEN_LENGTH, 1)
TARGET_LEADS = [LEADS[i] for i in TARGET_INDICES]


def shards(root, split):
    """Accept train.npy or train/*.npy, and similarly for val and test."""
    base = Path(root) / split
    candidates = list(base.glob("*")) if base.is_dir() else base.parent.glob(f"{split}.*")
    paths = sorted(p for p in candidates if p.is_file() and p.suffix in {".npy", ".npz", ".pt"})
    if not paths:
        raise FileNotFoundError(f"No waveform shards found for {base}")
    return paths


def read_waveforms(path, *, lead_only=False):
    """Return normalized FP32 or scaled int16 arrays, keeping .npy files memory mapped."""
    path = Path(path)
    if path.suffix == ".npy":
        waves = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            waves = arrays["waveforms"]
    elif path.suffix == ".pt":
        value = torch.load(path, map_location="cpu", weights_only=True)
        waves = (value["waveforms"] if isinstance(value, dict) else value).numpy()
    else:
        raise ValueError("Use .npy, .npz or .pt waveforms")
    if waves.ndim == 3 and waves.shape[1:] == (len(LEADS), SIGNAL_LENGTH):
        if lead_only:
            waves = waves[:, CONDITION_INDEX]
    elif not (lead_only and waves.ndim == 2 and waves.shape[1] == SIGNAL_LENGTH):
        raise ValueError(f"{path} must contain [N,12,1250]" + (" or [N,1250]" if lead_only else ""))
    if not len(waves) or waves.dtype not in (np.int16, np.float32):
        raise ValueError(f"{path} requires nonempty int16 (scale 32767) or normalized float32 signals")
    return waves


def as_float(batch):
    values = np.array(batch, dtype=np.float32, copy=True)
    if batch.dtype == np.int16:
        values /= STORAGE_SCALE
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 1.0001:
        raise ValueError("Expected normalized ECG input in [-1,1]")
    return values


class AffineFit:
    """Fit each target y=a*II+b on HEEDB training time points only."""

    def __init__(self):
        self.n = 0
        self.total = np.zeros(len(LEADS), dtype=np.float64)
        self.product = np.zeros_like(self.total)

    def update(self, waveforms):
        w = waveforms.astype(np.float64)
        self.total += w.sum(axis=(0, 2))
        self.product += np.einsum("nct,nt->c", w, w[:, CONDITION_INDEX])
        self.n += w.shape[0] * w.shape[2]

    def result(self):
        if not self.n:
            raise ValueError("No training examples")
        mean = self.total / self.n
        cov = self.product / self.n - mean * mean[CONDITION_INDEX]
        if cov[CONDITION_INDEX] <= 0:
            raise ValueError("Cannot fit a constant Lead II")
        slope = cov / cov[CONDITION_INDEX]
        bias = mean - slope * mean[CONDITION_INDEX]
        return {"fit_split": "train", "target_leads": TARGET_LEADS, "samples": self.n,
                "slope": slope[list(TARGET_INDICES)].tolist(), "bias": bias[list(TARGET_INDICES)].tolist()}


def affine_predict(lead_ii, fit):
    if fit["fit_split"] != "train" or list(fit["target_leads"]) != TARGET_LEADS:
        raise ValueError("Linear reference requires training-only parameters in canonical target order")
    slope, bias = (np.asarray(fit[key], np.float32) for key in ("slope", "bias"))
    if any(a.shape != (11,) or not np.isfinite(a).all() for a in (slope, bias)):
        raise ValueError("Invalid affine coefficients")
    result = np.empty((len(lead_ii), 12, SIGNAL_LENGTH), np.float32)
    result[:, CONDITION_INDEX] = lead_ii
    result[:, TARGET_INDICES] = lead_ii[:, None] * slope[:, None] + bias[:, None]
    return result


@torch.inference_mode()
def tokenize(root, destination, codec_path, device, batch_size):
    from ..cardiocodec.inference import load_frozen_codec

    codec = load_frozen_codec(codec_path, device)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {"codec_sha256": file_sha256(codec_path)}
    fit = AffineFit()
    for split in ("train", "val"):
        manifest[split] = []
        for i, path in enumerate(shards(root, split)):
            waves = read_waveforms(path)
            out = destination / f"{split}_{i:05d}.npy"
            temp = out.with_suffix(".tmp")
            tokens = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8, shape=(len(waves), *TOKEN_SHAPE))
            for start in range(0, len(waves), batch_size):
                batch = as_float(waves[start:start + batch_size])
                if split == "train":
                    fit.update(batch)
                flattened = torch.from_numpy(batch).to(device).flatten(0, 1)
                modality = torch.full((len(flattened),), int(Modality.ECG), device=device, dtype=torch.long)
                codes = codec.encode(flattened, modality)["codes"]
                if codes.shape != (len(flattened), TOKEN_LENGTH, 3) or codes.dtype != torch.long:
                    raise ValueError("Expected 10-second three-level codec")
                q0 = codes[..., :1].reshape(len(batch), *TOKEN_SHAPE).cpu().numpy()
                if q0.min() < 0 or q0.max() >= 64:
                    raise ValueError("Unexpected q0 vocabulary")
                tokens[start:start + len(batch)] = q0
            tokens.flush()
            del tokens
            os.replace(temp, out)
            manifest[split].append({"path": out.name, "rows": len(waves), "sha256": file_sha256(out)})
            print(f"{split} shard {i}: {len(waves)} windows", flush=True)
    for name, data in (("affine", fit.result()), ("manifest", manifest)):
        path = destination / f"{name}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)


class TokenCache:
    """Read arbitrarily ordered training indices across memory-mapped q0 shards."""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.offsets = {}
        for split in ("train", "val"):
            self.offsets[split] = np.cumsum([0, *self.shard_lengths(split)], dtype=np.int64)
            if not self.split_size(split):
                raise ValueError(f"Empty {split} token cache")
            for entry in self.manifest[split]:
                if file_sha256(self.root / entry["path"]) != entry["sha256"]:
                    raise ValueError("Token shard changed after preparation")

    def shard_lengths(self, split):
        return [entry["rows"] for entry in self.manifest[split]]

    def split_size(self, split):
        return int(self.offsets[split][-1])

    @lru_cache(maxsize=8)
    def _open(self, split, shard):
        entry = self.manifest[split][shard]
        array = np.load(self.root / entry["path"], mmap_mode="r", allow_pickle=False)
        if array.shape != (entry["rows"], *TOKEN_SHAPE) or array.dtype != np.uint8:
            raise ValueError("Invalid token array")
        return array

    def read(self, split, indices):
        offsets = self.offsets[split]
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= offsets[-1]):
            raise IndexError("Invalid q0 row selection")
        which = np.searchsorted(offsets[1:], indices, side="right")
        batch = np.empty((len(indices), *TOKEN_SHAPE), dtype=np.uint8)
        for shard in np.unique(which):
            mask = which == shard
            batch[mask] = self._open(split, shard)[indices[mask] - offsets[shard]]
        return torch.from_numpy(batch)
