"""Decoding schedules for the 4 s benchmark and waveform continuation."""
from __future__ import annotations

from hashlib import sha256

import torch

from omnicardio.cardiolm.tasks import Task, TaskSpec
from omnicardio.contracts import Modality


def route_name(spec: TaskSpec, prefix_samples: int = 0) -> str:
    task = spec.task.name.lower()
    source = "_".join(Modality(m).name.lower() for m in spec.condition_modalities)
    target = Modality(spec.target_modality).name.lower()
    if spec.task in (Task.TRANSLATE, Task.CONTINUE) or len(spec.condition_modalities) > 1:
        name = f"{task}_{source}_to_{target}"
    else:
        name = f"{task}_{target}"
    return f"{name}_prefix{prefix_samples}" if prefix_samples else name


def draw_seed(evaluation: dict, route: str, batch_index: int, first_draw: int) -> int:
    """Key draws by global batch, so changing the number of ranks preserves streams."""
    seed = evaluation["seed"]
    if route.startswith("continue_"):
        offset = batch_index * evaluation["batch_size"]
        key = f"cont40/mean50/t1/{seed}/{route}/{offset}/{first_draw}"
    elif route in ("translate_ppg_to_bp", "translate_ppg_ecg_to_bp"):
        key = f"cuffless4s-bp-mean50-v1/{seed}/{route}/{batch_index}/{first_draw}"
    else:
        size = evaluation.get("model_size", "large")
        key = f"cuffless4s-main-gap-mean50-v1/{seed}/{size}/{route}/full/{batch_index}/{first_draw}"
    return int.from_bytes(sha256(key.encode()).digest()[:8], "little")


@torch.no_grad()
def mean50(model, codec, layout, targets, tasks, starts, length, evaluation, route, batch_index):
    """Sample q0 at temperature 1 and average decoded waveforms in FP64."""
    chunk = evaluation.get("draw_batch", 5)
    if type(chunk) is not int or not 1 <= chunk <= 50:
        raise ValueError("draw_batch must be an integer in [1, 50].")
    stride = codec.config.compression_factor
    total = torch.zeros((len(targets), length * stride), dtype=torch.float64, device=targets.device)
    for first in range(0, 50, chunk):
        count = min(chunk, 50 - first)
        rng = torch.Generator(device=targets.device)
        rng.manual_seed(draw_seed(evaluation, route, batch_index, first))
        repeated = {
            key: value.repeat_interleave(count, dim=0) if torch.is_tensor(value) else value
            for key, value in layout.items()
        }
        expanded_targets = targets.repeat_interleave(count)
        codes = model.generate_cached(
            repeated, expanded_targets, tasks.repeat_interleave(count),
            starts.repeat_interleave(count), length, stride,
            sample=True, temperature=1.0, generator=rng,
        )
        decoded = codec.decode_codes(codes, expanded_targets)
        total += decoded.reshape(len(targets), count, -1).double().sum(dim=1)
    return (total / 50).float()
