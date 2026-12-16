# Author: Zheyu Wang
"""Restoration, translation and continuation tasks."""

from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
from itertools import combinations
from typing import TypedDict

import numpy as np
import torch

from omnicardio.contracts import Modality


class Task(IntEnum):
    DENOISE = 0
    IMPUTE = 1
    TRANSLATE = 2
    CONTINUE = 3

# Within each condition count: denoise, impute, translate (Task order).
TASK_PROBS = {
    1: (0.25, 0.25, 0.5),
    2: (0.25, 0.25, 0.5),
    3: (0.5, 0.5, 0.0),
}


def get_training_stage(epoch: int, curriculum: list[dict]) -> int:
    """Map a zero-based epoch to its one-based curriculum stage."""
    end_epoch = 0
    for stage, settings in enumerate(curriculum, start=1):
        end_epoch += settings["epochs"]
        if epoch < end_epoch:
            return stage
    raise ValueError("Epoch exceeds the configured curriculum.")


@dataclass(frozen=True)
class TaskSpec:
    task: Task
    target_modality: int
    condition_modalities: tuple[int, ...]

    def __post_init__(self) -> None:
        has_target = self.target_modality in self.condition_modalities
        if self.task == Task.TRANSLATE and has_target:
            raise ValueError("Translation conditions must exclude the target modality.")
        if self.task in (Task.DENOISE, Task.IMPUTE) and not has_target:
            raise ValueError("Restoration conditions must include the target modality.")


@dataclass(frozen=True)
class TaskConfig:
    denoise_snr_db: float = 15.0
    impute_fraction: float = 0.3
    impute_fill: float = -1.0
    continuation_prefix_token_range: tuple[int, int] = (25, 100)

    def __post_init__(self) -> None:
        if not np.isfinite(self.denoise_snr_db):
            raise ValueError(f"denoise_snr_db={self.denoise_snr_db} must be finite.")
        if not 0.0 < self.impute_fraction <= 1.0:
            raise ValueError(f"impute_fraction={self.impute_fraction} must be in (0,1].")
        if not np.isfinite(self.impute_fill):
            raise ValueError(f"impute_fill={self.impute_fill} must be finite.")
        first, last = self.continuation_prefix_token_range
        if not (isinstance(first, int) and isinstance(last, int) and 0 < first <= last):
            raise ValueError("continuation_prefix_token_range must contain two positive ordered integers.")


class ConditionSegment(TypedDict):
    waveform: torch.Tensor
    modality: int
    start_sample: int


def task_specs_for_target(target: int, num_conditions: int) -> tuple[TaskSpec, ...]:
    """Enumerate restoration and translation paths with a fixed condition count."""
    if not 1 <= num_conditions <= len(Modality):
        raise ValueError(f"num_conditions must be between 1 and {len(Modality)}.")
    others = tuple(modality for modality in range(len(Modality)) if modality != target)
    specs = []
    for task in (Task.DENOISE, Task.IMPUTE):
        for auxiliary in combinations(others, num_conditions - 1):
            conditions = tuple(sorted((target, *auxiliary)))
            specs.append(TaskSpec(task, target, conditions))
    specs.extend(
        TaskSpec(Task.TRANSLATE, target, conditions)
        for conditions in combinations(others, num_conditions)
    )
    return tuple(specs)


def all_task_specs(num_conditions: int | None = None) -> tuple[TaskSpec, ...]:
    """Return one condition-count group, or all groups with Stage1 paths first."""
    counts = range(1, len(Modality) + 1) if num_conditions is None else (num_conditions,)
    return tuple(
        spec for count in counts
        for target in range(len(Modality))
        for spec in task_specs_for_target(target, count)
    )


def continuation_task_specs(num_conditions: int | None = None) -> tuple[TaskSpec, ...]:
    """Return all 21 prefix-to-future paths, or one condition-count group."""
    counts = range(1, len(Modality) + 1) if num_conditions is None else (num_conditions,)
    return tuple(
        TaskSpec(Task.CONTINUE, target, conditions)
        for count in counts
        for target in range(len(Modality))
        for conditions in combinations(range(len(Modality)), count)
    )


def sample_condition_num(
    condition_probs: list[float],
    rng: np.random.Generator,
) -> int:
    """Choose one, two, or three conditions using the current stage probabilities."""
    return int(rng.choice(len(condition_probs), p=condition_probs)) + 1


def sample_task_spec(
    condition_num: int,
    task_rng: np.random.Generator,
    modality_rng: np.random.Generator,
    continuation: bool = False,
) -> TaskSpec:
    """Sample the task type, then a modality path; preserve the v1 task ratios."""
    if continuation:
        candidates = continuation_task_specs(condition_num)
    else:
        probabilities = TASK_PROBS[condition_num]
        task = Task(int(task_rng.choice(len(probabilities), p=probabilities)))
        candidates = [spec for spec in all_task_specs(condition_num) if spec.task == task]
    return candidates[int(modality_rng.integers(len(candidates)))]


def add_gaussian_noise(
    waveform: torch.Tensor,
    rng: np.random.Generator,
    snr_db: float,
) -> torch.Tensor:
    signal_power = float(waveform.square().mean())
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(
        loc = 0.0,
        scale = np.sqrt(max(noise_power, 0.0)),
        size = tuple(waveform.shape),
    ).astype(np.float32)

    return waveform + torch.from_numpy(noise).to(waveform)


def mask_contiguous(
    waveform: torch.Tensor,
    rng: np.random.Generator,
    fraction: float,
    fill_value: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    length = int(waveform.shape[-1])
    block_length = max(1, int(fraction * length))
    max_start = length - block_length
    start = 0 if max_start <= 0 else int(rng.integers(0, max_start+1))

    corrupted = waveform.clone()
    missing = torch.zeros(length, dtype=torch.bool, device=waveform.device)
    corrupted[..., start: start+block_length] = fill_value
    missing[..., start: start+block_length] = True

    return corrupted, missing


def build_task_example(
    waveforms: torch.Tensor,
    spec: TaskSpec,
    config: TaskConfig,
    rng: np.random.Generator,
    prefix_samples: int = 0,
) -> dict[str, object]:
    """Build a task from normalized waveforms [M,L]."""

    condition_modalities = torch.tensor(
        spec.condition_modalities,
        dtype=torch.long,
        device=waveforms.device
    )

    target_start = 0
    observed = waveforms
    if spec.task == Task.CONTINUE:
        if not 0 < prefix_samples < waveforms.shape[-1]:
            raise ValueError("Continuation requires a prefix shorter than the waveform.")
        observed = waveforms[:, :prefix_samples]
        target_start = prefix_samples

    condition = observed.index_select(dim=0, index=condition_modalities)
    target = waveforms[spec.target_modality, target_start:].clone()
    missing_mask = torch.zeros(target.shape[-1], dtype=torch.bool, device=waveforms.device)

    if spec.task in (Task.DENOISE, Task.IMPUTE):
        target_row = spec.condition_modalities.index(spec.target_modality)
        target_condition = condition[target_row:target_row + 1] # [1,L]
        if spec.task == Task.DENOISE:
            corrupted = add_gaussian_noise(target_condition, rng, config.denoise_snr_db)
        else:
            corrupted, missing_mask = mask_contiguous(
                target_condition, rng, config.impute_fraction, config.impute_fill,
            )
        condition[target_row:target_row + 1] = corrupted
    elif spec.task in (Task.TRANSLATE, Task.CONTINUE):
        pass
    else:
        raise ValueError(f"Unknown task {spec.task}")

    conditions: list[ConditionSegment] = [
        {
            'waveform': condition[index],
            'modality': int(modality),
            'start_sample': 0,
        }
        for index, modality in enumerate(spec.condition_modalities)
    ]

    return {
        "conditions": conditions,
        "target_waveforms": target,
        "target_modality": torch.tensor(spec.target_modality, dtype=torch.long, device=waveforms.device),
        "target_start_sample": torch.tensor(target_start, dtype=torch.long, device=waveforms.device),
        "task_id": torch.tensor(int(spec.task), dtype=torch.long, device=waveforms.device),
        "missing_mask": missing_mask,
    }
