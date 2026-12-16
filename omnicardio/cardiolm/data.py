# Author: Zheyu Wang
"""CardioLM task sampling, batching and online tokenization."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import numpy as np

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, ConcatDataset, DistributedSampler, Subset

from omnicardio.cardiolm.tasks import (
    TaskConfig,
    TaskSpec,
    all_task_specs,
    build_task_example,
    continuation_task_specs,
    get_training_stage,
    sample_condition_num,
    sample_task_spec,
)
from omnicardio.cardiocodec.model import CardioCodec


class CardioLMDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        waveform_dataset: torch.utils.data.Dataset,
        task_config: TaskConfig,
        training: bool = True,
        seed: int = 42,
        specs: tuple[TaskSpec, ...] | None = None,
    ) -> None:
        self.waveform_dataset = waveform_dataset
        self.task_config = task_config
        self.training = training
        self.seed = seed
        self.epoch = 0
        self.specs = all_task_specs(1) if specs is None else tuple(specs)
        if not self.specs:
            raise ValueError("At least one task specification is required.")
        # Stable path IDs keep evaluation corruption identical across subsets.
        path_ids = {
            spec: index for index, spec in enumerate(all_task_specs() + continuation_task_specs())
        }
        self.path_ids = tuple(path_ids[spec] for spec in self.specs)

    def __len__(self) -> int:
        if self.training:
            return len(self.waveform_dataset)
        return len(self.waveform_dataset) * len(self.specs)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index: int | tuple[int, int] | tuple[int, int, int]) -> dict[str, object]:
        explicit_path = isinstance(index, tuple)
        prefix_samples = 0
        if explicit_path:
            record_index, path_index = index[:2]
            if len(index) == 3:
                prefix_samples = index[2]
        elif self.training:
            record_index = index
            path_index = 0
        else:
            record_index, path_index = divmod(index, len(self.specs))

        record = self.waveform_dataset[record_index]
        sample_id = int(record["sample_id"])
        epoch_seed = self.epoch + 1 if self.training else 0
        path_id = 0 if self.training and not explicit_path else self.path_ids[path_index]
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [self.seed, epoch_seed, sample_id, path_id]
            )
        )
        if self.training and not explicit_path:
            path_index = int(rng.integers(len(self.specs)))

        example = build_task_example(
            waveforms=record["waveforms"],
            spec=self.specs[path_index],
            config=self.task_config,
            rng=rng,
            prefix_samples=prefix_samples,
        )
        example['sample_id'] = record['sample_id']

        return example


class CurriculumBatchSampler(BatchSampler):
    """Ranks share condition count/task/cut; each rank samples its modality path."""

    def __init__(
        self,
        sampler: DistributedSampler,
        batch_size: int,
        curriculum: list[dict],
        seed: int,
        compression_factor: int = 1,
    ) -> None:
        super().__init__(sampler, batch_size, drop_last=False)
        self.curriculum = curriculum
        self.seed = seed
        self.compression_factor = compression_factor
        self.prefix_token_range = sampler.dataset.task_config.continuation_prefix_token_range
        self.path_indices = {spec: index for index, spec in enumerate(sampler.dataset.specs)}
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.stage = get_training_stage(epoch, self.curriculum)
        self.condition_probs = self.curriculum[self.stage - 1]["condition_probs"]
        self.continuation_prob = self.curriculum[self.stage - 1].get("continuation_prob", 0.0)
        self.sampler.set_epoch(epoch)

    def __iter__(self):
        group_rng = np.random.default_rng([self.seed, self.epoch, 0])
        path_rng = np.random.default_rng([self.seed, self.epoch, 1, self.sampler.rank])
        for record_indices in super().__iter__():
            condition_num = sample_condition_num(self.condition_probs, group_rng)
            continuation = self.continuation_prob > 0 and group_rng.random() < self.continuation_prob
            spec = sample_task_spec(condition_num, group_rng, path_rng, continuation=continuation)
            path_index = self.path_indices[spec]
            if continuation:
                first, last = self.prefix_token_range
                prefix_samples = int(group_rng.integers(first, last + 1)) * self.compression_factor
                yield [(record_index, path_index, prefix_samples) for record_index in record_indices]
            else:
                yield [(record_index, path_index) for record_index in record_indices]


def build_lm_validation_dataset(
    waveform_dataset: torch.utils.data.Dataset,
    task_config: TaskConfig,
    specs: tuple[TaskSpec, ...],
    seed: int,
    compression_factor: int,
    include_continuation: bool = False,
    continuation_condition_counts: Sequence[int] | None = None,
) -> torch.utils.data.Dataset:
    """Evaluate original tasks and one fixed continuation path at four cut points per record."""
    datasets = []
    if specs:
        datasets.append(CardioLMDataset(
            waveform_dataset, task_config, training=False, seed=seed, specs=specs,
        ))
    if include_continuation:
        paths = tuple(
            spec for spec in continuation_task_specs()
            if continuation_condition_counts is None
            or len(spec.condition_modalities) in continuation_condition_counts
        )
        continuation_dataset = CardioLMDataset(
            waveform_dataset, task_config, training=False, seed=seed, specs=paths,
        )
        path_indices = [
            int(np.random.default_rng([seed, int(sample_id), int(paths[0].task)]).integers(len(paths)))
            for sample_id in waveform_dataset.sample_ids
        ]
        # Group by cut so most batches have the same future length.
        indices = [
            (record_index, path_index, prefix_tokens * compression_factor)
            for prefix_tokens in (25, 50, 75, 100)
            for record_index, path_index in enumerate(path_indices)
        ]
        datasets.append(Subset(continuation_dataset, indices))
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def collate_lm_examples(examples: list[dict[str, object]]) -> dict[str, object]:
    scalar_keys = ['task_id', 'target_modality', 'sample_id', 'target_start_sample']
    batch = {
        key: torch.stack([example[key] for example in examples])
        for key in scalar_keys
    }

    batch['conditions'] = [example['conditions'] for example in examples]
    batch['target_waveforms'] = [example['target_waveforms'] for example in examples]
    batch['missing_masks'] = [example['missing_mask'] for example in examples]

    return batch


@torch.no_grad()
def encode_waveform_segments(
    segments: list[dict[str, object]],
    codec: CardioCodec,
    device: str | torch.device,
    num_codebooks: int | None = None,
) -> list[torch.Tensor]:
    """Encode segments in order, retaining the first K RVQ levels (default: all)."""
    groups: dict[int, list[int]] = {}
    for index, segment in enumerate(segments):
        length = segment["waveform"].shape[-1]
        groups.setdefault(length, []).append(index)

    encoded = {}
    for indices in groups.values():
        waveforms = torch.stack([segments[index]["waveform"] for index in indices]).to(device)
        modalities = torch.tensor(
            [segments[index]["modality"] for index in indices],
            dtype=torch.long, device=device,
        )

        codes = codec.encode(waveforms, modalities)["codes"][..., :num_codebooks]

        for row, index in enumerate(indices):
            encoded[index] = codes[row]

    return [encoded[index] for index in range(len(segments))]


@torch.no_grad()
def prepare_lm_batch(
    batch: dict[str, object],
    codec: CardioCodec,
    device: str | torch.device,
    num_codebooks: int | None = None,
) -> dict[str, object]:
    """
    Use the first K RVQ levels for both conditions and training targets.
    Keep target_lengths as a Python list to avoid a GPU-to-CPU round trip.
    """

    condition_segments = [segment for conditions in batch['conditions'] for segment in conditions]
    num_conditions = len(condition_segments)

    target_segments = [
        {
            'waveform': waveform,
            'modality': int(modality),
            'start_sample': int(start_sample),
        }
        for waveform, modality, start_sample in zip(
            batch['target_waveforms'],
            batch['target_modality'],
            batch['target_start_sample'],
        )
    ]
    segments = condition_segments + target_segments

    encoded = encode_waveform_segments(segments, codec, device, num_codebooks)

    conditions = []
    offset = 0
    for sample_conditions in batch['conditions']:
        sample_codes = []
        for segment in sample_conditions:
            sample_codes.append({
                'codes': encoded[offset],
                'modality': segment['modality'],
                'start_sample': segment['start_sample'],
            })
            offset += 1
        conditions.append(sample_codes)

    target_list = [encoded[num_conditions + i] for i in range(len(target_segments))]
    target_lens = [codes.shape[0] for codes in target_list]
    reference_lens = [
        codec.config.token_length(int(segment["start_sample"]) + segment["waveform"].shape[-1])
        for segment in target_segments
    ]
    target_lens_tensor = torch.tensor(target_lens, dtype=torch.long, device=device)
    target_codes = pad_sequence(target_list, batch_first=True, padding_value=0)
    positions = torch.arange(target_codes.shape[1], device=device) # [0, 1, 2, ..., T-1]
    loss_mask = positions[None, :] < target_lens_tensor[:, None] # [B, T]

    return {
        "conditions": conditions,
        "target_codes": target_codes,
        "target_lengths": target_lens,
        "reference_token_lengths": reference_lens,
        "target_modality": batch["target_modality"].to(device),
        "target_start_sample": batch["target_start_sample"].to(device),
        "task_id": batch["task_id"].to(device),
        "loss_mask": loss_mask,
        "sample_id": batch["sample_id"],
        "missing_masks": batch["missing_masks"],
    }
