# Author: Zheyu Wang
"""Memory-mapped 4 s arrays and sharded 10 s recordings."""

from __future__ import annotations
import numpy as np
import torch

from bisect import bisect_right
from pathlib import Path

from omnicardio.contracts import Modality, normalize_bp


class CodecDataset(torch.utils.data.Dataset):
    def __init__(self, waveforms: torch.Tensor, sample_ids: torch.Tensor) -> None:
        if waveforms.ndim != 3:
            raise ValueError(f"Waveforms must be [B, num_modalities, L], got {waveforms.shape}")
        if sample_ids.shape != (waveforms.shape[0],):
            raise ValueError(f"sample_ids must be [B,], expect {waveforms.shape[0]}, got {sample_ids.shape}")

        self.waveforms = waveforms.float()
        self.sample_ids = sample_ids.long()

    def __len__(self) -> int:
        return self.waveforms.shape[0] * self.waveforms.shape[1]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample_position, modality = divmod(index, self.waveforms.shape[1])
        return {
            "waveform": self.waveforms[sample_position, modality],
            "modality_id": torch.tensor(modality, dtype=torch.long),
            "sample_id": self.sample_ids[sample_position]
        }


PART_NAMES = ("part1", "part2", "part3", "part4")
MODALITY_FILES = (
    (Modality.PPG, "seg_ppg_with_resp.npy"),
    (Modality.BP, "seg_bp.npy"),
    (Modality.ECG, "seg_ecg_with_resp.npy"),
)


def load_split_ids(split_path: str | Path, split_key: str) -> np.ndarray:
    with np.load(split_path, allow_pickle=False) as payload:
        return payload[split_key].copy()


def sample_validation_ids(ids: np.ndarray, count: int, seed: int, epoch: int) -> np.ndarray:
    """Sample record IDs without replacement; epoch is one-based and resume-stable."""
    if not 0 < count <= len(ids):
        raise ValueError("Validation sample count must be between 1 and the pool size.")
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    return np.sort(rng.choice(ids, size=count, replace=False))


class ShardedWaveformDataset(torch.utils.data.Dataset):
    """Read one modality per item across four aligned waveform shards."""

    def __init__(
        self,
        parts_path: str | Path,
        sample_ids: np.ndarray,
        signal_length: int = 1250,
    ) -> None:
        self.parts_path = Path(parts_path)
        self.signal_length = signal_length
        self.num_modalities = len(MODALITY_FILES)

        if signal_length <= 0:
            raise ValueError(f"Unexpected signal_length={signal_length}")

        self.offsets = [0]
        for part in PART_NAMES:
            expected_shape = None
            for _, suffix in MODALITY_FILES:
                path = self.parts_path / f"{part}_{suffix}"
                array = np.load(path, mmap_mode='r', allow_pickle=False)

                if array.ndim != 2 or array.shape[1] < self.signal_length:
                    raise ValueError(f"{path}: expected [N,L] with L >= {self.signal_length}, got {array.shape}")
                if expected_shape is not None and array.shape != expected_shape:
                    raise ValueError(f"{part}: array.shape={array.shape}, expected shape = {expected_shape}")
                expected_shape = array.shape
                del array

            self.offsets.append(self.offsets[-1] + expected_shape[0])

        ids = np.asarray(sample_ids)

        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("sample_ids must be a 1D int array")
        if np.any(ids < 0) or np.any(ids >= self.offsets[-1]):
            raise ValueError("sample_ids out of range.")
        self.sample_ids = ids.astype(np.int64, copy=True)
        self._arrays = {}

    def __len__(self) -> int:
        return len(self.sample_ids) * self.num_modalities

    def _locate(self, sample_id: int) -> tuple[int, int]:
        """Map a global record index to a shard and local index."""
        part_idx = bisect_right(self.offsets, sample_id) - 1
        local_idx = sample_id - self.offsets[part_idx]
        return part_idx, local_idx

    def _read_waveform(self, sample_id: int, modality_position: int) -> np.ndarray:
        part_index, local_index = self._locate(sample_id=sample_id)
        key = (part_index, modality_position)
        modality, suffix = MODALITY_FILES[modality_position]
        if key not in self._arrays:
            path = self.parts_path / f"{PART_NAMES[part_index]}_{suffix}"
            self._arrays[key] = np.load(path, mmap_mode='r', allow_pickle=False)

        waveform = np.array(self._arrays[key][local_index, :self.signal_length], dtype=np.float32, copy=True)
        if modality == Modality.BP:
            waveform = normalize_bp(waveform)

        return waveform

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample_position, modality_position = divmod(index, self.num_modalities)
        sample_id = self.sample_ids[sample_position]
        waveform = self._read_waveform(sample_id=sample_id, modality_position=modality_position)
        modality, _ = MODALITY_FILES[modality_position]
        return {
            "waveform": torch.from_numpy(waveform),
            "modality_id": torch.tensor(int(modality), dtype=torch.long),
            "sample_id": torch.tensor(sample_id, dtype=torch.long)
        }

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_arrays"] = {}
        return state


class MultimodalDataset(ShardedWaveformDataset):
    """Read all three modalities in PPG, BP, ECG order."""

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        waveforms = np.stack([
            self._read_waveform(sample_id, modality_pos)
            for modality_pos in range(self.num_modalities)
        ], axis=0)

        result = {
            'waveforms': torch.from_numpy(waveforms),
            'sample_id': torch.tensor(sample_id, dtype=torch.long),
        }

        return result


class ArrayWaveformDataset(torch.utils.data.Dataset):
    """Read one modality at a time from a memory-mapped [N,3,L] NPY file."""

    def __init__(
        self,
        signal_path: str | Path,
        sample_ids: np.ndarray,
        signal_length: int = 500,
    ) -> None:
        self.signal_path = Path(signal_path)
        self.signal_length = signal_length
        self.num_modalities = len(Modality)

        array = np.load(self.signal_path, mmap_mode="r", allow_pickle=False)
        if array.ndim != 3 or array.shape[1:] != (self.num_modalities, signal_length):
            raise ValueError(f"Expected [N,{self.num_modalities},{signal_length}], got {array.shape}")
        num_records = len(array)
        del array

        ids = np.asarray(sample_ids)
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("sample_ids must be a 1D integer array")
        if np.any(ids < 0) or np.any(ids >= num_records):
            raise ValueError("sample_ids out of range")
        self.sample_ids = ids.astype(np.int64, copy=True)
        self._array = None

    def __len__(self) -> int:
        return len(self.sample_ids) * self.num_modalities

    def _read_waveform(self, sample_id: int, modality: int) -> np.ndarray:
        if self._array is None:
            self._array = np.load(self.signal_path, mmap_mode="r", allow_pickle=False)
        waveform = np.array(self._array[sample_id, modality], dtype=np.float32, copy=True)
        if modality == Modality.BP:
            waveform = normalize_bp(waveform)
        return waveform

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample_position, modality = divmod(index, self.num_modalities)
        sample_id = self.sample_ids[sample_position]
        return {
            "waveform": torch.from_numpy(self._read_waveform(sample_id, modality)),
            "modality_id": torch.tensor(modality, dtype=torch.long),
            "sample_id": torch.tensor(sample_id, dtype=torch.long),
        }

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_array"] = None
        return state


class ArrayMultimodalDataset(ArrayWaveformDataset):
    """Read all three modalities for a record, preserving its original row ID."""

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample_id = self.sample_ids[index]
        waveforms = np.stack([
            self._read_waveform(sample_id, modality)
            for modality in range(self.num_modalities)
        ])
        return {
            "waveforms": torch.from_numpy(waveforms),
            "sample_id": torch.tensor(sample_id, dtype=torch.long),
        }


def build_codec_dataset(data_config: dict, sample_ids: np.ndarray) -> torch.utils.data.Dataset:
    """Select a storage format while keeping the codec sample interface unchanged."""
    data_format = data_config.get("format", "sharded")
    if data_format == "npy":
        return ArrayWaveformDataset(data_config["signal_path"], sample_ids, data_config["signal_length"])
    if data_format == "sharded":
        return ShardedWaveformDataset(data_config["parts_path"], sample_ids, data_config["signal_length"])
    raise ValueError(f"Unknown data format: {data_format}")


def build_multimodal_dataset(data_config: dict, sample_ids: np.ndarray) -> torch.utils.data.Dataset:
    """Select a storage format for LM examples and offline encoding."""
    data_format = data_config.get("format", "sharded")
    if data_format == "npy":
        return ArrayMultimodalDataset(data_config["signal_path"], sample_ids, data_config["signal_length"])
    if data_format == "sharded":
        return MultimodalDataset(data_config["parts_path"], sample_ids, data_config["signal_length"])
    raise ValueError(f"Unknown data format: {data_format}")
