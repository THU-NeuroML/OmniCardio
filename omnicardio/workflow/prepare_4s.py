"""Save the original 4s window split without loading or copying waveforms."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from sklearn.model_selection import train_test_split


def prepare_4s(config: dict) -> None:
    data = config["data"]
    if data["format"] != "npy" or data["signal_length"] != 500:
        raise ValueError("The original 4s input must be NPY with signal_length=500.")
    if data["sampling_rate_hz"] != 125:
        raise ValueError("The original 4s input uses sampling_rate_hz=125.")

    waveforms = np.load(data["signal_path"], mmap_mode="r", allow_pickle=False)
    if waveforms.ndim != 3 or waveforms.shape[1:] != (3, 500):
        raise ValueError(f"Expected original waveforms [N,3,500], got {waveforms.shape}.")
    num_samples = len(waveforms)
    del waveforms

    split = config.get("split", {})
    validation_size = split.get("validation_size", 20_000)
    test_size = split.get("test_size", 20_000)
    seed = split.get("seed", 42)
    if any(type(size) is not int or size <= 0 for size in (validation_size, test_size)):
        raise ValueError("validation_size and test_size must be positive integers.")

    sample_ids = np.arange(num_samples, dtype=np.int64)
    train_ids, held_out_ids = train_test_split(
        sample_ids, test_size=validation_size + test_size, random_state=seed,
    )
    val_ids, test_ids = train_test_split(
        held_out_ids, test_size=test_size, random_state=seed,
    )

    output_path = Path(data["split_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as file:
        np.savez(file, train_indices=train_ids, val_indices=val_ids, test_indices=test_ids)
    print(
        f"Saved {output_path} | records={num_samples} | "
        f"train={len(train_ids)} | validation={len(val_ids)} | test={len(test_ids)} | seed={seed}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the fixed original 4s window split.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as file:
        prepare_4s(yaml.safe_load(file))
