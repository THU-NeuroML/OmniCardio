import argparse
from dataclasses import asdict
import logging
from pathlib import Path

import numpy as np
import torch
import yaml

from torch.utils.data import DataLoader

from omnicardio.cardiocodec.data import (
    build_multimodal_dataset,
    load_split_ids,
)
from omnicardio.cardiocodec.inference import (
    load_frozen_codec,
    offline_encode,
)
from omnicardio.contracts import BP_MEAN, BP_SCALE

def offline_tokenization(
    data_config,
    ckpt_path,
    batch_size=4,
    device="cuda",
    split_key="val_indices",
    max_samples=None,
    *,
    output_path=None,
    num_workers=0,
    log_every_batches=100,
):
    """Preview tokens, or save one CPU PT with clean codes and original row IDs."""
    split_names = ("train_indices", "val_indices", "test_indices") if split_key == "all" else (split_key,)
    splits = {key: load_split_ids(data_config['split_path'], key) for key in split_names}
    sample_ids = np.sort(np.concatenate(list(splits.values()))) if split_key == "all" else splits[split_key]
    if max_samples is not None:
        if type(max_samples) is not int or max_samples <=0:
            raise ValueError("max_samples must be a positive integer or None.")
    sample_ids = sample_ids[:max_samples]
    if len(sample_ids) == 0:
        raise ValueError(f"No samples selected from {split_key}")

    dataset = build_multimodal_dataset(data_config, sample_ids)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )

    if output_path is not None:
        output_path = Path(output_path)
        if output_path.exists():
            raise FileExistsError(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    codec = load_frozen_codec(ckpt_path, device=device)
    if output_path is not None:
        shape = (len(dataset), codec.config.num_modalities,
                 codec.config.token_length(data_config['signal_length']), codec.config.num_codebooks)
        dtype = torch.uint8 if codec.config.codebook_size <= 256 else torch.int32
        saved_codes = torch.empty(shape, dtype=dtype, device="cpu")

    offset = 0
    for batch_idx, batch in enumerate(dataloader):
        waves = batch['waveforms'].to(device)
        codes = offline_encode(codec=codec, waveforms=waves)
        end = offset + len(batch['sample_id'])
        if output_path is None:
            print(
                f"batch={batch_idx} | "
                f"sample_ids={batch['sample_id'].tolist()} | "
                f"waveforms={tuple(waves.shape)} | codes={tuple(codes.shape)}"
            )
        else:
            saved_codes[offset:end].copy_(codes.cpu())
            if (batch_idx + 1) % log_every_batches == 0 or end == len(dataset):
                logging.info("records=%d/%d | codes=%s", end, len(dataset), tuple(codes.shape))
        offset = end

    if output_path is not None:
        result = {
            "codes": saved_codes, "sample_ids": torch.from_numpy(sample_ids),
            "splits": {key: torch.from_numpy(value) for key, value in splits.items()},
            "codec_checkpoint": str(ckpt_path), "codec_config": asdict(codec.config),
            "normalization": {"BP": {"mean": BP_MEAN, "scale": BP_SCALE}},
            "data": data_config, "split_key": split_key, "max_samples": max_samples,
            "content": "clean_waveforms_all_rvq_levels",
            "precision": {"dtype": "float32", "cudnn_tf32": False, "matmul_tf32": False},
        }
        temporary = output_path.with_name(output_path.name + ".tmp")
        torch.save(result, temporary)
        temporary.replace(output_path)
        logging.info("Saved %s | codes=%s", output_path, tuple(saved_codes.shape))

def main():
    parser = argparse.ArgumentParser(
        description="Preview or export clean waveform tokens"
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    inference = config["inference"]
    output_path = config.get("output", {}).get("path")
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s | %(message)s", force=True,
            handlers=[logging.StreamHandler(), logging.FileHandler(Path(output_path).parent / "tokenize.log", encoding="utf-8")],
        )
    offline_tokenization(
        data_config=config["data"],
        ckpt_path=config["codec_checkpoint"],
        batch_size=inference["batch_size"], device=inference["device"],
        split_key=inference["split_key"], max_samples=inference["max_samples"],
        output_path=output_path, num_workers=inference.get("num_workers", 0),
        log_every_batches=inference.get("log_every_batches", 100),
    )


if __name__ == "__main__":
    main()
