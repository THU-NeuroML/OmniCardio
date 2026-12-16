# Author: Zheyu Wang
"""Frozen codec loading and token extraction."""

from __future__ import annotations
from pathlib import Path

import torch

from omnicardio.cardiocodec.config import CodecConfig
from omnicardio.cardiocodec.model import CardioCodec
from omnicardio.contracts import BP_MEAN, BP_SCALE


def load_frozen_codec(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> CardioCodec:
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    bp_norm = {"BP": {"mean": BP_MEAN, "scale": BP_SCALE}}
    if ckpt['normalization'] != bp_norm:
        raise ValueError(f"Checkpoint BP Norm and current norm do not match.")

    config = CodecConfig(**ckpt['codec_config'])
    codec = CardioCodec(config)
    codec.load_state_dict(ckpt['model_state_dict'], strict=True)

    codec.to(device)
    codec.eval()
    codec.requires_grad_(False)

    return codec


@torch.inference_mode()
def offline_encode(codec, waveforms):
    """[B, Modal, L] -> [B, Modal, T, Q]"""
    if (
        waveforms.ndim != 3
        or waveforms.shape[1] != codec.config.num_modalities
    ):
        raise ValueError(
            f"Expected [B,{codec.config.num_modalities},L], "
            f"got {tuple(waveforms.shape)}"
        )

    B, M, L = waveforms.shape
    all_wave = waveforms.reshape(B * M, L)
    modality_id = torch.arange(M, device=waveforms.device).repeat(B)

    all_codes = codec.encode(all_wave, modality_id)['codes']

    T, Q = all_codes.shape[1:]

    return all_codes.reshape(B, M, T, Q)
