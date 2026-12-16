from __future__ import annotations

from pathlib import Path

import torch

from omnicardio.cardiolm.config import LMConfig
from omnicardio.cardiolm.model import CardioLM
from omnicardio.cardiocodec.model import CardioCodec
from omnicardio.cardiolm.data import encode_waveform_segments
from omnicardio.cardiolm.sequence import build_condition_layout


def load_frozen_lm(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> CardioLM:
    """Load a CardioLM checkpoint for inference."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True,)

    config = LMConfig(**checkpoint["lm_config"])
    model = CardioLM(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    model.to(device)
    model.eval()
    model.requires_grad_(False)

    return model


@torch.no_grad()
def prepare_condition_layout(
    conditions: list[list[dict[str, object]]],
    codec: CardioCodec,
    reference_token_lengths: list[int],
    device: str | torch.device,
    num_codebooks: int | None = None,
) -> dict[str, object]:
    """Build a condition layout using the first K RVQ levels (default: all)."""
    if num_codebooks is None:
        num_codebooks = codec.config.num_codebooks
    segments = [
        segment
        for sample_conditions in conditions
        for segment in sample_conditions
    ]
    encoded = encode_waveform_segments(segments, codec, device, num_codebooks)

    encoded_conditions = []
    offset = 0

    for sample_conditions in conditions:
        sample_segments = []
        for segment in sample_conditions:
            sample_segments.append({
                "codes": encoded[offset],
                "modality": segment["modality"],
                "start_sample": segment["start_sample"],
            })
            offset += 1

        encoded_conditions.append(sample_segments)

    return build_condition_layout(
        conditions=encoded_conditions,
        reference_token_lengths=reference_token_lengths,
        compression_factor=codec.config.compression_factor,
        num_codebooks=num_codebooks,
        num_modalities=codec.config.num_modalities,
        device=device,
    )


@torch.no_grad()
def generate_waveforms(
    model: CardioLM,
    codec: CardioCodec,
    condition_layout: dict[str, object],
    target_modalities: torch.Tensor,
    task_ids: torch.Tensor,
    target_start_sample: torch.Tensor,
    prediction_length: int,
    sample: bool = False,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Generate RVQ codes and decode them into waveforms."""
    codes = model.generate(
        condition_layout=condition_layout,
        target_modalities=target_modalities,
        task_ids=task_ids,
        target_start_sample=target_start_sample,
        prediction_length=prediction_length,
        compression_factor=codec.config.compression_factor,
        sample=sample,
        temperature=temperature,
    )

    waveforms = codec.decode_codes(codes, target_modalities)

    return {
        "codes": codes,          # [B, T, Q]
        "waveforms": waveforms,  # [B, L]
    }