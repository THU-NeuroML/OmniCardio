"""Waveform-domain Mean50 for the native q0 Lead II completion model."""

from __future__ import annotations

import operator
from collections.abc import Sequence

import numpy as np
import torch

from omnicardio.cardiocodec.model import CardioCodec
from omnicardio.contracts import Modality

from .lead_ii_q0 import (
    CONDITION_INDEX, LEADS, SIGNAL_LENGTH, TARGET_INDICES, TOKEN_LENGTH, LeadIIQ0CardioLM,
)

N_DRAWS = 50
N_TARGETS = len(TARGET_INDICES)


def _uniforms(window_ids: Sequence[int], seed: int, device: torch.device) -> torch.Tensor:
    """Give each test window its own reproducible stream, indexed by draw/time/lead."""
    arrays = []
    for window_id in window_ids:
        rng = np.random.Generator(np.random.PCG64([operator.index(seed), operator.index(window_id)]))
        arrays.append(rng.random((N_DRAWS, TOKEN_LENGTH, N_TARGETS), dtype=np.float32))
    return torch.from_numpy(np.stack(arrays)).to(device)


def _categorical(logits: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    # Full categorical at T=1. Using the CDF total also handles FP rounding at its end.
    cdf = torch.softmax(logits, dim=-1).cumsum(dim=-1, dtype=torch.float64)
    threshold = uniform.unsqueeze(-1) * cdf[..., -1:]
    return torch.searchsorted(cdf, threshold, right=True).squeeze(-1)


def _sample_codes(model, first_logits, prefix_cache, uniforms):
    batch, draws = uniforms.shape[:2]
    prefix_length = prefix_cache[0][0].shape[2]
    total_length = prefix_length + TOKEN_LENGTH - 1
    trajectories = batch * draws
    uniforms = uniforms.reshape(trajectories, TOKEN_LENGTH, N_TARGETS)
    codes = torch.empty((trajectories, TOKEN_LENGTH, N_TARGETS, 1),
                        dtype=torch.long, device=uniforms.device)
    cache = model.global_transformer.allocate_kv_cache(uniforms, total_length)
    # Each sampled history needs its own writable tail. The observed ECG prefix
    # was encoded once per window and is identical across all of its trajectories.
    for source, destination in zip(prefix_cache, cache):
        for prefix_values, values in zip(source, destination):
            expanded = values.unflatten(0, (batch, draws))
            expanded[:, :, :, :prefix_length].copy_(prefix_values.unsqueeze(1))

    logits = first_logits.expand(batch, draws, -1, -1).reshape(trajectories, N_TARGETS, -1)
    for step in range(TOKEN_LENGTH):
        if step:
            offset = prefix_length + step - 1
            position = slice(offset, offset + 1)
            hidden = model.global_transformer(
                model._embed_history(codes[:, step - 1:step]),
                model._allowed[None, None, position, :offset + 1].expand(trajectories, -1, -1, -1),
                model._positions[position].expand(trajectories, -1),
                model._modalities[position].expand(trajectories, -1),
                kv_cache=cache, cache_start=offset,
            )
            logits = model._readout(hidden[:, 0]).squeeze(-2)
        codes[:, step, :, 0] = _categorical(logits, uniforms[:, step])
    return codes


@torch.inference_mode()
def generate_mean50_waveforms(
    model: LeadIIQ0CardioLM,
    codec: CardioCodec,
    lead_ii: torch.Tensor,
    window_ids: Sequence[int],
    *,
    seed: int = 42,
    draw_batch_size: int = 10,
) -> torch.Tensor:
    """Average 50 independently decoded ECGs, then reinsert the measured Lead II.

    Only the input Lead II is encoded. Each window's fixed, unique test index
    selects its random stream independent of shard allocation and draw batch size.
    Inputs and output are FP32 on the original waveform scale, shaped [B,1250]
    and [B,12,1250]. No post-sampling rescaling or temporal alignment is applied.
    """
    if lead_ii.ndim != 2 or lead_ii.shape[1] != SIGNAL_LENGTH or not len(lead_ii):
        raise ValueError(f"Expected non-empty Lead II waveforms [B,{SIGNAL_LENGTH}].")
    if lead_ii.dtype != torch.float32 or not torch.isfinite(lead_ii).all():
        raise ValueError("Expected finite FP32 Lead II waveforms.")
    if len(window_ids) != len(lead_ii) or not 1 <= draw_batch_size <= N_DRAWS:
        raise ValueError("Provide one window ID per input and a draw batch size in [1,50].")
    if model.training or codec.training or any(
        p.dtype != torch.float32 for module in (model, codec) for p in module.parameters()
    ):
        raise ValueError("Mean50 requires the LM and codec in FP32 eval mode.")
    model.config.assert_codec_compatible(codec.config)
    if codec.config.num_codebooks != 3 or tuple(codec.config.strides) != (2, 5):
        raise ValueError("Mean50 requires the 10-second three-level codec.")

    batch = len(lead_ii)
    device = lead_ii.device
    ecg = torch.full((batch,), int(Modality.ECG), dtype=torch.long, device=device)
    uniforms = _uniforms(window_ids, seed, device)
    total = torch.zeros((batch, N_TARGETS, SIGNAL_LENGTH), dtype=torch.float64, device=device)
    precision = torch.get_float32_matmul_precision()
    try:
        if device.type == "cuda":
            torch.set_float32_matmul_precision("highest")
        with torch.autocast(device_type=device.type, enabled=False):
            observed = codec.encode(lead_ii, ecg)["codes"]
            if observed.shape != (batch, TOKEN_LENGTH, 3):
                raise ValueError("Unexpected Lead II codec token layout.")
            prefix = model._prefix(observed[..., :1])
            inputs = model._global_inputs(prefix, prefix[:, :0])
            prefix_cache = model.global_transformer.allocate_kv_cache(prefix, prefix.shape[1])
            hidden = model.global_transformer(
                inputs["tokens"], inputs["allowed"], inputs["position_ids"], inputs["modality_ids"],
                kv_cache=prefix_cache,
            )
            first_logits = model._readout(hidden[:, -1]).squeeze(-2).unsqueeze(1)
            for start in range(0, N_DRAWS, draw_batch_size):
                chunk = uniforms[:, start:start + draw_batch_size]
                codes = _sample_codes(model, first_logits, prefix_cache, chunk)
                leadwise = codes.transpose(1, 2).reshape(-1, TOKEN_LENGTH, 1)
                # Bound codec activation memory independently from LM trajectory batching.
                decoded = []
                for code_batch in leadwise.split(64):
                    decoded.append(codec.decode_codes(code_batch, ecg[:1].expand(len(code_batch))))
                waves = torch.cat(decoded).reshape(batch, chunk.shape[1], N_TARGETS, SIGNAL_LENGTH)
                total.add_(waves.sum(dim=1, dtype=torch.float64))
    finally:
        if device.type == "cuda":
            torch.set_float32_matmul_precision(precision)

    if not torch.isfinite(total).all():
        raise ValueError("Nonfinite Mean50 decoded waveform.")
    output = lead_ii.new_empty((batch, len(LEADS), SIGNAL_LENGTH))
    output[:, TARGET_INDICES] = (total / N_DRAWS).float()
    output[:, CONDITION_INDEX] = lead_ii
    return output
