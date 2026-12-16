# Author: Zheyu Wang
"""Condition slots, temporal positions and prefix attention masks."""

from __future__ import annotations
import torch


def build_conditions(
    condition_codes: torch.Tensor,
    condition_modalities: torch.Tensor,
    num_modalities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Place codes [B,C,T,Q] into fixed modality slots and return their visibility mask."""

    batch_size, _, token_length, num_codebooks = condition_codes.shape
    full_codes = condition_codes.new_zeros(
        batch_size, num_modalities, token_length, num_codebooks
    )
    visible = torch.zeros(
        batch_size, num_modalities, token_length,
        dtype=torch.bool, device=condition_codes.device
    )

    rows = torch.arange(batch_size, device=condition_codes.device)[:, None]
    full_codes[rows, condition_modalities] = condition_codes
    visible[rows, condition_modalities] = True

    return full_codes, visible


def build_global_mask(
    condition_length: int,
    target_length: int,
    device: str | torch.device,
) -> torch.Tensor:
    """Allow bidirectional attention within the prefix and causal attention thereafter."""

    if target_length <= 0:
        raise ValueError(f"Unexpected target_length={target_length}")

    total_length = condition_length + 1 + target_length
    allowed = torch.ones(total_length, total_length, dtype=torch.bool, device=device).tril()
    allowed[:condition_length, :condition_length] = True

    return allowed


def build_condition_layout(
    conditions: list[list[dict[str, object]]],
    reference_token_lengths: list[int],
    compression_factor: int,
    num_codebooks: int,
    num_modalities: int,
    device: str | torch.device,
):
    """Build a padded condition prefix, retaining every modality's open/close tokens.

    codes: [B,L,Q]; special/modality/position IDs and masks: [B,L].
    lengths: [B], before padding and excluding task/target BOS tokens.
    Metadata is built on CPU; content codes stay on their original device.
    """
    if not conditions or any(not parts for parts in conditions):
        raise ValueError("conditions must be a non-empty list of non-empty lists.")

    lengths = [
        2 * num_modalities + sum(segment["codes"].shape[0] for segment in parts)
        for parts in conditions
    ]
    batch_size, max_len = len(conditions), max(lengths)
    device = conditions[0][0]["codes"].device
    special_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    modality_ids = torch.zeros_like(special_ids)
    position_ids = torch.zeros(batch_size, max_len, dtype=torch.float32)
    is_content = torch.zeros(batch_size, max_len, dtype=torch.bool)
    code_chunks = []

    for batch_idx, parts in enumerate(conditions):
        cursor = 0
        for modality in range(num_modalities):
            modal_parts = [segment for segment in parts if segment["modality"] == modality]
            modality_start = cursor
            special_ids[batch_idx, cursor] = 2 * modality
            cursor += 1

            for segment in modal_parts:
                token_len = segment["codes"].shape[0]
                end = cursor + token_len
                time_offset = segment["start_sample"] / compression_factor
                code_chunks.append(segment["codes"])
                is_content[batch_idx, cursor:end] = True
                position_ids[batch_idx, cursor:end] = (
                    torch.arange(1, token_len + 1, dtype=torch.float32) + time_offset
                )
                cursor = end

            close_time = (
                max(segment["start_sample"] / compression_factor + segment["codes"].shape[0]
                    for segment in modal_parts)
                if modal_parts else reference_token_lengths[batch_idx]
            )
            special_ids[batch_idx, cursor] = 2 * modality + 1
            position_ids[batch_idx, cursor] = close_time + 1
            cursor += 1
            modality_ids[batch_idx, modality_start:cursor] = modality + 1

    lengths_tensor = torch.tensor(lengths, dtype=torch.long)
    key_padding = torch.arange(max_len)[None, :] >= lengths_tensor[:, None]
    # CPU nonzero avoids a dynamic CUDA boolean-indexing operation.
    destinations = is_content.flatten().nonzero().flatten().to(device, non_blocking=True)
    codes = torch.zeros(batch_size, max_len, num_codebooks, dtype=torch.long, device=device)
    codes.view(-1, num_codebooks).index_copy_(0, destinations, torch.cat(code_chunks, dim=0).long())

    metadata = {
        "special_ids": special_ids,
        "modality_ids": modality_ids,
        "position_ids": position_ids,
        "is_content": is_content,
        "key_padding": key_padding,
        "lengths": lengths_tensor,
    }
    return {
        "codes": codes,
        **{name: value.to(device, non_blocking=True) for name, value in metadata.items()},
        "max_length": max_len,
    }


def add_key_padding(
    allowed: torch.Tensor,
    key_padding: torch.Tensor,
) -> torch.Tensor:
    """[N,N] + [B,N] -> [B,N,N]"""
    key_valid = ~key_padding
    return (
        allowed[None,None,:,:]
        & key_valid[:,None,None,:]
    )
