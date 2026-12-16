# Author: Zheyu Wang
"""Masked token cross entropy."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_lm_loss(
    logits: torch.Tensor,
    target_codes: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """
    compute mean cross entropy loss for CardioLM

    logits: [B,T,Q,V]
    target_codes: [B,T,Q]
    loss_mask: [B,T], True for valid target positions
    """
    valid_logits = logits[loss_mask] # [B,T,Q,V] -- loss_mask --> [N,Q,V]
    valid_targets = target_codes[loss_mask] # [N,Q]

    vocabulary_size = logits.shape[-1] # [V,] (codebook_size)
    loss = F.cross_entropy(
        valid_logits.reshape(-1, vocabulary_size), # [N*Q,V]
        valid_targets.reshape(-1), # [N*Q,]
    )

    return loss
