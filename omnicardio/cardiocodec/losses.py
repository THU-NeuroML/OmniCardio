# Author: Zheyu Wang
"""Waveform, first-difference and residual quantizer losses."""

from __future__ import annotations
import torch
import torch.nn.functional as F


def codec_losses(
    output: dict[str, torch.Tensor],
    target: torch.Tensor,
    diff_weight: float = 0.5
) -> dict[str, torch.Tensor]:
    recon = output["decoder_out"]
    if recon.shape !=  target.shape:
        raise ValueError(f"target shape {target.shape} != recon shape {recon.shape}")

    reconstruction_loss = F.l1_loss(recon,target)
    first_difference_loss = F.l1_loss(
        recon[:, 1:] - recon[:, :-1],
        target[:, 1:] - target[:, :-1]
    )
    rvq_loss = output["rvq_aux_loss"]

    total = reconstruction_loss + diff_weight * first_difference_loss + rvq_loss
    return {
        "total": total,
        "reconstruction": reconstruction_loss,
        "first_difference": first_difference_loss,
        "rvq": rvq_loss
    }
