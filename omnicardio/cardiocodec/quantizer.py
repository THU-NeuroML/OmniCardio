# Author: Zheyu Wang
"""Residual vector quantization and decoding from partial codebooks."""

from __future__ import annotations
from typing import TypedDict

import torch
from torch import nn
from vector_quantize_pytorch import ResidualVQ


class QuantizedOutput(TypedDict):
    quantized: torch.Tensor # [B,T,D], features after quantization
    codes: torch.Tensor # [B,T,Q] integer index for codebook 1-Q
    aux_loss: torch.Tensor # scalar tensor, shape: []


class CodecQuantizer(nn.Module):
    def __init__(
        self,
        code_dim: int,
        num_codebooks: int,
        codebook_size: int,
        decay: float,
        commitment_weight: float,
        kmeans_init: bool,
    ) -> None:
        super().__init__()
        self.code_dim = int(code_dim)
        self.num_codebooks = int(num_codebooks)
        self.codebook_size = int(codebook_size)
        self.decay = float(decay)
        self.commitment_weight = float(commitment_weight)
        self.kmeans_init = bool(kmeans_init)

        self.rvq = ResidualVQ(
            dim=self.code_dim,
            num_quantizers=self.num_codebooks,
            codebook_size=self.codebook_size,
            decay=self.decay,
            commitment_weight=self.commitment_weight,
            kmeans_init=self.kmeans_init
        )

    def forward(self, vectors:torch.Tensor) -> QuantizedOutput:
        if vectors.ndim != 3 or vectors.shape[-1] != self.code_dim:
            raise ValueError(f"Expected [B,T,{self.code_dim}] in Quantization Layer, got {vectors.shape}")

        quantized, codes, aux_loss = self.rvq(vectors)
        expected_codes = (*vectors.shape[:2], self.num_codebooks) # [B,T,num_codebooks]

        if quantized.shape != vectors.shape or tuple(codes.shape) != expected_codes:
            raise RuntimeError(
                f"Unexpected RVQ output: quantized={tuple(quantized.shape)}, "
                f"codes={tuple(codes.shape)}"
            )

        if torch.is_tensor(aux_loss):
            aux_loss = aux_loss.mean()
        else:
            aux_loss = vectors.new_tensor(float(aux_loss))

        return {
            "quantized": quantized,
            "codes": codes.long(),
            "aux_loss": aux_loss,
        }

    def codes_to_vectors(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode the first K RVQ levels: [B,T,K] -> [B,T,D], 1 <= K <= Q."""
        if codes.ndim != 3 or not 1 <= codes.shape[-1] <= self.num_codebooks:
            raise ValueError(
                f"Expected codes [B,T,K] with 1 <= K <= {self.num_codebooks}, "
                f"got {tuple(codes.shape)}"
            )

        if torch.any(codes < 0) or torch.any(codes >= self.codebook_size):
            raise ValueError("RVQ code index is outside the codebook.")

        codes = codes.long()
        num_levels = codes.shape[-1]
        if num_levels == self.num_codebooks:
            return self.rvq.get_output_from_indices(codes)

        level_vectors = [
            self.rvq.layers[q].get_codes_from_indices(codes[..., q])
            for q in range(num_levels)
        ]
        return torch.stack(level_vectors, dim=0).sum(dim=0)
