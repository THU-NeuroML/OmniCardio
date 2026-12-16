# Author: Zheyu Wang
"""CardioCodec architecture and temporal compression."""

from __future__ import annotations
from dataclasses import dataclass
from math import prod, isfinite


@dataclass(frozen=True)
class CodecConfig:
    num_modalities: int = 3
    branch_channels: int = 48
    kernel_sizes: tuple[int, ...] = (1, 3, 5, 7, 9, 11)
    strides: tuple[int, ...] = (1, 5)

    code_dim: int = 8
    num_codebooks: int = 3
    codebook_size: int = 64
    rvq_decay: float = 0.95
    rvq_commitment_weight: float = 0.5
    rvq_kmeans_init: bool = True

    def __post_init__(self) -> None:
        if self.num_modalities != 3:
            raise NotImplementedError("Expected PPG, BP and ECG.")
        if not self.kernel_sizes or any(k <= 0 or k % 2 ==0 for k in self.kernel_sizes):
            raise ValueError("kernel_sizes must be non-empty positive odd integers.")
        if not self.strides or any(s not in (1,2,5) for s in self.strides):
            raise ValueError("Each codec stride must be 1, 2 or 5.")
        if min(self.branch_channels, self.code_dim, self.num_codebooks, self.codebook_size) <= 0:
            raise ValueError("Channel and codebook dimensions must be positive.")
        if self.channels % 16:
            raise ValueError("The temporal trunk requires channels divisible by 16.")
        if not isfinite(self.rvq_decay) or not 0<=self.rvq_decay<1:
            raise ValueError(f"rvq_decay={self.rvq_decay} must be finite and in [0,1).")
        if not isfinite(self.rvq_commitment_weight) or self.rvq_commitment_weight < 0:
            raise ValueError(f"rvq_commitment_weight={self.rvq_commitment_weight} must be finite and non-negative.")

    @property
    def channels(self) -> int:
        return self.branch_channels * len(self.kernel_sizes)

    @property
    def compression_factor(self) -> int:
        return prod(self.strides)

    def token_length(self, signal_length: int) -> int:
        if signal_length <= 0 or signal_length % self.compression_factor != 0:
            raise ValueError(
                f"signal_length={signal_length} must be divisible by "
                f"compression_factor={self.compression_factor}."
            )
        return signal_length // self.compression_factor

    def assert_baseline(self) -> None:
        """Validate the three 64-entry, eight-dimensional codebooks."""

        if (self.num_codebooks, self.codebook_size, self.code_dim) != (3, 64, 8):
            raise ValueError("Expected 3 codebooks of size 64 and dimension 8.")
