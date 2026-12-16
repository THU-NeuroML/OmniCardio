# Author: Zheyu Wang
"""CardioLM architecture and codec compatibility."""

from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from omnicardio.cardiocodec.config import CodecConfig


@dataclass(frozen=True)
class LMConfig:
    num_modalities: int = 3
    num_tasks: int = 3
    num_codebooks: int = 3  # Use the first K levels of the codec's RVQ codes.
    codebook_size: int = 64

    d_model: int = 512
    nhead: int = 8
    global_layers: int = 6
    local_layers: int = 1
    mlp_ratio: float = 4.0
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.num_modalities != 3 or self.num_tasks not in (3, 4):
            raise NotImplementedError("Supported: 3 modalities, with 3 original tasks or 4 including continuation.")
        if self.num_codebooks < 1:
            raise ValueError("num_codebooks must be positive.")
        if min(self.codebook_size, self.d_model, self.nhead) <=0:
            raise ValueError("Check codebook_size / num_codebooks / d_model / nhead")
        if self.d_model % self.nhead:
            raise ValueError("d_model must be divisible by nhead")
        if (self.d_model // self.nhead) % 2:
            raise ValueError("RoPE requires an even attention head dimension.")
        if self.global_layers <= 0:
            raise ValueError("global_layers must be positive.")
        if self.num_codebooks == 1 and self.local_layers != 0:
            raise ValueError("Single-codebook AR requires local_layers=0.")
        if self.num_codebooks > 1 and self.local_layers <= 0:
            raise ValueError("Multi-codebook AR requires positive local_layers.")
        if not isfinite(self.mlp_ratio) or self.mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be finite and positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("Dropout probability should in [0,1).")

    def assert_codec_compatible(self, codec: "CodecConfig") -> None:
        if self.num_modalities != codec.num_modalities:
            raise ValueError("LM and Codec disagree on num_modalities.")
        if self.num_codebooks > codec.num_codebooks:
            raise ValueError("LM cannot use more codebooks than the codec provides.")
        if self.codebook_size != codec.codebook_size:
            raise ValueError("LM and Codec disagree on codebook_size.")
