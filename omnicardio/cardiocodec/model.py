# Author: Zheyu Wang
"""CardioCodec waveform encoder, residual quantizer and decoder."""

from __future__ import annotations
from typing import TypedDict

import torch
from torch import nn

from .config import CodecConfig
from .layers import (
    PostQuantProjection,
    PreQuantProjection,
    SignalDecoder,
    SignalEncoder,
    TemporalCompressor,
    TemporalExpander,
)
from .quantizer import CodecQuantizer


class CodecOutput(TypedDict):
    encoder_out: torch.Tensor
    compressed_out: torch.Tensor
    pre_quant: torch.Tensor
    quantized: torch.Tensor
    codes: torch.Tensor
    rvq_aux_loss: torch.Tensor
    post_quant: torch.Tensor
    expanded_out: torch.Tensor
    decoder_out: torch.Tensor


class CardioCodec(nn.Module):
    def __init__(self, config: CodecConfig) -> None:
        super().__init__()
        self.config = config

        self.encoders = nn.ModuleList(
            [
                SignalEncoder(config.branch_channels, config.kernel_sizes)
                for _ in range(config.num_modalities)
            ]
        )
        self.compress = TemporalCompressor(config.channels, config.strides)
        self.pre_quant = PreQuantProjection(config.channels, config.code_dim)
        self.quantizer = CodecQuantizer(
            code_dim=config.code_dim,
            num_codebooks=config.num_codebooks,
            codebook_size=config.codebook_size,
            decay=config.rvq_decay,
            commitment_weight=config.rvq_commitment_weight,
            kmeans_init=config.rvq_kmeans_init
        )
        self.post_quant = PostQuantProjection(config.code_dim, config.channels)
        self.expand = TemporalExpander(config.channels, config.strides)
        self.decoders = nn.ModuleList(
            [
                SignalDecoder(config.channels)
                for _ in range(config.num_modalities)
            ]
        )

    def _validate_inputs(self, waveform: torch.Tensor, modality_id: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        if waveform.ndim != 3 or waveform.shape[1] != 1:
            raise ValueError(f"Expect waveform [B,1,L], got {tuple(waveform.shape)}")
        if modality_id.shape != (waveform.shape[0],):
            raise ValueError(f"Expect modality_id have shape [B,]")
        if modality_id.device != waveform.device:
            raise ValueError(f"Expect modality_id and waveform on same device")
        if torch.any(modality_id < 0) or torch.any(modality_id >= self.config.num_modalities):
            raise ValueError(f"Expect {self.config.num_modalities} modalities, got {modality_id} modality id")
        self.config.token_length(int(waveform.shape[-1]))

        return waveform

    def _route_waveform_encode(
        self, waveform: torch.Tensor, modality_id: torch.Tensor
    ) -> torch.Tensor:
        result = waveform.new_zeros(waveform.shape[0], self.config.channels, waveform.shape[-1])
        for curr_modality, encoder in enumerate(self.encoders):
            matched_sample = modality_id == curr_modality
            if matched_sample.any():
                result[matched_sample] = encoder(waveform[matched_sample])
        return result

    def _route_waveform_decode(
        self, expanded: torch.Tensor, modality_id: torch.Tensor
    ) -> torch.Tensor:
        # expanded: [B,C,L] -> decoded: [B,L]
        result = expanded.new_zeros(expanded.shape[0],expanded.shape[-1])
        for curr_modality, decoder in enumerate(self.decoders):
            matched_samples = curr_modality == modality_id
            if matched_samples.any():
                result[matched_samples] = decoder(expanded[matched_samples])
        return result

    def encode(
        self, waveform: torch.Tensor, modality_id: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        waveform = self._validate_inputs(waveform=waveform, modality_id=modality_id)
        encoder_out = self._route_waveform_encode(waveform=waveform, modality_id=modality_id)
        compressed = self.compress(encoder_out)

        actual_token_length = compressed.shape[-1]
        expected_token_length = self.config.token_length(int(waveform.shape[-1]))
        if actual_token_length != expected_token_length:
            raise RuntimeError(f"Expected token length {expected_token_length}, got {actual_token_length}")

        prequant_out = self.pre_quant(compressed)
        rvq_out = self.quantizer(prequant_out.transpose(1,2)) # [B,code_dim,T] -> [B,T,code_dim]

        encoded = {
            "encoder_out": encoder_out,
            "compressed_out": compressed,
            "pre_quant": prequant_out,
            "quantized": rvq_out["quantized"].transpose(1,2), # [B,T,code_dim]->[B,code_dim,T]
            "codes": rvq_out["codes"],
            "rvq_aux_loss": rvq_out["aux_loss"]
        }

        return encoded

    def decode_vectors(self, quantized: torch.Tensor, modality_id: torch.Tensor) -> dict[str, torch.Tensor]:
        if quantized.ndim != 3 or quantized.shape[1] != self.config.code_dim:
            raise ValueError(f"Unexpected quantized latent shape: {quantized.shape}, we expect quantized [b,{self.config.code_dim},T]")
        if modality_id.shape != (quantized.shape[0],):
            raise ValueError(f"modality_id shape {modality_id.shape} must be the same as quantized shape ({quantized.shape[0]},)")
        if modality_id.device != quantized.device:
            raise ValueError(f"quantized -- {quantized.device} and modality_id -- {modality_id.device} must be on the same device")
        if torch.any(modality_id < 0) or torch.any(modality_id >= self.config.num_modalities):
            raise ValueError(f"Unknown modality_id: {modality_id}")

        projected = self.post_quant(quantized)
        expanded = self.expand(projected)
        recon = self._route_waveform_decode(expanded=expanded, modality_id=modality_id)

        return {"post_quant": projected, "expanded_out": expanded, "decoder_out": recon}

    def decode_codes(self, codes: torch.Tensor, modality_id: torch.Tensor) -> torch.Tensor:
        """Decode codes [B,T,K] from the first K RVQ levels into waveforms [B,L]."""
        vectors = self.quantizer.codes_to_vectors(codes=codes).transpose(1,2) # [B,code_dim,T]
        return self.decode_vectors(quantized=vectors, modality_id=modality_id)["decoder_out"]

    def forward(self, waveform: torch.Tensor, modality_id: torch.Tensor) -> CodecOutput:
        encoded = self.encode(waveform=waveform, modality_id=modality_id)
        decoded = self.decode_vectors(encoded["quantized"], modality_id)
        return {**encoded, **decoded}
