"""Joint twelve-lead ECG completion from Lead II with CardioLM q0 tokens."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from omnicardio.cardiolm.config import LMConfig
from omnicardio.cardiolm.model import CardioLM
from omnicardio.cardiolm.sequence import build_global_mask
from omnicardio.cardiolm.tasks import Task
from omnicardio.contracts import LEADS, SIGNAL_LENGTH, Modality

if TYPE_CHECKING:
    from omnicardio.cardiocodec.model import CardioCodec

CONDITION_INDEX = LEADS.index("II")
TARGET_INDICES = tuple(index for index in range(len(LEADS)) if index != CONDITION_INDEX)
TOKEN_LENGTH = 125

_TARGET_COUNT = len(TARGET_INDICES)
_CODEBOOK_SIZE = 64
_ADAPTER_RANK = 16
_ECG_BOS = 2 * int(Modality.ECG)
_ECG_ROPE_ID = int(Modality.ECG) + 1
_CONDITION_LENGTH = TOKEN_LENGTH + 6
_TARGET_START = _CONDITION_LENGTH + 1
_PREFIX_LENGTH = _TARGET_START + 1
_MODEL_ADDITIONS = frozenset({
    "history_projection.weight", "lead_embeddings.weight", "multi_lead_ecg_bos", "q0_down", "q0_up",
})


class LeadIIQ0CardioLM(CardioLM):
    """Predict all eleven missing q0 codes from one global state per time step."""

    def __init__(self, config: LMConfig) -> None:
        if (config.num_modalities, config.num_tasks, config.num_codebooks,
                config.codebook_size, config.local_layers) != (3, 3, 1, _CODEBOOK_SIZE, 0):
            raise ValueError("Lead II completion requires the three-task CardioLM q0 vocabulary.")
        super().__init__(config)
        width = config.d_model
        self.history_projection = nn.Linear(_TARGET_COUNT * width, width, bias=False)
        self.lead_embeddings = nn.Embedding(_TARGET_COUNT, width)
        self.multi_lead_ecg_bos = nn.Parameter(self.special_token_embeddings.weight[_ECG_BOS].detach().clone())
        self.q0_down = nn.Parameter(torch.empty(_TARGET_COUNT, width, _ADAPTER_RANK))
        self.q0_up = nn.Parameter(torch.zeros(_TARGET_COUNT, _ADAPTER_RANK, _CODEBOOK_SIZE))
        with torch.no_grad():
            identity = torch.eye(width, dtype=self.history_projection.weight.dtype,
                                 device=self.history_projection.weight.device)
            self.history_projection.weight.copy_(identity.repeat(1, _TARGET_COUNT) / _TARGET_COUNT)
            nn.init.normal_(self.lead_embeddings.weight, std=0.02)
            nn.init.normal_(self.q0_down, std=width ** -0.5)

        # Empty PPG/BP condition slots retain their original boundary tokens.
        closed = TOKEN_LENGTH + 1
        condition_positions = [0, closed, 0, closed, *range(TOKEN_LENGTH + 2)]
        condition_modalities = [1, 1, 2, 2] + [_ECG_ROPE_ID] * (TOKEN_LENGTH + 2)
        self.register_buffer("_positions", torch.tensor(
            [*condition_positions, 0, *range(TOKEN_LENGTH)], dtype=torch.float32,
        ), persistent=False)
        self.register_buffer("_modalities", torch.tensor(
            [*condition_modalities, 0] + [_ECG_ROPE_ID] * TOKEN_LENGTH,
        ), persistent=False)
        self.register_buffer("_allowed", build_global_mask(
            _CONDITION_LENGTH, TOKEN_LENGTH, self._positions.device,
        ), persistent=False)

    @torch.no_grad()
    def initialize_from_backbone(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        """Warm-start only the shared CardioLM tensors and copy its ECG BOS."""
        state = self.state_dict()
        expected = state.keys() - _MODEL_ADDITIONS
        if state_dict.keys() != expected:
            missing = sorted(expected - state_dict.keys())
            unexpected = sorted(state_dict.keys() - expected)
            raise ValueError(f"Backbone keys differ (missing={missing}, unexpected={unexpected}).")
        incompatible = sorted(name for name in expected if state_dict[name].shape != state[name].shape)
        if incompatible:
            raise ValueError(f"Backbone tensor shapes differ for {incompatible}.")
        self.load_state_dict({**state, **state_dict}, strict=True)
        self.multi_lead_ecg_bos.copy_(self.special_token_embeddings.weight[_ECG_BOS])

    def _prefix(self, lead_ii_codes: torch.Tensor) -> torch.Tensor:
        if lead_ii_codes.ndim != 3 or lead_ii_codes.shape[1:] != (TOKEN_LENGTH, 1) or len(lead_ii_codes) == 0:
            raise ValueError(f"Expected non-empty Lead II codes [B,{TOKEN_LENGTH},1].")
        if lead_ii_codes.dtype not in (torch.uint8, torch.long):
            raise ValueError("Lead II codes must be uint8 or long token IDs.")
        batch_size = len(lead_ii_codes)
        boundaries = self.special_token_embeddings.weight
        closing = boundaries[_ECG_BOS + 1]
        translation = self.task_embeddings.weight[int(Task.TRANSLATE)]
        return torch.cat((
            boundaries[:_ECG_BOS + 1].unsqueeze(0).expand(batch_size, -1, -1),
            self._embed_levels(lead_ii_codes.long()),
            torch.stack((closing, translation, self.multi_lead_ecg_bos)).unsqueeze(0).expand(batch_size, -1, -1),
        ), dim=1)

    def _embed_history(self, codes: torch.Tensor) -> torch.Tensor:
        return self.history_projection(self._embed_levels(codes).flatten(-2))

    def _global_inputs(self, prefix: torch.Tensor, history: torch.Tensor) -> dict[str, object]:
        tokens = self.dropout_layer(torch.cat((prefix, history), dim=1))
        batch_size, length, _ = tokens.shape
        return {
            "tokens": tokens,
            "allowed": self._allowed[None, None, :length, :length].expand(batch_size, -1, -1, -1),
            "position_ids": self._positions[:length].expand(batch_size, -1),
            "modality_ids": self._modalities[:length].expand(batch_size, -1),
            "target_start": _TARGET_START,
        }

    def _readout(self, hidden: torch.Tensor) -> torch.Tensor:
        # Linearity lets us avoid copying the shared state once per lead.
        shared = self.global_head(hidden).unsqueeze(-2)
        lead_bias = F.linear(self.lead_embeddings.weight, self.global_head.weight)
        projected = torch.einsum("...d,ldr->...lr", hidden, self.q0_down)
        residual = torch.einsum("...lr,lrk->...lk", projected, self.q0_up)
        return (shared + lead_bias + residual).unsqueeze(-2)

    def forward(self, lead_ii_codes: torch.Tensor, target_codes: torch.Tensor) -> torch.Tensor:
        """Score true q0 groups with a one-time-step shift of grouped history."""
        prefix = self._prefix(lead_ii_codes)
        expected = (len(prefix), TOKEN_LENGTH, _TARGET_COUNT, 1)
        if target_codes.shape != expected or target_codes.dtype not in (torch.uint8, torch.long):
            raise ValueError(f"Expected uint8 or long q0 target codes of shape {expected}.")
        history = self._embed_history(target_codes[:, :-1].long())
        return self._readout(self.forward_global(self._global_inputs(prefix, history)))

    def _generate_uncached(self, prefix: torch.Tensor, codes: torch.Tensor) -> None:
        history = prefix.new_empty((len(prefix), TOKEN_LENGTH - 1, self.config.d_model))
        for step in range(TOKEN_LENGTH):
            hidden = self.forward_global(self._global_inputs(prefix, history[:, :step]))[:, -1]
            codes[:, step] = self._readout(hidden).argmax(dim=-1)
            if step < TOKEN_LENGTH - 1:
                history[:, step] = self._embed_history(codes[:, step])

    def _generate_cached(self, prefix: torch.Tensor, codes: torch.Tensor) -> None:
        inputs = self._global_inputs(prefix, prefix[:, :0])
        cache = self.global_transformer.allocate_kv_cache(prefix, _TARGET_START + TOKEN_LENGTH)
        hidden = self.global_transformer(
            inputs["tokens"], inputs["allowed"], inputs["position_ids"], inputs["modality_ids"], kv_cache=cache,
        )
        codes[:, 0] = self._readout(hidden[:, -1]).argmax(dim=-1)
        batch_size = len(prefix)
        for step in range(1, TOKEN_LENGTH):
            cache_start = _PREFIX_LENGTH + step - 1
            position = slice(cache_start, cache_start + 1)
            hidden = self.global_transformer(
                self._embed_history(codes[:, step - 1:step]),
                self._allowed[None, None, position, :cache_start + 1].expand(batch_size, -1, -1, -1),
                self._positions[position].expand(batch_size, -1),
                self._modalities[position].expand(batch_size, -1),
                kv_cache=cache, cache_start=cache_start,
            )
            codes[:, step] = self._readout(hidden[:, 0]).argmax(dim=-1)

    @torch.no_grad()
    def generate_codes(self, lead_ii_codes: torch.Tensor, *, use_cache: bool = True) -> torch.Tensor:
        """Generate all missing q0 groups greedily in FP32."""
        if self.training:
            raise ValueError("Call eval() before Lead II completion.")
        if any(parameter.dtype != torch.float32 for parameter in self.parameters()):
            raise ValueError("Lead II completion requires FP32 model parameters.")
        device = lead_ii_codes.device
        if device.type == "cuda":
            matmul_precision = torch.get_float32_matmul_precision()
        try:
            if device.type == "cuda":
                torch.set_float32_matmul_precision("highest")
            with torch.autocast(device_type=device.type, enabled=False):
                prefix = self._prefix(lead_ii_codes)
                codes = lead_ii_codes.new_empty((len(prefix), TOKEN_LENGTH, _TARGET_COUNT, 1), dtype=torch.long)
                decode = self._generate_cached if use_cache else self._generate_uncached
                decode(prefix, codes)
        finally:
            if device.type == "cuda":
                torch.set_float32_matmul_precision(matmul_precision)
        return codes


@torch.no_grad()
def generate_waveforms(model: LeadIIQ0CardioLM, codec: CardioCodec, lead_ii: torch.Tensor) -> torch.Tensor:
    """Decode generated q0 and insert the unchanged observed Lead II."""
    if lead_ii.ndim != 2 or lead_ii.shape[1] != SIGNAL_LENGTH or len(lead_ii) == 0:
        raise ValueError(f"Expected non-empty Lead II waveforms [B,{SIGNAL_LENGTH}].")
    if lead_ii.dtype != torch.float32 or not torch.isfinite(lead_ii).all():
        raise ValueError("Expected finite FP32 Lead II waveforms.")
    model.config.assert_codec_compatible(codec.config)
    if codec.training or codec.config.num_codebooks != 3 or tuple(codec.config.strides) != (2, 5):
        raise ValueError("Lead II completion requires the 10-second three-level codec in eval mode.")

    batch_size = len(lead_ii)
    ecg = torch.full((batch_size,), int(Modality.ECG), dtype=torch.long, device=lead_ii.device)
    with torch.autocast(device_type=lead_ii.device.type, enabled=False):
        codes = codec.encode(lead_ii, ecg)["codes"]
        if codes.shape != (batch_size, TOKEN_LENGTH, 3):
            raise ValueError("Codec returned unexpected Lead II token dimensions.")
        generated = model.generate_codes(codes[..., :1])
        leadwise_codes = generated.transpose(1, 2).reshape(-1, TOKEN_LENGTH, 1)
        missing = codec.decode_codes(leadwise_codes, ecg.repeat_interleave(_TARGET_COUNT))
    if missing.shape != (batch_size * _TARGET_COUNT, SIGNAL_LENGTH) or not torch.isfinite(missing).all():
        raise ValueError("Codec returned invalid missing-lead waveforms.")

    output = lead_ii.new_empty((batch_size, len(LEADS), SIGNAL_LENGTH))
    output[:, TARGET_INDICES] = missing.reshape(batch_size, _TARGET_COUNT, SIGNAL_LENGTH)
    output[:, CONDITION_INDEX] = lead_ii
    return output
