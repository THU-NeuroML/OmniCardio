# Author: Zheyu Wang
"""Multi-head attention with time and modality positions."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

KVCache = tuple[torch.Tensor, torch.Tensor]


class MultiHeadAttentionForCardioLM(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float,
        rope_period: int,
    ) -> None:
        super().__init__()

        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout
        self.rope_period = rope_period

        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")

        self.Q = nn.Linear(d_model, d_model)
        self.K = nn.Linear(d_model, d_model)
        self.V = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

        # layernorm in each head for QK-Norm
        self.layernorm_q = nn.LayerNorm(self.head_dim)
        self.layernorm_k = nn.LayerNorm(self.head_dim)

        inv_freq = 1.0 / (
            10000.0
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
            )
        ) # shape: [head_dim/2]
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, head, seq_len, Dim] rotate to [batch_size, head, seq_len, Dim/2, 2]
        pairs = x.reshape(*x.shape[:-1], self.head_dim//2, 2)
        x1, x2 = pairs.unbind(-1)
        rotated = torch.stack((-x2, x1), dim=-1)
        return rotated.reshape_as(x)

    def _apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        pos_ids: torch.Tensor,
        mod_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = pos_ids.to(torch.float32)  # [B, L]
        modalities = mod_ids.to(torch.float32)  # [B, L]
        mod_phase = modalities * (2.0*math.pi / self.rope_period)
        # Apply RoPE to the query and key tensors
        angles = positions.unsqueeze(-1) * self.inv_freq + mod_phase.unsqueeze(-1)  # [B, L, Dim/2]
        cos = angles.cos().repeat_interleave(2, dim=-1).unsqueeze(1).to(q.dtype)  # [B, 1, L, Dim]
        sin = angles.sin().repeat_interleave(2, dim=-1).unsqueeze(1).to(q.dtype)  # [B, 1, L, Dim]
        q = q * cos + self._rotate_half(q) * sin
        k = k * cos + self._rotate_half(k) * sin
        return q, k

    def forward(
        self,
        x: torch.Tensor,
        allowed: torch.Tensor,
        pos_ids: torch.Tensor,
        mod_ids: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        cache_start: int = 0,
    ) -> torch.Tensor:
        """
        x: [B, L, D]; allowed: [B,1,L,L]
        """

        batch_size, seq_len, _ = x.shape

        q = self.Q(x).reshape(batch_size, seq_len, self.nhead, self.head_dim)
        k = self.K(x).reshape(batch_size, seq_len, self.nhead, self.head_dim)
        v = self.V(x).reshape(batch_size, seq_len, self.nhead, self.head_dim)

        q, k = self.layernorm_q(q).transpose(1,2), self.layernorm_k(k).transpose(1,2)  # [B, head, L, Dim]
        v = v.transpose(1,2)  # [B, head, L, Dim]
        q, k = self._apply_rope(q, k, pos_ids, mod_ids)  # [B, head, L, Dim]

        if kv_cache is not None:
            cached_k, cached_v = kv_cache
            cache_end = cache_start + seq_len
            cached_k[:, :, cache_start:cache_end].copy_(k)
            cached_v[:, :, cache_start:cache_end].copy_(v)
            if cache_start:
                k = cached_k[:, :, :cache_end]
                v = cached_v[:, :, :cache_end]

        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )  # [B, head, L, Dim]

        output = output.transpose(1,2).reshape(batch_size, seq_len, self.d_model)
        final = self.out(output)  # [B, L, D]

        return final


class TransformerBlockForCardioLM(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        mlp_ratio: float,
        dropout: float,
        rope_period: int,
    ) -> None:
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttentionForCardioLM(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            rope_period=rope_period,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        hidden_dim = int(d_model * mlp_ratio)
        self.linear1 = nn.Linear(d_model, hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(hidden_dim, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        allowed: torch.Tensor,
        pos_ids: torch.Tensor,
        mod_ids: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        cache_start: int = 0,
    ) -> torch.Tensor:
        attn_output = self.self_attn(
            self.norm1(x),
            allowed=allowed,
            pos_ids=pos_ids,
            mod_ids=mod_ids,
            kv_cache=kv_cache,
            cache_start=cache_start,
        )
        x = x + self.dropout1(attn_output)

        hidden = self.norm2(x)
        hidden = self.linear1(hidden)
        hidden = self.activation(hidden)
        hidden = self.dropout(hidden)
        hidden = self.linear2(hidden)

        return x + self.dropout2(hidden)


class TransformerForCardioLM(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        mlp_ratio: float,
        dropout: float,
        rope_period: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlockForCardioLM(
                d_model=d_model,
                nhead=nhead,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                rope_period=rope_period,
            ) for _ in range(num_layers)
        ])

    def allocate_kv_cache(self, tokens: torch.Tensor, total_length: int) -> tuple[KVCache, ...]:
        caches = []
        for layer in self.layers:
            attention = layer.self_attn
            shape = (tokens.shape[0], attention.nhead, total_length, attention.head_dim)
            caches.append((tokens.new_empty(shape), tokens.new_empty(shape)))
        return tuple(caches)

    def forward(
        self,
        x: torch.Tensor,
        allowed: torch.Tensor,
        pos_ids: torch.Tensor,
        mod_ids: torch.Tensor,
        *,
        kv_cache: tuple[KVCache, ...] | None = None,
        cache_start: int = 0,
    ) -> torch.Tensor:
        for index, layer in enumerate(self.layers):
            x = layer(
                x,
                allowed=allowed,
                pos_ids=pos_ids,
                mod_ids=mod_ids,
                kv_cache=kv_cache[index] if kv_cache is not None else None,
                cache_start=cache_start,
            )
        return x
