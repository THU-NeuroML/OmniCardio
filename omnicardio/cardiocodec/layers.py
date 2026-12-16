# Author: Zheyu Wang
"""Modality branches and shared temporal and channel projections."""

from __future__ import annotations
from collections.abc import Sequence

import torch
from torch import nn


def conv1d(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    **kwargs
) -> nn.Conv1d:
    layer = nn.Conv1d(in_channels, out_channels, kernel_size, **kwargs)
    nn.init.kaiming_normal_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def conv_transpose1d(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    **kwargs
) -> nn.ConvTranspose1d:
    layer = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, **kwargs)
    nn.init.kaiming_normal_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def group_count(channels: int, target: int = 16) -> int:
    """Find the largest divisor of channels that does not exceed target."""

    for groups in range(min(target, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def downsample_block(channels: int, stride: int) -> list[nn.Module]:
    """Strides 1 and 2 use overlapping kernels. Stride 5 partitions the input."""

    if stride == 1:
        layer = conv1d(channels, channels, kernel_size=3, stride=1, padding=1)
    elif stride == 2:
        layer = conv1d(channels, channels, kernel_size=4, stride=2, padding=1)
    elif stride == 5:
        layer = conv1d(channels, channels, kernel_size=5, stride=5, padding=0)
    else:
        raise NotImplementedError(f"Unsupported stride {stride}")
    return [layer, nn.GroupNorm(16, channels), nn.GELU()]


def upsample_block(channels: int, stride: int) -> list[nn.Module]:
    if stride == 1:
        layer = conv1d(channels, channels, kernel_size=3, stride=1, padding=1)
    elif stride == 2:
        layer = conv_transpose1d(channels, channels, kernel_size=4, stride=2, padding=1)
    elif stride == 5:
        layer = conv_transpose1d(channels, channels, kernel_size=5, stride=5, padding=0)
    else:
        raise NotImplementedError(f"Unsupported stride {stride}")
    return [layer, nn.GroupNorm(16,channels), nn.GELU()]


class SignalEncoder(nn.Module):
    def __init__(
        self,
        branch_channels: int = 48,
        kernel_sizes: Sequence[int] =  (1,3,5,7,9,11)
    ) -> None:
        super().__init__()

        self.conv_layers = nn.ModuleList(
            [
                conv1d(1, branch_channels, kernel_size=k, padding=k//2)
                for k in kernel_sizes
            ]
        )

    def forward(
        self,
        waveform: torch.Tensor
    ) -> torch.Tensor:
        """Concatenate equal-length branches along the channel dimension."""

        out = torch.cat([layer(waveform) for layer in self.conv_layers], dim=1)
        return out


class TemporalCompressor(nn.Module):
    def __init__(self, channels: int, strides: Sequence[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(16, channels),
            nn.GELU(),
        ]
        for stride in strides:
            layers.extend(downsample_block(channels=channels, stride=stride))
        layers.append(conv1d(channels, channels, kernel_size=3, padding=1))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalExpander(nn.Module):
    def __init__(self, channels: int, strides: Sequence[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(16, channels),
            nn.GELU(),
        ]
        for stride in reversed(strides):
            layers.extend(upsample_block(channels=channels, stride=stride))
        layers.append(conv1d(channels, channels, kernel_size=3, padding=1))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PreQuantProjection(nn.Module):
    """Project [B,C,T] to [B,code_dim,T] before quantization."""

    def __init__(self, in_channels: int, code_dim: int) -> None:
        super().__init__()
        half, quarter = in_channels // 2, in_channels // 4
        self.net = nn.Sequential(
            conv1d(in_channels=in_channels, out_channels=half, kernel_size=1),
            nn.GroupNorm(group_count(half), half),
            nn.GELU(),
            conv1d(in_channels=half, out_channels=quarter, kernel_size=1),
            nn.GroupNorm(group_count(quarter), quarter),
            nn.GELU(),
            conv1d(in_channels=quarter, out_channels=code_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PostQuantProjection(nn.Module):
    """
    [B, quant_dim, T] -> [B, C, T]
    """
    def __init__(self, code_dim: int, out_channels: int) -> None:
        super().__init__()
        half, quarter =  out_channels // 2,  out_channels // 4
        self.net = nn.Sequential(
            conv1d(in_channels=code_dim, out_channels=quarter, kernel_size=1),
            nn.GroupNorm(group_count(quarter), quarter),
            nn.GELU(),
            conv1d(in_channels=quarter, out_channels=half, kernel_size=3, padding=1),
            nn.GroupNorm(group_count(half), half),
            nn.GELU(),
            conv1d(in_channels=half, out_channels=out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SignalDecoder(nn.Module):
    """
    Decode features [B,C,L] into waveform [B,L]
    """
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            conv1d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1),
            nn.GELU(),
            conv1d(in_channels=channels, out_channels=96, kernel_size=3, padding=1),
            nn.GELU(),
            conv1d(in_channels=96, out_channels=1, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)
