"""Compact, ONNX-exportable raw 1 Hz causal sequence classifiers: CausalCNN1D & CausalTCN.

Strictly causal (left-only padding, zero future lookahead) so window-tail scoring matches
real-time onboard streaming semantics identically. Outputs fault probability in [0, 1].
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CausalConv1d(nn.Module):
    """1D convolution with strict left-only padding (output[t] depends only on <= t)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class CausalCNN1D(nn.Module):
    """Multi-scale causal 1D-CNN directly over raw [B, L, F] 1 Hz telemetry windows."""

    def __init__(self, n_features: int, hidden: int = 48, dropout: float = 0.2) -> None:
        super().__init__()
        self.b3 = CausalConv1d(n_features, hidden, kernel_size=3, dilation=1)
        self.b7 = CausalConv1d(n_features, hidden, kernel_size=7, dilation=1)
        self.bn1 = nn.BatchNorm1d(hidden * 2)
        self.c2 = CausalConv1d(hidden * 2, hidden, kernel_size=5, dilation=2)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(dropout)
        # Global avg + max pooling captures both sustained drift and transient spikes
        self.head = nn.Linear(hidden * 2, 1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F) -> (B, F, L)
        xt = x.transpose(1, 2)
        h = torch.cat([F.gelu(self.b3(xt)), F.gelu(self.b7(xt))], dim=1)
        h = self.drop(self.bn1(h))
        h = self.drop(F.gelu(self.bn2(self.c2(h))))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(pooled).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x))


class _TCNBlock(nn.Module):
    def __init__(self, ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2) -> None:
        super().__init__()
        self.c1 = CausalConv1d(ch, ch, kernel_size=kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(ch)
        self.c2 = CausalConv1d(ch, ch, kernel_size=kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.bn1(self.c1(x))))
        h = self.drop(F.gelu(self.bn2(self.c2(h))))
        return F.gelu(x + h)


class CausalTCN(nn.Module):
    """Dilated causal residual Temporal Convolutional Network over raw 1 Hz windows."""

    def __init__(
        self,
        n_features: int,
        channels: int = 48,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_features, channels, kernel_size=1), nn.BatchNorm1d(channels), nn.GELU())
        self.blocks = nn.Sequential(*[_TCNBlock(channels, kernel_size=3, dilation=d, dropout=dropout) for d in dilations])
        self.head = nn.Linear(channels * 2, 1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x.transpose(1, 2)))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(pooled).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x))
