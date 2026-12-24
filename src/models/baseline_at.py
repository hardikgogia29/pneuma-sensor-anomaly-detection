"""Compact, ONNX-exportable AnomalyTransformer-inspired baseline for Pneuma.

Matches Pneuma's #1 unsupervised anomaly detection baseline configuration
(d_model=64, d_ff=128, e_layers=2, n_heads=4; paper P@R10 = 23.11 across 9 subsets)
using pure PyTorch ops with zero external repo coupling and deterministic ONNX export.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class _AssociationAttention(nn.Module):
    """Multi-head self-attention paired with a learnable Gaussian prior."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.sigma_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        series = torch.softmax(scores, dim=-1)

        # Learnable temporal Gaussian prior (causal-safe absolute distance kernel)
        sigma = F.softplus(self.sigma_proj(x)).transpose(1, 2).unsqueeze(-1) + 1e-2  # (B, H, L, 1)
        pos = torch.arange(seq_len, device=x.device, dtype=x.dtype)
        dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)
        prior = torch.exp(-0.5 * (dist / sigma) ** 2)
        prior = prior / (prior.sum(dim=-1, keepdim=True) + 1e-8)

        out = torch.matmul(self.dropout(series), v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out), series, prior


class _EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = _AssociationAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, series, prior = self.attn(x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x, series, prior


class BaselineAnomalyTransformer(nn.Module):
    """Pneuma baseline AnomalyTransformer returning a per-window reconstruction score.

    Input shape:  (B, seq_len, n_features)
    Output shape: (B, seq_len, n_features) reconstruction + (B,) scalar anomaly score.
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        d_ff: int = 128,
        e_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.embed = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            [_EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)]
        )
        self.head = nn.Linear(d_model, n_features)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(x)
        discrepancy = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for layer in self.layers:
            h, series, prior = layer(h)
            # Symmetric KL association discrepancy per window (differentiable & ONNX-safe)
            kl_sp = torch.sum(series * (torch.log(series + 1e-5) - torch.log(prior + 1e-5)), dim=-1)
            kl_ps = torch.sum(prior * (torch.log(prior + 1e-5) - torch.log(series + 1e-5)), dim=-1)
            discrepancy = discrepancy + torch.mean(kl_sp + kl_ps, dim=(1, 2))

        recon = self.head(h)
        rec_err = torch.mean((recon - x) ** 2, dim=(1, 2))
        score = rec_err + 0.05 * (discrepancy / max(1, len(self.layers)))
        return recon, score


class ONNXScoreWrapper(nn.Module):
    """Lightweight serving wrapper exporting only the scalar anomaly score tensor."""

    def __init__(self, model: BaselineAnomalyTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, score = self.model(x)
        return score
