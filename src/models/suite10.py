"""10 diverse, strictly causal, ONNX-exportable 1 Hz sequence architectures (M01..M10).

Every module accepts `(B, L, C)` and outputs fault probability `(B,)` in `[0, 1]`
(with `logits(x)` used during training for numerical stability). Zero future lookahead:
all convolutions use left-only padding, GRU runs forward only, and attention is causal.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.causal_conv import CausalConv1d


class _LNTCNBlock(nn.Module):
    """LayerNorm (drift-invariant!) dilated causal residual block + optional SE attention."""

    def __init__(self, ch: int, k: int = 3, dilation: int = 1, dropout: float = 0.25, use_se: bool = False) -> None:
        super().__init__()
        self.c1 = CausalConv1d(ch, ch, kernel_size=k, dilation=dilation)
        self.ln1 = nn.LayerNorm(ch)
        self.c2 = CausalConv1d(ch, ch, kernel_size=k, dilation=dilation)
        self.ln2 = nn.LayerNorm(ch)
        self.drop = nn.Dropout(dropout)
        self.use_se = use_se
        if use_se:
            mid = max(8, ch // 4)
            self.se = nn.Sequential(nn.Linear(ch, mid), nn.SiLU(), nn.Linear(mid, ch), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        h = F.silu(self.ln1(self.c1(x).transpose(1, 2))).transpose(1, 2)
        h = self.drop(h)
        h = F.silu(self.ln2(self.c2(h).transpose(1, 2))).transpose(1, 2)
        h = self.drop(h)
        if self.use_se:
            w = self.se(h.mean(dim=-1)).unsqueeze(-1)
            h = h * w
        return x + h


class M01PhaseGatedCNN(nn.Module):
    """Multi-scale causal 1D-CNN with LayerNorm."""

    def __init__(self, n_features: int, hidden: int = 48, dropout: float = 0.25) -> None:
        super().__init__()
        self.b3 = CausalConv1d(n_features, hidden, 3, 1)
        self.b7 = CausalConv1d(n_features, hidden, 7, 1)
        self.ln1 = nn.LayerNorm(hidden * 2)
        self.c2 = CausalConv1d(hidden * 2, hidden, 5, 2)
        self.ln2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 2, 1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        h = torch.cat([F.gelu(self.b3(xt)), F.gelu(self.b7(xt))], dim=1)
        h = self.drop(self.ln1(h.transpose(1, 2)).transpose(1, 2))
        h = self.drop(F.gelu(self.ln2(self.c2(h).transpose(1, 2)).transpose(1, 2)))
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x))


class M02WideRF_LNTCN(nn.Module):
    """LayerNorm dilated causal TCN with wide receptive field (1,2,4,8,16)."""

    def __init__(
        self,
        n_features: int,
        ch: int = 48,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        dropout: float = 0.25,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        self.stem = nn.Conv1d(n_features, ch, kernel_size=1)
        self.ln0 = nn.LayerNorm(ch)
        self.blocks = nn.Sequential(*[_LNTCNBlock(ch, 3, d, dropout, use_se=use_se) for d in dilations])
        self.head = nn.Linear(ch * 2, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln0(self.stem(x.transpose(1, 2)).transpose(1, 2))).transpose(1, 2)
        h = self.blocks(h)
        return torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x))


class _DepthwiseCausalConvNeXt1D(nn.Module):
    def __init__(self, ch: int, k: int = 7, dropout: float = 0.25) -> None:
        super().__init__()
        self.pad = k - 1
        self.dw = nn.Conv1d(ch, ch, kernel_size=k, groups=ch, padding=0)
        self.ln = nn.LayerNorm(ch)
        self.pw1 = nn.Linear(ch, ch * 2)
        self.pw2 = nn.Linear(ch * 2, ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(F.pad(x, (self.pad, 0))).transpose(1, 2)
        h = self.ln(h)
        h = self.drop(self.pw2(F.gelu(self.pw1(h)))).transpose(1, 2)
        return x + h


class M05ConvNeXt1D(nn.Module):
    """Lightweight depthwise-separable causal ConvNeXt-1D."""

    def __init__(self, n_features: int, ch: int = 48, n_blocks: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Conv1d(n_features, ch, kernel_size=1)
        self.blocks = nn.Sequential(*[_DepthwiseCausalConvNeXt1D(ch, k=7, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(ch * 2, 1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x.transpose(1, 2)))
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x))


class M07CausalGRUHybrid(nn.Module):
    """Causal Conv1d stem + forward-only 2-layer GRU (infinite recursive streaming state)."""

    def __init__(self, n_features: int, hidden: int = 48, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv = CausalConv1d(n_features, hidden, kernel_size=5, dilation=1)
        self.ln = nn.LayerNorm(hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden * 2, 1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln(self.conv(x.transpose(1, 2)).transpose(1, 2)))
        out, _ = self.gru(h)
        return self.head(torch.cat([out[:, -1, :], out.mean(dim=1)], dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x))


class M08CausalPatchTransformer(nn.Module):
    """PatchTST-inspired compact causal patch Transformer over raw 1 Hz windows."""

    def __init__(
        self,
        n_features: int,
        seq_len: int = 128,
        patch_len: int = 16,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.n_patches = seq_len // patch_len
        self.proj = nn.Linear(patch_len * n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model * 2, 1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        b, _, f = x.shape
        x_p = x[:, : self.n_patches * self.patch_len, :].reshape(b, self.n_patches, self.patch_len * f)
        h = self.proj(x_p) + self.pos[:, : self.n_patches, :]
        # Causal mask: patch i attends only to patches <= i
        mask = torch.triu(torch.ones(self.n_patches, self.n_patches, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln(self.enc(h, mask=mask))
        return self.head(torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x))


class MILAttentionWrapper(nn.Module):
    """Wraps any `(B, L, C)` encoder with gated MIL attention across windows of a flight bag."""

    def __init__(self, encoder: M02WideRF_LNTCN, emb_dim: int = 96) -> None:
        super().__init__()
        self.encoder = encoder
        self.attn_v = nn.Linear(emb_dim, 32)
        self.attn_u = nn.Linear(emb_dim, 32)
        self.attn_w = nn.Linear(32, 1)
        self.head = nn.Linear(emb_dim, 1)

    def bag_logits(self, x_bag: torch.Tensor) -> torch.Tensor:
        # x_bag: (B, K, L, C)
        b, k, length, c = x_bag.shape
        emb = self.encoder.encode(x_bag.reshape(b * k, length, c)).reshape(b, k, -1)
        a = self.attn_w(torch.tanh(self.attn_v(emb)) * torch.sigmoid(self.attn_u(emb)))  # (B, K, 1)
        weights = torch.softmax(a, dim=1)
        bag_emb = (weights * emb).sum(dim=1)
        return self.head(bag_emb).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Single-window ONNX streaming forward (exact same weights, K=1!)
        emb = self.encoder.encode(x)
        return torch.sigmoid(self.head(emb)).squeeze(-1)
