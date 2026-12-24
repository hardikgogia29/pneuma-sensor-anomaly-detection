"""Research-grade contrastive, entropy-regularized & ONNX-safe causal architectures (Recipes 1–3).

All modules are strictly causal and export cleanly to ONNX opset 17 with zero dynamic FFT bugs:
  - Recipe 1: `R1RevINConvNeXt` (CausalRevIN + ConvNeXt-1D + SupCon + KoLeo + LogitNorm)
  - Recipe 2: `R2StaticDFTTFC` (ONNX-safe static cos/sin DFT MatMul dual-branch TF-C + VICReg + CORAL + MIL)
  - Recipe 3: `R3TS2VecEncoder` (CausalRevIN + TS2Vec dilated encoder for SoftCLT pretrain -> MIL fine-tune)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.models.causal_conv import CausalConv1d


class CausalRevIN(nn.Module):
    """Per-window instance normalization (no affine denorm) removing DC era-offset shifts."""

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        mu = x.mean(dim=1, keepdim=True)
        sd = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        return torch.clamp((x - mu) / sd, -10.0, 10.0)


class _ConvNeXt1DBlock(nn.Module):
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


class R1RevINConvNeXt(nn.Module):
    """Recipe 1: CausalRevIN + depthwise-separable ConvNeXt-1D + projection head for SupCon/KoLeo."""

    def __init__(
        self,
        n_features: int,
        ch: int = 48,
        n_blocks: int = 4,
        k: int = 7,
        proj_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.revin = CausalRevIN()
        self.stem = nn.Conv1d(n_features, ch, kernel_size=1)
        self.blocks = nn.Sequential(*[_ConvNeXt1DBlock(ch, k=k, dropout=dropout) for _ in range(n_blocks)])
        self.cls_head = nn.Linear(ch * 2, 1)
        # Projection head used ONLY during training (discarded in ONNX forward!)
        self.proj = nn.Sequential(nn.Linear(ch * 2, ch), nn.GELU(), nn.Linear(ch, proj_dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.revin(x).transpose(1, 2)
        h = self.blocks(self.stem(h))
        return torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)

    def logits_and_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(x)
        z = F.normalize(self.proj(emb), p=2, dim=-1)
        return self.cls_head(emb).squeeze(-1), z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.cls_head(self.encode(x))).squeeze(-1)


class StaticDFTMagnitude(nn.Module):
    """ONNX-safe static cosine/sine DFT MatMul computing log-magnitude spectrum (zero rfft bugs!)."""

    def __init__(self, seq_len: int = 128, n_freqs: int = 32) -> None:
        super().__init__()
        t = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)  # (L, 1)
        k = torch.arange(1, n_freqs + 1, dtype=torch.float32).unsqueeze(0)  # (1, F)
        angles = 2.0 * math.pi * t * k / float(seq_len)
        # Hann window prevents spectral leakage
        hann = 0.5 - 0.5 * torch.cos(2.0 * math.pi * torch.arange(seq_len, dtype=torch.float32) / float(seq_len))
        self.register_buffer("cos_w", (torch.cos(angles) * hann.unsqueeze(1)) / math.sqrt(seq_len))
        self.register_buffer("sin_w", (torch.sin(angles) * hann.unsqueeze(1)) / math.sqrt(seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) -> transpose to (B, C, L) @ (L, F) -> (B, C, F)
        xt = x.transpose(1, 2)
        re = torch.matmul(xt, self.cos_w)
        im = torch.matmul(xt, self.sin_w)
        mag = torch.sqrt(re * re + im * im + 1e-6)
        return torch.log1p(mag)  # (B, C, n_freqs)


class R2StaticDFTTFC(nn.Module):
    """Recipe 2: Dual-branch Time-Frequency Consistency (Static DFT) + gated MIL head."""

    def __init__(
        self,
        n_features: int,
        seq_len: int = 128,
        ch: int = 48,
        n_blocks: int = 4,
        n_freqs: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.revin = CausalRevIN()
        # Time branch
        self.t_stem = nn.Conv1d(n_features, ch, kernel_size=1)
        self.t_blocks = nn.Sequential(*[_ConvNeXt1DBlock(ch, k=9, dropout=dropout) for _ in range(n_blocks)])
        # Freq branch (ONNX-safe static DFT MatMul)
        self.dft = StaticDFTMagnitude(seq_len=seq_len, n_freqs=n_freqs)
        self.f_net = nn.Sequential(
            nn.Conv1d(n_features, ch, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, kernel_size=3, padding=1),
            nn.GELU(),
        )
        # Dual projections for TF-C contrastive alignment
        self.t_proj = nn.Linear(ch * 2, ch)
        self.f_proj = nn.Linear(ch * 2, ch)
        emb_dim = ch * 4
        # Gated MIL attention (used on K>1 bags during training, bypassed cleanly for K=1 ONNX)
        self.attn_v = nn.Linear(emb_dim, 32)
        self.attn_u = nn.Linear(emb_dim, 32)
        self.attn_w = nn.Linear(32, 1)
        self.head = nn.Linear(emb_dim, 1)

    def encode_branches(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xr = self.revin(x)
        ht = self.t_blocks(self.t_stem(xr.transpose(1, 2)))
        et = torch.cat([ht.mean(dim=-1), ht.amax(dim=-1)], dim=-1)
        hf = self.f_net(self.dft(xr))
        ef = torch.cat([hf.mean(dim=-1), hf.amax(dim=-1)], dim=-1)
        return torch.cat([et, ef], dim=-1), F.normalize(self.t_proj(et), p=2, dim=-1), F.normalize(self.f_proj(ef), p=2, dim=-1)

    def bag_forward(self, x_bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_bag: (B, K, L, C)
        b, k, length, c = x_bag.shape
        emb, zt, zf = self.encode_branches(x_bag.reshape(b * k, length, c))
        emb_b = emb.reshape(b, k, -1)
        a = self.attn_w(torch.tanh(self.attn_v(emb_b)) * torch.sigmoid(self.attn_u(emb_b)))
        w = torch.softmax(a, dim=1)
        bag_emb = (w * emb_b).sum(dim=1)
        return self.head(bag_emb).squeeze(-1), bag_emb, zt, zf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb, _, _ = self.encode_branches(x)
        return torch.sigmoid(self.head(emb)).squeeze(-1)


class _TS2VecBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.c1 = CausalConv1d(ch, ch, kernel_size=3, dilation=dilation)
        self.c2 = CausalConv1d(ch, ch, kernel_size=3, dilation=dilation)
        self.ln = nn.LayerNorm(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.c1(x)))
        h = self.drop(F.gelu(self.c2(h)))
        return self.ln((x + h).transpose(1, 2)).transpose(1, 2)


class R3TS2VecMIL(nn.Module):
    """Recipe 3: CausalRevIN + TS2Vec dilated encoder (SoftCLT pretrain -> MIL fine-tune)."""

    def __init__(
        self,
        n_features: int,
        ch: int = 48,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        proj_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.revin = CausalRevIN()
        self.stem = nn.Conv1d(n_features, ch, kernel_size=1)
        self.blocks = nn.Sequential(*[_TS2VecBlock(ch, d, dropout) for d in dilations])
        self.proj = nn.Linear(ch * 2, proj_dim)
        emb_dim = ch * 2
        self.attn_v = nn.Linear(emb_dim, 32)
        self.attn_u = nn.Linear(emb_dim, 32)
        self.attn_w = nn.Linear(32, 1)
        self.head = nn.Linear(emb_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(self.revin(x).transpose(1, 2)))
        return torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.encode(x)), p=2, dim=-1)

    def bag_logits(self, x_bag: torch.Tensor) -> torch.Tensor:
        b, k, length, c = x_bag.shape
        emb = self.encode(x_bag.reshape(b * k, length, c)).reshape(b, k, -1)
        a = self.attn_w(torch.tanh(self.attn_v(emb)) * torch.sigmoid(self.attn_u(emb)))
        bag_emb = (torch.softmax(a, dim=1) * emb).sum(dim=1)
        return self.head(bag_emb).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head(self.encode(x))).squeeze(-1)


# ---------------------------------------------------------------------------
# Contrastive, Entropy-Preserving & Drift-Invariance Losses
# ---------------------------------------------------------------------------

def logit_norm_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor,
    tau_l: float = 0.10,
) -> torch.Tensor:
    """LogitNorm-scaled BCE preventing overconfident ECE calibration collapse."""
    # For scalar binary logits, stabilize magnitude via tanh-like soft norm scaling
    scaled = logits / (torch.sqrt(logits * logits + 1.0) * tau_l + 1e-6) * 0.25
    return F.binary_cross_entropy_with_logits(scaled, targets, pos_weight=pos_weight)


def supcon_loss(z: torch.Tensor, y: torch.Tensor, tau: float = 0.15) -> torch.Tensor:
    """Supervised contrastive InfoNCE loss pulling same-class embeddings together."""
    if len(z) < 4:
        return z.sum() * 0.0
    zf = z.float()
    sim = torch.matmul(zf, zf.T) / tau
    eye = torch.eye(len(zf), device=zf.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    pos_mask = (y.unsqueeze(1) == y.unsqueeze(0)) & (~eye)
    valid = pos_mask.any(dim=1)
    if not valid.any():
        return zf.sum() * 0.0
    log_prob = F.log_softmax(sim, dim=1)
    pos_log_prob = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.float().sum(dim=1).clamp_min(1.0)
    return -pos_log_prob[valid].mean()


def koleo_entropy_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """DINOv2 KoLeo differential-entropy estimator maximizing NN hypersphere spacing."""
    if len(z) < 4:
        return z.sum() * 0.0
    zf = z.float()
    dots = torch.matmul(zf, zf.T)
    eye = torch.eye(len(zf), device=zf.device, dtype=torch.bool)
    dist2 = torch.clamp(2.0 - 2.0 * dots, min=0.0).masked_fill(eye, 1e4)
    nn_dist = torch.sqrt(dist2.min(dim=1).values + eps)
    return -torch.log(nn_dist + eps).mean()


def vicreg_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    inv_w: float = 1.0,
    var_w: float = 1.0,
    cov_w: float = 0.04,
) -> torch.Tensor:
    """VICReg invariance + variance + covariance decorrelation (prevents collapse)."""
    inv = F.mse_loss(z1, z2)
    z1c = z1 - z1.mean(dim=0, keepdim=True)
    z2c = z2 - z2.mean(dim=0, keepdim=True)
    std1 = torch.sqrt(z1c.var(dim=0) + 1e-4)
    std2 = torch.sqrt(z2c.var(dim=0) + 1e-4)
    var = 0.5 * (F.relu(1.0 - std1).mean() + F.relu(1.0 - std2).mean())
    n = max(1, len(z1) - 1)
    cov1 = (z1c.T @ z1c) / n
    cov2 = (z2c.T @ z2c) / n
    off1 = cov1 - torch.diag(torch.diag(cov1))
    off2 = cov2 - torch.diag(torch.diag(cov2))
    cov = 0.5 * ((off1 ** 2).mean() + (off2 ** 2).mean())
    return inv_w * inv + var_w * var + cov_w * cov


def deep_coral_loss(z_early: torch.Tensor, z_late: torch.Tensor) -> torch.Tensor:
    """Align mean & covariance between early-era and late-era normal embeddings."""
    if len(z_early) < 4 or len(z_late) < 4:
        return z_early.sum() * 0.0
    mu_diff = ((z_early.mean(dim=0) - z_late.mean(dim=0)) ** 2).mean()
    ce = (z_early - z_early.mean(dim=0, keepdim=True))
    cl = (z_late - z_late.mean(dim=0, keepdim=True))
    c_early = (ce.T @ ce) / max(1, len(z_early) - 1)
    c_late = (cl.T @ cl) / max(1, len(z_late) - 1)
    return mu_diff + ((c_early - c_late) ** 2).mean()


def alignment_uniformity_loss(z1: torch.Tensor, z2: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    """Wang & Isola (ICML 2020) hypersphere alignment + uniformity entropy term."""
    align = (z1 - z2).norm(p=2, dim=-1).pow(2).mean()
    sq_pdist = torch.pdist(z1, p=2).pow(2)
    unif = sq_pdist.mul(-t).exp().mean().log() if len(sq_pdist) else z1.sum() * 0.0
    return align + 0.15 * unif


def pairwise_rank_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pos = logits[y > 0.5]
    neg = logits[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return logits.sum() * 0.0
    return F.softplus(-(pos.unsqueeze(1) - neg.unsqueeze(0))).mean()


def tfc_infonce_loss(zt: torch.Tensor, zf: torch.Tensor, tau: float = 0.15) -> torch.Tensor:
    """Time-Frequency Consistency InfoNCE pulling same-window time & freq views together."""
    if len(zt) < 4:
        return zt.sum() * 0.0
    sim = torch.matmul(zt, zf.T) / tau
    labels = torch.arange(len(zt), device=zt.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
