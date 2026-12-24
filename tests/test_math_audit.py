"""Math audit unit tests for Recipes 1–3: forward shapes, causality, loss math & backprop grads."""

from __future__ import annotations

import math

import torch

from src.models.contrastive_recipes import (
    CausalRevIN,
    R1RevINConvNeXt,
    R2StaticDFTTFC,
    R3TS2VecMIL,
    StaticDFTMagnitude,
    alignment_uniformity_loss,
    deep_coral_loss,
    koleo_entropy_loss,
    logit_norm_bce,
    pairwise_rank_loss,
    supcon_loss,
    tfc_infonce_loss,
    vicreg_loss,
)


def test_causal_revin_removes_dc_shift_and_preserves_shape():
    torch.manual_seed(0)
    x = torch.randn(4, 64, 8)
    revin = CausalRevIN()
    y1 = revin(x)
    y2 = revin(x + 123.45)  # large DC era shift
    assert y1.shape == x.shape
    assert torch.allclose(y1, y2, atol=1e-4)
    assert torch.allclose(y1.mean(dim=1), torch.zeros(4, 8), atol=1e-4)


def test_static_dft_recovers_exact_sine_peak():
    seq_len = 128
    freq_bin = 10
    t = torch.arange(seq_len, dtype=torch.float32)
    wave = torch.sin(2.0 * math.pi * freq_bin * t / seq_len).reshape(1, seq_len, 1)
    dft = StaticDFTMagnitude(seq_len=seq_len, n_freqs=32)
    mag = dft(wave)  # (1, 1, 32), bins are 1..32
    peak_bin = int(mag[0, 0].argmax().item()) + 1
    assert peak_bin == freq_bin
    assert torch.isfinite(mag).all()


def test_losses_finite_and_backprop_gradients_exist():
    torch.manual_seed(42)
    raw1 = torch.randn(16, 32, requires_grad=True)
    raw2 = torch.randn(16, 32, requires_grad=True)
    z1 = torch.nn.functional.normalize(raw1, dim=-1)
    z2 = torch.nn.functional.normalize(raw2, dim=-1)
    logits = torch.randn(16, requires_grad=True)
    y = torch.tensor([0, 1] * 8, dtype=torch.float32)
    pw = torch.tensor([1.0])

    losses = [
        logit_norm_bce(logits, y, pw),
        supcon_loss(z1, y, tau=0.15),
        koleo_entropy_loss(z1),
        vicreg_loss(z1, z2),
        deep_coral_loss(z1[:8], z1[8:]),
        alignment_uniformity_loss(z1, z2),
        pairwise_rank_loss(logits, y),
        tfc_infonce_loss(z1, z2),
    ]
    for loss in losses:
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    total = sum(losses)
    total.backward()
    assert raw1.grad is not None and torch.isfinite(raw1.grad).all()
    assert raw2.grad is not None and torch.isfinite(raw2.grad).all()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_recipe_models_forward_and_backprop():
    torch.manual_seed(1)
    x = torch.randn(4, 128, 14)
    x_bag = torch.randn(4, 3, 128, 14)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])
    pw = torch.tensor([1.0])

    # Recipe 1
    m1 = R1RevINConvNeXt(14, ch=16, n_blocks=2)
    l1, z1 = m1.logits_and_proj(x)
    assert l1.shape == (4,) and z1.shape == (4, 64)
    assert torch.allclose(z1.norm(dim=-1), torch.ones(4), atol=1e-4)
    (logit_norm_bce(l1, y, pw) + supcon_loss(z1, y) + koleo_entropy_loss(z1)).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m1.parameters())
    assert (0.0 <= m1(x)).all() and (m1(x) <= 1.0).all()

    # Recipe 2
    m2 = R2StaticDFTTFC(14, seq_len=128, ch=16, n_blocks=2)
    l2, be, zt, zf = m2.bag_forward(x_bag)
    assert l2.shape == (4,) and be.shape == (4, 64)
    (logit_norm_bce(l2, y, pw) + tfc_infonce_loss(zt, zf) + vicreg_loss(zt, zf)).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m2.parameters())
    assert m2(x).shape == (4,)

    # Recipe 3
    m3 = R3TS2VecMIL(14, ch=16, dilations=(1, 2))
    l3 = m3.bag_logits(x_bag)
    assert l3.shape == (4,)
    (logit_norm_bce(l3, y, pw) + pairwise_rank_loss(l3, y)).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m3.parameters())
    assert m3(x).shape == (4,)
