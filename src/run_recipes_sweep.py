"""Full sweep for Recipes 1, 2, and 3 across depth, width, epochs, and LR on RTX 3050.

Targets `321-WEAV` and `787-CAC` with strict flight-level chronological splits:
  - Train -> Normal-Val P95 calibration (zero training-accuracy reporting!)
  - Checkpoint `.pt` -> reload from disk -> export `.onnx` w/ `onnx.checker` & parity gate
  - Blind evaluation strictly via deterministic CPU ONNX Runtime (`intra_op=1, inter_op=1`)
  - Reports `AUROC`, `P@R10_fc`, `FA/100FH`, `Brier`, `ECE`, `PSI`, `onnx_kb`, `cpu_p99_ms`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import (
    brier_score,
    evaluate_predictions,
    expected_calibration_error,
    psi_score,
)
from src.models.contrastive_recipes import (
    R1RevINConvNeXt,
    R2StaticDFTTFC,
    R3TS2VecMIL,
    alignment_uniformity_loss,
    deep_coral_loss,
    koleo_entropy_loss,
    logit_norm_bce,
    pairwise_rank_loss,
    supcon_loss,
    tfc_infonce_loss,
    vicreg_loss,
)
from src.run_10_models import _load_subset_cache
from src.serve import build_deterministic_ort_session, sha256_file


def _augment_window(x: torch.Tensor) -> torch.Tensor:
    """Mild physics-preserving noise + random scale jitter for contrastive views."""
    noise = torch.randn_like(x) * 0.05
    scale = 1.0 + (torch.rand(x.shape[0], 1, x.shape[2], device=x.device) - 0.5) * 0.1
    return x * scale + noise


def _export_eval_ort(
    subset: str,
    tag: str,
    model: torch.nn.Module,
    seq_len: int,
    n_ch: int,
    va_b: np.ndarray,
    te_b: np.ndarray,
    te_y: np.ndarray,
    te_d: np.ndarray,
    art_dir: Path,
    pool_pct: float = 80.0,
) -> dict[str, object]:
    pt_path = art_dir / f"{tag}.pt"
    torch.save(model.state_dict(), pt_path)
    model.eval().cpu()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))

    dummy = torch.randn(1, seq_len, n_ch, dtype=torch.float32)
    with torch.no_grad():
        ref = model(dummy).numpy()
    op = art_dir / f"{tag}.onnx"
    torch.onnx.export(
        model, dummy, str(op), input_names=["window"], output_names=["prob"],
        dynamic_axes={"window": {0: "batch"}}, opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(op)))
    sess = build_deterministic_ort_session(op, intra_threads=1, inter_threads=1)
    ort_ref = sess.run(None, {"window": dummy.numpy()})[0]
    diff = float(np.max(np.abs(ref - ort_ref)))
    if diff >= 1e-3:
        raise RuntimeError(f"Parity failed for {tag}: max_diff={diff}")

    xd = np.random.randn(1, seq_len, n_ch).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"window": xd})
    lats = []
    for _ in range(60):
        tl = time.perf_counter()
        sess.run(None, {"window": xd})
        lats.append((time.perf_counter() - tl) * 1000.0)

    def _score(bags: np.ndarray) -> np.ndarray:
        bn, bk, bl, bc = bags.shape
        flat = bags.reshape(bn * bk, bl, bc)
        out = np.empty(bn * bk, dtype=np.float64)
        for st in range(0, len(flat), 256):
            out[st : st + 256] = sess.run(None, {"window": flat[st : st + 256]})[0].reshape(-1)
        return np.percentile(out.reshape(bn, bk), pool_pct, axis=1)

    va_s = _score(va_b)
    te_s = _score(te_b)
    m = evaluate_predictions(te_y, te_s, durations_s=te_d, val_normal_scores=va_s)
    m["brier"] = round(brier_score(te_y, te_s), 5)
    m["ece"] = round(expected_calibration_error(te_y, te_s, n_bins=10), 5)
    m["psi"] = round(psi_score(va_s, te_s[te_y == 0], n_bins=10), 4)
    return {
        "subset": subset,
        "tag": tag,
        "onnx_kb": round(op.stat().st_size / 1024.0, 1),
        "onnx_sha256": sha256_file(op)[:12],
        "parity_max_abs_diff": round(diff, 7),
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 3),
        "cpu_p99_ms": round(float(np.percentile(lats, 99)), 3),
        "test_metrics": m,
    }


def run_recipe1(
    subset: str, tag: str, tr_b, tr_y, va_b, te_b, te_y, te_d,
    ch: int, n_blocks: int, epochs: int, lr: float, tau: float, koleo_w: float,
    device: torch.device, art_dir: Path, seed: int = 42,
) -> dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    _, _, length, c = tr_b.shape
    xw = tr_b.reshape(-1, length, c)
    yw = np.repeat(tr_y, tr_b.shape[1]).astype(np.float32)
    pw = torch.tensor([max(1.0, float((tr_y == 0).sum()) / max(1.0, float(tr_y.sum())))], device=device)

    model = R1RevINConvNeXt(c, ch=ch, n_blocks=n_blocks, dropout=0.25).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(torch.from_numpy(xw), torch.from_numpy(yw)), batch_size=256, shuffle=True)

    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits, z = model.logits_and_proj(bx)
            loss = logit_norm_bce(logits, by, pw, tau_l=0.10)
            loss = loss + 0.30 * supcon_loss(z, by, tau=tau) + koleo_w * koleo_entropy_loss(z)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    res = _export_eval_ort(subset, tag, model, length, c, va_b, te_b, te_y, te_d, art_dir, pool_pct=80.0)
    res.update({"recipe": "R1_SupCon_KoLeo_LogitNorm", "n_params": n_params, "epochs": epochs, "lr": lr, "runtime_s": round(time.perf_counter() - t0, 1)})
    tm = res["test_metrics"]
    print(f"  [R1] {subset:8s} {tag:24s} | p={n_params:7,d} ep={epochs:2d} | AUROC={tm['auroc']:.4f} P@R10={tm['p_at_r10_fc']:.4f} FA={tm['fa_per_100_fh']:5.2f} ECE={tm['ece']:.3f} PSI={tm['psi']:.2f} p99={res['cpu_p99_ms']:.3f}ms", flush=True)
    return res


def run_recipe2(
    subset: str, tag: str, tr_b, tr_y, va_b, te_b, te_y, te_d,
    ch: int, n_blocks: int, epochs: int, lr: float, coral_w: float,
    device: torch.device, art_dir: Path, seed: int = 42,
) -> dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    n, _, length, c = tr_b.shape
    is_late = np.zeros(n, dtype=np.float32)
    is_late[n // 2 :] = 1.0  # first half vs second half of train for Deep CORAL era alignment
    pw = torch.tensor([max(1.0, float((tr_y == 0).sum()) / max(1.0, float(tr_y.sum())))], device=device)

    model = R2StaticDFTTFC(c, seq_len=length, ch=ch, n_blocks=n_blocks, dropout=0.25).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(tr_b), torch.from_numpy(tr_y.astype(np.float32)), torch.from_numpy(is_late)),
        batch_size=48, shuffle=True,
    )

    for _ in range(epochs):
        model.train()
        for bx, by, bl in loader:
            bx, by, bl = bx.to(device, non_blocking=True), by.to(device, non_blocking=True), bl.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits, bag_emb, zt, zf = model.bag_forward(bx)
            loss = logit_norm_bce(logits, by, pw, tau_l=0.10) + 0.35 * pairwise_rank_loss(logits, by)
            loss = loss + 0.25 * tfc_infonce_loss(zt, zf, tau=0.15) + 0.15 * vicreg_loss(zt, zf)
            norm_mask = by <= 0.5
            z_early = bag_emb[norm_mask & (bl < 0.5)]
            z_late = bag_emb[norm_mask & (bl >= 0.5)]
            loss = loss + coral_w * deep_coral_loss(z_early, z_late)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    res = _export_eval_ort(subset, tag, model, length, c, va_b, te_b, te_y, te_d, art_dir, pool_pct=90.0)
    res.update({"recipe": "R2_StaticDFT_TFC_VICReg_CORAL", "n_params": n_params, "epochs": epochs, "lr": lr, "runtime_s": round(time.perf_counter() - t0, 1)})
    tm = res["test_metrics"]
    print(f"  [R2] {subset:8s} {tag:24s} | p={n_params:7,d} ep={epochs:2d} | AUROC={tm['auroc']:.4f} P@R10={tm['p_at_r10_fc']:.4f} FA={tm['fa_per_100_fh']:5.2f} ECE={tm['ece']:.3f} PSI={tm['psi']:.2f} p99={res['cpu_p99_ms']:.3f}ms", flush=True)
    return res


def run_recipe3(
    subset: str, tag: str, tr_b, tr_y, va_b, te_b, te_y, te_d,
    ch: int, dilations: tuple[int, ...], pre_ep: int, ft_ep: int, lr: float,
    device: torch.device, art_dir: Path, seed: int = 42,
) -> dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    _, _, length, c = tr_b.shape
    model = R3TS2VecMIL(c, ch=ch, dilations=dilations, dropout=0.25).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # Stage A: Healthy-only contrastive pretraining with AlignUnif + KoLeo entropy
    norm_wins = tr_b[tr_y == 0].reshape(-1, length, c)
    pre_loader = DataLoader(TensorDataset(torch.from_numpy(norm_wins)), batch_size=256, shuffle=True)
    opt_pre = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    for _ in range(pre_ep):
        model.train()
        for (bx,) in pre_loader:
            bx = bx.to(device, non_blocking=True)
            opt_pre.zero_grad(set_to_none=True)
            z1 = model.project(_augment_window(bx))
            z2 = model.project(_augment_window(bx))
            loss = alignment_uniformity_loss(z1, z2, t=2.0) + 0.10 * koleo_entropy_loss(z1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_pre.step()

    # Stage B: MIL flight-bag fine-tuning with LogitNorm-BCE + PairRank
    pw = torch.tensor([max(1.0, float((tr_y == 0).sum()) / max(1.0, float(tr_y.sum())))], device=device)
    opt_ft = torch.optim.AdamW(model.parameters(), lr=lr * 0.5, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=ft_ep)
    ft_loader = DataLoader(
        TensorDataset(torch.from_numpy(tr_b), torch.from_numpy(tr_y.astype(np.float32))),
        batch_size=48, shuffle=True,
    )
    for _ in range(ft_ep):
        model.train()
        for bx, by in ft_loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            opt_ft.zero_grad(set_to_none=True)
            logits = model.bag_logits(bx)
            loss = logit_norm_bce(logits, by, pw, tau_l=0.10) + 0.35 * pairwise_rank_loss(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_ft.step()
        sched.step()

    res = _export_eval_ort(subset, tag, model, length, c, va_b, te_b, te_y, te_d, art_dir, pool_pct=90.0)
    res.update({"recipe": "R3_SoftCLT_Pretrain_MIL", "n_params": n_params, "pre_epochs": pre_ep, "ft_epochs": ft_ep, "lr": lr, "runtime_s": round(time.perf_counter() - t0, 1)})
    tm = res["test_metrics"]
    print(f"  [R3] {subset:8s} {tag:24s} | p={n_params:7,d} pre={pre_ep:2d}+ft={ft_ep:2d} | AUROC={tm['auroc']:.4f} P@R10={tm['p_at_r10_fc']:.4f} FA={tm['fa_per_100_fh']:5.2f} ECE={tm['ece']:.3f} PSI={tm['psi']:.2f} p99={res['cpu_p99_ms']:.3f}ms", flush=True)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    for sub in ("321-WEAV", "787-CAC"):
        print(f"\n========== [RECIPES 1-3 FULL SWEEP] {sub} ==========", flush=True)
        _, tr_b, tr_y, va_b, te_b, te_y, te_d = _load_subset_cache(sub, seed=42)
        art_dir = Path("artifacts/recipes123") / sub.lower().replace("-", "_")
        art_dir.mkdir(parents=True, exist_ok=True)

        # Recipe 1 sweep (depth / width / epochs / tau / KoLeo)
        for tag, ch, nb, ep, lr, tau, kw in (
            ("r1_L4_c48_ep10", 48, 4, 10, 1e-3, 0.15, 0.10),
            ("r1_L4_c96_ep20", 96, 4, 20, 5e-4, 0.15, 0.10),
            ("r1_L6_c48_ep20_t01", 48, 6, 20, 5e-4, 0.10, 0.15),
        ):
            all_rows.append(run_recipe1(sub, tag, tr_b, tr_y, va_b, te_b, te_y, te_d, ch, nb, ep, lr, tau, kw, device, art_dir))

        # Recipe 2 sweep (Static DFT TF-C + VICReg + Deep CORAL)
        for tag, ch, nb, ep, lr, cw in (
            ("r2_L4_c48_ep12", 48, 4, 12, 1e-3, 0.20),
            ("r2_L4_c64_ep20_c05", 64, 4, 20, 5e-4, 0.50),
            ("r2_L6_c48_ep20", 48, 6, 20, 5e-4, 0.20),
        ):
            all_rows.append(run_recipe2(sub, tag, tr_b, tr_y, va_b, te_b, te_y, te_d, ch, nb, ep, lr, cw, device, art_dir))

        # Recipe 3 sweep (Healthy Pretrain -> MIL fine-tune)
        for tag, ch, dils, pre_ep, ft_ep, lr in (
            ("r3_d4_c48_p6f10", 48, (1, 2, 4, 8), 6, 10, 1e-3),
            ("r3_d4_c64_p10f16", 64, (1, 2, 4, 8), 10, 16, 5e-4),
            ("r3_d5_c48_p10f20", 48, (1, 2, 4, 8, 16), 10, 20, 5e-4),
        ):
            all_rows.append(run_recipe3(sub, tag, tr_b, tr_y, va_b, te_b, te_y, te_d, ch, dils, pre_ep, ft_ep, lr, device, art_dir))

    out_p = Path("results/recipes_123_sweep.json")
    out_p.parent.mkdir(exist_ok=True)
    out_p.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\n[RECIPES 1-3 DONE] {len(all_rows)} models saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
