"""Depth / width / epochs / LR sweep on our two best raw 1 Hz ONNX architectures.

Evaluates the exact **Accuracy vs. Depth vs. CPU Latency Pareto curve** strictly via
blind deterministic CPU ONNX Runtime (zero training-accuracy reporting, zero Test peeking):
  - `787-CAC`: `M05ConvNeXt1D` depth {2, 4, 6, 8}, channels {48, 96}, epochs {8, 20, 30}, lr {1e-3, 5e-4}
  - `321-WEAV`: `CausalTCN` (BatchNorm) depth {2, 4, 6}, channels {48, 96}, epochs {8, 20, 30}, lr {1e-3, 5e-4}
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import (
    brier_score,
    evaluate_predictions,
    expected_calibration_error,
    psi_score,
)
from src.models.causal_conv import CausalTCN
from src.models.suite10 import M05ConvNeXt1D
from src.run_10_models import _load_subset_cache
from src.serve import build_deterministic_ort_session, sha256_file


def _train_export_eval(
    subset: str,
    tag: str,
    model: nn.Module,
    tr_b: np.ndarray,
    tr_y: np.ndarray,
    va_b: np.ndarray,
    te_b: np.ndarray,
    te_y: np.ndarray,
    te_d: np.ndarray,
    epochs: int,
    lr: float,
    device: torch.device,
    art_dir: Path,
    seed: int = 42,
) -> dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    n, k, length, c = tr_b.shape
    xw = tr_b.reshape(n * k, length, c)
    yw = np.repeat(tr_y, k).astype(np.float32)

    pos = float(tr_y.sum())
    neg = float(len(tr_y) - pos)
    pw = torch.tensor([max(1.0, neg / max(1.0, pos))], device=device)

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(torch.from_numpy(xw), torch.from_numpy(yw)), batch_size=256, shuffle=True)

    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model.logits(bx)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, by, pos_weight=pw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    # Checkpoint .pt -> reload -> export ONNX -> parity gate -> blind ORT test
    pt_path = art_dir / f"{tag}.pt"
    torch.save(model.state_dict(), pt_path)
    model.eval().cpu()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))

    dummy = torch.randn(1, length, c, dtype=torch.float32)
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

    xd = np.random.randn(1, length, c).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"window": xd})
    lats = []
    for _ in range(80):
        tl = time.perf_counter()
        sess.run(None, {"window": xd})
        lats.append((time.perf_counter() - tl) * 1000.0)

    def _score(bags: np.ndarray) -> np.ndarray:
        bn, bk, bl, bc = bags.shape
        flat = bags.reshape(bn * bk, bl, bc)
        out = np.empty(bn * bk, dtype=np.float64)
        for st in range(0, len(flat), 256):
            out[st : st + 256] = sess.run(None, {"window": flat[st : st + 256]})[0].reshape(-1)
        return np.percentile(out.reshape(bn, bk), 75.0, axis=1)

    va_s = _score(va_b)
    te_s = _score(te_b)
    m = evaluate_predictions(te_y, te_s, durations_s=te_d, val_normal_scores=va_s)
    m["brier"] = round(brier_score(te_y, te_s), 5)
    m["ece"] = round(expected_calibration_error(te_y, te_s, n_bins=10), 5)
    m["psi"] = round(psi_score(va_s, te_s[te_y == 0], n_bins=10), 4)

    rec = {
        "subset": subset,
        "tag": tag,
        "n_params": n_params,
        "epochs": epochs,
        "lr": lr,
        "onnx_kb": round(op.stat().st_size / 1024.0, 1),
        "onnx_sha256": sha256_file(op)[:12],
        "parity_max_abs_diff": round(diff, 7),
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 3),
        "cpu_p99_ms": round(float(np.percentile(lats, 99)), 3),
        "runtime_s": round(time.perf_counter() - t0, 1),
        "test_metrics": m,
    }
    print(
        f"  [{subset:8s}] {tag:28s} | params={n_params:7,d} | ep={epochs:2d} lr={lr:.0e} | "
        f"AUROC={m['auroc']:.4f} | P@R10={m['p_at_r10_fc']:.4f} | FA={m['fa_per_100_fh']:5.2f} | "
        f"ECE={m['ece']:.3f} | PSI={m['psi']:.2f} | {rec['onnx_kb']:5.1f}KB | p99={rec['cpu_p99_ms']:.3f}ms",
        flush=True,
    )
    return rec


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    art_dir = Path("artifacts/depth_epoch_sweep")
    art_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []

    # 1. 787-CAC: M05_ConvNeXt1D depth/width/epochs/LR Pareto sweep
    _, tr_b, tr_y, va_b, te_b, te_y, te_d = _load_subset_cache("787-CAC", seed=42)
    n_ch = tr_b.shape[-1]
    cac_grid = [
        ("cnxt_L2_c48_ep8", 2, 48, 8, 1e-3),
        ("cnxt_L4_c48_ep8", 4, 48, 8, 1e-3),
        ("cnxt_L4_c48_ep20", 4, 48, 20, 5e-4),
        ("cnxt_L4_c96_ep20", 4, 96, 20, 5e-4),
        ("cnxt_L6_c48_ep20", 6, 48, 20, 5e-4),
        ("cnxt_L8_c48_ep30", 8, 48, 30, 5e-4),
    ]
    print("\n=== DEPTH/WIDTH/EPOCH SWEEP: 787-CAC (ConvNeXt-1D) ===", flush=True)
    for tag, nb, ch, ep, lr in cac_grid:
        m = M05ConvNeXt1D(n_ch, ch=ch, n_blocks=nb, dropout=0.25)
        all_rows.append(_train_export_eval("787-CAC", tag, m, tr_b, tr_y, va_b, te_b, te_y, te_d, ep, lr, device, art_dir))

    # 2. 321-WEAV: CausalTCN (BatchNorm) depth/width/epochs/LR Pareto sweep
    _, tr_b, tr_y, va_b, te_b, te_y, te_d = _load_subset_cache("321-WEAV", seed=42)
    n_ch = tr_b.shape[-1]
    weav_grid = [
        ("tcn_d2_c48_ep8", (1, 2), 48, 8, 1e-3),
        ("tcn_d4_c48_ep8", (1, 2, 4, 8), 48, 8, 1e-3),
        ("tcn_d4_c48_ep20", (1, 2, 4, 8), 48, 20, 5e-4),
        ("tcn_d4_c96_ep20", (1, 2, 4, 8), 96, 20, 5e-4),
        ("tcn_d5_c48_ep20", (1, 2, 4, 8, 16), 48, 20, 5e-4),
        ("tcn_d6_c48_ep30", (1, 2, 4, 8, 16, 32), 48, 30, 5e-4),
    ]
    print("\n=== DEPTH/WIDTH/EPOCH SWEEP: 321-WEAV (BatchNorm CausalTCN) ===", flush=True)
    for tag, dils, ch, ep, lr in weav_grid:
        m = CausalTCN(n_ch, channels=ch, dilations=dils, dropout=0.25)
        all_rows.append(_train_export_eval("321-WEAV", tag, m, tr_b, tr_y, va_b, te_b, te_y, te_d, ep, lr, device, art_dir))

    out_p = Path("results/depth_epoch_sweep.json")
    out_p.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\n[SWEEP SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
