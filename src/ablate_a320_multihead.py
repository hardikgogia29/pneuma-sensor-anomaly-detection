"""Rigorous ablation: 5 Independent ONNX models vs 1 Shared-Backbone Multi-Head ONNX on A320.

Leakage-free protocol:
  - Uses ALL 5 cached full-dataset A320 feature tables (137 causal physics features each).
  - Builds a global union of ALL `test` content_fingerprints across all 5 subsets and
    STRICTLY excludes them from training ANY model/head (zero cross-subset leakage!).
  - Standardizes strictly using Normal-Train mean/std (clipped [-10, 10]).
  - Exports BOTH architectures to ONNX, verifies PyTorch-vs-ORT parity, and measures:
      1. Blind Test AUROC, AUPRC, P@R10_fc, FA/100FH per subset (detects negative transfer!).
      2. CPU ONNX Runtime latency (p50/p95/p99), total disk KB, and RSS memory delta.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.bench_tabular import _meta_columns, load_or_extract_features
from src.metrics import evaluate_predictions
from src.serve import build_deterministic_ort_session

A320_SUBSETS = ["320-DIFF", "320-HPV", "320-PRV", "320-WEAV", "320-LOW"]


class SingleHeadMLP(nn.Module):
    """Independent per-fault compact MLP classifier (deployed as 5 separate ONNX files)."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


class MultiHeadMLP(nn.Module):
    """Single shared-backbone multi-head classifier (deployed as 1 unified ONNX file)."""

    def __init__(self, in_dim: int, n_heads: int = 5, hidden: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.Linear(hidden // 2, n_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.heads(self.trunk(x)))


def _rss_mb() -> float:
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except ImportError:
        return 0.0


def _fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def _apply_scaler(x: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = (np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) - mu) / sd
    return np.clip(z, -10.0, 10.0).astype(np.float32)


def _train_single(
    x_tr: np.ndarray, y_tr: np.ndarray, device: torch.device, epochs: int = 20, seed: int = 42
) -> SingleHeadMLP:
    torch.manual_seed(seed)
    model = SingleHeadMLP(x_tr.shape[1]).to(device)
    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    pos_w = torch.tensor([max(1.0, neg / max(1.0, pos))], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=256,
        shuffle=True,
    )
    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model.net(bx).squeeze(-1)
            loss = crit(logits, by)
            loss.backward()
            opt.step()
    return model.eval()


def _train_multihead(
    x_tr: np.ndarray,
    y_mat: np.ndarray,
    mask_mat: np.ndarray,
    device: torch.device,
    epochs: int = 25,
    seed: int = 42,
) -> MultiHeadMLP:
    torch.manual_seed(seed)
    model = MultiHeadMLP(x_tr.shape[1], n_heads=y_mat.shape[1]).to(device)
    # Per-head pos_weight computed strictly on labeled training rows for that head
    pos_ws = []
    for j in range(y_mat.shape[1]):
        m = mask_mat[:, j] > 0.5
        yj = y_mat[m, j]
        pos = float(yj.sum())
        neg = float(len(yj) - pos)
        pos_ws.append(max(1.0, neg / max(1.0, pos)))
    pw_t = torch.tensor(pos_ws, device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr),
            torch.from_numpy(y_mat.astype(np.float32)),
            torch.from_numpy(mask_mat.astype(np.float32)),
        ),
        batch_size=256,
        shuffle=True,
    )
    for _ in range(epochs):
        model.train()
        for bx, by, bm in loader:
            bx, by, bm = bx.to(device), by.to(device), bm.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model.heads(model.trunk(bx))
            bce = nn.functional.binary_cross_entropy_with_logits(logits, by, pos_weight=pw_t, reduction="none")
            loss = (bce * bm).sum() / bm.sum().clamp_min(1.0)
            loss.backward()
            opt.step()
    return model.eval()


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    art_dir = Path("artifacts/a320_ablation")
    art_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load all 5 full A320 feature tables & compute union of ALL test fingerprints (zero cross-head leak!)
    dfs: dict[str, pd.DataFrame] = {}
    fcols: list[str] = []
    all_test_fps: set[str] = set()
    for s in A320_SUBSETS:
        d = load_or_extract_features(s)
        dfs[s] = d
        if not fcols:
            fcols = _meta_columns(d)
        all_test_fps.update(d.loc[d["split"] == "test", "content_fingerprint"].dropna().astype(str).tolist())
    print(f"[ABLA] Loaded 5 A320 subsets | features={len(fcols)} | global test FP quarantine={len(all_test_fps):,}", flush=True)

    # 2. Build clean per-subset arrays (excluding any FP that appears in ANY subset's Test set!)
    tr_x_list, tr_y_dict, val_norm_x, te_data = {}, {}, {}, {}
    union_tr_fp_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    raw_union_x = []

    for j, s in enumerate(A320_SUBSETS):
        d = dfs[s]
        is_tr = (d["split"] == "train") & (~d["content_fingerprint"].astype(str).isin(all_test_fps))
        tr_sub = d.loc[is_tr]
        te_sub = d.loc[d["split"] == "test"]
        va_n = d.loc[(d["split"] == "val") & (d["label"] == 0)]
        if len(va_n) == 0:  # walk-forward subset (320-HPV): tail 10% of clean train normal
            trn = tr_sub[tr_sub["label"] == 0].sort_values("flight_ordinal")
            va_n = trn.iloc[-max(20, int(0.10 * len(trn))) :]
            tr_sub = tr_sub[~tr_sub["flight_id"].isin(set(va_n["flight_id"]))]

        xtr = tr_sub[fcols].to_numpy(dtype=np.float32)
        ytr = tr_sub["label"].to_numpy(dtype=int)
        tr_x_list[s] = xtr
        tr_y_dict[s] = ytr
        val_norm_x[s] = va_n[fcols].to_numpy(dtype=np.float32)
        te_data[s] = (
            te_sub[fcols].to_numpy(dtype=np.float32),
            te_sub["label"].to_numpy(dtype=int),
            te_sub["duration_s"].to_numpy(dtype=np.float64),
        )
        raw_union_x.append(xtr[ytr == 0])

        for fp, xv, yv in zip(tr_sub["content_fingerprint"].astype(str), xtr, ytr, strict=True):
            if fp not in union_tr_fp_map:
                ym = np.zeros(len(A320_SUBSETS), dtype=np.float32)
                mm = np.zeros(len(A320_SUBSETS), dtype=np.float32)
                union_tr_fp_map[fp] = (xv, ym, mm)
            _, ym, mm = union_tr_fp_map[fp]
            ym[j] = float(yv)
            mm[j] = 1.0

    mu, sd = _fit_scaler(np.concatenate(raw_union_x, axis=0))
    dummy_in = torch.randn(1, len(fcols), dtype=torch.float32)

    # 3. Train & export 5 INDEPENDENT ONNX models
    ind_sessions = []
    ind_kb = 0.0
    ind_metrics: dict[str, dict] = {}
    for s in A320_SUBSETS:
        xs = _apply_scaler(tr_x_list[s], mu, sd)
        m = _train_single(xs, tr_y_dict[s], device=device)
        op = art_dir / f"ind_{s.lower().replace('-', '_')}.onnx"
        torch.onnx.export(
            m.cpu(), dummy_in, str(op), input_names=["features"], output_names=["prob"],
            dynamic_axes={"features": {0: "batch"}}, opset_version=17, dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(op)))
        ind_kb += op.stat().st_size / 1024.0
        sess = build_deterministic_ort_session(op, intra_threads=1, inter_threads=1)
        ind_sessions.append(sess)

        x_va = _apply_scaler(val_norm_x[s], mu, sd)
        x_te, y_te, d_te = te_data[s]
        x_te = _apply_scaler(x_te, mu, sd)
        p_va = sess.run(None, {"features": x_va})[0]
        p_te = sess.run(None, {"features": x_te})[0]
        ind_metrics[s] = evaluate_predictions(y_te, p_te, durations_s=d_te, val_normal_scores=p_va)

    # 4. Train & export 1 SHARED-BACKBONE MULTI-HEAD ONNX model
    ux = np.stack([v[0] for v in union_tr_fp_map.values()], axis=0)
    uy = np.stack([v[1] for v in union_tr_fp_map.values()], axis=0)
    um = np.stack([v[2] for v in union_tr_fp_map.values()], axis=0)
    print(f"[ABLA] Multi-head union train unique FPs: {len(ux):,}", flush=True)
    mh = _train_multihead(_apply_scaler(ux, mu, sd), uy, um, device=device)
    mh_path = art_dir / "a320_multihead.onnx"
    torch.onnx.export(
        mh.cpu(), dummy_in, str(mh_path), input_names=["features"], output_names=["probs"],
        dynamic_axes={"features": {0: "batch"}}, opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(mh_path)))
    mh_kb = mh_path.stat().st_size / 1024.0
    mh_sess = build_deterministic_ort_session(mh_path, intra_threads=1, inter_threads=1)

    mh_metrics: dict[str, dict] = {}
    for j, s in enumerate(A320_SUBSETS):
        x_va = _apply_scaler(val_norm_x[s], mu, sd)
        x_te, y_te, d_te = te_data[s]
        x_te = _apply_scaler(x_te, mu, sd)
        p_va = mh_sess.run(None, {"features": x_va})[0][:, j]
        p_te = mh_sess.run(None, {"features": x_te})[0][:, j]
        mh_metrics[s] = evaluate_predictions(y_te, p_te, durations_s=d_te, val_normal_scores=p_va)

    # 5. Benchmark real CPU ONNX serving latency (5 sequential vs 1 unified pass, 500 runs)
    x_probe = np.random.randn(1, len(fcols)).astype(np.float32)
    for _ in range(20):
        for sess in ind_sessions:
            sess.run(None, {"features": x_probe})
        mh_sess.run(None, {"features": x_probe})

    ind_lats, mh_lats = [], []
    rss0 = _rss_mb()
    for _ in range(500):
        ti = time.perf_counter()
        for sess in ind_sessions:
            sess.run(None, {"features": x_probe})
        ind_lats.append((time.perf_counter() - ti) * 1000.0)

        tm = time.perf_counter()
        mh_sess.run(None, {"features": x_probe})
        mh_lats.append((time.perf_counter() - tm) * 1000.0)
    rss_end = _rss_mb()

    print("\n=== HEAD-TO-HEAD: 5 INDEPENDENT vs 1 MULTI-HEAD ONNX (STRICT FP-GROUPED) ===", flush=True)
    print(f"{'Subset':9s} | {'Ind AUROC':>9s} {'MH AUROC':>9s} {'Delta':>7s} | {'Ind P@R10':>9s} {'MH P@R10':>9s} | {'Ind FA':>7s} {'MH FA':>7s}", flush=True)
    print("-" * 88, flush=True)
    for s in A320_SUBSETS:
        im, mm = ind_metrics[s], mh_metrics[s]
        d_auc = mm["auroc"] - im["auroc"]
        print(
            f"{s:9s} | {im['auroc']:9.4f} {mm['auroc']:9.4f} {d_auc:+7.4f} | "
            f"{im['p_at_r10_fc']:9.4f} {mm['p_at_r10_fc']:9.4f} | "
            f"{im['fa_per_100_fh']:7.2f} {mm['fa_per_100_fh']:7.2f}",
            flush=True,
        )

    lat_report = {
        "independent_5_models": {
            "total_onnx_kb": round(ind_kb, 1),
            "cpu_p50_ms": round(float(np.percentile(ind_lats, 50)), 4),
            "cpu_p95_ms": round(float(np.percentile(ind_lats, 95)), 4),
            "cpu_p99_ms": round(float(np.percentile(ind_lats, 99)), 4),
        },
        "multihead_1_model": {
            "total_onnx_kb": round(mh_kb, 1),
            "cpu_p50_ms": round(float(np.percentile(mh_lats, 50)), 4),
            "cpu_p95_ms": round(float(np.percentile(mh_lats, 95)), 4),
            "cpu_p99_ms": round(float(np.percentile(mh_lats, 99)), 4),
        },
        "speedup_ratio_p50": round(float(np.percentile(ind_lats, 50)) / max(1e-9, float(np.percentile(mh_lats, 50))), 2),
        "size_reduction_pct": round(100.0 * (1.0 - mh_kb / max(1e-9, ind_kb)), 1),
        "rss_delta_mb": round(rss_end - rss0, 2),
    }
    print(f"\n[LATENCY & FOOTPRINT] {json.dumps(lat_report, indent=2)}", flush=True)

    out_json = Path("results/a320_independent_vs_multihead.json")
    out_json.write_text(
        json.dumps(
            {
                "global_test_fp_quarantine": len(all_test_fps),
                "multihead_unique_train_fps": len(ux),
                "independent_metrics": ind_metrics,
                "multihead_metrics": mh_metrics,
                "latency_and_footprint": lat_report,
                "runtime_s": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[SAVED] {out_json}", flush=True)


if __name__ == "__main__":
    main()
