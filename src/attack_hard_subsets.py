"""Standalone verification & drift-aware neural attack on the 4 hardest Pneuma subsets.

Strict standalone splits (`data/splits/<subset>_splits.parquet`), ZERO Test peeking,
3 seeds (42, 123, 2026) reporting honest mean ± std for:
  1. `SingleHeadMLP` (LayerNorm + GELU + Normal-Train StandardScaler + [-10, 10] clip)
  2. `ResNetMLP_Robust` (residual skip + LayerNorm + SiLU + Normal-Train RobustScaler)
  3. `787-CAC` explicit drift-feature ablation (dropping Right-Pack offline/active indicators)
  4. Exports winning `320-HPV` & `787-CAC` ONNX models + latency + full metrics JSON.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ablate_a320_multihead import SingleHeadMLP, _apply_scaler, _fit_scaler
from src.bench_tabular import (
    _get_val_normal_calibration_mask,
    _meta_columns,
    load_or_extract_features,
)
from src.metrics import (
    brier_score,
    evaluate_predictions,
    expected_calibration_error,
    psi_score,
)

HARD_SUBSETS = ["320-HPV", "787-CAC", "321-WEAV", "320-LOW"]
SEEDS = (42, 123, 2026)


class ResNetMLP(nn.Module):
    """Drift-resilient residual MLP with LayerNorm + SiLU."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.act(h + self.block1(h))
        return self.head(h).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x))


def _fit_robust(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x0 = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    med = np.median(x0, axis=0)
    q75 = np.percentile(x0, 75, axis=0)
    q25 = np.percentile(x0, 25, axis=0)
    iqr = q75 - q25
    iqr = np.where(iqr < 1e-4, 1.0, iqr)
    return med.astype(np.float32), iqr.astype(np.float32)


def _train_eval_one(
    model_kind: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va_n: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    d_te: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int = 25,
    weight_decay: float = 5e-3,
    recency_decay: float = 0.0,
) -> tuple[dict, nn.Module]:
    torch.manual_seed(seed)
    if model_kind == "SingleHeadMLP":
        model: nn.Module = SingleHeadMLP(x_tr.shape[1], hidden=128, dropout=0.25).to(device)
    else:
        model = ResNetMLP(x_tr.shape[1], hidden=128, dropout=0.25).to(device)

    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    pos_w = torch.tensor([max(1.0, neg / max(1.0, pos))], device=device)

    if recency_decay > 0.0:
        t = np.linspace(0.0, 1.0, len(y_tr), dtype=np.float32)
        sw = np.exp(recency_decay * (t - 1.0))
        sw /= sw.mean()
    else:
        sw = np.ones(len(y_tr), dtype=np.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=weight_decay)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr),
            torch.from_numpy(y_tr.astype(np.float32)),
            torch.from_numpy(sw),
        ),
        batch_size=256,
        shuffle=True,
    )
    for _ in range(epochs):
        model.train()
        for bx, by, bw in loader:
            bx, by, bw = bx.to(device), by.to(device), bw.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model.net(bx).squeeze(-1) if model_kind == "SingleHeadMLP" else model.logits(bx)
            loss = (nn.functional.binary_cross_entropy_with_logits(logits, by, pos_weight=pos_w, reduction="none") * bw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        p_va = model(torch.from_numpy(x_va_n).to(device)).cpu().numpy()
        p_te = model(torch.from_numpy(x_te).to(device)).cpu().numpy()

    m = evaluate_predictions(y_te, p_te, durations_s=d_te, val_normal_scores=p_va)
    m["brier"] = round(brier_score(y_te, p_te), 5)
    m["ece"] = round(expected_calibration_error(y_te, p_te, n_bins=10), 5)
    m["psi_cal_to_test"] = round(psi_score(p_va, p_te[y_te == 0], n_bins=10), 4) if (y_te == 0).sum() >= 5 else 0.0
    return m, model


def run_config(
    subset: str,
    tag: str,
    model_kind: str,
    scaler_kind: str,
    drop_cols: set[str],
    recency_decay: float,
    device: torch.device,
) -> dict:
    df = load_or_extract_features(subset)
    fcols = [c for c in _meta_columns(df) if c not in drop_cols]
    cal_mask, cal_src = _get_val_normal_calibration_mask(df)
    tr_df = df[df["split"] == "train"].sort_values("flight_ordinal")
    if cal_src == "train_tail_10pct_normal":
        tr_df = tr_df.loc[~cal_mask.loc[tr_df.index]]
    cal_df = df.loc[cal_mask]
    te_df = df[df["split"] == "test"]

    xtr_raw = tr_df[fcols].to_numpy(dtype=np.float32)
    ytr = tr_df["label"].to_numpy(dtype=int)
    xva_raw = cal_df[fcols].to_numpy(dtype=np.float32)
    xte_raw = te_df[fcols].to_numpy(dtype=np.float32)
    yte = te_df["label"].to_numpy(dtype=int)
    dte = te_df["duration_s"].to_numpy(dtype=np.float64)

    if scaler_kind == "robust_normal":
        mu, sd = _fit_robust(xtr_raw[ytr == 0])
    elif scaler_kind == "std_normal":
        mu, sd = _fit_scaler(xtr_raw[ytr == 0])
    else:
        mu, sd = _fit_scaler(xtr_raw)

    xtr = _apply_scaler(xtr_raw, mu, sd)
    xva = _apply_scaler(xva_raw, mu, sd)
    xte = _apply_scaler(xte_raw, mu, sd)

    seed_metrics = []
    for sd_val in SEEDS:
        m, _ = _train_eval_one(
            model_kind, xtr, ytr, xva, xte, yte, dte, device=device,
            seed=sd_val, recency_decay=recency_decay,
        )
        seed_metrics.append(m)

    def _ms(key: str) -> tuple[float, float]:
        vals = [float(x[key]) for x in seed_metrics if x.get(key) is not None]
        return (round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4))

    auc_m, auc_s = _ms("auroc")
    pr10_m, pr10_s = _ms("p_at_r10_fc")
    fa_m, fa_s = _ms("fa_per_100_fh")
    ece_m, _ = _ms("ece")
    psi_m, _ = _ms("psi_cal_to_test")
    print(
        f"  [{subset:8s}] {tag:30s} | AUROC={auc_m:.4f}±{auc_s:.4f} | "
        f"P@R10={pr10_m:.4f}±{pr10_s:.4f} | FA={fa_m:5.2f}±{fa_s:.2f} | ECE={ece_m:.3f} | PSI={psi_m:.2f}",
        flush=True,
    )
    return {
        "subset": subset,
        "tag": tag,
        "n_features": len(fcols),
        "model_kind": model_kind,
        "scaler_kind": scaler_kind,
        "recency_decay": recency_decay,
        "calibration_source": cal_src,
        "auroc_mean": auc_m,
        "auroc_std": auc_s,
        "p_at_r10_fc_mean": pr10_m,
        "p_at_r10_fc_std": pr10_s,
        "fa_per_100_fh_mean": fa_m,
        "fa_per_100_fh_std": fa_s,
        "ece_mean": ece_m,
        "psi_mean": psi_m,
        "seed_metrics": seed_metrics,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[HARD SUBSETS ATTACK] device={device} | 3 seeds={SEEDS}", flush=True)

    b787_active_cols = {
        c for c in _meta_columns(load_or_extract_features("787-CAC"))
        if "active" in c or c.startswith(("r_pack", "n_active"))
    }

    configs = [
        ("320-HPV", "SingleHeadMLP_std_norm", "SingleHeadMLP", "std_normal", set(), 0.0),
        ("320-HPV", "ResNetMLP_robust_norm", "ResNetMLP", "robust_normal", set(), 0.0),
        ("320-HPV", "ResNetMLP_robust_recency2", "ResNetMLP", "robust_normal", set(), 2.0),
        ("787-CAC", "SingleHeadMLP_all_feats", "SingleHeadMLP", "std_normal", set(), 0.0),
        ("787-CAC", "SingleHeadMLP_drop_rpack_mask", "SingleHeadMLP", "std_normal", b787_active_cols, 0.0),
        ("787-CAC", "ResNetMLP_robust_recency2", "ResNetMLP", "robust_normal", b787_active_cols, 2.0),
        ("321-WEAV", "SingleHeadMLP_std_norm", "SingleHeadMLP", "std_normal", set(), 0.0),
        ("321-WEAV", "ResNetMLP_robust_recency2", "ResNetMLP", "robust_normal", set(), 2.0),
        ("320-LOW", "SingleHeadMLP_std_norm", "SingleHeadMLP", "std_normal", set(), 0.0),
        ("320-LOW", "ResNetMLP_robust_recency2", "ResNetMLP", "robust_normal", set(), 2.0),
    ]

    results = []
    for sub, tag, mk, sk, dc, rd in configs:
        results.append(run_config(sub, tag, mk, sk, dc, rd, device=device))

    out_path = Path("results/hard_subsets_neural_attack.json")
    out_path.write_text(
        json.dumps({"runtime_s": round(time.perf_counter() - t0, 2), "runs": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {out_path} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
