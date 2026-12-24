"""Causal Adaptive Weighted Conformal Thresholding for non-stationary flight telemetry.

Evaluates strictly chronological blind Test streams (ZERO Test label leakage!) comparing:
  1. Frozen Val-P95 Baseline (`tau = percentile(val_normal, 95)`)
  2. Drift-Safe Weighted Conformal (`EWMA` exponentially weighted rolling quantile,
     updated strictly with unlabeled non-alarming flights to avoid fault poisoning)
  3. Adaptive Conformal Inference (`ACI`, Gibbs & Candes NeurIPS 2021, controlling
     online miscoverage alpha_t under arbitrary distribution shift)

Tested on:
  - `320-HPV` (classic frozen-threshold failure: `Kumo-Small` PSI=4.53, F1=0.000!)
  - All 4 hardest distilled ONNX winners (`320-HPV`, `320-LOW`, `321-WEAV`, `787-CAC`)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.ablate_a320_multihead import _apply_scaler
from src.attack_hard_subsets import _fit_robust
from src.bench_tabular import (
    _get_val_normal_calibration_mask,
    _meta_columns,
    load_or_extract_features,
)
from src.metrics import false_alarms_per_100_fh
from src.run_10_models import _load_subset_cache
from src.serve import build_deterministic_ort_session


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted empirical quantile (exact linear interpolation on sorted CDF)."""
    if len(values) == 0:
        return 1.0
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s) / max(1e-12, float(w_s.sum()))
    return float(np.interp(q, cdf, v_s))


def run_frozen(
    val_norm: np.ndarray,
    te_scores: np.ndarray,
    q: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    tau = float(np.percentile(val_norm, 100.0 * q))
    taus = np.full(len(te_scores), tau, dtype=np.float64)
    preds = (te_scores >= tau).astype(int)
    return preds, taus


def run_weighted_conformal(
    val_norm: np.ndarray,
    te_scores: np.ndarray,
    q: float = 0.95,
    window: int = 200,
    decay: float = 0.985,
    admit_only_below_tau: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal EWMA-weighted rolling quantile using ONLY unlabeled past scores."""
    buf = list(np.asarray(val_norm, dtype=np.float64)[-window:])
    preds = np.zeros(len(te_scores), dtype=int)
    taus = np.zeros(len(te_scores), dtype=np.float64)

    for t, s in enumerate(te_scores):
        n = len(buf)
        ages = np.arange(n - 1, -1, -1, dtype=np.float64)
        weights = np.power(decay, ages)
        tau_t = weighted_quantile(np.asarray(buf, dtype=np.float64), weights, q)
        taus[t] = tau_t
        is_alarm = s >= tau_t
        preds[t] = 1 if is_alarm else 0
        # Drift-safe update: avoid poisoning the normal buffer with high-risk alarms
        if (not admit_only_below_tau) or (not is_alarm):
            buf.append(float(s))
            if len(buf) > window:
                buf.pop(0)
    return preds, taus


def run_aci(
    val_norm: np.ndarray,
    te_scores: np.ndarray,
    alpha: float = 0.05,
    gamma: float = 0.02,
    window: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal Adaptive Conformal Inference (Gibbs & Candes, NeurIPS 2021)."""
    buf = list(np.asarray(val_norm, dtype=np.float64)[-window:])
    alpha_t = float(alpha)
    preds = np.zeros(len(te_scores), dtype=int)
    taus = np.zeros(len(te_scores), dtype=np.float64)

    for t, s in enumerate(te_scores):
        q_t = float(np.clip(1.0 - alpha_t, 0.50, 0.999))
        tau_t = float(np.quantile(np.asarray(buf, dtype=np.float64), q_t))
        taus[t] = tau_t
        err_t = 1.0 if s >= tau_t else 0.0
        preds[t] = int(err_t)
        # Update target miscoverage strictly causally (zero Test labels!)
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_t), 0.005, 0.25))
        if err_t == 0.0:
            buf.append(float(s))
            if len(buf) > window:
                buf.pop(0)
    return preds, taus


def _summarize(
    y: np.ndarray,
    d: np.ndarray,
    preds: np.ndarray,
    taus: np.ndarray,
) -> dict[str, float | int]:
    tp = int(((y == 1) & (preds == 1)).sum())
    fp = int(((y == 0) & (preds == 1)).sum())
    tn = int(((y == 0) & (preds == 0)).sum())
    fn = int(((y == 1) & (preds == 0)).sum())
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    spec = tn / max(1, tn + fp)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    bal_acc = 0.5 * (rec + spec)
    total_fh = float(d[y == 0].sum()) / 3600.0
    fa_100fh = 100.0 * fp / total_fh if total_fh > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "bal_acc": round(bal_acc, 4),
        "prec": round(prec, 4),
        "rec": round(rec, 4),
        "f1": round(f1, 4),
        "fa_per_100_fh": round(fa_100fh, 3),
        "tau_start": round(float(taus[0]), 6),
        "tau_end": round(float(taus[-1]), 6),
    }


def _eval_stream(
    name: str,
    val_norm: np.ndarray,
    te_scores: np.ndarray,
    te_y: np.ndarray,
    te_d: np.ndarray,
) -> dict[str, object]:
    p_fr, t_fr = run_frozen(val_norm, te_scores, q=0.95)
    p_wc, t_wc = run_weighted_conformal(val_norm, te_scores, q=0.95, window=200, decay=0.985)
    p_ac, t_ac = run_aci(val_norm, te_scores, alpha=0.05, gamma=0.02, window=200)
    out = {
        "model": name,
        "n_test": len(te_y),
        "n_pos": int(te_y.sum()),
        "frozen_val_p95": _summarize(te_y, te_d, p_fr, t_fr),
        "weighted_conformal": _summarize(te_y, te_d, p_wc, t_wc),
        "aci_online": _summarize(te_y, te_d, p_ac, t_ac),
        "fa_check_frozen": round(
            false_alarms_per_100_fh(te_y, te_scores, te_d, float(t_fr[0])), 3
        ),
    }
    print(f"\n=== {name} (n={len(te_y)}, pos={int(te_y.sum())}) ===")
    for k in ("frozen_val_p95", "weighted_conformal", "aci_online"):
        m = out[k]
        print(
            f"  {k:20s}: F1={m['f1']:.4f} | BalAcc={m['bal_acc']:.4f} | "
            f"Prec={m['prec']:.4f} | Rec={m['rec']:.4f} | FA/100FH={m['fa_per_100_fh']:.2f} | "
            f"tau: {m['tau_start']:.4f}->{m['tau_end']:.4f}"
        )
    return out


def _score_tabular_onnx(subset: str, onnx_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = load_or_extract_features(subset)
    fcols = _meta_columns(df)
    cal_mask, cal_src = _get_val_normal_calibration_mask(df)
    tr_df = df[df["split"] == "train"].sort_values("flight_ordinal")
    if cal_src == "train_tail_10pct_normal":
        tr_df = tr_df.loc[~cal_mask.loc[tr_df.index]]
    cal_df = df.loc[cal_mask].sort_values("flight_ordinal")
    te_df = df[df["split"] == "test"].sort_values("flight_ordinal")

    center, scale = _fit_robust(tr_df[fcols].to_numpy(dtype=np.float32))
    xva = _apply_scaler(cal_df[fcols].to_numpy(dtype=np.float32), center, scale)
    xte = _apply_scaler(te_df[fcols].to_numpy(dtype=np.float32), center, scale)

    sess = build_deterministic_ort_session(onnx_path, intra_threads=1, inter_threads=1)
    va_s = sess.run(None, {"features": xva})[0].reshape(-1).astype(np.float64)
    te_s = sess.run(None, {"features": xte})[0].reshape(-1).astype(np.float64)
    return va_s, te_s, te_df["label"].to_numpy(dtype=int), te_df["duration_s"].to_numpy(dtype=np.float64)


def _score_seq_onnx(subset: str, onnx_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _, _, _, va_b, te_b, te_y, te_d = _load_subset_cache(
        subset, seq_len=128, max_train=2400, max_val=400, max_test=1200, k_bag=6
    )
    sess = build_deterministic_ort_session(onnx_path, intra_threads=1, inter_threads=1)

    def _run_bags(bags: np.ndarray) -> np.ndarray:
        bn, bk, bl, bc = bags.shape
        flat = bags.reshape(bn * bk, bl, bc)
        out = np.empty(bn * bk, dtype=np.float64)
        for st in range(0, len(flat), 256):
            out[st : st + 256] = sess.run(None, {"window": flat[st : st + 256]})[0].reshape(-1)
        return np.percentile(out.reshape(bn, bk), 80.0, axis=1)

    return _run_bags(va_b), _run_bags(te_b), te_y, te_d


def _score_kumo_320_hpv() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replay Kumo-Tabular-Small on `320-HPV` to test adaptive conformal on PSI=4.534 drift."""
    import sdm
    import torch

    from src.bench_tabular import _extract_pos_probs, _select_stratified_chronological

    df = load_or_extract_features("320-HPV")
    fcols = _meta_columns(df)
    cal_mask, cal_src = _get_val_normal_calibration_mask(df)
    tr_df = df[df["split"] == "train"].sort_values("flight_ordinal")
    if cal_src == "train_tail_10pct_normal":
        tr_df = tr_df.loc[~cal_mask.loc[tr_df.index]]
    cal_df = df.loc[cal_mask].sort_values("flight_ordinal")
    te_df = df[df["split"] == "test"].sort_values("flight_ordinal")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx_sub = _select_stratified_chronological(tr_df, cap=1200, seed=42)
    ctx_df = ctx_sub[fcols + ["label"]].copy()
    ctx_df["label"] = ctx_df["label"].map({0: "normal", 1: "fault_warning"})
    stypes = sdm.infer_stypes(ctx_df, overrides={"label": "categorical"})
    x_stypes = {k: v for k, v in stypes.items() if k != "label"}
    ctx_t = sdm.TableTensor.from_pandas(df=ctx_df, stypes=stypes, device=device)
    model = sdm.models.KumoTabular(task="classification", device=device)

    def _pred(part: pd.DataFrame) -> np.ndarray:
        out = np.empty(len(part), dtype=np.float64)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            for st in range(0, len(part), 512):
                q_t = sdm.TableTensor.from_pandas(df=part.iloc[st : st + 512][fcols].copy(), stypes=x_stypes, device=device)
                preds = model(
                    x_context=ctx_t.drop_columns("label"),
                    y_context=ctx_t["label"],
                    x_query=q_t,
                    num_estimators=4,
                )
                out[st : st + 512] = _extract_pos_probs(preds, pos_col="fault_warning")
        return out

    return _pred(cal_df), _pred(te_df), te_df["label"].to_numpy(dtype=int), te_df["duration_s"].to_numpy(dtype=np.float64)


def main() -> None:
    t0 = time.perf_counter()
    distill_meta = json.loads(Path("results/distill_hard4.json").read_text())
    results: list[dict[str, object]] = []

    # 1. Classic drift poster-child: 320-HPV Kumo-Small (PSI=4.534, Frozen F1=0.000!)
    va_k, te_k, y_k, d_k = _score_kumo_320_hpv()
    results.append(_eval_stream("320-HPV | Kumo-Small (ICL ne=4)", va_k, te_k, y_k, d_k))

    # 2. Winning distilled Track A ONNX bundles
    for subset, cfg_name in [("320-HPV", "kd_kumo_a05_T2"), ("320-LOW", "kd_ens_a05_T2")]:
        onnx_p = Path(distill_meta[subset]["configs"][cfg_name]["best_seed_bundle"])
        va_s, te_s, y_s, d_s = _score_tabular_onnx(subset, onnx_p)
        results.append(_eval_stream(f"{subset} | {cfg_name} (ONNX)", va_s, te_s, y_s, d_s))

    # 3. Winning distilled Track B raw 1 Hz ONNX bundles
    for subset, cfg_name in [("321-WEAV", "kd_r1_a05_T2"), ("787-CAC", "kd_hybrid_a05_T2")]:
        onnx_p = Path(distill_meta[subset]["configs"][cfg_name]["onnx_path"])
        va_s, te_s, y_s, d_s = _score_seq_onnx(subset, onnx_p)
        results.append(_eval_stream(f"{subset} | {cfg_name} (ONNX)", va_s, te_s, y_s, d_s))

    out_path = Path("results/adaptive_conformal_hard4.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[ADAPTIVE CONFORMAL DONE] saved {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
