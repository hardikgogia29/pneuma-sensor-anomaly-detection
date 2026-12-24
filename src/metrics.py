"""Unified evaluation metrics for Pneuma sensor anomaly detection.

Every model (baseline and future architectures) is scored on this exact contract:
  - flight-level P@R10 (first_crossing & best_precision, tied-score safe)
  - AUROC, AUPRC, Lift (= AUPRC / prevalence)
  - False alarms per 100 flight-hours (FA/100FH) at a Normal-Val-frozen threshold
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def precision_at_recall(
    labels: Any,
    scores: Any,
    target_recall: float = 0.10,
    rule: str = "first_crossing",
) -> dict[str, float | int | bool | None]:
    """Tied-score-safe Precision at >= `target_recall` (matches Pneuma benchmark_metrics.py)."""
    y = np.asarray(labels, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.size == 0 or y.shape != s.shape:
        raise ValueError("Expected nonempty, equally sized labels and scores.")
    positives = int(y.sum())
    if positives == 0:
        return {
            "defined": False,
            "precision": None,
            "achieved_recall": None,
            "threshold": None,
            "tp": 0,
            "fp": 0,
        }
    required = max(1, math.ceil(target_recall * positives))
    order = np.argsort(-s, kind="stable")
    y_s = y[order]
    s_s = s[order]
    ends = np.r_[np.flatnonzero(s_s[:-1] != s_s[1:]), y.size - 1]
    cum_tp = np.cumsum(y_s)[ends]
    precisions = cum_tp / (ends + 1)
    first = int(np.searchsorted(cum_tp, required))
    best = first + int(np.argmax(precisions[first:]))
    sel = first if rule == "first_crossing" else best
    tp = int(cum_tp[sel])
    fp = int(ends[sel] + 1) - tp
    return {
        "defined": True,
        "precision": float(precisions[sel]),
        "achieved_recall": float(tp / positives),
        "threshold": float(s_s[ends[sel]]),
        "tp": tp,
        "fp": fp,
    }


def false_alarms_per_100_fh(
    labels: Any,
    scores: Any,
    durations_s: Any,
    threshold: float,
) -> float:
    """Compute false alarms per 100 normal flight-hours at a frozen deployment threshold."""
    y = np.asarray(labels, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    d = np.asarray(durations_s, dtype=np.float64).reshape(-1)
    is_norm = y == 0
    total_fh = float(d[is_norm].sum()) / 3600.0
    if total_fh <= 0.0:
        return 0.0
    fp = int((is_norm & (s >= threshold)).sum())
    return float(100.0 * fp / total_fh)


def evaluate_predictions(
    labels: Any,
    scores: Any,
    durations_s: Any | None = None,
    val_normal_scores: Any | None = None,
    threshold_percentile: float = 95.0,
) -> dict[str, float | int | None]:
    """Compute the full standardized Pneuma benchmark metric suite."""
    y = np.asarray(labels, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    prevalence = float(y.mean()) if y.size else 0.0
    has_both = np.unique(y).size == 2

    auroc = float(roc_auc_score(y, s)) if has_both else None
    auprc = float(average_precision_score(y, s)) if has_both else None
    lift = float(auprc / prevalence) if (auprc is not None and prevalence > 0.0) else None
    pr10_fc = precision_at_recall(y, s, target_recall=0.10, rule="first_crossing")
    pr10_bp = precision_at_recall(y, s, target_recall=0.10, rule="best_precision")

    out: dict[str, float | int | None] = {
        "n_samples": int(y.size),
        "n_pos": int(y.sum()),
        "prevalence": round(prevalence, 5),
        "auroc": round(auroc, 5) if auroc is not None else None,
        "auprc": round(auprc, 5) if auprc is not None else None,
        "auprc_lift": round(lift, 4) if lift is not None else None,
        "p_at_r10_fc": round(float(pr10_fc["precision"]), 5) if pr10_fc["defined"] else None,
        "p_at_r10_bp": round(float(pr10_bp["precision"]), 5) if pr10_bp["defined"] else None,
    }

    if val_normal_scores is not None and durations_s is not None:
        vn = np.asarray(val_normal_scores, dtype=np.float64).reshape(-1)
        tau = float(np.percentile(vn, threshold_percentile))
        out["threshold_p95_val"] = round(tau, 6)
        out["fa_per_100_fh"] = round(false_alarms_per_100_fh(y, s, durations_s, tau), 4)

    return out


def brier_score(labels: Any, probs: Any) -> float:
    """Mean squared probability calibration error (0.0 = perfect)."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(labels: Any, probs: Any, n_bins: int = 10) -> float:
    """Weighted average gap between predicted confidence and empirical fault rate."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.any():
            ece += (float(mask.sum()) / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def bootstrap_metric_ci(
    labels: Any,
    scores: Any,
    metric: str = "auroc",
    n_boot: int = 400,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | None]:
    """Stratified-safe bootstrap confidence interval for `auroc`, `auprc`, or `p_at_r10`."""
    y = np.asarray(labels, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, sb = y[idx], s[idx]
        if np.unique(yb).size < 2:
            continue
        if metric == "auroc":
            vals.append(float(roc_auc_score(yb, sb)))
        elif metric == "auprc":
            vals.append(float(average_precision_score(yb, sb)))
        elif metric == "p_at_r10":
            res = precision_at_recall(yb, sb, target_recall=0.10, rule="first_crossing")
            if res["defined"] and res["precision"] is not None:
                vals.append(float(res["precision"]))
        else:
            raise ValueError(f"Unsupported bootstrap metric: {metric!r}")
    if not vals:
        return {"mean": None, "ci_low": None, "ci_high": None}
    lo = float(np.percentile(vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(vals, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean": round(float(np.mean(vals)), 5),
        "ci_low": round(lo, 5),
        "ci_high": round(hi, 5),
    }


def psi_score(reference: Any, current: Any, n_bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index (PSI): <0.1 stable, 0.1-0.25 moderate, >0.25 drift."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cur = np.asarray(current, dtype=np.float64).reshape(-1)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 2 or len(cur) < 2:
        return 0.0
    edges = np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    r_cnt, _ = np.histogram(ref, bins=edges)
    c_cnt, _ = np.histogram(cur, bins=edges)
    r_pct = np.clip(r_cnt / max(1, len(ref)), eps, 1.0)
    c_pct = np.clip(c_cnt / max(1, len(cur)), eps, 1.0)
    return float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct)))
