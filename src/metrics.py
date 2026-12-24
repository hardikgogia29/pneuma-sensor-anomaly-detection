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
