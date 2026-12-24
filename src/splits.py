"""Leakage-free chronological & walk-forward split builder for Pneuma.

Reads deduplicated flight manifests (`data/dedup/*_dedup_manifest.parquet`),
applies embargo gaps between splits, marks contemporaneous-normal audit pools
and duration-caliper matched slices (`777-PRSOV`), and writes:
  - data/splits/<subset>_splits.parquet
  - data/splits/splits_summary.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

EARLY_FAULT_SUBSETS = {"320-HPV", "321-DIFF"}
GLOBAL_SPLIT_SUBSETS = [
    "320-DIFF",
    "320-LOW",
    "320-PRV",
    "320-WEAV",
    "321-WEAV",
    "777-PRSOV",
    "787-CAC",
]


def compute_embargo(n_flights: int, min_gap: int = 50, frac: float = 0.01) -> int:
    return max(min_gap, math.ceil(frac * n_flights))


def assign_purged_global_split(df: pd.DataFrame, embargo: int | None = None) -> pd.Series:
    """Purged global chronological 70/10/20 split ordered by `flight_ordinal`."""
    g = df.sort_values("flight_ordinal").reset_index()
    n = len(g)
    emb = compute_embargo(n) if embargo is None else embargo
    tr_end = int(0.70 * n)
    va_start = tr_end + emb
    va_end = int(0.80 * n)
    te_start = va_end + emb

    labels = np.full(n, "embargo", dtype=object)
    labels[:tr_end] = "train"
    if va_start < va_end:
        labels[va_start:va_end] = "val"
    if te_start < n:
        labels[te_start:] = "test"
    return pd.Series(labels, index=g["index"], name="split").reindex(df.index)


def assign_walk_forward_splits(
    df: pd.DataFrame, n_folds: int = 3, embargo: int | None = None
) -> tuple[pd.Series, pd.DataFrame]:
    """3-fold expanding-window purged walk-forward CV inside fault-active era.

    Flights after `max_fault_ordinal + embargo` are assigned `late_normal_holdout`
    exclusively for measuring real-world out-of-time FA / 100 flight-hours.
    """
    g = df.sort_values("flight_ordinal").reset_index()
    n = len(g)
    emb = compute_embargo(n) if embargo is None else embargo
    max_fault_ord = int(g.loc[g["label"] == 1, "flight_ordinal"].max())

    era = g.loc[g["flight_ordinal"] <= max_fault_ord].reset_index(drop=True)
    m = len(era)
    # 3 expanding windows covering [0..40%]->[40..60%], [0..60%]->[60..80%], [0..80%]->[80..100%]
    cuts = np.linspace(0.40, 1.00, n_folds + 1)
    fold_cols: dict[str, np.ndarray] = {}
    for k in range(n_folds):
        tr_end = int(cuts[k] * m)
        va_start = tr_end + emb
        va_end = int(cuts[k + 1] * m)
        col = np.full(n, "unused", dtype=object)
        col[:tr_end] = "train"
        if va_start < va_end:
            col[va_start:va_end] = "val"
        col[tr_end:va_start] = "embargo"
        col[g["flight_ordinal"] > max_fault_ord + emb] = "late_normal_holdout"
        fold_cols[f"wf_fold_{k}"] = col

    primary = np.full(n, "embargo", dtype=object)
    # Primary convenience split = final fold (train ~80% active era, test final 20% active era)
    last = fold_cols[f"wf_fold_{n_folds - 1}"]
    primary[:] = last
    primary[primary == "val"] = "test"
    split_s = pd.Series(primary, index=g["index"], name="split").reindex(df.index)
    fold_df = pd.DataFrame(fold_cols, index=g["index"]).reindex(df.index)
    return split_s, fold_df


def mark_contemporaneous_normal_audit(
    df: pd.DataFrame, target_split: str = "test", window: int = 250
) -> pd.Series:
    """Flag normal flights within ±`window` ordinals of any target-split fault."""
    fault_ords = np.sort(df.loc[(df["split"] == target_split) & (df["label"] == 1), "flight_ordinal"].to_numpy())
    flag = np.zeros(len(df), dtype=bool)
    if len(fault_ords) == 0:
        return pd.Series(flag, index=df.index, name="audit_contemp_normal")

    ords = df["flight_ordinal"].to_numpy()
    is_norm = (df["label"] == 0).to_numpy()
    idx = np.searchsorted(fault_ords, ords)
    dist_left = np.where(idx > 0, np.abs(ords - fault_ords[np.maximum(idx - 1, 0)]), np.inf)
    dist_right = np.where(idx < len(fault_ords), np.abs(fault_ords[np.minimum(idx, len(fault_ords) - 1)] - ords), np.inf)
    flag = is_norm & (np.minimum(dist_left, dist_right) <= window)
    return pd.Series(flag, index=df.index, name="audit_contemp_normal")


def mark_duration_matched_slice(
    df: pd.DataFrame, target_split: str = "test", caliper_s: float = 900.0
) -> pd.Series:
    """Greedy 1:1 duration-caliper matched normal/fault slice inside `target_split`."""
    flag = np.zeros(len(df), dtype=bool)
    sub = df.loc[df["split"] == target_split]
    faults = sub.loc[sub["label"] == 1].sort_values("duration_s")
    norms = sub.loc[sub["label"] == 0].sort_values("duration_s")
    if faults.empty or norms.empty:
        return pd.Series(flag, index=df.index, name="audit_duration_matched")

    norm_durs = norms["duration_s"].to_numpy()
    norm_idx = norms.index.to_numpy()
    used = np.zeros(len(norms), dtype=bool)
    matched_pos: list = []

    for f_pos, f_dur in zip(faults.index.to_numpy(), faults["duration_s"].to_numpy()):
        diffs = np.abs(norm_durs - f_dur)
        diffs[used] = np.inf
        best = int(np.argmin(diffs))
        if diffs[best] <= caliper_s:
            used[best] = True
            matched_pos.append(f_pos)
            matched_pos.append(norm_idx[best])

    s = pd.Series(flag, index=df.index, name="audit_duration_matched")
    if matched_pos:
        s.loc[matched_pos] = True
    return s


def _stats(sub: pd.DataFrame) -> dict:
    n = len(sub)
    n_pos = int((sub["label"] == 1).sum())
    n_neg = int((sub["label"] == 0).sum())
    return {
        "n": n,
        "normal": n_neg,
        "fault": n_pos,
        "fault_pct": round(100.0 * n_pos / n, 2) if n else 0.0,
    }


def build_all_splits(
    dedup_dir: Path = Path("data/dedup"),
    out_dir: Path = Path("data/splits"),
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    airbus = pd.read_parquet(dedup_dir / "airbus_dedup_manifest.parquet")
    boeing = pd.read_parquet(dedup_dir / "boeing_dedup_manifest.parquet")
    cols = [
        "subset",
        "aircraft",
        "flight_id",
        "flight_ordinal",
        "label",
        "num_rows",
        "duration_s",
        "content_fingerprint",
    ]
    manifest = pd.concat([airbus[cols], boeing[cols]], ignore_index=True)

    summary: dict = {"subsets": {}}
    for subset, g in manifest.groupby("subset", sort=True):
        g = g.sort_values("flight_ordinal").reset_index(drop=True)
        emb = compute_embargo(len(g))

        if subset in EARLY_FAULT_SUBSETS:
            split_s, fold_df = assign_walk_forward_splits(g, n_folds=3, embargo=emb)
            g["split"] = split_s
            for col in fold_df.columns:
                g[col] = fold_df[col]
            strategy = "walk_forward_3fold_plus_late_normal_holdout"
        else:
            g["split"] = assign_purged_global_split(g, embargo=emb)
            strategy = "purged_global_chronological_70_10_20"

        g["audit_contemp_normal"] = mark_contemporaneous_normal_audit(g, target_split="test", window=250)
        g["audit_duration_matched"] = (
            mark_duration_matched_slice(g, target_split="test", caliper_s=900.0)
            if subset == "777-PRSOV"
            else False
        )

        # Sanity invariants: zero fingerprint leakage across train/test
        tr_fps = set(g.loc[g["split"] == "train", "content_fingerprint"])
        te_fps = set(g.loc[g["split"] == "test", "content_fingerprint"])
        va_fps = set(g.loc[g["split"] == "val", "content_fingerprint"])
        assert len(tr_fps & te_fps) == 0, f"Leakage train<->test in {subset}"
        assert len(tr_fps & va_fps) == 0, f"Leakage train<->val in {subset}"

        out_path = out_dir / f"{subset}_splits.parquet"
        g.to_parquet(out_path, index=False, compression="zstd")

        rec = {
            "strategy": strategy,
            "embargo": emb,
            "total": _stats(g),
            "train": _stats(g[g["split"] == "train"]),
            "val": _stats(g[g["split"] == "val"]),
            "test": _stats(g[g["split"] == "test"]),
            "embargo_dropped": _stats(g[g["split"] == "embargo"]),
            "late_normal_holdout": _stats(g[g["split"] == "late_normal_holdout"]),
            "audit_contemp_normal_count": int(g["audit_contemp_normal"].sum()),
            "audit_duration_matched_count": int(g["audit_duration_matched"].sum()),
        }
        summary["subsets"][subset] = rec
        print(
            f"{subset:<10} [{strategy[:12]}] emb={emb:>2} | "
            f"Tr={rec['train']['n']:>4}({rec['train']['fault_pct']:>4.1f}%) "
            f"Va={rec['val']['n']:>4}({rec['val']['fault_pct']:>4.1f}%) "
            f"Te={rec['test']['n']:>4}({rec['test']['fault_pct']:>4.1f}%) "
            f"LateN={rec['late_normal_holdout']['n']:>4} | "
            f"ContempN={rec['audit_contemp_normal_count']:>4} "
            f"DurMatch={rec['audit_duration_matched_count']:>3}"
        )

    (out_dir / "splits_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all 9 split manifests + summary to {out_dir.resolve()}")
    return summary


if __name__ == "__main__":
    build_all_splits()
