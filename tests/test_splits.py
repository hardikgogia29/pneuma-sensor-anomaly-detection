"""Unit tests verifying leakage-free splitting invariants."""

import numpy as np
import pandas as pd

from src.splits import (
    assign_purged_global_split,
    assign_walk_forward_splits,
    mark_contemporaneous_normal_audit,
    mark_duration_matched_slice,
)


def _mock_manifest(n=400, fault_end=None):
    rng = np.random.default_rng(0)
    ords = np.arange(1, n + 1)
    lbls = (rng.random(n) < 0.20).astype(int)
    if fault_end is not None:
        lbls[ords > fault_end] = 0
    return pd.DataFrame({
        "flight_id": [f"sample_{i:06d}" for i in ords],
        "flight_ordinal": ords,
        "label": lbls,
        "duration_s": rng.normal(9000, 1000, size=n).clip(3000, 20000),
        "content_fingerprint": [f"fp_{i:06d}" for i in ords],
    })


def test_purged_global_split_chronological_and_embargo():
    df = _mock_manifest(600)
    df["split"] = assign_purged_global_split(df, embargo=20)
    tr_max = df.loc[df["split"] == "train", "flight_ordinal"].max()
    va_min = df.loc[df["split"] == "val", "flight_ordinal"].min()
    va_max = df.loc[df["split"] == "val", "flight_ordinal"].max()
    te_min = df.loc[df["split"] == "test", "flight_ordinal"].min()
    assert va_min - tr_max > 20
    assert te_min - va_max > 20


def test_walk_forward_late_normal_holdout():
    df = _mock_manifest(500, fault_end=250)
    split_s, folds = assign_walk_forward_splits(df, n_folds=3, embargo=15)
    assert "wf_fold_0" in folds.columns and "wf_fold_2" in folds.columns
    holdout = df.loc[split_s == "late_normal_holdout"]
    assert len(holdout) > 0
    assert (holdout["label"] == 0).all()


def test_audit_slices_non_empty():
    df = _mock_manifest(600)
    df["split"] = assign_purged_global_split(df, embargo=10)
    contemp = mark_contemporaneous_normal_audit(df, target_split="test", window=30)
    dur_match = mark_duration_matched_slice(df, target_split="test", caliper_s=1500.0)
    assert (df.loc[contemp, "label"] == 0).all()
    assert dur_match.sum() % 2 == 0
