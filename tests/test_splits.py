"""Unit tests verifying leakage-free splitting invariants."""

import numpy as np
import pandas as pd
import pytest

from src.splits import (
    assign_purged_global_split,
    assign_walk_forward_splits,
    mark_contemporaneous_normal_audit,
    mark_duration_matched_slice,
)


def _mock_manifest(n=600, fault_end=None):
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


def test_purged_global_split_rejects_oversized_embargo():
    df = _mock_manifest(60)
    with pytest.raises(ValueError, match="empty val/test"):
        assign_purged_global_split(df, embargo=50)


def test_walk_forward_no_orphaned_unused_rows():
    df = _mock_manifest(500, fault_end=250)
    split_s, folds = assign_walk_forward_splits(df, n_folds=3, embargo=15)
    assert "wf_fold_0" in folds.columns and "wf_fold_2" in folds.columns
    assert not (split_s == "unused").any()
    holdout = df.loc[split_s == "late_normal_holdout"]
    assert len(holdout) > 0
    assert (holdout["label"] == 0).all()
    # Post-fault embargo window (max_fault_ord, max_fault_ord + 15] must be explicitly marked "embargo"
    max_fault_ord = int(df.loc[df["label"] == 1, "flight_ordinal"].max())
    post_emb = split_s.loc[(df["flight_ordinal"] > max_fault_ord) & (df["flight_ordinal"] <= max_fault_ord + 15)]
    assert (post_emb == "embargo").all()


def test_contemp_normal_audit_strictly_inside_target_split():
    df = _mock_manifest(600)
    df["split"] = assign_purged_global_split(df, embargo=10)
    contemp = mark_contemporaneous_normal_audit(df, target_split="test", window=250)
    # Zero leakage of train/val/embargo normals even with huge window
    assert (df.loc[contemp, "split"] == "test").all()
    assert (df.loc[contemp, "label"] == 0).all()


def test_duration_matched_slice_balanced():
    df = _mock_manifest(600)
    df["split"] = assign_purged_global_split(df, embargo=10)
    dur_match = mark_duration_matched_slice(df, target_split="test", caliper_s=1500.0)
    assert dur_match.sum() % 2 == 0
    assert (df.loc[dur_match, "split"] == "test").all()
