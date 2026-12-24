"""Causal, leakage-free per-flight feature extractor for tabular/foundation benchmarks.

Extracts physics-grounded bilateral symmetry residuals (`|E1 - E2|`), phase-stratified
summary stats (median/IQR/std/p95), and valid-data counts — strictly per flight with
zero cross-flight or label leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocess import sanitize_flight_causal

AIRBUS_CORE = (
    "n21",
    "n22",
    "bmps1",
    "bmps2",
    "precool_press1",
    "precool_press2",
    "prv_eng1_r",
    "prv_eng2_r",
    "hpv_eng1_r",
    "hpv_eng2_r",
    "precool_temp1",
    "precool_temp2",
    "pack1_ram_i_dr",
    "pack2_ram_i_dr",
)

AIRBUS_SYM_PAIRS = (
    ("n21", "n22", "n2"),
    ("bmps1", "bmps2", "bmps"),
    ("precool_press1", "precool_press2", "precool_press"),
    ("prv_eng1_r", "prv_eng2_r", "prv"),
    ("hpv_eng1_r", "hpv_eng2_r", "hpv"),
    ("precool_temp1", "precool_temp2", "precool_temp"),
    ("pack1_ram_i_dr", "pack2_ram_i_dr", "pack_ram_i"),
)


def _robust_stats(arr: np.ndarray, prefix: str, out: dict[str, float]) -> None:
    vals = arr[np.isfinite(arr)]
    if len(vals) == 0:
        out[f"{prefix}_med"] = 0.0
        out[f"{prefix}_std"] = 0.0
        out[f"{prefix}_p95"] = 0.0
        return
    out[f"{prefix}_med"] = float(np.median(vals))
    out[f"{prefix}_std"] = float(np.std(vals))
    out[f"{prefix}_p95"] = float(np.percentile(vals, 95))


def extract_airbus_flight_features(df_raw: pd.DataFrame, subset: str) -> dict[str, float]:
    """Extract physics & bilateral symmetry features from one raw Airbus flight."""
    df = sanitize_flight_causal(df_raw, subset)
    feats: dict[str, float] = {}
    phase = df["flight_phase"].to_numpy(dtype=np.int16)
    is_cruise = phase == 6
    is_climb = phase == 5
    feats["cruise_frac"] = float(is_cruise.mean()) if len(phase) else 0.0

    for col in AIRBUS_CORE:
        if col not in df.columns:
            continue
        x = df[col].to_numpy(dtype=np.float32)
        _robust_stats(x, col, feats)
        if is_cruise.any():
            _robust_stats(x[is_cruise], f"{col}_cr", feats)
        else:
            _robust_stats(np.empty(0, dtype=np.float32), f"{col}_cr", feats)

    for c1, c2, tag in AIRBUS_SYM_PAIRS:
        if c1 in df.columns and c2 in df.columns:
            diff = df[c1].to_numpy(dtype=np.float32) - df[c2].to_numpy(dtype=np.float32)
            abs_d = np.abs(diff)
            _robust_stats(abs_d, f"sym_abs_{tag}", feats)
            feats[f"sym_mean_{tag}"] = float(np.nanmean(abs_d)) if np.isfinite(abs_d).any() else 0.0
            if is_cruise.any():
                c_abs = abs_d[is_cruise]
                feats[f"sym_cr_mean_{tag}"] = float(np.nanmean(c_abs)) if np.isfinite(c_abs).any() else 0.0
                feats[f"sym_cr_p95_{tag}"] = (
                    float(np.nanpercentile(c_abs, 95)) if np.isfinite(c_abs).any() else 0.0
                )
            else:
                feats[f"sym_cr_mean_{tag}"] = 0.0
                feats[f"sym_cr_p95_{tag}"] = 0.0
            if is_climb.any():
                cl_abs = abs_d[is_climb]
                feats[f"sym_cl_mean_{tag}"] = (
                    float(np.nanmean(cl_abs)) if np.isfinite(cl_abs).any() else 0.0
                )
            else:
                feats[f"sym_cl_mean_{tag}"] = 0.0

    # Key cross-sensor coupling correlation inside steady Cruise
    if is_cruise.sum() >= 30 and {"precool_press1", "precool_press2", "n21", "n22"}.issubset(df.columns):
        p1, p2 = df["precool_press1"].to_numpy()[is_cruise], df["precool_press2"].to_numpy()[is_cruise]
        n1, n2 = df["n21"].to_numpy()[is_cruise], df["n22"].to_numpy()[is_cruise]
        for a, b, cname in ((p1, p2, "cr_corr_p1_p2"), (n1, p1, "cr_corr_n1_p1"), (n2, p2, "cr_corr_n2_p2")):
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 30 and np.std(a[ok]) > 1e-6 and np.std(b[ok]) > 1e-6:
                feats[cname] = float(np.corrcoef(a[ok], b[ok])[0, 1])
            else:
                feats[cname] = 0.0

    return feats
