"""Causal, leakage-free per-flight feature extractor for ALL 9 Pneuma subsets.

Supports all 4 aircraft families with physics-grounded bilateral/4-way symmetry
residuals, phase-stratified summary stats (median/std/p95), sentinel/active masks,
and Cruise cross-sensor coupling correlations — strictly per flight with zero
cross-flight or label leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocess import B787_CAC_GROUPS, B787_CAC_RPM_COLS, sanitize_flight_causal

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

B777_CORE = (
    "e60031500l",
    "e60031500r",
    "e60041500l",
    "e60041500r",
    "e60091515l",
    "e60091515r",
    "n21",
    "n22",
)

B777_SYM_PAIRS = (
    ("e60031500l", "e60031500r", "e60031500"),
    ("e60041500l", "e60041500r", "e60041500"),
    ("e60091515l", "e60091515r", "e60091515"),
    ("n21", "n22", "n2"),
)

B787_SCALAR_CORE = (
    "alt_std",
    "ias",
    "caslpackcotempmp_01",
    "casrpackcotempmp_01",
)

B787_CAC_METRICS = (
    ("rpm", ("caslcac1rpmpm_ctl_01", "caslcac2rpmpm_ctl_01", "casrcac1rpmpm_ctl_01", "casrcac2rpmpm_ctl_01")),
    ("outemp", ("caslcac1outempmp_01", "caslcac2outempmp_01", "casrcac1outempmp_01", "casrcac2outempmp_01")),
    ("oupres", ("caslcac1oupresmp_01", "caslcac2oupresmp_01", "casrcac1oupresmp_01", "casrcac2oupresmp_01")),
    ("surge", ("caslcac1surgemp_c_01", "caslcac2surgemp_c_01", "casrcac1surgemp_c_01", "casrcac2surgemp_c_01")),
)

B787_CAC_ACTIVE_KEYS = ("caslcac1_active", "caslcac2_active", "casrcac1_active", "casrcac2_active")

B787_ALL_MODEL_COLS = [
    *B787_SCALAR_CORE,
    *(c for grp in B787_CAC_GROUPS.values() for c in grp),
]

SUBSET_CONFIG: dict[str, dict[str, object]] = {
    "320-DIFF": {
        "family": "airbus",
        "parquet_path": "data/dedup/airbus_a320_dedup.parquet",
        "manifest_path": "data/dedup/airbus_dedup_manifest.parquet",
        "feature_cols": list(AIRBUS_CORE),
    },
    "320-HPV": {
        "family": "airbus",
        "parquet_path": "data/dedup/airbus_a320_dedup.parquet",
        "manifest_path": "data/dedup/airbus_dedup_manifest.parquet",
        "feature_cols": list(AIRBUS_CORE),
    },
    "320-PRV": {
        "family": "airbus",
        "parquet_path": "data/dedup/airbus_a320_dedup.parquet",
        "manifest_path": "data/dedup/airbus_dedup_manifest.parquet",
        "feature_cols": list(AIRBUS_CORE),
    },
    "320-WEAV": {
        "family": "airbus",
        "parquet_path": "data/dedup/airbus_a320_dedup.parquet",
        "manifest_path": "data/dedup/airbus_dedup_manifest.parquet",
        "feature_cols": list(AIRBUS_CORE),
    },
    "320-LOW": {
        "family": "airbus",
        "parquet_path": "data/dedup/airbus_a320_dedup.parquet",
        "manifest_path": "data/dedup/airbus_dedup_manifest.parquet",
        "feature_cols": list(AIRBUS_CORE),
    },
    "321-DIFF": {
        "family": "airbus",
        "parquet_path": "data/dedup/airbus_a321_dedup.parquet",
        "manifest_path": "data/dedup/airbus_dedup_manifest.parquet",
        "feature_cols": list(AIRBUS_CORE),
    },
    "321-WEAV": {
        "family": "airbus",
        "parquet_path": "data/dedup/airbus_a321_dedup.parquet",
        "manifest_path": "data/dedup/airbus_dedup_manifest.parquet",
        "feature_cols": list(AIRBUS_CORE),
    },
    "777-PRSOV": {
        "family": "b777",
        "parquet_path": "data/dedup/boeing_777_dedup.parquet",
        "manifest_path": "data/dedup/boeing_dedup_manifest.parquet",
        "feature_cols": list(B777_CORE),
    },
    "787-CAC": {
        "family": "b787",
        "parquet_path": "data/dedup/boeing_787_dedup.parquet",
        "manifest_path": "data/dedup/boeing_dedup_manifest.parquet",
        "feature_cols": list(B787_ALL_MODEL_COLS),
    },
}


def get_subset_config(subset: str) -> dict[str, object]:
    if subset not in SUBSET_CONFIG:
        raise ValueError(f"Unknown subset {subset!r}. Expected one of {sorted(SUBSET_CONFIG)}.")
    return SUBSET_CONFIG[subset]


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


def _safe_corr(a: np.ndarray, b: np.ndarray, min_n: int = 30) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n:
        return 0.0
    ao, bo = a[ok], b[ok]
    if np.std(ao) <= 1e-6 or np.std(bo) <= 1e-6:
        return 0.0
    return float(np.corrcoef(ao, bo)[0, 1])


def _cruise_hf_ratio(arr: np.ndarray, is_cruise: np.ndarray) -> float:
    """High-frequency energy ratio inside the longest contiguous Cruise segment."""
    if is_cruise.sum() < 128:
        return 0.0
    x = arr[is_cruise].astype(np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 128:
        return 0.0
    x = x - np.mean(x)
    var = float(np.var(x))
    if var <= 1e-10:
        return 0.0
    dx = np.diff(x)
    # Ratio of first-difference variance to signal variance (fast proxy for HF power)
    return float(np.var(dx) / (2.0 * var))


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
        feats["cr_corr_p1_p2"] = _safe_corr(p1, p2)
        feats["cr_corr_n1_p1"] = _safe_corr(n1, p1)
        feats["cr_corr_n2_p2"] = _safe_corr(n2, p2)
    else:
        feats["cr_corr_p1_p2"] = 0.0
        feats["cr_corr_n1_p1"] = 0.0
        feats["cr_corr_n2_p2"] = 0.0

    return feats


def extract_b777_flight_features(df_raw: pd.DataFrame, subset: str = "777-PRSOV") -> dict[str, float]:
    """Extract PRSOV pressure-drop, symmetry, sentinel, and HF features from one B777 flight."""
    df = sanitize_flight_causal(df_raw, subset)
    feats: dict[str, float] = {}
    phase = df["flight_phase"].to_numpy(dtype=np.int16)
    is_climb = phase == 5
    is_cruise = phase == 6
    is_descent = phase == 7
    feats["climb_frac"] = float(is_climb.mean()) if len(phase) else 0.0
    feats["cruise_frac"] = float(is_cruise.mean()) if len(phase) else 0.0
    feats["descent_frac"] = float(is_descent.mean()) if len(phase) else 0.0

    # Track 12-bit 4095 saturation sentinel fraction across pressure channels
    sent_cols = [c for c in df.columns if c.endswith("_is_sentinel_4095")]
    if sent_cols:
        sent_mat = df[sent_cols].to_numpy(dtype=np.float32)
        feats["sentinel_4095_any_frac"] = float((sent_mat > 0).any(axis=1).mean())
        for sc in sent_cols:
            feats[sc.replace("_is_sentinel_4095", "_sent_frac")] = float(df[sc].mean())
    else:
        feats["sentinel_4095_any_frac"] = 0.0

    for col in B777_CORE:
        if col not in df.columns:
            continue
        x = df[col].to_numpy(dtype=np.float32)
        _robust_stats(x, col, feats)
        _robust_stats(x[is_climb] if is_climb.any() else np.empty(0, dtype=np.float32), f"{col}_cl", feats)
        _robust_stats(x[is_cruise] if is_cruise.any() else np.empty(0, dtype=np.float32), f"{col}_cr", feats)
        _robust_stats(x[is_descent] if is_descent.any() else np.empty(0, dtype=np.float32), f"{col}_ds", feats)

    # Physical pressure drop across PRSOV: dp = e60031500 - e60041500
    dp_l = df["e60031500l"].to_numpy(dtype=np.float32) - df["e60041500l"].to_numpy(dtype=np.float32)
    dp_r = df["e60031500r"].to_numpy(dtype=np.float32) - df["e60041500r"].to_numpy(dtype=np.float32)
    for tag, arr in (("dp_l", dp_l), ("dp_r", dp_r)):
        _robust_stats(arr, tag, feats)
        _robust_stats(arr[is_cruise] if is_cruise.any() else np.empty(0, dtype=np.float32), f"{tag}_cr", feats)
        feats[f"{tag}_cr_hf_ratio"] = _cruise_hf_ratio(arr, is_cruise)

    sym_dp = np.abs(dp_l - dp_r)
    _robust_stats(sym_dp, "sym_abs_dp", feats)
    feats["sym_cr_mean_dp"] = (
        float(np.nanmean(sym_dp[is_cruise])) if (is_cruise.any() and np.isfinite(sym_dp[is_cruise]).any()) else 0.0
    )
    feats["sym_cr_p95_dp"] = (
        float(np.nanpercentile(sym_dp[is_cruise], 95))
        if (is_cruise.any() and np.isfinite(sym_dp[is_cruise]).any())
        else 0.0
    )

    for c1, c2, tag in B777_SYM_PAIRS:
        if c1 in df.columns and c2 in df.columns:
            abs_d = np.abs(df[c1].to_numpy(dtype=np.float32) - df[c2].to_numpy(dtype=np.float32))
            _robust_stats(abs_d, f"sym_abs_{tag}", feats)
            feats[f"sym_mean_{tag}"] = float(np.nanmean(abs_d)) if np.isfinite(abs_d).any() else 0.0
            if is_cruise.any() and np.isfinite(abs_d[is_cruise]).any():
                feats[f"sym_cr_mean_{tag}"] = float(np.nanmean(abs_d[is_cruise]))
                feats[f"sym_cr_p95_{tag}"] = float(np.nanpercentile(abs_d[is_cruise], 95))
            else:
                feats[f"sym_cr_mean_{tag}"] = 0.0
                feats[f"sym_cr_p95_{tag}"] = 0.0
            feats[f"sym_cl_mean_{tag}"] = (
                float(np.nanmean(abs_d[is_climb])) if (is_climb.any() and np.isfinite(abs_d[is_climb]).any()) else 0.0
            )

    if is_cruise.sum() >= 30:
        feats["cr_corr_dp_l_r"] = _safe_corr(dp_l[is_cruise], dp_r[is_cruise])
        feats["cr_corr_n21_p4l"] = _safe_corr(
            df["n21"].to_numpy()[is_cruise], df["e60041500l"].to_numpy()[is_cruise]
        )
        feats["cr_corr_n22_p4r"] = _safe_corr(
            df["n22"].to_numpy()[is_cruise], df["e60041500r"].to_numpy()[is_cruise]
        )
        feats["cr_corr_p3l_p3r"] = _safe_corr(
            df["e60031500l"].to_numpy()[is_cruise], df["e60031500r"].to_numpy()[is_cruise]
        )
    else:
        feats["cr_corr_dp_l_r"] = 0.0
        feats["cr_corr_n21_p4l"] = 0.0
        feats["cr_corr_n22_p4r"] = 0.0
        feats["cr_corr_p3l_p3r"] = 0.0

    return feats


def extract_b787_flight_features(df_raw: pd.DataFrame, subset: str = "787-CAC") -> dict[str, float]:
    """Extract active-CAC-masked 4-way dispersion & pack symmetry features from one B787 flight."""
    df = sanitize_flight_causal(df_raw, subset)
    feats: dict[str, float] = {}
    phase = df["flight_phase"].to_numpy(dtype=np.int16)
    is_cruise = phase == 6
    is_climb = phase == 5
    feats["cruise_frac"] = float(is_cruise.mean()) if len(phase) else 0.0
    feats["climb_frac"] = float(is_climb.mean()) if len(phase) else 0.0

    # Scalar flight/pack channels
    for col in B787_SCALAR_CORE:
        if col not in df.columns:
            continue
        x = df[col].to_numpy(dtype=np.float32)
        _robust_stats(x, col, feats)
        _robust_stats(x[is_cruise] if is_cruise.any() else np.empty(0, dtype=np.float32), f"{col}_cr", feats)

    # Left vs Right pack outlet temp symmetry
    if {"caslpackcotempmp_01", "casrpackcotempmp_01"}.issubset(df.columns):
        diff = np.abs(
            df["caslpackcotempmp_01"].to_numpy(dtype=np.float32)
            - df["casrpackcotempmp_01"].to_numpy(dtype=np.float32)
        )
        _robust_stats(diff, "sym_abs_packcotemp", feats)
        feats["sym_cr_mean_packcotemp"] = (
            float(np.nanmean(diff[is_cruise])) if (is_cruise.any() and np.isfinite(diff[is_cruise]).any()) else 0.0
        )

    # Per-CAC active fraction (critical for drift-resilience given Right-pack offline drift)
    active_masks = []
    for k in B787_CAC_ACTIVE_KEYS:
        if k in df.columns:
            m = df[k].to_numpy(dtype=bool)
        else:
            m = np.ones(len(df), dtype=bool)
        active_masks.append(m)
        feats[f"{k}_frac"] = float(m.mean()) if len(m) else 0.0
        feats[f"{k}_cr_frac"] = float(m[is_cruise].mean()) if is_cruise.any() else 0.0
    mask_mat = np.stack(active_masks, axis=1)  # (N, 4)
    feats["n_active_cac_mean"] = float(mask_mat.sum(axis=1).mean()) if len(df) else 0.0
    feats["r_pack_active_any_frac"] = float((mask_mat[:, 2] | mask_mat[:, 3]).mean()) if len(df) else 0.0

    # Active-CAC masked per-unit stats + 4-way dispersion (std4 / range4)
    cac_tags = ("l1", "l2", "r1", "r2")
    for metric_name, cols in B787_CAC_METRICS:
        mat = np.full((len(df), 4), np.nan, dtype=np.float32)
        for j, (col, m) in enumerate(zip(cols, active_masks, strict=True)):
            if col not in df.columns:
                continue
            raw_v = df[col].to_numpy(dtype=np.float32)
            masked = np.where(m, raw_v, np.nan)
            mat[:, j] = masked
            _robust_stats(masked, f"{metric_name}_{cac_tags[j]}", feats)
            if is_cruise.any():
                _robust_stats(masked[is_cruise], f"{metric_name}_{cac_tags[j]}_cr", feats)
            else:
                _robust_stats(np.empty(0, dtype=np.float32), f"{metric_name}_{cac_tags[j]}_cr", feats)
            if metric_name == "rpm":
                feats[f"rpm_{cac_tags[j]}_cr_hf_ratio"] = _cruise_hf_ratio(masked, is_cruise)

        # Compute cross-CAC dispersion ONLY on ticks with >= 2 active CACs
        n_act = np.isfinite(mat).sum(axis=1)
        ok = n_act >= 2
        if ok.any():
            m_ok = mat[ok]
            with np.errstate(all="ignore"):
                std4 = np.nanstd(m_ok, axis=1)
                rng4 = np.nanmax(m_ok, axis=1) - np.nanmin(m_ok, axis=1)
            _robust_stats(std4, f"disp_std4_{metric_name}", feats)
            _robust_stats(rng4, f"disp_rng4_{metric_name}", feats)
        else:
            _robust_stats(np.empty(0, dtype=np.float32), f"disp_std4_{metric_name}", feats)
            _robust_stats(np.empty(0, dtype=np.float32), f"disp_rng4_{metric_name}", feats)

        # Cruise-only 4-way dispersion
        ok_cr = ok & is_cruise
        if ok_cr.any():
            m_cr = mat[ok_cr]
            with np.errstate(all="ignore"):
                std4_cr = np.nanstd(m_cr, axis=1)
                rng4_cr = np.nanmax(m_cr, axis=1) - np.nanmin(m_cr, axis=1)
            _robust_stats(std4_cr, f"disp_std4_{metric_name}_cr", feats)
            _robust_stats(rng4_cr, f"disp_rng4_{metric_name}_cr", feats)
        else:
            _robust_stats(np.empty(0, dtype=np.float32), f"disp_std4_{metric_name}_cr", feats)
            _robust_stats(np.empty(0, dtype=np.float32), f"disp_rng4_{metric_name}_cr", feats)

    # Cruise correlation between L1 and L2 RPM (always active pair)
    if is_cruise.sum() >= 30 and all(c in df.columns for c in B787_CAC_RPM_COLS[:2]):
        r1 = np.where(active_masks[0], df[B787_CAC_RPM_COLS[0]].to_numpy(), np.nan)[is_cruise]
        r2 = np.where(active_masks[1], df[B787_CAC_RPM_COLS[1]].to_numpy(), np.nan)[is_cruise]
        feats["cr_corr_rpm_l1_l2"] = _safe_corr(r1, r2)
    else:
        feats["cr_corr_rpm_l1_l2"] = 0.0

    return feats


def extract_flight_features(df_raw: pd.DataFrame, subset: str) -> dict[str, float]:
    """Dispatch per-flight causal feature extraction based on subset aircraft family."""
    family = get_subset_config(subset)["family"]
    if family == "airbus":
        return extract_airbus_flight_features(df_raw, subset)
    if family == "b777":
        return extract_b777_flight_features(df_raw, subset)
    if family == "b787":
        return extract_b787_flight_features(df_raw, subset)
    raise ValueError(f"Unsupported aircraft family: {family!r}")
