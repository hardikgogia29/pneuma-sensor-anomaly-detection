"""Comprehensive, bounded-RAM Exploratory Data Analysis for Airbus A321 Pneuma subsets.

Analyzes both `321-DIFF` (pressure-sensing line fault) and `321-WEAV` (bleed-air duct
leakage), plus normal-flight domain-shift comparison against `320-DIFF` and `320-WEAV`.

Outputs:
  - `c:/Sensor Anomalies/eda/a321/eda_a321.json`
  - `c:/Sensor Anomalies/eda/a321/fig01_flight_meta_and_phases.png`
  - `c:/Sensor Anomalies/eda/a321/fig02_missingness_and_sampling.png`
  - `c:/Sensor Anomalies/eda/a321/fig03_sensor_distributions_effect_sizes.png`
  - `c:/Sensor Anomalies/eda/a321/fig04_symmetry_residuals_and_correlations.png`
  - `c:/Sensor Anomalies/eda/a321/fig05_chronological_drift_and_domain_shift.png`
  - `c:/Sensor Anomalies/eda/a321/fig06_spectral_rolling_var_and_weav_anchor.png`
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import signal, stats

DATA_ROOT = Path(r"c:\Sensor Anomalies\data\parquet")
OUT_DIR = Path(r"c:\Sensor Anomalies\eda\a321")

SENSORS = [
    "bmps1",
    "bmps2",
    "hpv_eng1_r",
    "hpv_eng2_r",
    "n21",
    "n22",
    "pack1_ram_i_dr",
    "pack1_ram_o_dr",
    "pack2_ram_i_dr",
    "pack2_ram_o_dr",
    "precool_press1",
    "precool_press2",
    "precool_temp1",
    "precool_temp2",
    "prv_eng1_r",
    "prv_eng2_r",
]

SYMMETRY_PAIRS = [
    ("bmps", "bmps1", "bmps2"),
    ("precool_press", "precool_press1", "precool_press2"),
    ("precool_temp", "precool_temp1", "precool_temp2"),
    ("n2", "n21", "n22"),
    ("prv", "prv_eng1_r", "prv_eng2_r"),
    ("hpv", "hpv_eng1_r", "hpv_eng2_r"),
    ("pack_ram_i", "pack1_ram_i_dr", "pack2_ram_i_dr"),
    ("pack_ram_o", "pack1_ram_o_dr", "pack2_ram_o_dr"),
]

# Pneuma phase-transition anchors (from Pneuma/data_provider/pneuma_tsfile.py)
STANDARD_WINDOWS = (
    (0, 1, 30, 100),
    (1, 2, 30, 80),
    (2, 3, 30, 30),
    (4, 5, 30, 500),
    (5, 6, 200, 200),
    (8, 9, 200, 250),
    (9, 11, 200, 80),
    (11, 12, 5, 40),
    (12, 13, 30, 200),
)
PREDICT_2_3_WINDOW = ((2, 3, 30, 50),)


def parse_flight_ordinal(fid: str) -> int:
    m = re.search(r"(\d+)$", str(fid))
    return int(m.group(1)) if m else -1


def list_shard_inventory(subset: str) -> dict[str, Any]:
    """Scan Parquet footers across all shards without loading sensor columns."""
    sub_dir = DATA_ROOT / subset
    shards = []
    flight_index: list[dict[str, Any]] = []
    schema_info = None

    for label_name in ("normal", "fault_warning"):
        for path in sorted(sub_dir.glob(f"{label_name}_shard_*.parquet")):
            pf = pq.ParquetFile(path)
            if schema_info is None:
                schema_info = [
                    {"name": f.name, "type": str(f.type), "nullable": f.nullable}
                    for f in pf.schema_arrow
                ]
            meta = pf.metadata
            n_rgs = meta.num_row_groups
            # Read only flight_id first row per row group via column projection
            fids_tbl = pf.read(columns=["flight_id"])
            # Map row group row offsets to flight_id
            fid_col = fids_tbl["flight_id"].to_numpy(zero_copy_only=False)
            offset = 0
            rg_records = []
            for rg_idx in range(n_rgs):
                rg_rows = meta.row_group(rg_idx).num_rows
                fid = str(fid_col[offset]) if rg_rows > 0 else ""
                offset += rg_rows
                rec = {
                    "shard": path.name,
                    "path": str(path),
                    "rg_idx": rg_idx,
                    "label": label_name,
                    "flight_id": fid,
                    "ordinal": parse_flight_ordinal(fid),
                    "rows": int(rg_rows),
                }
                rg_records.append(rec)
            flight_index.extend(rg_records)
            shards.append(
                {
                    "shard": path.name,
                    "label": label_name,
                    "bytes": path.stat().st_size,
                    "size_mb": round(path.stat().st_size / 1e6, 2),
                    "num_row_groups": n_rgs,
                    "num_flights": len({r["flight_id"] for r in rg_records}),
                    "num_rows": int(meta.num_rows),
                }
            )

    norm_orbs = [r["ordinal"] for r in flight_index if r["label"] == "normal"]
    fault_orbs = [r["ordinal"] for r in flight_index if r["label"] == "fault_warning"]
    norm_rows = [r["rows"] for r in flight_index if r["label"] == "normal"]
    fault_rows = [r["rows"] for r in flight_index if r["label"] == "fault_warning"]

    return {
        "subset": subset,
        "schema": schema_info,
        "shards": shards,
        "total_flights": len(flight_index),
        "normal_flights": len(norm_orbs),
        "fault_warning_flights": len(fault_orbs),
        "fault_rate_pct": round(100.0 * len(fault_orbs) / max(1, len(flight_index)), 2),
        "total_rows": int(sum(s["num_rows"] for s in shards)),
        "total_parquet_mb": round(sum(s["bytes"] for s in shards) / 1e6, 2),
        "ordinal_ranges": {
            "normal": {
                "min": int(min(norm_orbs)),
                "p25": int(np.percentile(norm_orbs, 25)),
                "median": int(np.median(norm_orbs)),
                "p75": int(np.percentile(norm_orbs, 75)),
                "max": int(max(norm_orbs)),
            },
            "fault_warning": {
                "min": int(min(fault_orbs)),
                "p25": int(np.percentile(fault_orbs, 25)),
                "median": int(np.median(fault_orbs)),
                "p75": int(np.percentile(fault_orbs, 75)),
                "max": int(max(fault_orbs)),
            },
        },
        "row_count_stats": {
            "normal": _arr_quantiles(np.asarray(norm_rows, dtype=np.float64)),
            "fault_warning": _arr_quantiles(np.asarray(fault_rows, dtype=np.float64)),
        },
        "_flight_index": flight_index,
    }


def _arr_quantiles(a: np.ndarray) -> dict[str, float]:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {}
    return {
        "count": int(a.size),
        "min": float(np.min(a)),
        "p01": float(np.percentile(a, 1)),
        "p05": float(np.percentile(a, 5)),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if a.size > 1 else 0.0,
        "p75": float(np.percentile(a, 75)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
    }


def _full_moment_stats(a: np.ndarray) -> dict[str, float]:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {}
    d = _arr_quantiles(a)
    if a.size > 2 and d["std"] > 1e-12:
        d["skew"] = float(stats.skew(a, bias=False))
        d["kurtosis_excess"] = float(stats.kurtosis(a, fisher=True, bias=False))
    else:
        d["skew"] = 0.0
        d["kurtosis_excess"] = 0.0
    return d


def _check_window_eligibility(phases_raw: np.ndarray, windows: tuple[tuple[int, int, int, int], ...]) -> tuple[bool, list[str]]:
    """Mirror Pneuma's _flight_window phase-transition check."""
    valid_mask = np.isfinite(phases_raw)
    if not valid_mask.any():
        return False, ["all_nan"]
    p = np.where(valid_mask, phases_raw, 0.0)
    phase = np.floor(p.astype(np.float64) + 0.5).astype(np.int64)
    changes = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    first: dict[tuple[int, int], int] = {}
    for idx in changes:
        first.setdefault((int(phase[idx - 1]), int(phase[idx])), int(idx))

    missing = []
    n = len(p)
    for a, b, pre, post in windows:
        i = first.get((a, b))
        if i is None and (a, b) == (9, 11):
            i = first.get((10, 11))
        if i is None:
            missing.append(f"missing_{a}->{b}")
        elif i < pre or n - i < post:
            missing.append(f"short_{a}->{b}")
    return len(missing) == 0, missing


def _cohens_d(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    x1 = x_pos[np.isfinite(x_pos)]
    x0 = x_neg[np.isfinite(x_neg)]
    if x1.size < 2 or x0.size < 2:
        return 0.0
    v1 = np.var(x1, ddof=1)
    v0 = np.var(x0, ddof=1)
    pooled = math.sqrt(((x1.size - 1) * v1 + (x0.size - 1) * v0) / max(1, x1.size + x0.size - 2))
    if pooled < 1e-12:
        return 0.0
    return float((np.mean(x1) - np.mean(x0)) / pooled)


def _psi(base: np.ndarray, curr: np.ndarray, bins: int = 10) -> float:
    b = base[np.isfinite(base)]
    c = curr[np.isfinite(curr)]
    if b.size < 20 or c.size < 20:
        return 0.0
    edges = np.unique(np.percentile(b, np.linspace(0, 100, bins + 1)))
    if edges.size < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    bp = np.histogram(b, bins=edges)[0] / b.size
    cp = np.histogram(c, bins=edges)[0] / c.size
    bp = np.clip(bp, 1e-6, None)
    cp = np.clip(cp, 1e-6, None)
    return float(np.sum((cp - bp) * np.log(cp / bp)))


def stratified_sample_records(flight_index: list[dict[str, Any]], label: str, n_sample: int) -> list[dict[str, Any]]:
    """Chronologically stratified sample across the full ordinal range of a label."""
    group = sorted((r for r in flight_index if r["label"] == label), key=lambda r: r["ordinal"])
    if len(group) <= n_sample:
        return group
    idx = np.linspace(0, len(group) - 1, n_sample, dtype=int)
    return [group[i] for i in idx]


def analyze_subset(
    subset: str,
    n_per_class: int = 400,
    n_pooled_flights: int = 140,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """Run full streaming + pooled EDA on one Pneuma A321 subset."""
    print(f"\n=== Analyzing {subset} ===")
    inv = list_shard_inventory(subset)
    flight_index = inv.pop("_flight_index")

    sampled_norm = stratified_sample_records(flight_index, "normal", n_per_class)
    sampled_fault = stratified_sample_records(flight_index, "fault_warning", n_per_class)
    sampled = sampled_norm + sampled_fault

    # Cache open ParquetFiles by path
    pf_cache: dict[str, pq.ParquetFile] = {}
    for rec in sampled:
        if rec["path"] not in pf_cache:
            pf_cache[rec["path"]] = pq.ParquetFile(rec["path"])

    # Choose evenly spaced flights from sampled_norm and sampled_fault for pooled matrix
    pool_norm_ids = {sampled_norm[i]["flight_id"] for i in np.linspace(0, len(sampled_norm) - 1, min(n_pooled_flights, len(sampled_norm)), dtype=int)}
    pool_fault_ids = {sampled_fault[i]["flight_id"] for i in np.linspace(0, len(sampled_fault) - 1, min(n_pooled_flights, len(sampled_fault)), dtype=int)}
    pool_ids = pool_norm_ids | pool_fault_ids

    per_flight_rows: list[dict[str, Any]] = []
    pooled_frames: dict[str, list[pd.DataFrame]] = {"normal": [], "fault_warning": []}
    anchor_windows: dict[str, list[np.ndarray]] = {"normal": [], "fault_warning": []}

    # Spectral & rolling variance accumulators (cruise phase == 6)
    spectral_sensors = ["bmps1", "bmps2", "precool_press1", "precool_press2", "precool_temp1", "precool_temp2", "prv_eng1_r", "hpv_eng1_r", "pack1_ram_i_dr"]
    psd_accum: dict[str, dict[str, list[np.ndarray]]] = {
        lbl: {s: [] for s in spectral_sensors} for lbl in ("normal", "fault_warning")
    }
    psd_freqs: np.ndarray | None = None
    roll_std_records: dict[str, dict[str, list[float]]] = {
        lbl: {s: [] for s in SENSORS} for lbl in ("normal", "fault_warning")
    }

    raw_phase_counter = {"normal": pd.Series(dtype=np.int64), "fault_warning": pd.Series(dtype=np.int64)}
    round_phase_counter = {"normal": pd.Series(dtype=np.int64), "fault_warning": pd.Series(dtype=np.int64)}

    for rec in sampled:
        pf = pf_cache[rec["path"]]
        df = pf.read_row_group(rec["rg_idx"]).to_pandas()
        lbl = rec["label"]

        # Time & dt diagnostics (time is in nanoseconds)
        t_ns = df["time"].to_numpy(dtype=np.int64)
        dt_s = np.diff(t_ns) / 1e9
        dt_pos = dt_s[dt_s > 0]
        duration_min = float((t_ns.max() - t_ns.min()) / 60e9) if len(t_ns) > 1 else 0.0

        # Null & staggered sampling diagnostics
        null_fracs = {c: float(df[c].isna().mean()) for c in ["col_0", "flight_phase"] + SENSORS if c in df.columns}

        # Check staggered alternation on pack1_ram_i_dr vs pack2_ram_i_dr
        p1_null = df["pack1_ram_i_dr"].isna().to_numpy()
        p2_null = df["pack2_ram_i_dr"].isna().to_numpy()
        both_valid_frac = float((~p1_null & ~p2_null).mean())
        xor_stagger_frac = float((p1_null ^ p2_null).mean())

        # Fractional phase check
        fp_raw = df["flight_phase"].to_numpy(dtype=np.float64)
        fp_valid = fp_raw[np.isfinite(fp_raw)]
        frac_phase_rate = float(np.mean(np.abs(fp_valid - np.round(fp_valid)) > 1e-4)) if fp_valid.size else 0.0
        fp_round = np.floor(fp_valid + 0.5).astype(np.int64)

        vc_raw = pd.Series(np.round(fp_valid, 4)).value_counts()
        raw_phase_counter[lbl] = raw_phase_counter[lbl].add(vc_raw, fill_value=0)
        vc_rnd = pd.Series(fp_round).value_counts()
        round_phase_counter[lbl] = round_phase_counter[lbl].add(vc_rnd, fill_value=0)

        std_ok, std_missing = _check_window_eligibility(fp_raw, STANDARD_WINDOWS)
        p23_ok, p23_missing = _check_window_eligibility(fp_raw, PREDICT_2_3_WINDOW)

        # Symmetry residuals per flight
        sym_abs_means = {}
        for pname, c1, c2 in SYMMETRY_PAIRS:
            diff = (df[c1] - df[c2]).to_numpy(dtype=np.float64)
            diff_v = diff[np.isfinite(diff)]
            sym_abs_means[f"{pname}_abs_mean"] = float(np.mean(np.abs(diff_v))) if diff_v.size else np.nan
            sym_abs_means[f"{pname}_signed_std"] = float(np.std(diff_v, ddof=1)) if diff_v.size > 1 else np.nan

        # Rolling 30s std per sensor (flight-level median of rolling std)
        for s in SENSORS:
            ser = df[s].ffill().bfill()
            if len(ser) >= 30:
                rstd = ser.rolling(30, min_periods=15).std().dropna()
                if len(rstd):
                    roll_std_records[lbl][s].append(float(rstd.mean()))

        # Welch PSD on longest contiguous cruise segment (rounded phase == 6, len >= 256)
        fp_full_round = np.floor(np.nan_to_num(fp_raw, nan=-1.0) + 0.5).astype(np.int64)
        cruise_idx = np.flatnonzero(fp_full_round == 6)
        if cruise_idx.size >= 512:
            # take contiguous block inside cruise
            seg_slice = slice(int(cruise_idx[0]), int(cruise_idx[min(cruise_idx.size - 1, 2048)]))
            for s in spectral_sensors:
                arr = df[s].iloc[seg_slice].interpolate(limit_direction="both").to_numpy(dtype=np.float64)
                if arr.size >= 256 and np.isfinite(arr).all():
                    arr_zm = arr - np.mean(arr)
                    freqs, pxx = signal.welch(arr_zm, fs=1.0, nperseg=min(256, arr.size))
                    if psd_freqs is None:
                        psd_freqs = freqs
                    psd_accum[lbl][s].append(pxx)

        # Extract predict_2_3 anchor window [-30, +50] for trajectory comparison
        if p23_ok:
            p_clean = np.floor(np.nan_to_num(fp_raw, nan=-1.0) + 0.5).astype(np.int64)
            chg = np.flatnonzero(p_clean[1:] != p_clean[:-1]) + 1
            idx_23 = next((int(i) for i in chg if p_clean[i - 1] == 2 and p_clean[i] == 3), None)
            if idx_23 is not None and idx_23 >= 30 and len(df) - idx_23 >= 50:
                if len(anchor_windows[lbl]) < 250:
                    w_arr = df[SENSORS].iloc[idx_23 - 30 : idx_23 + 50].ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
                    anchor_windows[lbl].append(w_arr)

        flight_row = {
            "flight_id": rec["flight_id"],
            "ordinal": rec["ordinal"],
            "label": lbl,
            "rows": int(len(df)),
            "duration_min": duration_min,
            "dt_median_s": float(np.median(dt_pos)) if dt_pos.size else np.nan,
            "dt_p99_s": float(np.percentile(dt_pos, 99)) if dt_pos.size else np.nan,
            "dt_non1s_frac": float(np.mean(np.abs(dt_s - 1.0) > 1e-3)) if dt_s.size else 0.0,
            "frac_phase_rate": frac_phase_rate,
            "both_ram_valid_frac": both_valid_frac,
            "xor_stagger_frac": xor_stagger_frac,
            "std_window_ok": std_ok,
            "std_window_missing_first": std_missing[0] if std_missing else "",
            "p23_window_ok": p23_ok,
            **{f"null_{k}": v for k, v in null_fracs.items()},
            **sym_abs_means,
        }
        # Flight-level sensor means for chronological drift & flight-level discrimination
        for s in SENSORS:
            flight_row[f"mean_{s}"] = float(df[s].mean(skipna=True))
            flight_row[f"std_{s}"] = float(df[s].std(skipna=True))
        per_flight_rows.append(flight_row)

        if rec["flight_id"] in pool_ids:
            keep_cols = ["flight_id", "label", "flight_phase", "col_0"] + SENSORS
            sub_df = df[keep_cols].copy()
            sub_df["ordinal"] = np.int32(rec["ordinal"])
            pooled_frames[lbl].append(sub_df)

    flight_df = pd.DataFrame(per_flight_rows)
    pool_norm = pd.concat(pooled_frames["normal"], ignore_index=True)
    pool_fault = pd.concat(pooled_frames["fault_warning"], ignore_index=True)

    # 1. Flight-level summary & window eligibility
    norm_f = flight_df[flight_df["label"] == "normal"]
    fault_f = flight_df[flight_df["label"] == "fault_warning"]

    elig_summary = {
        "normal_std_window_pct": round(100.0 * float(norm_f["std_window_ok"].mean()), 2),
        "fault_std_window_pct": round(100.0 * float(fault_f["std_window_ok"].mean()), 2),
        "normal_p23_window_pct": round(100.0 * float(norm_f["p23_window_ok"].mean()), 2),
        "fault_p23_window_pct": round(100.0 * float(fault_f["p23_window_ok"].mean()), 2),
        "top_std_missing_reasons_normal": norm_f.loc[~norm_f["std_window_ok"], "std_window_missing_first"].value_counts().head(6).to_dict(),
        "top_std_missing_reasons_fault": fault_f.loc[~fault_f["std_window_ok"], "std_window_missing_first"].value_counts().head(6).to_dict(),
    }

    sampling_summary = {
        "duration_min_normal": _arr_quantiles(norm_f["duration_min"].to_numpy()),
        "duration_min_fault": _arr_quantiles(fault_f["duration_min"].to_numpy()),
        "dt_median_s_normal": _arr_quantiles(norm_f["dt_median_s"].to_numpy()),
        "dt_non1s_frac_mean_normal": float(norm_f["dt_non1s_frac"].mean()),
        "dt_non1s_frac_mean_fault": float(fault_f["dt_non1s_frac"].mean()),
        "frac_phase_rate_mean_normal": float(norm_f["frac_phase_rate"].mean()),
        "frac_phase_rate_mean_fault": float(fault_f["frac_phase_rate"].mean()),
        "both_ram_valid_frac_mean": float(flight_df["both_ram_valid_frac"].mean()),
        "xor_stagger_frac_mean": float(flight_df["xor_stagger_frac"].mean()),
        "null_frac_mean": {
            c: round(float(flight_df[f"null_{c}"].mean()), 6)
            for c in ["col_0", "flight_phase"] + SENSORS
            if f"null_{c}" in flight_df.columns
        },
    }

    # 2. Flight phase distributions
    n_tot = float(round_phase_counter["normal"].sum())
    f_tot = float(round_phase_counter["fault_warning"].sum())
    all_phases = sorted(set(round_phase_counter["normal"].index) | set(round_phase_counter["fault_warning"].index))
    phase_dist = {
        str(int(ph)): {
            "normal_pct": round(100.0 * float(round_phase_counter["normal"].get(ph, 0)) / max(1.0, n_tot), 3),
            "fault_pct": round(100.0 * float(round_phase_counter["fault_warning"].get(ph, 0)) / max(1.0, f_tot), 3),
        }
        for ph in all_phases
    }
    raw_frac_phases = {
        str(k): int(v)
        for k, v in raw_phase_counter["normal"].items()
        if abs(float(k) - round(float(k))) > 1e-4
    }

    # 3. Per-sensor stats & effect sizes (pooled + phase-conditioned)
    sensor_stats: dict[str, Any] = {}
    for s in SENSORS:
        xn = pool_norm[s].to_numpy(dtype=np.float64)
        xf = pool_fault[s].to_numpy(dtype=np.float64)
        xn_v = xn[np.isfinite(xn)]
        xf_v = xf[np.isfinite(xf)]
        ks_stat, ks_p = stats.ks_2samp(
            xn_v[:: max(1, len(xn_v) // 25000)],
            xf_v[:: max(1, len(xf_v) // 25000)],
        )
        # Flight-level Cohen's d on flight means & flight stds
        f_d_mean = _cohens_d(fault_f[f"mean_{s}"].to_numpy(), norm_f[f"mean_{s}"].to_numpy())
        f_d_std = _cohens_d(fault_f[f"std_{s}"].to_numpy(), norm_f[f"std_{s}"].to_numpy())

        sensor_stats[s] = {
            "normal": _full_moment_stats(xn_v),
            "fault_warning": _full_moment_stats(xf_v),
            "cohens_d_timestep": _cohens_d(xf_v, xn_v),
            "cohens_d_flight_mean": f_d_mean,
            "cohens_d_flight_std": f_d_std,
            "ks_stat": float(ks_stat),
            "ks_pvalue": float(ks_p),
            "wasserstein": float(
                stats.wasserstein_distance(
                    xn_v[:: max(1, len(xn_v) // 25000)],
                    xf_v[:: max(1, len(xf_v) // 25000)],
                )
            ),
        }

    # Phase-conditioned Cohen's d (phases 2=Takeoff, 3=InitClimb, 5=Climb, 6=Cruise, 8=Descent, 10=Approach)
    phase_effect_sizes: dict[str, dict[str, float]] = {}
    n_ph = np.floor(np.nan_to_num(pool_norm["flight_phase"].to_numpy(), nan=-1.0) + 0.5).astype(np.int64)
    f_ph = np.floor(np.nan_to_num(pool_fault["flight_phase"].to_numpy(), nan=-1.0) + 0.5).astype(np.int64)
    for ph in (0, 2, 3, 5, 6, 8, 10, 11):
        n_mask = n_ph == ph
        f_mask = f_ph == ph
        if n_mask.sum() > 200 and f_mask.sum() > 200:
            phase_effect_sizes[str(ph)] = {
                s: round(_cohens_d(pool_fault[s].to_numpy()[f_mask], pool_norm[s].to_numpy()[n_mask]), 4)
                for s in SENSORS
            }

    # 4. Cross-sensor correlations & shifts
    corr_norm = pool_norm[SENSORS].corr(method="pearson").fillna(0.0)
    corr_fault = pool_fault[SENSORS].corr(method="pearson").fillna(0.0)
    corr_diff = corr_fault - corr_norm
    top_corr_shifts = []
    for i in range(len(SENSORS)):
        for j in range(i + 1, len(SENSORS)):
            s1, s2 = SENSORS[i], SENSORS[j]
            top_corr_shifts.append(
                {
                    "pair": f"{s1} vs {s2}",
                    "corr_normal": round(float(corr_norm.loc[s1, s2]), 4),
                    "corr_fault": round(float(corr_fault.loc[s1, s2]), 4),
                    "delta": round(float(corr_diff.loc[s1, s2]), 4),
                    "abs_delta": round(abs(float(corr_diff.loc[s1, s2])), 4),
                }
            )
    top_corr_shifts.sort(key=lambda d: d["abs_delta"], reverse=True)

    # 5. Symmetry residuals (signed & |eng1 - eng2|)
    symmetry_stats: dict[str, Any] = {}
    for pname, c1, c2 in SYMMETRY_PAIRS:
        rn = (pool_norm[c1] - pool_norm[c2]).to_numpy(dtype=np.float64)
        rf = (pool_fault[c1] - pool_fault[c2]).to_numpy(dtype=np.float64)
        rn_v, rf_v = rn[np.isfinite(rn)], rf[np.isfinite(rf)]
        arn, arf = np.abs(rn_v), np.abs(rf_v)
        ks_abs, _ = stats.ks_2samp(arn[:: max(1, len(arn) // 25000)], arf[:: max(1, len(arf) // 25000)])
        symmetry_stats[pname] = {
            "signed_normal": _arr_quantiles(rn_v),
            "signed_fault": _arr_quantiles(rf_v),
            "abs_normal": _arr_quantiles(arn),
            "abs_fault": _arr_quantiles(arf),
            "cohens_d_abs": _cohens_d(arf, arn),
            "ks_abs": float(ks_abs),
            "cohens_d_flight_abs_mean": _cohens_d(
                fault_f[f"{pname}_abs_mean"].to_numpy(),
                norm_f[f"{pname}_abs_mean"].to_numpy(),
            ),
        }

    # 6. Chronological drift check in NORMAL flights (earliest 25% vs latest 25% ordinal)
    # Also check normal flights overlapping fault ordinal range vs post-fault ordinal range
    q25_ord = np.percentile(norm_f["ordinal"], 25)
    q75_ord = np.percentile(norm_f["ordinal"], 75)
    early_pool = pool_norm[pool_norm["ordinal"] <= np.percentile(pool_norm["ordinal"].unique(), 25)]
    late_pool = pool_norm[pool_norm["ordinal"] >= np.percentile(pool_norm["ordinal"].unique(), 75)]
    chron_drift: dict[str, Any] = {
        "early_ordinal_max": int(q25_ord),
        "late_ordinal_min": int(q75_ord),
        "sensors": {},
    }
    for s in SENSORS:
        xe = early_pool[s].to_numpy(dtype=np.float64)
        xl = late_pool[s].to_numpy(dtype=np.float64)
        xe_v, xl_v = xe[np.isfinite(xe)], xl[np.isfinite(xl)]
        ks_d, _ = stats.ks_2samp(xe_v[:: max(1, len(xe_v) // 20000)], xl_v[:: max(1, len(xl_v) // 20000)])
        chron_drift["sensors"][s] = {
            "early_mean": float(np.mean(xe_v)),
            "late_mean": float(np.mean(xl_v)),
            "cohens_d_late_vs_early": _cohens_d(xl_v, xe_v),
            "ks_late_vs_early": float(ks_d),
            "psi": _psi(xe_v, xl_v),
        }

    # 7. Rolling variance & spectral power ratios
    rolling_var_stats: dict[str, Any] = {}
    for s in SENSORS:
        rn_s = np.asarray(roll_std_records["normal"][s], dtype=np.float64)
        rf_s = np.asarray(roll_std_records["fault_warning"][s], dtype=np.float64)
        rolling_var_stats[s] = {
            "normal_mean_roll30_std": float(np.mean(rn_s)) if rn_s.size else 0.0,
            "fault_mean_roll30_std": float(np.mean(rf_s)) if rf_s.size else 0.0,
            "ratio_fault_over_normal": float(np.mean(rf_s) / max(1e-9, np.mean(rn_s))) if rn_s.size and rf_s.size else 1.0,
            "cohens_d": _cohens_d(rf_s, rn_s),
        }

    spectral_summary: dict[str, Any] = {"freqs": psd_freqs.tolist() if psd_freqs is not None else [], "sensors": {}}
    if psd_freqs is not None:
        hf_mask = psd_freqs >= 0.05  # >= 0.05 Hz (period <= 20s)
        lf_mask = (psd_freqs > 0) & (psd_freqs < 0.05)
        for s in spectral_sensors:
            pn = np.mean(psd_accum["normal"][s], axis=0) if psd_accum["normal"][s] else None
            pf_arr = np.mean(psd_accum["fault_warning"][s], axis=0) if psd_accum["fault_warning"][s] else None
            if pn is not None and pf_arr is not None:
                hf_n = float(np.trapezoid(pn[hf_mask], psd_freqs[hf_mask]))
                lf_n = float(np.trapezoid(pn[lf_mask], psd_freqs[lf_mask]))
                hf_f = float(np.trapezoid(pf_arr[hf_mask], psd_freqs[hf_mask]))
                lf_f = float(np.trapezoid(pf_arr[lf_mask], psd_freqs[lf_mask]))
                spectral_summary["sensors"][s] = {
                    "psd_normal": pn.tolist(),
                    "psd_fault": pf_arr.tolist(),
                    "hf_power_normal": hf_n,
                    "hf_power_fault": hf_f,
                    "hf_ratio_fault_over_normal": float(hf_f / max(1e-12, hf_n)),
                    "hf_share_normal": float(hf_n / max(1e-12, hf_n + lf_n)),
                    "hf_share_fault": float(hf_f / max(1e-12, hf_f + lf_f)),
                }

    # 8. predict_2_3 anchor window profile ([-30, +50])
    anchor_profile: dict[str, Any] = {}
    if anchor_windows["normal"] and anchor_windows["fault_warning"]:
        wn = np.stack(anchor_windows["normal"], axis=0)  # (N, 80, 16)
        wf = np.stack(anchor_windows["fault_warning"], axis=0)
        # Window-normalized comparison (mimicking Pneuma's per-window z-norm)
        anchor_profile["n_normal_windows"] = int(wn.shape[0])
        anchor_profile["n_fault_windows"] = int(wf.shape[0])
        anchor_profile["per_sensor_raw_cohens_d"] = {
            SENSORS[i]: round(_cohens_d(wf[:, :, i].ravel(), wn[:, :, i].ravel()), 4)
            for i in range(len(SENSORS))
        }
        anchor_profile["mean_traj_normal"] = np.mean(wn, axis=0).tolist()  # (80, 16)
        anchor_profile["mean_traj_fault"] = np.mean(wf, axis=0).tolist()
        anchor_profile["std_traj_normal"] = np.std(wn, axis=0).tolist()
        anchor_profile["std_traj_fault"] = np.std(wf, axis=0).tolist()

    return {
        "inventory": inv,
        "sample_counts": {
            "flights_normal": int(len(norm_f)),
            "flights_fault": int(len(fault_f)),
            "pooled_rows_normal": int(len(pool_norm)),
            "pooled_rows_fault": int(len(pool_fault)),
        },
        "window_eligibility": elig_summary,
        "sampling_and_missingness": sampling_summary,
        "flight_phase_distribution": phase_dist,
        "raw_fractional_phases_count_in_normal": len(raw_frac_phases),
        "sensor_stats": sensor_stats,
        "phase_conditioned_cohens_d": phase_effect_sizes,
        "correlations": {
            "normal": corr_norm.round(4).to_dict(),
            "fault_warning": corr_fault.round(4).to_dict(),
            "top_shifts": top_corr_shifts[:15],
        },
        "symmetry_residuals": symmetry_stats,
        "chronological_drift_normal": chron_drift,
        "rolling_std_30s": rolling_var_stats,
        "spectral_cruise": spectral_summary,
        "predict_2_3_anchor": anchor_profile,
        "_internals": {
            "flight_df": flight_df,
            "pool_norm": pool_norm,
            "pool_fault": pool_fault,
            "corr_norm": corr_norm,
            "corr_fault": corr_fault,
            "corr_diff": corr_diff,
        },
    }


def compute_a320_vs_a321_domain_shift(
    a321_res: dict[str, dict[str, Any]],
    n_a320_flights: int = 150,
) -> dict[str, Any]:
    """Compare normal flight sensor distributions between A320 (320-DIFF/320-WEAV) and A321."""
    shift_out: dict[str, Any] = {}
    for pair_name, sub_320, sub_321 in [
        ("DIFF_320_vs_321", "320-DIFF", "321-DIFF"),
        ("WEAV_320_vs_321", "320-WEAV", "321-WEAV"),
    ]:
        inv_320 = list_shard_inventory(sub_320)
        fidx = inv_320.pop("_flight_index")
        recs = stratified_sample_records(fidx, "normal", n_a320_flights)
        pf_cache: dict[str, pq.ParquetFile] = {}
        frames = []
        for r in recs:
            if r["path"] not in pf_cache:
                pf_cache[r["path"]] = pq.ParquetFile(r["path"])
            frames.append(pf_cache[r["path"]].read_row_group(r["rg_idx"]).to_pandas()[["flight_phase"] + SENSORS])
        p320 = pd.concat(frames, ignore_index=True)
        p321 = a321_res[sub_321]["_internals"]["pool_norm"]

        per_sensor = {}
        for s in SENSORS:
            x0 = p320[s].to_numpy(dtype=np.float64)
            x1 = p321[s].to_numpy(dtype=np.float64)
            x0_v, x1_v = x0[np.isfinite(x0)], x1[np.isfinite(x1)]
            ks_s, _ = stats.ks_2samp(x0_v[:: max(1, len(x0_v) // 25000)], x1_v[:: max(1, len(x1_v) // 25000)])
            ws = stats.wasserstein_distance(x0_v[:: max(1, len(x0_v) // 25000)], x1_v[:: max(1, len(x1_v) // 25000)])
            per_sensor[s] = {
                "a320_mean": float(np.mean(x0_v)),
                "a320_std": float(np.std(x0_v, ddof=1)),
                "a321_mean": float(np.mean(x1_v)),
                "a321_std": float(np.std(x1_v, ddof=1)),
                "cohens_d_321_vs_320": _cohens_d(x1_v, x0_v),
                "ks_stat": float(ks_s),
                "wasserstein": float(ws),
                "psi": _psi(x0_v, x1_v),
            }
        shift_out[pair_name] = {
            "a320_normal_flights": inv_320["normal_flights"],
            "a320_fault_flights": inv_320["fault_warning_flights"],
            "a320_sampled_rows": int(len(p320)),
            "a321_sampled_rows": int(len(p321)),
            "sensors": per_sensor,
        }
    return shift_out


def make_plots(res: dict[str, dict[str, Any]], domain_shift: dict[str, Any], out_dir: Path) -> list[str]:
    """Generate 6 publication-quality EDA diagnostic figures."""
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
    saved: list[str] = []

    # --- Fig 01: Flight metadata, ordinal distributions, phases, and window eligibility ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for row_idx, sub in enumerate(["321-DIFF", "321-WEAV"]):
        fdf = res[sub]["_internals"]["flight_df"]
        nf = fdf[fdf["label"] == "normal"]
        ff = fdf[fdf["label"] == "fault_warning"]

        ax = axes[row_idx, 0]
        ax.hist(nf["ordinal"], bins=30, alpha=0.55, label=f"Normal (n={res[sub]['inventory']['normal_flights']})", density=True, color="#1f77b4")
        ax.hist(ff["ordinal"], bins=30, alpha=0.65, label=f"Fault (n={res[sub]['inventory']['fault_warning_flights']})", density=True, color="#d62728")
        ax.set_title(f"{sub}: Chronological Flight Ordinal Distribution")
        ax.set_xlabel("sample_XXXXXX ordinal")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

        ax = axes[row_idx, 1]
        ax.hist(nf["duration_min"].clip(upper=450), bins=35, alpha=0.55, label="Normal", density=True, color="#1f77b4")
        ax.hist(ff["duration_min"].clip(upper=450), bins=35, alpha=0.65, label="Fault", density=True, color="#d62728")
        ax.set_title(f"{sub}: Flight Duration (min, clipped@450)")
        ax.set_xlabel("Duration (minutes)")
        ax.legend(fontsize=8)

        ax = axes[row_idx, 2]
        ph_dict = res[sub]["flight_phase_distribution"]
        phs = sorted([int(k) for k in ph_dict.keys() if 0 <= int(k) <= 13])
        x = np.arange(len(phs))
        w = 0.38
        ax.bar(x - w / 2, [ph_dict[str(p)]["normal_pct"] for p in phs], w, label="Normal", color="#1f77b4", alpha=0.8)
        ax.bar(x + w / 2, [ph_dict[str(p)]["fault_pct"] for p in phs], w, label="Fault", color="#d62728", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([str(p) for p in phs])
        elig = res[sub]["window_eligibility"]
        ax.set_title(f"{sub}: Phase % | StdWin Ok: N={elig['normal_std_window_pct']}% F={elig['fault_std_window_pct']}%")
        ax.set_xlabel("Rounded Flight Phase (0..13)")
        ax.set_ylabel("% of timesteps")
        ax.legend(fontsize=8)

    fig.suptitle("Airbus A321 (321-DIFF & 321-WEAV): Cohort Ordering, Durations, Phases & Pneuma Window Eligibility", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = out_dir / "fig01_flight_meta_and_phases.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # --- Fig 02: Missingness & Staggered Sampling Diagnostic ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    cols_null = ["col_0", "flight_phase"] + SENSORS
    y = np.arange(len(cols_null))
    for idx, sub in enumerate(["321-DIFF", "321-WEAV"]):
        ax = axes[idx]
        vals = [100.0 * res[sub]["sampling_and_missingness"]["null_frac_mean"].get(c, 0.0) for c in cols_null]
        colors = ["#d62728" if v > 40 else "#ff7f0e" if v > 1 else "#2ca02c" for v in vals]
        ax.barh(y, vals, color=colors, alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels(cols_null, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Null Percentage (%)")
        sm = res[sub]["sampling_and_missingness"]
        ax.set_title(
            f"{sub}: Null % | RamDoor XOR={sm['xor_stagger_frac_mean']*100:.1f}% | "
            f"FracPhase={sm['frac_phase_rate_mean_normal']*100:.2f}%"
        )
    fig.suptitle("Missingness & Staggered 0.5 Hz vs Resampled-1 Hz Diagnostics in A321 Subsets", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p2 = out_dir / "fig02_missingness_and_sampling.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # --- Fig 03: Effect Sizes (Cohen's d & KS) Separating Normal vs Fault ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for idx, sub in enumerate(["321-DIFF", "321-WEAV"]):
        ax = axes[idx]
        ss = res[sub]["sensor_stats"]
        ordered = sorted(SENSORS, key=lambda s: ss[s]["ks_stat"], reverse=True)
        yy = np.arange(len(ordered))
        ks_vals = [ss[s]["ks_stat"] for s in ordered]
        cd_ts = [abs(ss[s]["cohens_d_timestep"]) for s in ordered]
        cd_fl = [abs(ss[s]["cohens_d_flight_mean"]) for s in ordered]
        ax.barh(yy - 0.25, ks_vals, 0.25, label="KS stat (timestep)", color="#1f77b4")
        ax.barh(yy, cd_ts, 0.25, label="|Cohen's d| (timestep)", color="#ff7f0e")
        ax.barh(yy + 0.25, cd_fl, 0.25, label="|Cohen's d| (flight mean)", color="#d62728")
        ax.set_yticks(yy)
        ax.set_yticklabels(ordered, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Effect Size Magnitude")
        ax.set_title(f"{sub}: Fault vs Normal Discriminative Power")
        ax.legend(fontsize=8)
    fig.suptitle("Per-Sensor Effect Sizes (KS Statistic & |Cohen's d|): 321-DIFF vs 321-WEAV", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p3 = out_dir / "fig03_sensor_distributions_effect_sizes.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    # --- Fig 04: Cross-Sensor Correlation Shifts & Engine 1 vs Engine 2 Symmetry Residuals ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for row_idx, sub in enumerate(["321-DIFF", "321-WEAV"]):
        ax = axes[row_idx, 0]
        cdiff = res[sub]["_internals"]["corr_diff"].to_numpy()
        im = ax.imshow(cdiff, cmap="RdBu_r", vmin=-0.35, vmax=0.35)
        ax.set_xticks(np.arange(len(SENSORS)))
        ax.set_yticks(np.arange(len(SENSORS)))
        ax.set_xticklabels(SENSORS, rotation=60, ha="right", fontsize=7)
        ax.set_yticklabels(SENSORS, fontsize=7)
        ax.set_title(f"{sub}: Correlation Shift (Fault - Normal)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax = axes[row_idx, 1]
        sym = res[sub]["symmetry_residuals"]
        pnames = [p[0] for p in SYMMETRY_PAIRS]
        x = np.arange(len(pnames))
        d_ts = [sym[p]["cohens_d_abs"] for p in pnames]
        d_fl = [sym[p]["cohens_d_flight_abs_mean"] for p in pnames]
        ks_a = [sym[p]["ks_abs"] for p in pnames]
        ax.bar(x - 0.25, ks_a, 0.25, label="KS(|E1 - E2|)", color="#1f77b4")
        ax.bar(x, d_ts, 0.25, label="Cohen's d(|E1-E2| ts)", color="#ff7f0e")
        ax.bar(x + 0.25, d_fl, 0.25, label="Cohen's d(|E1-E2| flight)", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels(pnames, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Separation (Fault vs Normal)")
        ax.set_title(f"{sub}: Engine 1 vs Engine 2 Symmetry Residual Separation")
        ax.legend(fontsize=8)

    fig.suptitle("Cross-Sensor Correlation Coupling Shifts & Dual-Engine Symmetry Residuals", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p4 = out_dir / "fig04_symmetry_residuals_and_correlations.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4))

    # --- Fig 05: Chronological Drift (Normal Early vs Late) & A320 vs A321 Domain Shift ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for idx, sub in enumerate(["321-DIFF", "321-WEAV"]):
        ax = axes[0, idx]
        cd = res[sub]["chronological_drift_normal"]["sensors"]
        ordered = sorted(SENSORS, key=lambda s: abs(cd[s]["cohens_d_late_vs_early"]), reverse=True)
        yy = np.arange(len(ordered))
        ax.barh(yy - 0.18, [abs(cd[s]["cohens_d_late_vs_early"]) for s in ordered], 0.35, label="|Cohen's d| (Late vs Early Q4 vs Q1)", color="#9467bd")
        ax.barh(yy + 0.18, [cd[s]["psi"] for s in ordered], 0.35, label="PSI (Late vs Early)", color="#8c564b")
        ax.set_yticks(yy)
        ax.set_yticklabels(ordered, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{sub} Normal Chronological Drift (Early Q1 vs Late Q4)")
        ax.legend(fontsize=8)

    for idx, pair_key in enumerate(["DIFF_320_vs_321", "WEAV_320_vs_321"]):
        ax = axes[1, idx]
        ds = domain_shift[pair_key]["sensors"]
        ordered = sorted(SENSORS, key=lambda s: ds[s]["ks_stat"], reverse=True)
        yy = np.arange(len(ordered))
        ax.barh(yy - 0.18, [ds[s]["ks_stat"] for s in ordered], 0.35, label="KS (A321 vs A320 Normal)", color="#17becf")
        ax.barh(yy + 0.18, [abs(ds[s]["cohens_d_321_vs_320"]) for s in ordered], 0.35, label="|Cohen's d| (A321 vs A320)", color="#bcbd22")
        ax.set_yticks(yy)
        ax.set_yticklabels(ordered, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"Cross-Aircraft Domain Shift: {pair_key}")
        ax.legend(fontsize=8)

    fig.suptitle("Chronological Non-Stationarity Within A321 & Cross-Aircraft Domain Shift (A320 <-> A321)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p5 = out_dir / "fig05_chronological_drift_and_domain_shift.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(str(p5))

    # --- Fig 06: Spectral Welch PSD, Rolling 30s Variance, & 321-WEAV predict_2_3 Anchor ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Top-left: Rolling 30s std ratio (Fault / Normal) for 321-DIFF and 321-WEAV
    ax = axes[0, 0]
    x = np.arange(len(SENSORS))
    r_diff = [res["321-DIFF"]["rolling_std_30s"][s]["ratio_fault_over_normal"] for s in SENSORS]
    r_weav = [res["321-WEAV"]["rolling_std_30s"][s]["ratio_fault_over_normal"] for s in SENSORS]
    ax.bar(x - 0.2, r_diff, 0.4, label="321-DIFF (Fault/Normal)", color="#1f77b4")
    ax.bar(x + 0.2, r_weav, 0.4, label="321-WEAV (Fault/Normal)", color="#d62728")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(SENSORS, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Mean 30s Rolling Std Ratio")
    ax.set_title("Local Volatility Amplification (30s Rolling Std: Fault / Normal)")
    ax.legend(fontsize=8)

    # Top-right: Cruise Welch PSD for bmps1 & precool_press1
    ax = axes[0, 1]
    for sub, ls in [("321-DIFF", "-"), ("321-WEAV", "--")]:
        sp = res[sub]["spectral_cruise"]
        freqs = np.asarray(sp["freqs"])
        if "bmps1" in sp["sensors"]:
            ax.semilogy(freqs[1:], np.asarray(sp["sensors"]["bmps1"]["psd_normal"])[1:], linestyle=ls, color="#1f77b4", alpha=0.8, label=f"{sub} bmps1 Normal")
            ax.semilogy(freqs[1:], np.asarray(sp["sensors"]["bmps1"]["psd_fault"])[1:], linestyle=ls, color="#d62728", alpha=0.8, label=f"{sub} bmps1 Fault")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Welch PSD (log)")
    ax.set_title("Cruise Phase Spectral Power Density (bmps1)")
    ax.legend(fontsize=8)

    # Bottom row: 321-WEAV predict_2_3 anchor [-30, +50] trajectories for precool_temp1 & bmps1
    t_axis = np.arange(-30, 50)
    for col_idx, (s_name, s_idx) in enumerate([("bmps1", 0), ("precool_temp1", 12)]):
        ax = axes[1, col_idx]
        for sub, col_n, col_f in [("321-WEAV", "#1f77b4", "#d62728"), ("321-DIFF", "#2ca02c", "#ff7f0e")]:
            ap = res[sub]["predict_2_3_anchor"]
            if "mean_traj_normal" in ap:
                mn = np.asarray(ap["mean_traj_normal"])[:, s_idx]
                mf = np.asarray(ap["mean_traj_fault"])[:, s_idx]
                ax.plot(t_axis, mn, color=col_n, linestyle="--", label=f"{sub} Normal")
                ax.plot(t_axis, mf, color=col_f, linewidth=2.0, label=f"{sub} Fault")
        ax.axvline(0, color="black", linestyle=":", linewidth=1.2, label="Phase 2->3 transition")
        ax.set_xlabel("Timesteps relative to Phase 2->3 (1 Hz)")
        ax.set_ylabel(s_name)
        ax.set_title(f"predict_2_3 Anchor Window [-30, +50]: {s_name}")
        ax.legend(fontsize=8)

    fig.suptitle("Spectral PSD, Rolling Volatility & 321-WEAV predict_2_3 Transition Anchor Analysis", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p6 = out_dir / "fig06_spectral_rolling_var_and_weav_anchor.png"
    fig.savefig(p6)
    plt.close(fig)
    saved.append(str(p6))

    return saved


def _strip_internals(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_internals(v) for k, v in obj.items() if k != "_internals"}
    if isinstance(obj, list):
        return [_strip_internals(v) for v in obj]
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=400)
    ap.add_argument("--n-pooled", type=int, default=140)
    ap.add_argument("--n-a320", type=int, default=150)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for sub in ("321-DIFF", "321-WEAV"):
        results[sub] = analyze_subset(sub, n_per_class=args.n_per_class, n_pooled_flights=args.n_pooled)

    domain_shift = compute_a320_vs_a321_domain_shift(results, n_a320_flights=args.n_a320)
    plots = make_plots(results, domain_shift, OUT_DIR)

    report_payload = {
        "subsets": _strip_internals(results),
        "a320_vs_a321_domain_shift": domain_shift,
        "plots": plots,
    }
    json_path = OUT_DIR / "eda_a321.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print(f"\nSaved JSON report -> {json_path}")
    for p in plots:
        print(f"Saved plot        -> {p}")


if __name__ == "__main__":
    main()
