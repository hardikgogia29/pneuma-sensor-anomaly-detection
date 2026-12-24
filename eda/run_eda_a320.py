"""Comprehensive Exploratory Data Analysis (EDA) for all 5 Airbus A320 Pneuma subsets.

Analyzes Zstd Parquet shards under `data/parquet/320-{DIFF,HPV,PRV,WEAV,LOW}`:
  1. Full-cohort Parquet metadata audit (shapes, schemas, dtypes, duration distributions,
     ordinal flight_id ranges, normal pool overlap, leakage checks).
  2. Representative balanced sampling (default 25 normal + 25 fault_warning flights per subset)
     via O(1) row-group reads with bounded memory.
  3. Sampling cadence (dt), col_0 nullness, anti-phase 0.5 Hz staggered ram-air door sensors,
     flight-phase distributions (0-13), and Pneuma _STANDARD_WINDOWS eligibility.
  4. Per-sensor summary stats (min, p01, p05, median, mean, std, p95, p99, max, skew, kurtosis)
     and separability (Cohen's d, KS statistic, Mann-Whitney AUROC, Mutual Information),
     both pointwise and flight-level, plus flight-phase stratification.
  5. Engine-1 vs Engine-2 bilateral symmetry residuals (e.g., precool_press1 - precool_press2).
  6. Cross-sensor correlation matrices (normal vs fault_warning) and top correlation shifts.
  7. Signal quality (isolated zero spikes, airborne flatlines), Cruise-phase ADF stationarity,
     ACF decay, FFT spectral energy, and chronological drift within normal flights.
  8. Saves structured JSON (`eda/a320/eda_a320.json`) and 7 publication-grade PNG figures.

Usage:
    C:\\Users\\harsi\\.conda\\envs\\ai\\python.exe c:\\Sensor Anomalies\\eda\\run_eda_a320.py
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats, spatial, special
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore", category=RuntimeWarning)

A320_SUBSETS = ["320-DIFF", "320-HPV", "320-PRV", "320-WEAV", "320-LOW"]

SENSORS = [
    "bmps1", "bmps2",
    "hpv_eng1_r", "hpv_eng2_r",
    "n21", "n22",
    "pack1_ram_i_dr", "pack1_ram_o_dr",
    "pack2_ram_i_dr", "pack2_ram_o_dr",
    "precool_press1", "precool_press2",
    "precool_temp1", "precool_temp2",
    "prv_eng1_r", "prv_eng2_r",
]

SYMMETRY_PAIRS = [
    ("precool_press", "precool_press1", "precool_press2"),
    ("precool_temp", "precool_temp1", "precool_temp2"),
    ("bmps", "bmps1", "bmps2"),
    ("n2", "n21", "n22"),
    ("prv", "prv_eng1_r", "prv_eng2_r"),
    ("hpv", "hpv_eng1_r", "hpv_eng2_r"),
    ("pack_ram_i", "pack1_ram_i_dr", "pack2_ram_i_dr"),
    ("pack_ram_o", "pack1_ram_o_dr", "pack2_ram_o_dr"),
]

CORE_CONTINUOUS = [
    "bmps1", "bmps2", "precool_press1", "precool_press2",
    "precool_temp1", "precool_temp2", "n21", "n22",
    "prv_eng1_r", "prv_eng2_r", "hpv_eng1_r", "hpv_eng2_r",
]

# Standard Pneuma classification window transitions: (phase_a, phase_b, pre, post)
STANDARD_WINDOWS = (
    (0, 1, 30, 100), (1, 2, 30, 80), (2, 3, 30, 30), (4, 5, 30, 500),
    (5, 6, 200, 200), (8, 9, 200, 250), (9, 11, 200, 80),
    (11, 12, 5, 40), (12, 13, 30, 200),
)

PHASE_GROUPS = {
    "ground_start (0-2)": [0, 1, 2],
    "takeoff_climb (3-5)": [3, 4, 5],
    "cruise (6)": [6],
    "descent_approach_land (7-13)": [7, 8, 9, 10, 11, 12, 13],
}


def parse_flight_ordinal(fid: str) -> int | None:
    m = re.search(r"(\d+)", str(fid))
    return int(m.group(1)) if m else None


def safe_float(val) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if not math.isfinite(f) else round(f, 6)


def mutual_info_binary_ksg(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42) -> np.ndarray:
    """Ross (2014) KSG mutual information between continuous features and binary target."""
    rng = np.random.default_rng(seed)
    n = len(y)
    scores = np.zeros(X.shape[1], dtype=np.float64)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or np.min(counts) <= k:
        return scores
    for j in range(X.shape[1]):
        col = X[:, j].astype(np.float64).copy()
        std = np.std(col)
        if std < 1e-12:
            continue
        col = (col - np.mean(col)) / std
        col += rng.normal(0.0, 1e-10, size=n)
        pts = col[:, None]
        full_tree = spatial.cKDTree(pts)
        psi_nx = np.empty(n, dtype=np.float64)
        m_i = np.empty(n, dtype=np.float64)
        for c, cnt in zip(classes, counts):
            mask = y == c
            c_pts = pts[mask]
            c_tree = spatial.cKDTree(c_pts)
            dists, _ = c_tree.query(c_pts, k=k + 1)
            radii = np.nextafter(dists[:, -1], np.inf)
            psi_nx[mask] = special.digamma(cnt)
            # Count total points within radius
            m_i[mask] = [len(full_tree.query_ball_point(p, r)) - 1 for p, r in zip(c_pts, radii)]
        m_i = np.maximum(m_i, 1.0)
        mi = special.digamma(n) - np.mean(psi_nx) + special.digamma(k) - np.mean(special.digamma(m_i))
        scores[j] = max(0.0, float(mi))
    return scores


def cohens_d(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    x_pos = x_pos[np.isfinite(x_pos)]
    x_neg = x_neg[np.isfinite(x_neg)]
    if len(x_pos) < 2 or len(x_neg) < 2:
        return 0.0
    m1, m0 = np.mean(x_pos), np.mean(x_neg)
    s1, s0 = np.var(x_pos, ddof=1), np.var(x_neg, ddof=1)
    pooled = math.sqrt(((len(x_pos) - 1) * s1 + (len(x_neg) - 1) * s0) / (len(x_pos) + len(x_neg) - 2))
    if pooled < 1e-12:
        return 0.0
    return float((m1 - m0) / pooled)


def separation_metrics(x_fault: np.ndarray, x_norm: np.ndarray) -> dict:
    xf = x_fault[np.isfinite(x_fault)]
    xn = x_norm[np.isfinite(x_norm)]
    if len(xf) < 3 or len(xn) < 3:
        return {"cohens_d": 0.0, "abs_d": 0.0, "ks_stat": 0.0, "ks_p": 1.0, "auroc": 0.5}
    d = cohens_d(xf, xn)
    ks_stat, ks_p = stats.ks_2samp(xf, xn)
    try:
        u_stat, _ = stats.mannwhitneyu(xf, xn, alternative="two-sided")
        auc = float(u_stat / (len(xf) * len(xn)))
        auroc_sym = max(auc, 1.0 - auc)
    except Exception:
        auc, auroc_sym = 0.5, 0.5
    return {
        "cohens_d": round(d, 4),
        "abs_d": round(abs(d), 4),
        "ks_stat": round(float(ks_stat), 4),
        "ks_p": float(f"{ks_p:.3e}"),
        "auroc": round(auroc_sym, 4),
        "auroc_signed": round(auc, 4),
    }


def summarize_array(arr: np.ndarray) -> dict:
    x = arr[np.isfinite(arr)]
    if len(x) == 0:
        return {"count": 0}
    qs = np.percentile(x, [1, 5, 50, 95, 99])
    std = float(np.std(x))
    return {
        "count": int(len(x)),
        "min": round(float(np.min(x)), 4),
        "p01": round(float(qs[0]), 4),
        "p05": round(float(qs[1]), 4),
        "median": round(float(qs[2]), 4),
        "mean": round(float(np.mean(x)), 4),
        "std": round(std, 4),
        "p95": round(float(qs[3]), 4),
        "p99": round(float(qs[4]), 4),
        "max": round(float(np.max(x)), 4),
        "skew": round(float(stats.skew(x)), 4) if std > 1e-12 else 0.0,
        "kurtosis": round(float(stats.kurtosis(x)), 4) if std > 1e-12 else 0.0,
    }


def check_standard_windows(phase_arr: np.ndarray) -> tuple[bool, list[str]]:
    phase = np.floor(phase_arr.astype(np.float64) + 0.5)
    changes = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    first = {}
    for i in changes:
        first.setdefault((int(phase[i - 1]), int(phase[i])), int(i))
    missing = []
    for a, b, pre, post in STANDARD_WINDOWS:
        i = first.get((a, b))
        if i is None and (a, b) == (9, 11):
            i = first.get((10, 11))
        if i is None or i < pre or len(phase) - i < post:
            missing.append(f"{a}->{b}")
    return len(missing) == 0, missing


def audit_subset_metadata(subset_dir: Path) -> tuple[dict, list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Scan all Parquet shard footers + flight_id column without loading sensor matrices."""
    normal_shards = sorted(subset_dir.glob("normal_shard_*.parquet"))
    fault_shards = sorted(subset_dir.glob("fault_warning_shard_*.parquet"))

    schema_ref = None
    schema_variants = set()
    total_bytes = 0
    normal_rgs: list[tuple[Path, int]] = []
    fault_rgs: list[tuple[Path, int]] = []
    normal_row_counts = []
    fault_row_counts = []
    normal_ids = []
    fault_ids = []
    rg_per_flight_ok = True

    for label_name, shards, rg_list, row_counts, id_list in [
        ("normal", normal_shards, normal_rgs, normal_row_counts, normal_ids),
        ("fault_warning", fault_shards, fault_rgs, fault_row_counts, fault_ids),
    ]:
        for sp in shards:
            total_bytes += sp.stat().st_size
            pf = pq.ParquetFile(sp)
            sig = tuple((f.name, str(f.type)) for f in pf.schema_arrow)
            schema_variants.add(sig)
            if schema_ref is None:
                schema_ref = sig
            meta = pf.metadata
            fid_col_idx = pf.schema_arrow.get_field_index("flight_id")
            for rg_idx in range(meta.num_row_groups):
                rg = meta.row_group(rg_idx)
                rg_list.append((sp, rg_idx))
                row_counts.append(rg.num_rows)
                col_meta = rg.column(fid_col_idx)
                if col_meta.is_stats_set and col_meta.statistics.has_min_max:
                    fmin = col_meta.statistics.min
                    fmax = col_meta.statistics.max
                    if fmin != fmax:
                        rg_per_flight_ok = False
                    id_list.append(str(fmin))
                else:
                    rg_per_flight_ok = False

    n_cnt = len(normal_row_counts)
    f_cnt = len(fault_row_counts)
    n_rows = int(sum(normal_row_counts))
    f_rows = int(sum(fault_row_counts))

    n_ords = [parse_flight_ordinal(x) for x in normal_ids]
    n_ords = np.array([x for x in n_ords if x is not None], dtype=np.int64)
    f_ords = [parse_flight_ordinal(x) for x in fault_ids]
    f_ords = np.array([x for x in f_ords if x is not None], dtype=np.int64)

    overlap_ids = len(set(normal_ids) & set(fault_ids)) if (normal_ids and fault_ids) else -1

    info = {
        "normal_shards": len(normal_shards),
        "fault_shards": len(fault_shards),
        "normal_flights": n_cnt,
        "fault_flights": f_cnt,
        "total_flights": n_cnt + f_cnt,
        "fault_rate_pct": round(100.0 * f_cnt / max(1, n_cnt + f_cnt), 2),
        "normal_rows": n_rows,
        "fault_rows": f_rows,
        "total_rows": n_rows + f_rows,
        "parquet_gb": round(total_bytes / (1024**3), 4),
        "schema_variants": len(schema_variants),
        "columns": [c[0] for c in schema_ref] if schema_ref else [],
        "dtypes": {c[0]: c[1] for c in schema_ref} if schema_ref else {},
        "duplicate_columns": len([c[0] for c in schema_ref]) != len(set(c[0] for c in schema_ref)) if schema_ref else False,
        "one_row_group_per_flight": rg_per_flight_ok,
        "flight_id_overlap_normal_vs_fault": overlap_ids,
        "normal_duration_rows": summarize_array(np.array(normal_row_counts, dtype=np.float64)),
        "fault_duration_rows": summarize_array(np.array(fault_row_counts, dtype=np.float64)),
        "normal_ordinal_stats": summarize_array(n_ords.astype(np.float64)) if len(n_ords) else {},
        "fault_ordinal_stats": summarize_array(f_ords.astype(np.float64)) if len(f_ords) else {},
        "_normal_row_counts_raw": normal_row_counts,
        "_fault_row_counts_raw": fault_row_counts,
    }
    return info, normal_rgs, fault_rgs


def sample_flights_from_rgs(
    rg_list: list[tuple[Path, int]],
    n_samples: int,
    label_val: int,
) -> list[pd.DataFrame]:
    """Read evenly spaced flights (row groups) across chronological shard order."""
    if not rg_list:
        return []
    idxs = np.unique(np.linspace(0, len(rg_list) - 1, min(n_samples, len(rg_list)), dtype=int))
    by_file: dict[Path, list[int]] = {}
    for idx in idxs:
        sp, rg_idx = rg_list[int(idx)]
        by_file.setdefault(sp, []).append(rg_idx)

    flights = []
    for sp, rgs in by_file.items():
        pf = pq.ParquetFile(sp)
        for rg_idx in rgs:
            df = pf.read_row_group(rg_idx).to_pandas()
            df["label"] = label_val
            flights.append(df)
    return flights


def ffill_ram_doors(df: pd.DataFrame) -> pd.DataFrame:
    """Forward/backward fill staggered 0.5 Hz ram-air door columns within a single flight."""
    out = df.copy()
    for col in ("pack1_ram_i_dr", "pack1_ram_o_dr", "pack2_ram_i_dr", "pack2_ram_o_dr"):
        if col in out.columns:
            out[col] = out[col].ffill().bfill()
    return out


def compute_flight_features(df: pd.DataFrame) -> dict:
    """Compute per-flight summary features, quality stats, ADF, ACF, FFT."""
    fid = str(df["flight_id"].iloc[0])
    ordinal = parse_flight_ordinal(fid)
    label = int(df["label"].iloc[0])
    n_rows = len(df)

    # Time delta check
    t = df["time"].to_numpy(dtype=np.int64)
    diffs = np.diff(t)
    dt_med_ns = float(np.median(diffs)) if len(diffs) else 0.0
    dt_non_1s = int(np.sum(diffs != 1_000_000_000)) if len(diffs) else 0

    # Staggered ram-air door check
    p1_valid = df["pack1_ram_i_dr"].notna().to_numpy()
    p2_valid = df["pack2_ram_i_dr"].notna().to_numpy()
    anti_phase_frac = float(np.mean(p1_valid ^ p2_valid))

    # Standard windows eligibility
    phase_arr = df["flight_phase"].to_numpy(dtype=np.float64)
    eligible, missing_trans = check_standard_windows(phase_arr)

    # Forward-fill ram doors for symmetry & correlation
    df_ff = ffill_ram_doors(df)

    row = {
        "flight_id": fid,
        "ordinal": ordinal if ordinal is not None else -1,
        "label": label,
        "n_rows": n_rows,
        "dt_med_ms": dt_med_ns / 1e6,
        "dt_non_1s_count": dt_non_1s,
        "anti_phase_ram_frac": anti_phase_frac,
        "eligible_standard_windows": int(eligible),
        "missing_transitions": missing_trans,
        "col_0_null_frac": float(df["col_0"].isna().mean()) if "col_0" in df.columns else 1.0,
    }

    # Per-sensor flight-level stats & quality
    zero_spikes = {}
    flatlines_air = {}
    airborne = np.isin(np.floor(phase_arr + 0.5).astype(int), [4, 5, 6, 7])

    for s in SENSORS:
        v = df[s].to_numpy(dtype=np.float64)
        valid = v[np.isfinite(v)]
        if len(valid) > 0:
            row[f"{s}__mean"] = float(np.mean(valid))
            row[f"{s}__std"] = float(np.std(valid))
            row[f"{s}__p99_p01"] = float(np.percentile(valid, 99) - np.percentile(valid, 1))
        else:
            row[f"{s}__mean"] = np.nan
            row[f"{s}__std"] = np.nan
            row[f"{s}__p99_p01"] = np.nan

        # Isolated zero spikes on non-NaN series
        v_clean = df_ff[s].to_numpy(dtype=np.float64)
        if len(v_clean) > 2:
            z_sp = int(np.sum((v_clean[1:-1] == 0.0) & (v_clean[:-2] != 0.0) & (v_clean[2:] != 0.0)))
        else:
            z_sp = 0
        zero_spikes[s] = z_sp

        # Max consecutive flatline during airborne phases (4..7)
        if np.sum(airborne) > 5:
            va = v_clean[airborne]
            if len(va) > 1:
                neq = np.flatnonzero(va[1:] != va[:-1])
                idx = np.r_[-1, neq, len(va) - 1]
                max_run = int(np.max(np.diff(idx)))
            else:
                max_run = len(va)
        else:
            max_run = 0
        flatlines_air[s] = max_run

    # Bilateral symmetry residuals (on ffilled df)
    for name, c1, c2 in SYMMETRY_PAIRS:
        diff = df_ff[c1].to_numpy(dtype=np.float64) - df_ff[c2].to_numpy(dtype=np.float64)
        adiff = np.abs(diff)
        row[f"sym_{name}__mean"] = float(np.nanmean(diff))
        row[f"sym_{name}__abs_mean"] = float(np.nanmean(adiff))
        row[f"sym_{name}__abs_p95"] = float(np.nanpercentile(adiff, 95))
        row[f"sym_{name}__abs_max"] = float(np.nanmax(adiff))

    # Cruise-phase (phase == 6) stationarity (ADF), ACF, FFT
    cruise_mask = np.floor(phase_arr + 0.5).astype(int) == 6
    adf_results = {}
    acf_results = {}
    fft_results = {}
    if np.sum(cruise_mask) >= 150:
        # Take longest contiguous cruise block
        idx_c = np.flatnonzero(cruise_mask)
        splits = np.where(np.diff(idx_c) > 1)[0] + 1
        blocks = np.split(idx_c, splits)
        longest = max(blocks, key=len)
        if len(longest) >= 150:
            for s in ["precool_press1", "precool_press2", "precool_temp1", "bmps1", "n21", "prv_eng1_r", "hpv_eng1_r"]:
                sig = df_ff[s].to_numpy(dtype=np.float64)[longest]
                sig = sig[np.isfinite(sig)]
                if len(sig) < 120 or np.std(sig) < 1e-8:
                    adf_results[s] = None
                    acf_results[s] = {"lag1": 1.0, "lag5": 1.0, "lag30": 1.0}
                    fft_results[s] = {"hf_ratio": 0.0, "dom_freq_hz": 0.0}
                    continue
                try:
                    res = adfuller(sig[:1000], autolag="AIC")
                    adf_results[s] = float(res[1]) < 0.05
                except Exception:
                    adf_results[s] = None

                sig_z = sig - np.mean(sig)
                denom = np.dot(sig_z, sig_z)
                acf_results[s] = {
                    "lag1": float(np.dot(sig_z[:-1], sig_z[1:]) / denom) if denom > 0 else 0.0,
                    "lag5": float(np.dot(sig_z[:-5], sig_z[5:]) / denom) if denom > 0 and len(sig_z) > 5 else 0.0,
                    "lag30": float(np.dot(sig_z[:-30], sig_z[30:]) / denom) if denom > 0 and len(sig_z) > 30 else 0.0,
                }

                # FFT power ratio: f >= 0.05 Hz vs total AC power (1 Hz sampling)
                fft_vals = np.fft.rfft(sig_z)
                freqs = np.fft.rfftfreq(len(sig_z), d=1.0)
                psd = (np.abs(fft_vals) ** 2)
                psd[0] = 0.0  # remove DC
                tot_p = np.sum(psd)
                if tot_p > 1e-12:
                    hf_p = np.sum(psd[freqs >= 0.05])
                    dom_f = float(freqs[int(np.argmax(psd))])
                    fft_results[s] = {"hf_ratio": float(hf_p / tot_p), "dom_freq_hz": dom_f}
                else:
                    fft_results[s] = {"hf_ratio": 0.0, "dom_freq_hz": 0.0}

    return {
        "flight_row": row,
        "zero_spikes": zero_spikes,
        "flatlines_air": flatlines_air,
        "adf_cruise_stationary": adf_results,
        "acf_cruise": acf_results,
        "fft_cruise": fft_results,
    }


def analyze_subset(subset: str, data_root: Path, n_samples: int) -> tuple[dict, dict]:
    t0 = time.time()
    sdir = data_root / subset
    meta, normal_rgs, fault_rgs = audit_subset_metadata(sdir)

    normal_dfs = sample_flights_from_rgs(normal_rgs, n_samples, label_val=0)
    fault_dfs = sample_flights_from_rgs(fault_rgs, n_samples, label_val=1)
    all_dfs = normal_dfs + fault_dfs

    # Per-flight analysis
    flight_records = []
    zero_spike_totals = {0: {s: 0 for s in SENSORS}, 1: {s: 0 for s in SENSORS}}
    row_totals = {0: 0, 1: 0}
    flatline_max = {0: {s: [] for s in SENSORS}, 1: {s: [] for s in SENSORS}}
    adf_counts = {0: {}, 1: {}}
    acf_vals = {0: {}, 1: {}}
    fft_vals = {0: {}, 1: {}}

    for df in all_dfs:
        lbl = int(df["label"].iloc[0])
        res = compute_flight_features(df)
        flight_records.append(res["flight_row"])
        row_totals[lbl] += len(df)
        for s in SENSORS:
            zero_spike_totals[lbl][s] += res["zero_spikes"][s]
            flatline_max[lbl][s].append(res["flatlines_air"][s])
        for s, st in res["adf_cruise_stationary"].items():
            if st is not None:
                adf_counts[lbl].setdefault(s, []).append(int(st))
        for s, ac in res["acf_cruise"].items():
            acf_vals[lbl].setdefault(s, []).append(ac)
        for s, ff in res["fft_cruise"].items():
            fft_vals[lbl].setdefault(s, []).append(ff)

    flight_df = pd.DataFrame(flight_records)

    # Concatenate sampled frames for pointwise / phase-stratified / correlation analysis
    df_norm = pd.concat(normal_dfs, ignore_index=True)
    df_fault = pd.concat(fault_dfs, ignore_index=True)
    df_norm_ff = pd.concat([ffill_ram_doors(d) for d in normal_dfs], ignore_index=True)
    df_fault_ff = pd.concat([ffill_ram_doors(d) for d in fault_dfs], ignore_index=True)

    # Missingness & dt summary
    null_frac_norm = {c: round(float(df_norm[c].isna().mean()), 4) for c in df_norm.columns if c not in ("flight_id", "label")}
    null_frac_fault = {c: round(float(df_fault[c].isna().mean()), 4) for c in df_fault.columns if c not in ("flight_id", "label")}

    # Flight phase distribution (0..13)
    ph_n = np.floor(df_norm["flight_phase"].to_numpy(dtype=np.float64) + 0.5).astype(int)
    ph_f = np.floor(df_fault["flight_phase"].to_numpy(dtype=np.float64) + 0.5).astype(int)
    phase_dist = {}
    for ph in sorted(set(np.unique(ph_n)) | set(np.unique(ph_f))):
        phase_dist[str(int(ph))] = {
            "normal_pct": round(100.0 * float(np.mean(ph_n == ph)), 3),
            "fault_pct": round(100.0 * float(np.mean(ph_f == ph)), 3),
        }

    # Per-sensor summary stats & pointwise + flight-level separability
    sensor_stats = {}
    flight_level_sep = {}
    pointwise_sep = {}
    for s in SENSORS:
        xn = df_norm[s].to_numpy(dtype=np.float64)
        xf = df_fault[s].to_numpy(dtype=np.float64)
        sensor_stats[s] = {
            "normal": summarize_array(xn),
            "fault": summarize_array(xf),
        }
        pointwise_sep[s] = separation_metrics(xf, xn)

        fn = flight_df.loc[flight_df["label"] == 0, f"{s}__mean"].to_numpy(dtype=np.float64)
        ff = flight_df.loc[flight_df["label"] == 1, f"{s}__mean"].to_numpy(dtype=np.float64)
        fn_std = flight_df.loc[flight_df["label"] == 0, f"{s}__std"].to_numpy(dtype=np.float64)
        ff_std = flight_df.loc[flight_df["label"] == 1, f"{s}__std"].to_numpy(dtype=np.float64)
        flight_level_sep[s] = {
            "mean": separation_metrics(ff, fn),
            "std": separation_metrics(ff_std, fn_std),
        }

    # Mutual Information (Ross 2014 discrete-continuous KSG estimator) on flight-level features
    mi_cols = [f"{s}__mean" for s in SENSORS] + [f"{s}__std" for s in SENSORS] + [f"sym_{p[0]}__abs_mean" for p in SYMMETRY_PAIRS]
    X_mi = flight_df[mi_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y_mi = flight_df["label"].to_numpy(dtype=int)
    mi_scores = mutual_info_binary_ksg(X_mi, y_mi, k=5)
    mi_ranked = sorted(
        [{"feature": col, "mi": round(float(sc), 4)} for col, sc in zip(mi_cols, mi_scores)],
        key=lambda x: x["mi"],
        reverse=True,
    )

    # Phase-stratified pointwise Cohen's d
    phase_stratified_d = {}
    for gname, plist in PHASE_GROUPS.items():
        mn = np.isin(ph_n, plist)
        mf = np.isin(ph_f, plist)
        phase_stratified_d[gname] = {}
        for s in SENSORS:
            phase_stratified_d[gname][s] = round(
                cohens_d(df_fault_ff[s].to_numpy(dtype=np.float64)[mf], df_norm_ff[s].to_numpy(dtype=np.float64)[mn]),
                4,
            )

    # Symmetry residuals separability (pointwise & flight-level)
    symmetry_analysis = {}
    for name, c1, c2 in SYMMETRY_PAIRS:
        dn = np.abs(df_norm_ff[c1].to_numpy(dtype=np.float64) - df_norm_ff[c2].to_numpy(dtype=np.float64))
        df_v = np.abs(df_fault_ff[c1].to_numpy(dtype=np.float64) - df_fault_ff[c2].to_numpy(dtype=np.float64))
        fn_sym = flight_df.loc[flight_df["label"] == 0, f"sym_{name}__abs_mean"].to_numpy(dtype=np.float64)
        ff_sym = flight_df.loc[flight_df["label"] == 1, f"sym_{name}__abs_mean"].to_numpy(dtype=np.float64)
        fn_p95 = flight_df.loc[flight_df["label"] == 0, f"sym_{name}__abs_p95"].to_numpy(dtype=np.float64)
        ff_p95 = flight_df.loc[flight_df["label"] == 1, f"sym_{name}__abs_p95"].to_numpy(dtype=np.float64)
        symmetry_analysis[name] = {
            "normal_abs": summarize_array(dn),
            "fault_abs": summarize_array(df_v),
            "pointwise_abs_sep": separation_metrics(df_v, dn),
            "flight_abs_mean_sep": separation_metrics(ff_sym, fn_sym),
            "flight_abs_p95_sep": separation_metrics(ff_p95, fn_p95),
        }

    # Cross-sensor Pearson & Spearman correlations + shifts
    corr_n = df_norm_ff[SENSORS].corr(method="pearson").fillna(0.0)
    corr_f = df_fault_ff[SENSORS].corr(method="pearson").fillna(0.0)
    corr_diff = corr_f - corr_n

    # Subsample 50k rows for fast Spearman
    step_n = max(1, len(df_norm_ff) // 50000)
    step_f = max(1, len(df_fault_ff) // 50000)
    scorr_n = df_norm_ff[SENSORS].iloc[::step_n].corr(method="spearman").fillna(0.0)
    scorr_f = df_fault_ff[SENSORS].iloc[::step_f].corr(method="spearman").fillna(0.0)
    scorr_diff = scorr_f - scorr_n

    top_pearson_shifts = []
    top_spearman_shifts = []
    for i in range(len(SENSORS)):
        for j in range(i + 1, len(SENSORS)):
            s1, s2 = SENSORS[i], SENSORS[j]
            top_pearson_shifts.append({
                "pair": f"{s1} <-> {s2}",
                "r_normal": round(float(corr_n.iloc[i, j]), 4),
                "r_fault": round(float(corr_f.iloc[i, j]), 4),
                "delta_r": round(float(corr_diff.iloc[i, j]), 4),
                "abs_delta_r": round(abs(float(corr_diff.iloc[i, j])), 4),
            })
            top_spearman_shifts.append({
                "pair": f"{s1} <-> {s2}",
                "rho_normal": round(float(scorr_n.iloc[i, j]), 4),
                "rho_fault": round(float(scorr_f.iloc[i, j]), 4),
                "delta_rho": round(float(scorr_diff.iloc[i, j]), 4),
                "abs_delta_rho": round(abs(float(scorr_diff.iloc[i, j])), 4),
            })
    top_pearson_shifts.sort(key=lambda x: x["abs_delta_r"], reverse=True)
    top_spearman_shifts.sort(key=lambda x: x["abs_delta_rho"], reverse=True)

    # Zero-spike rates per 10k rows
    zero_spike_rates = {}
    for s in SENSORS:
        zero_spike_rates[s] = {
            "normal_per_10k": round(10000.0 * zero_spike_totals[0][s] / max(1, row_totals[0]), 3),
            "fault_per_10k": round(10000.0 * zero_spike_totals[1][s] / max(1, row_totals[1]), 3),
            "normal_max_air_flatline": int(max(flatline_max[0][s])) if flatline_max[0][s] else 0,
            "fault_max_air_flatline": int(max(flatline_max[1][s])) if flatline_max[1][s] else 0,
        }

    # Cruise stationarity / ACF / FFT summary
    cruise_dynamics = {}
    for s in ["precool_press1", "precool_press2", "precool_temp1", "bmps1", "n21", "prv_eng1_r", "hpv_eng1_r"]:
        n_adf = adf_counts[0].get(s, [])
        f_adf = adf_counts[1].get(s, [])
        n_acf = acf_vals[0].get(s, [])
        f_acf = acf_vals[1].get(s, [])
        n_fft = fft_vals[0].get(s, [])
        f_fft = fft_vals[1].get(s, [])
        cruise_dynamics[s] = {
            "normal_adf_stationary_pct": round(100.0 * np.mean(n_adf), 1) if n_adf else None,
            "fault_adf_stationary_pct": round(100.0 * np.mean(f_adf), 1) if f_adf else None,
            "normal_acf_lag1": round(float(np.mean([a["lag1"] for a in n_acf])), 4) if n_acf else None,
            "fault_acf_lag1": round(float(np.mean([a["lag1"] for a in f_acf])), 4) if f_acf else None,
            "normal_acf_lag30": round(float(np.mean([a["lag30"] for a in n_acf])), 4) if n_acf else None,
            "fault_acf_lag30": round(float(np.mean([a["lag30"] for a in f_acf])), 4) if f_acf else None,
            "normal_hf_power_ratio": round(float(np.mean([f["hf_ratio"] for f in n_fft])), 4) if n_fft else None,
            "fault_hf_power_ratio": round(float(np.mean([f["hf_ratio"] for f in f_fft])), 4) if f_fft else None,
        }

    # Chronological drift within normal flights (earliest half vs latest half)
    norm_flights = flight_df[flight_df["label"] == 0].sort_values("ordinal")
    half = len(norm_flights) // 2
    drift_stats = {}
    if half >= 5:
        early = norm_flights.iloc[:half]
        late = norm_flights.iloc[-half:]
        for s in SENSORS:
            drift_stats[s] = separation_metrics(
                late[f"{s}__mean"].to_numpy(dtype=np.float64),
                early[f"{s}__mean"].to_numpy(dtype=np.float64),
            )

    # Pneuma _STANDARD_WINDOWS eligibility rate
    elig_norm = float(flight_df.loc[flight_df["label"] == 0, "eligible_standard_windows"].mean())
    elig_fault = float(flight_df.loc[flight_df["label"] == 1, "eligible_standard_windows"].mean())

    summary = {
        "metadata": {k: v for k, v in meta.items() if not k.startswith("_")},
        "sample_counts": {
            "normal_flights_sampled": len(normal_dfs),
            "fault_flights_sampled": len(fault_dfs),
            "normal_rows_sampled": len(df_norm),
            "fault_rows_sampled": len(df_fault),
            "dt_median_ms_normal": round(float(flight_df.loc[flight_df["label"] == 0, "dt_med_ms"].median()), 3),
            "dt_median_ms_fault": round(float(flight_df.loc[flight_df["label"] == 1, "dt_med_ms"].median()), 3),
            "dt_non_1s_total": int(flight_df["dt_non_1s_count"].sum()),
            "anti_phase_ram_door_frac_mean": round(float(flight_df["anti_phase_ram_frac"].mean()), 4),
            "pneuma_standard_window_eligible_normal_pct": round(100.0 * elig_norm, 1),
            "pneuma_standard_window_eligible_fault_pct": round(100.0 * elig_fault, 1),
        },
        "null_frac": {"normal": null_frac_norm, "fault": null_frac_fault},
        "flight_phase_distribution": phase_dist,
        "sensor_summary_stats": sensor_stats,
        "pointwise_separability": pointwise_sep,
        "flight_level_separability": flight_level_sep,
        "mutual_information_top15": mi_ranked[:15],
        "phase_stratified_cohens_d": phase_stratified_d,
        "symmetry_residuals": symmetry_analysis,
        "top_pearson_correlation_shifts": top_pearson_shifts[:12],
        "top_spearman_correlation_shifts": top_spearman_shifts[:12],
        "signal_quality_and_zero_spikes": zero_spike_rates,
        "cruise_dynamics_adf_acf_fft": cruise_dynamics,
        "chronological_drift_normal_early_vs_late": drift_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    plot_cache = {
        "normal_durations": meta["_normal_row_counts_raw"],
        "fault_durations": meta["_fault_row_counts_raw"],
        "flight_df": flight_df,
        "corr_n": corr_n,
        "corr_diff": corr_diff,
        "sample_norm_zoom": normal_dfs[0].iloc[:30].copy(),
        "sample_norm_cruise": df_norm_ff[np.floor(df_norm_ff["flight_phase"] + 0.5).astype(int) == 6].head(600),
        "sample_fault_cruise": df_fault_ff[np.floor(df_fault_ff["flight_phase"] + 0.5).astype(int) == 6].head(600),
    }

    del df_norm, df_fault, df_norm_ff, df_fault_ff, normal_dfs, fault_dfs, all_dfs
    gc.collect()
    return summary, plot_cache


def make_plots(results: dict, caches: dict, out_dir: Path) -> list[str]:
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    })
    saved = []

    # 1. Dataset Overview & Flight Duration Distributions
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    subs = A320_SUBSETS
    n_cnts = [results[s]["metadata"]["normal_flights"] for s in subs]
    f_cnts = [results[s]["metadata"]["fault_flights"] for s in subs]
    x = np.arange(len(subs))
    w = 0.38
    axes[0].bar(x - w / 2, n_cnts, w, label="Normal", color="#2b6cb0")
    axes[0].bar(x + w / 2, f_cnts, w, label="Fault Warning", color="#c53030")
    for i, (nc, fc) in enumerate(zip(n_cnts, f_cnts)):
        rate = results[subs[i]]["metadata"]["fault_rate_pct"]
        axes[0].text(i + w / 2, fc + 120, f"{fc:,}\n({rate:.1f}%)", ha="center", va="bottom", fontsize=7.5, color="#9b2c2c")
        axes[0].text(i - w / 2, nc + 120, f"{nc:,}", ha="center", va="bottom", fontsize=7.5, color="#2b6cb0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(subs, fontweight="bold")
    axes[0].set_ylabel("Number of Flights (1 Row Group = 1 Flight)")
    axes[0].set_title("A320 Full Cohort Flight Counts & Fault Rates")
    axes[0].set_ylim(0, max(n_cnts) * 1.18)
    axes[0].legend()

    # Duration boxplots (minutes at 1 Hz)
    box_data = []
    box_labels = []
    box_colors = []
    for s in subs:
        nd = np.array(caches[s]["normal_durations"]) / 60.0
        fd = np.array(caches[s]["fault_durations"]) / 60.0
        box_data.extend([nd, fd])
        box_labels.extend([f"{s}\nNorm", f"{s}\nFault"])
        box_colors.extend(["#63b3ed", "#fc8181"])
    bp = axes[1].boxplot(box_data, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1.5))
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
    axes[1].set_xticklabels(box_labels, fontsize=7.5)
    axes[1].set_ylabel("Flight Duration (minutes @ 1 Hz)")
    axes[1].set_title("Full-Cohort Flight Duration Distribution (Outliers Hidden)")
    fig.tight_layout()
    p1 = out_dir / "01_dataset_overview_and_durations.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # 2. Missingness, Staggered 0.5 Hz Ram Doors & Zero-Spike Artifacts
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    zoom = caches["320-DIFF"]["sample_norm_zoom"].reset_index(drop=True)
    t_sec = (zoom["time"] - zoom["time"].iloc[0]) / 1e9
    for col, lbl, mk, clr in [
        ("pack1_ram_i_dr", "pack1_ram_i_dr (odd sec)", "o", "#2b6cb0"),
        ("pack2_ram_i_dr", "pack2_ram_i_dr (even sec)", "s", "#dd6b20"),
    ]:
        mask = zoom[col].notna()
        axes[0].plot(t_sec[mask], zoom.loc[mask, col], marker=mk, linestyle="--", alpha=0.85, label=lbl, color=clr)
        nan_t = t_sec[~mask]
        axes[0].scatter(nan_t, np.full(len(nan_t), zoom[col].min() - 3), marker="x", color=clr, s=25, alpha=0.6)
    axes[0].set_xlabel("Elapsed Flight Time (s)")
    axes[0].set_ylabel("Ram-Air Inlet Door Position")
    axes[0].set_title("Anti-Phase 0.5 Hz Staggered Sampling (x = NaN at 1 Hz)")
    axes[0].legend(fontsize=8)

    # Zero-spike rates across subsets (top sensors)
    spike_mat = np.zeros((len(SENSORS), len(subs)))
    for j, s in enumerate(subs):
        for i, sen in enumerate(SENSORS):
            spike_mat[i, j] = max(
                results[s]["signal_quality_and_zero_spikes"][sen]["normal_per_10k"],
                results[s]["signal_quality_and_zero_spikes"][sen]["fault_per_10k"],
            )
    im = axes[1].imshow(spike_mat, aspect="auto", cmap="YlOrRd")
    axes[1].set_xticks(np.arange(len(subs)))
    axes[1].set_xticklabels(subs, fontweight="bold")
    axes[1].set_yticks(np.arange(len(SENSORS)))
    axes[1].set_yticklabels(SENSORS, fontsize=8)
    axes[1].set_title("Isolated Zero-Spike Rate (max per 10k samples)")
    for i in range(len(SENSORS)):
        for j in range(len(subs)):
            val = spike_mat[i, j]
            if val > 0.05:
                axes[1].text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7, color="black" if val < 15 else "white")
    fig.colorbar(im, ax=axes[1], shrink=0.85)
    fig.tight_layout()
    p2 = out_dir / "02_missingness_staggered_and_quality.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # 3. Flight-Phase Stratification & Pneuma Window Eligibility
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [2.2, 1.0]})
    phases = [str(i) for i in range(14)]
    ph_n_mat = np.zeros((len(subs), len(phases)))
    ph_f_mat = np.zeros((len(subs), len(phases)))
    for i, s in enumerate(subs):
        pd_map = results[s]["flight_phase_distribution"]
        for j, ph in enumerate(phases):
            ph_n_mat[i, j] = pd_map.get(ph, {}).get("normal_pct", 0.0)
            ph_f_mat[i, j] = pd_map.get(ph, {}).get("fault_pct", 0.0)
    x_ph = np.arange(len(phases))
    axes[0].plot(x_ph, ph_n_mat.mean(axis=0), "o-", color="#2b6cb0", lw=2, label="Normal (mean % across subsets)")
    axes[0].plot(x_ph, ph_f_mat.mean(axis=0), "s--", color="#c53030", lw=2, label="Fault Warning (mean % across subsets)")
    axes[0].set_xticks(x_ph)
    axes[0].set_xticklabels(phases)
    axes[0].set_xlabel("Flight Phase Code (0..13)")
    axes[0].set_ylabel("Share of 1 Hz Samples (%)")
    axes[0].set_title("Flight Phase Occupancy: Cruise (Phase 6) Dominates (~60%)")
    axes[0].legend()

    el_n = [results[s]["sample_counts"]["pneuma_standard_window_eligible_normal_pct"] for s in subs]
    el_f = [results[s]["sample_counts"]["pneuma_standard_window_eligible_fault_pct"] for s in subs]
    axes[1].bar(x - w / 2, el_n, w, label="Normal", color="#2b6cb0")
    axes[1].bar(x + w / 2, el_f, w, label="Fault", color="#c53030")
    for i, (en, ef) in enumerate(zip(el_n, el_f)):
        axes[1].text(i - w / 2, en + 1.5, f"{en:.0f}%", ha="center", fontsize=7.5)
        axes[1].text(i + w / 2, ef + 1.5, f"{ef:.0f}%", ha="center", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.replace("320-", "") for s in subs], fontweight="bold")
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("Eligible Flights (%)")
    axes[1].set_title("Pneuma _STANDARD_WINDOWS Eligibility")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p3 = out_dir / "03_flight_phase_distribution.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # 4. Sensor + Symmetry Flight-Level Separability Heatmap (AUROC)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    rows_labels = SENSORS + [f"sym_{p[0]}" for p in SYMMETRY_PAIRS]
    auc_mat = np.zeros((len(rows_labels), len(subs)))
    d_mat = np.zeros((len(rows_labels), len(subs)))
    for j, s in enumerate(subs):
        for i, sen in enumerate(SENSORS):
            auc_mat[i, j] = results[s]["flight_level_separability"][sen]["mean"]["auroc"]
            d_mat[i, j] = results[s]["flight_level_separability"][sen]["mean"]["cohens_d"]
        for k, (pname, _, _) in enumerate(SYMMETRY_PAIRS):
            idx = len(SENSORS) + k
            auc_mat[idx, j] = results[s]["symmetry_residuals"][pname]["flight_abs_mean_sep"]["auroc"]
            d_mat[idx, j] = results[s]["symmetry_residuals"][pname]["flight_abs_mean_sep"]["cohens_d"]

    im1 = axes[0].imshow(auc_mat, aspect="auto", cmap="viridis", vmin=0.5, vmax=1.0)
    axes[0].set_xticks(np.arange(len(subs)))
    axes[0].set_xticklabels([s.replace("320-", "") for s in subs], fontweight="bold")
    axes[0].set_yticks(np.arange(len(rows_labels)))
    axes[0].set_yticklabels(rows_labels, fontsize=8)
    axes[0].axhline(len(SENSORS) - 0.5, color="white", lw=1.5, ls="--")
    axes[0].set_title("Flight-Level AUROC (Mean / |L-R| Symmetry)")
    for i in range(len(rows_labels)):
        for j in range(len(subs)):
            v = auc_mat[i, j]
            axes[0].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="black" if v > 0.78 else "white")
    fig.colorbar(im1, ax=axes[0], shrink=0.8)

    vmax = max(1.5, float(np.max(np.abs(d_mat))))
    im2 = axes[1].imshow(d_mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[1].set_xticks(np.arange(len(subs)))
    axes[1].set_xticklabels([s.replace("320-", "") for s in subs], fontweight="bold")
    axes[1].set_yticks(np.arange(len(rows_labels)))
    axes[1].set_yticklabels(rows_labels, fontsize=8)
    axes[1].axhline(len(SENSORS) - 0.5, color="black", lw=1.2, ls="--")
    axes[1].set_title("Flight-Level Cohen's d (Fault - Normal)")
    for i in range(len(rows_labels)):
        for j in range(len(subs)):
            v = d_mat[i, j]
            axes[1].text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > vmax * 0.55 else "black")
    fig.colorbar(im2, ax=axes[1], shrink=0.8)
    fig.tight_layout()
    p4 = out_dir / "04_sensor_effect_sizes_heatmap.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # 5. Symmetry Residuals Boxplots across all 5 subsets
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    sym_keys = ["precool_press", "bmps", "precool_temp", "prv", "hpv", "n2"]
    for ax, skey in zip(axes.flat, sym_keys):
        bdata, blbls, bclrs = [], [], []
        for s in subs:
            fdf = caches[s]["flight_df"]
            col = f"sym_{skey}__abs_mean"
            bdata.append(fdf.loc[fdf["label"] == 0, col].dropna().to_numpy())
            bdata.append(fdf.loc[fdf["label"] == 1, col].dropna().to_numpy())
            blbls.extend([f"{s.replace('320-', '')}\nN", f"{s.replace('320-', '')}\nF"])
            bclrs.extend(["#63b3ed", "#fc8181"])
        bp = ax.boxplot(bdata, patch_artist=True, showfliers=True, flierprops=dict(marker="o", markersize=3, alpha=0.5),
                        medianprops=dict(color="black", lw=1.4))
        for p, c in zip(bp["boxes"], bclrs):
            p.set_facecolor(c)
        ax.set_xticklabels(blbls, fontsize=7)
        ax.set_title(f"Flight Mean |Eng1 - Eng2|: {skey}")
    fig.suptitle("Engine-1 vs Engine-2 Bilateral Symmetry Residuals (Normal vs Fault Warning)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p5 = out_dir / "05_symmetry_residuals_boxplots.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    # 6. Correlation Matrix (Normal) & Correlation Shifts per Subset
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    cn = caches["320-DIFF"]["corr_n"]
    im0 = axes[0, 0].imshow(cn.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0, 0].set_title("Baseline Normal Correlation (320-DIFF)")
    axes[0, 0].set_xticks(np.arange(len(SENSORS)))
    axes[0, 0].set_xticklabels(SENSORS, rotation=90, fontsize=6.5)
    axes[0, 0].set_yticks(np.arange(len(SENSORS)))
    axes[0, 0].set_yticklabels(SENSORS, fontsize=6.5)
    fig.colorbar(im0, ax=axes[0, 0], shrink=0.75)

    for ax, s in zip(axes.flat[1:], subs):
        cd = caches[s]["corr_diff"].to_numpy()
        im = ax.imshow(cd, cmap="PuOr", vmin=-0.6, vmax=0.6)
        ax.set_title(f"Correlation Shift Δr (Fault - Normal): {s}")
        ax.set_xticks(np.arange(len(SENSORS)))
        ax.set_xticklabels(SENSORS, rotation=90, fontsize=6.5)
        ax.set_yticks(np.arange(len(SENSORS)))
        ax.set_yticklabels(SENSORS, fontsize=6.5)
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout()
    p6 = out_dir / "06_correlation_shifts_heatmaps.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p6))

    # 7. Spectral / ACF & Chronological Drift
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    # Panel A: High-freq power ratio in Cruise across subsets for precool_press1 & prv_eng1_r
    hf_n = [results[s]["cruise_dynamics_adf_acf_fft"]["precool_press1"]["normal_hf_power_ratio"] or 0.0 for s in subs]
    hf_f = [results[s]["cruise_dynamics_adf_acf_fft"]["precool_press1"]["fault_hf_power_ratio"] or 0.0 for s in subs]
    axes[0].bar(x - w / 2, hf_n, w, label="Normal", color="#2b6cb0")
    axes[0].bar(x + w / 2, hf_f, w, label="Fault", color="#c53030")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.replace("320-", "") for s in subs], fontweight="bold")
    axes[0].set_ylabel("HF Power Ratio (f >= 0.05 Hz)")
    axes[0].set_title("Cruise Spectral HF Power (precool_press1)")
    axes[0].legend(fontsize=8)

    # Panel B: Cruise ACF lag-30 decay for bmps1
    ac_n = [results[s]["cruise_dynamics_adf_acf_fft"]["bmps1"]["normal_acf_lag30"] or 0.0 for s in subs]
    ac_f = [results[s]["cruise_dynamics_adf_acf_fft"]["bmps1"]["fault_acf_lag30"] or 0.0 for s in subs]
    axes[1].bar(x - w / 2, ac_n, w, label="Normal", color="#2b6cb0")
    axes[1].bar(x + w / 2, ac_f, w, label="Fault", color="#c53030")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.replace("320-", "") for s in subs], fontweight="bold")
    axes[1].set_ylabel("Mean ACF at Lag 30s")
    axes[1].set_title("Cruise Autocorrelation Persistence (bmps1)")
    axes[1].legend(fontsize=8)

    # Panel C: Chronological drift |Cohen's d| (Early vs Late Normal flights)
    drift_mat = np.zeros((len(SENSORS), len(subs)))
    for j, s in enumerate(subs):
        for i, sen in enumerate(SENSORS):
            drift_mat[i, j] = results[s]["chronological_drift_normal_early_vs_late"].get(sen, {}).get("abs_d", 0.0)
    im_d = axes[2].imshow(drift_mat, aspect="auto", cmap="Oranges", vmin=0, vmax=1.2)
    axes[2].set_xticks(np.arange(len(subs)))
    axes[2].set_xticklabels([s.replace("320-", "") for s in subs], fontweight="bold")
    axes[2].set_yticks(np.arange(len(SENSORS)))
    axes[2].set_yticklabels(SENSORS, fontsize=7)
    axes[2].set_title("Normal Concept Drift |d| (Early vs Late IDs)")
    fig.colorbar(im_d, ax=axes[2], shrink=0.8)
    fig.tight_layout()
    p7 = out_dir / "07_spectral_acf_and_drift.png"
    fig.savefig(p7, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p7))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"c:\Sensor Anomalies\data\parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"c:\Sensor Anomalies\eda\a320"))
    parser.add_argument("--samples-per-label", type=int, default=25)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    caches = {}

    t_start = time.time()
    for sub in A320_SUBSETS:
        print(f"[{sub}] Running EDA ({args.samples_per_label} normal + {args.samples_per_label} fault flights)...")
        summary, cache = analyze_subset(sub, args.data_root, args.samples_per_label)
        results[sub] = summary
        caches[sub] = cache
        print(f"[{sub}] Done in {summary['elapsed_sec']}s | flights={summary['metadata']['total_flights']:,} | rows={summary['metadata']['total_rows']:,}")

    # Cross-subset shared normal cohort check via flight duration multisets
    norm_multisets = {s: sorted(caches[s]["normal_durations"]) for s in A320_SUBSETS}
    cohort_checks = {
        "diff_hpv_normal_row_multiset_identical": norm_multisets["320-DIFF"] == norm_multisets["320-HPV"],
        "diff_prv_normal_row_multiset_identical": norm_multisets["320-DIFF"] == norm_multisets["320-PRV"],
        "weav_low_normal_row_multiset_identical": norm_multisets["320-WEAV"] == norm_multisets["320-LOW"],
    }

    plots = make_plots(results, caches, args.out_dir)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "samples_per_label": args.samples_per_label,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "cross_subset_cohort_checks": cohort_checks,
        "subsets": results,
        "plots": plots,
    }

    json_path = args.out_dir / "eda_a320.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved JSON report to {json_path}")
    print(f"Saved {len(plots)} PNG plots to {args.out_dir}")


if __name__ == "__main__":
    main()
