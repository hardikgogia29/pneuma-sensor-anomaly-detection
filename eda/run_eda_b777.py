"""Comprehensive, bounded-RAM Exploratory Data Analysis for Boeing 777 (`777-PRSOV`).

Analyzes all 12 Zstd Parquet shards under `c:/Sensor Anomalies/data/parquet/777-PRSOV/`:
  1. Full-cohort Parquet metadata & ordinal audit (100% of 6,400 flights / ~183.2M rows):
     exact shapes, schemas, dtypes, duplicate columns, 1 row group = 1 flight check,
     flight_id overlap, ordinal distributions, fault clustering / cohort confounders,
     and flight duration distributions.
  2. Chronologically stratified balanced flight sampling (default 200 normal + 200
     fault_warning streaming; 80 + 80 pooled for timestep distributions) keeping RAM bounded.
  3. Sampling cadence (dt), col_0 / column nullness, constant/dead channels,
     isolated zero-spikes, airborne flatlines, fractional flight_phase audit,
     and flight-phase occupancy (phases 0-13).
  4. Pneuma window attrition audit against `_STANDARD_WINDOWS` (9 transitions, len=2235)
     and all 4 `FORECAST_ANCHORS` (`predict_2_3`, `predict_4_5`, `predict_5_6`, `predict_8_9`).
  5. Per-sensor summary stats (min, p01, p05, p25, median, mean, std, p75, p95, p99, max,
     skew, excess kurtosis) and separability (Cohen's d, KS, AUROC, Wasserstein, KSG MI)
     at both timestep and flight levels, overall and stratified by flight phase (esp. Cruise).
  6. Physics-informed PRSOV diagnostics:
     - Bilateral Engine-1 vs Engine-2 symmetry residuals (`l` vs `r`, `n21` vs `n22`),
     - PRSOV pressure drop (`dp_l = e60031500l - e60041500l`, `dp_r`) & pressure ratio,
     - Discrete state (`e60091515l/r`) agreement & transition profile across phases 0-13,
     - Cross-sensor correlation matrices (Pearson & Spearman) and shifts (Delta r) overall
       and during Cruise.
  7. Cruise-phase (phase 6) dynamics: Welch PSD, spectral entropy, HF power ratio (>=0.05 Hz),
     ACF decay (lags 1, 5, 30, 60), rolling 30s volatility, and ADF stationarity.
  8. Chronological drift audit within normal flights (Q1 vs Q4 PSI, KS, Cohen's d)
     and flight-level univariate P@R10 ranking diagnostics.

Outputs:
  - `c:/Sensor Anomalies/eda/b777/eda_b777.json`
  - `c:/Sensor Anomalies/eda/b777/fig01_inventory_durations_ordinals.png`
  - `c:/Sensor Anomalies/eda/b777/fig02_phase_occupancy_and_windows.png`
  - `c:/Sensor Anomalies/eda/b777/fig03_sensor_distributions_and_effect_sizes.png`
  - `c:/Sensor Anomalies/eda/b777/fig04_prsov_physics_and_symmetry.png`
  - `c:/Sensor Anomalies/eda/b777/fig05_correlation_shifts.png`
  - `c:/Sensor Anomalies/eda/b777/fig06_spectral_acf_and_rolling_var.png`
  - `c:/Sensor Anomalies/eda/b777/fig07_chronological_drift_and_tails.png`

Usage:
    C:\\Users\\harsi\\.conda\\envs\\ai\\python.exe "c:\\Sensor Anomalies\\eda\\run_eda_b777.py"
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
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import signal, spatial, special, stats
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path(r"c:\Sensor Anomalies\data\parquet\777-PRSOV")
OUT_DIR = Path(r"c:\Sensor Anomalies\eda\b777")

SENSORS = [
    "n21",
    "n22",
    "e60031500l",
    "e60031500r",
    "e60041500l",
    "e60041500r",
    "e60091515l",
    "e60091515r",
]

CONTINUOUS_SENSORS = [
    "n21",
    "n22",
    "e60031500l",
    "e60031500r",
    "e60041500l",
    "e60041500r",
]

SYMMETRY_PAIRS = [
    ("n2", "n21", "n22"),
    ("e60031500", "e60031500l", "e60031500r"),
    ("e60041500", "e60041500l", "e60041500r"),
    ("e60091515", "e60091515l", "e60091515r"),
]

# From Pneuma/data_provider/pneuma_tsfile.py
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

FORECAST_ANCHORS = {
    "predict_2_3": ((2, 3, 30, 50),),
    "predict_4_5": ((4, 5, 30, 50),),
    "predict_5_6": ((5, 6, 30, 50),),
    "predict_8_9": ((8, 9, 30, 50),),
}

PHASE_GROUPS = {
    "ground_start (0-2)": [0, 1, 2],
    "takeoff_climb (3-5)": [3, 4, 5],
    "cruise (6)": [6],
    "descent_approach_land (7-13)": [7, 8, 9, 10, 11, 12, 13],
}


def parse_flight_ordinal(fid: str) -> int:
    m = re.search(r"(\d+)$", str(fid))
    return int(m.group(1)) if m else -1


def safe_round(val: Any, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if not math.isfinite(f) else round(f, digits)


def summarize_array(arr: np.ndarray, with_moments: bool = True) -> dict[str, Any]:
    x = arr[np.isfinite(arr)]
    if x.size == 0:
        return {"count": 0}
    qs = np.percentile(x, [1, 5, 25, 50, 75, 95, 99])
    std = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
    out: dict[str, Any] = {
        "count": int(x.size),
        "min": round(float(np.min(x)), 5),
        "p01": round(float(qs[0]), 5),
        "p05": round(float(qs[1]), 5),
        "p25": round(float(qs[2]), 5),
        "median": round(float(qs[3]), 5),
        "mean": round(float(np.mean(x)), 5),
        "std": round(std, 5),
        "p75": round(float(qs[4]), 5),
        "p95": round(float(qs[5]), 5),
        "p99": round(float(qs[6]), 5),
        "max": round(float(np.max(x)), 5),
    }
    if with_moments:
        if x.size > 2 and std > 1e-12:
            out["skew"] = round(float(stats.skew(x, bias=False)), 4)
            out["kurtosis_excess"] = round(float(stats.kurtosis(x, fisher=True, bias=False)), 4)
        else:
            out["skew"] = 0.0
            out["kurtosis_excess"] = 0.0
    return out


def cohens_d(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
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


def separation_metrics(x_pos: np.ndarray, x_neg: np.ndarray, max_n: int = 40000) -> dict[str, Any]:
    xf = x_pos[np.isfinite(x_pos)]
    xn = x_neg[np.isfinite(x_neg)]
    if xf.size < 3 or xn.size < 3:
        return {"cohens_d": 0.0, "abs_d": 0.0, "ks_stat": 0.0, "ks_pvalue": 1.0, "auroc": 0.5, "auroc_signed": 0.5, "wasserstein": 0.0}
    d = cohens_d(xf, xn)
    xf_s = xf[:: max(1, xf.size // max_n)]
    xn_s = xn[:: max(1, xn.size // max_n)]
    ks_stat, ks_p = stats.ks_2samp(xf_s, xn_s)
    wass = float(stats.wasserstein_distance(xf_s, xn_s))
    try:
        u_stat, _ = stats.mannwhitneyu(xf_s, xn_s, alternative="two-sided")
        auc = float(u_stat / (len(xf_s) * len(xn_s)))
        auc_sym = max(auc, 1.0 - auc)
    except Exception:
        auc, auc_sym = 0.5, 0.5
    return {
        "cohens_d": round(d, 4),
        "abs_d": round(abs(d), 4),
        "ks_stat": round(float(ks_stat), 4),
        "ks_pvalue": float(f"{ks_p:.3e}"),
        "auroc": round(auc_sym, 4),
        "auroc_signed": round(auc, 4),
        "wasserstein": round(wass, 5),
    }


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
        finite = np.isfinite(col)
        if not finite.all():
            med = np.nanmedian(col) if finite.any() else 0.0
            col = np.where(finite, col, med)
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
            m_i[mask] = [len(full_tree.query_ball_point(p, r)) - 1 for p, r in zip(c_pts, radii)]
        m_i = np.maximum(m_i, 1.0)
        mi = special.digamma(n) - np.mean(psi_nx) + special.digamma(k) - np.mean(special.digamma(m_i))
        scores[j] = max(0.0, float(mi))
    return scores


def psi_metric(base: np.ndarray, curr: np.ndarray, bins: int = 10) -> float:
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


def precision_at_recall(labels: np.ndarray, scores: np.ndarray, target_recall: float = 0.10, rule: str = "first_crossing") -> float:
    """Match Pneuma/utils/benchmark_metrics.py tied-score precision@recall."""
    y = np.asarray(labels).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    valid = np.isfinite(s)
    if not valid.all():
        s = np.where(valid, s, -np.inf)
    positives = int(y.sum())
    if positives == 0:
        return 0.0
    required = max(1, int(math.ceil(target_recall * positives)))
    order = np.argsort(-s, kind="stable")
    sorted_scores = s[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), y.size - 1]
    cumulative_tp = np.cumsum(y[order])[ends]
    precisions = cumulative_tp / (ends + 1)
    first = int(np.searchsorted(cumulative_tp, required))
    best = first + int(np.argmax(precisions[first:]))
    idx = first if rule == "first_crossing" else best
    return float(precisions[idx])


def check_window_eligibility(phases_raw: np.ndarray, windows: tuple[tuple[int, int, int, int], ...]) -> tuple[bool, list[str]]:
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


def full_shard_inventory() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Scan all 12 Parquet shards via metadata + flight_id column only."""
    shards: list[dict[str, Any]] = []
    flight_index: list[dict[str, Any]] = []
    schema_variants: set[tuple[tuple[str, str, bool], ...]] = set()
    schema_info: list[dict[str, Any]] = []
    one_rg_per_flight = True

    for label_name in ("normal", "fault_warning"):
        for path in sorted(DATA_DIR.glob(f"{label_name}_shard_*.parquet")):
            pf = pq.ParquetFile(path)
            sig = tuple((f.name, str(f.type), f.nullable) for f in pf.schema_arrow)
            schema_variants.add(sig)
            if not schema_info:
                schema_info = [{"name": f.name, "type": str(f.type), "nullable": f.nullable} for f in pf.schema_arrow]
            meta = pf.metadata
            n_rgs = meta.num_row_groups
            fid_col_idx = pf.schema_arrow.get_field_index("flight_id")

            # Verify 1 row group = 1 flight via Parquet statistics or column read
            fids_tbl = pf.read(columns=["flight_id"])
            fid_col = fids_tbl["flight_id"].to_numpy(zero_copy_only=False)
            offset = 0
            rg_fids: list[str] = []
            for rg_idx in range(n_rgs):
                rg = meta.row_group(rg_idx)
                rg_rows = int(rg.num_rows)
                col_meta = rg.column(fid_col_idx)
                if col_meta.is_stats_set and col_meta.statistics.has_min_max:
                    fmin = str(col_meta.statistics.min)
                    fmax = str(col_meta.statistics.max)
                    if fmin != fmax:
                        one_rg_per_flight = False
                    fid = fmin
                else:
                    seg = fid_col[offset : offset + rg_rows]
                    uniq = np.unique(seg)
                    if len(uniq) != 1:
                        one_rg_per_flight = False
                    fid = str(uniq[0]) if len(uniq) else ""
                offset += rg_rows
                rg_fids.append(fid)
                flight_index.append(
                    {
                        "shard": path.name,
                        "path": str(path),
                        "rg_idx": rg_idx,
                        "label": label_name,
                        "flight_id": fid,
                        "ordinal": parse_flight_ordinal(fid),
                        "rows": rg_rows,
                    }
                )
            shards.append(
                {
                    "shard": path.name,
                    "label": label_name,
                    "bytes": int(path.stat().st_size),
                    "size_mb": round(path.stat().st_size / 1e6, 2),
                    "num_row_groups": n_rgs,
                    "num_unique_flights": len(set(rg_fids)),
                    "num_rows": int(meta.num_rows),
                    "ordinal_min": min(parse_flight_ordinal(x) for x in rg_fids),
                    "ordinal_max": max(parse_flight_ordinal(x) for x in rg_fids),
                }
            )

    norm_recs = [r for r in flight_index if r["label"] == "normal"]
    fault_recs = [r for r in flight_index if r["label"] == "fault_warning"]
    norm_ids = {r["flight_id"] for r in norm_recs}
    fault_ids = {r["flight_id"] for r in fault_recs}
    norm_ords = np.array([r["ordinal"] for r in norm_recs], dtype=np.int64)
    fault_ords = np.array([r["ordinal"] for r in fault_recs], dtype=np.int64)
    norm_rows = np.array([r["rows"] for r in norm_recs], dtype=np.float64)
    fault_rows = np.array([r["rows"] for r in fault_recs], dtype=np.float64)

    # Check if ordinals across normal + fault form a contiguous 1..6400 or have clusters
    all_ords = np.concatenate([norm_ords, fault_ords])
    dup_ords = int(len(all_ords) - len(np.unique(all_ords)))

    # Ordinal decile fault density audit
    all_sorted = sorted(flight_index, key=lambda r: r["ordinal"])
    decile_audit = []
    n_tot = len(all_sorted)
    for d in range(10):
        lo = int(d * n_tot / 10)
        hi = int((d + 1) * n_tot / 10)
        chunk = all_sorted[lo:hi]
        fc = sum(1 for r in chunk if r["label"] == "fault_warning")
        decile_audit.append(
            {
                "decile": d + 1,
                "ordinal_min": chunk[0]["ordinal"],
                "ordinal_max": chunk[-1]["ordinal"],
                "n_flights": len(chunk),
                "n_fault": fc,
                "fault_pct": round(100.0 * fc / max(1, len(chunk)), 2),
            }
        )

    col_names = [f["name"] for f in schema_info]
    inventory = {
        "subset": "777-PRSOV",
        "num_shards": len(shards),
        "normal_shards": sum(1 for s in shards if s["label"] == "normal"),
        "fault_shards": sum(1 for s in shards if s["label"] == "fault_warning"),
        "shards": shards,
        "schema": schema_info,
        "schema_variants": len(schema_variants),
        "duplicate_columns": len(col_names) != len(set(col_names)),
        "one_row_group_per_flight": one_rg_per_flight,
        "total_flights": len(flight_index),
        "normal_flights": len(norm_recs),
        "fault_warning_flights": len(fault_recs),
        "fault_rate_pct": round(100.0 * len(fault_recs) / max(1, len(flight_index)), 2),
        "flight_id_overlap_normal_vs_fault": len(norm_ids & fault_ids),
        "duplicate_ordinals_across_classes": dup_ords,
        "total_rows": int(sum(s["num_rows"] for s in shards)),
        "normal_rows": int(norm_rows.sum()),
        "fault_rows": int(fault_rows.sum()),
        "total_parquet_mb": round(sum(s["bytes"] for s in shards) / 1e6, 2),
        "total_parquet_gb": round(sum(s["bytes"] for s in shards) / (1024**3), 4),
        "ordinal_stats": {
            "normal": summarize_array(norm_ords.astype(np.float64), with_moments=False),
            "fault_warning": summarize_array(fault_ords.astype(np.float64), with_moments=False),
        },
        "ordinal_decile_fault_density": decile_audit,
        "row_count_stats": {
            "normal": summarize_array(norm_rows, with_moments=True),
            "fault_warning": summarize_array(fault_rows, with_moments=True),
        },
        "row_count_separation": separation_metrics(fault_rows, norm_rows),
    }
    return inventory, flight_index


def stratified_sample(flight_index: list[dict[str, Any]], label: str, n: int) -> list[dict[str, Any]]:
    group = sorted((r for r in flight_index if r["label"] == label), key=lambda r: r["ordinal"])
    if len(group) <= n:
        return group
    idx = np.unique(np.linspace(0, len(group) - 1, n, dtype=int))
    return [group[int(i)] for i in idx]


def run_eda(n_flights_per_class: int = 200, n_pooled_per_class: int = 80) -> dict[str, Any]:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Scanning all 12 Parquet shard footers & flight_id inventory...")
    inv, flight_index = full_shard_inventory()
    print(
        f"  Total flights={inv['total_flights']} ({inv['normal_flights']} N / {inv['fault_warning_flights']} F, "
        f"{inv['fault_rate_pct']}%), rows={inv['total_rows']:,}, size={inv['total_parquet_gb']} GB, "
        f"1_rg_per_flight={inv['one_row_group_per_flight']}, overlap={inv['flight_id_overlap_normal_vs_fault']}"
    )

    sampled_norm = stratified_sample(flight_index, "normal", n_flights_per_class)
    sampled_fault = stratified_sample(flight_index, "fault_warning", n_flights_per_class)
    sampled = sampled_norm + sampled_fault

    pool_norm_ids = {
        sampled_norm[i]["flight_id"]
        for i in np.unique(np.linspace(0, len(sampled_norm) - 1, min(n_pooled_per_class, len(sampled_norm)), dtype=int))
    }
    pool_fault_ids = {
        sampled_fault[i]["flight_id"]
        for i in np.unique(np.linspace(0, len(sampled_fault) - 1, min(n_pooled_per_class, len(sampled_fault)), dtype=int))
    }
    pool_ids = pool_norm_ids | pool_fault_ids

    pf_cache: dict[str, pq.ParquetFile] = {}
    for rec in sampled:
        if rec["path"] not in pf_cache:
            pf_cache[rec["path"]] = pq.ParquetFile(rec["path"])

    print(f"[2/5] Streaming {len(sampled_norm)} normal + {len(sampled_fault)} fault_warning flights (pooling {len(pool_norm_ids)}+{len(pool_fault_ids)})...")

    per_flight_rows: list[dict[str, Any]] = []
    pooled_frames: dict[str, list[pd.DataFrame]] = {"normal": [], "fault_warning": []}

    raw_phase_counter = {"normal": pd.Series(dtype=np.int64), "fault_warning": pd.Series(dtype=np.int64)}
    round_phase_counter = {"normal": pd.Series(dtype=np.int64), "fault_warning": pd.Series(dtype=np.int64)}

    zero_spikes = {lbl: {s: 0 for s in SENSORS} for lbl in ("normal", "fault_warning")}
    row_totals = {lbl: 0 for lbl in ("normal", "fault_warning")}
    max_air_flatlines = {lbl: {s: [] for s in SENSORS} for lbl in ("normal", "fault_warning")}
    inf_counts = {lbl: {s: 0 for s in SENSORS} for lbl in ("normal", "fault_warning")}

    # Cruise spectral, ACF, ADF, rolling variance accumulators
    spectral_sensors = CONTINUOUS_SENSORS + ["dp_l", "dp_r"]
    psd_accum: dict[str, dict[str, list[np.ndarray]]] = {
        lbl: {s: [] for s in spectral_sensors} for lbl in ("normal", "fault_warning")
    }
    psd_freqs: np.ndarray | None = None
    acf_accum: dict[str, dict[str, list[dict[str, float]]]] = {
        lbl: {s: [] for s in spectral_sensors} for lbl in ("normal", "fault_warning")
    }
    adf_accum: dict[str, dict[str, list[int]]] = {
        lbl: {s: [] for s in spectral_sensors} for lbl in ("normal", "fault_warning")
    }
    roll_std_accum: dict[str, dict[str, list[float]]] = {
        lbl: {s: [] for s in SENSORS + ["dp_l", "dp_r"]} for lbl in ("normal", "fault_warning")
    }

    # Discrete e60091515 phase-by-phase profiles across flights
    disc_phase_accum: dict[str, dict[int, list[float]]] = {
        lbl: {ph: [] for ph in range(14)} for lbl in ("normal", "fault_warning")
    }

    for rec in sampled:
        pf = pf_cache[rec["path"]]
        df = pf.read_row_group(rec["rg_idx"]).to_pandas()
        lbl = rec["label"]
        n_rows = len(df)
        row_totals[lbl] += n_rows

        # Time & dt diagnostics (nanoseconds)
        t_ns = df["time"].to_numpy(dtype=np.int64)
        dt_s = np.diff(t_ns) / 1e9
        dt_pos = dt_s[dt_s > 0]
        duration_min = float((t_ns[-1] - t_ns[0]) / 60e9) if n_rows > 1 else 0.0

        # Nullness & Inf
        null_fracs = {c: float(df[c].isna().mean()) for c in ["col_0", "flight_phase"] + SENSORS if c in df.columns}
        for s in SENSORS:
            arr_raw = df[s].to_numpy(dtype=np.float64)
            inf_counts[lbl][s] += int(np.isinf(arr_raw).sum())

        # Flight phase counts
        fp_raw = df["flight_phase"].to_numpy(dtype=np.float64)
        fp_valid = fp_raw[np.isfinite(fp_raw)]
        frac_phase_rate = float(np.mean(np.abs(fp_valid - np.round(fp_valid)) > 1e-4)) if fp_valid.size else 0.0
        fp_round_full = np.floor(np.nan_to_num(fp_raw, nan=-1.0) + 0.5).astype(np.int64)
        fp_round = np.floor(fp_valid + 0.5).astype(np.int64)

        vc_raw = pd.Series(np.round(fp_valid, 4)).value_counts()
        raw_phase_counter[lbl] = raw_phase_counter[lbl].add(vc_raw, fill_value=0)
        vc_rnd = pd.Series(fp_round).value_counts()
        round_phase_counter[lbl] = round_phase_counter[lbl].add(vc_rnd, fill_value=0)

        # Window eligibility checks
        std_ok, std_missing = check_window_eligibility(fp_raw, STANDARD_WINDOWS)
        anchor_ok = {}
        for aname, awin in FORECAST_ANCHORS.items():
            ok, _ = check_window_eligibility(fp_raw, awin)
            anchor_ok[aname] = ok

        # Physics-informed derived series
        dp_l = (df["e60031500l"] - df["e60041500l"]).to_numpy(dtype=np.float64)
        dp_r = (df["e60031500r"] - df["e60041500r"]).to_numpy(dtype=np.float64)
        df_ext = df[SENSORS].copy()
        df_ext["dp_l"] = dp_l
        df_ext["dp_r"] = dp_r

        # Zero-spikes & airborne flatlines (phases 4..7)
        airborne = np.isin(fp_round_full, [4, 5, 6, 7])
        for s in SENSORS:
            v = df[s].ffill().bfill().to_numpy(dtype=np.float64)
            if len(v) > 2:
                z_sp = int(np.sum((v[1:-1] == 0.0) & (v[:-2] != 0.0) & (v[2:] != 0.0)))
                zero_spikes[lbl][s] += z_sp
            if airborne.sum() > 5:
                va = v[airborne]
                neq = np.flatnonzero(va[1:] != va[:-1])
                idx = np.r_[-1, neq, len(va) - 1]
                max_air_flatlines[lbl][s].append(int(np.max(np.diff(idx))))
            else:
                max_air_flatlines[lbl][s].append(0)

        # Rolling 30s std
        for s in SENSORS + ["dp_l", "dp_r"]:
            ser = df_ext[s].ffill().bfill()
            if len(ser) >= 30:
                rstd = ser.rolling(30, min_periods=15).std().dropna()
                if len(rstd):
                    roll_std_accum[lbl][s].append(float(rstd.mean()))

        # Discrete e60091515 mean per phase
        e9_mean_lr = 0.5 * (df["e60091515l"].to_numpy(dtype=np.float64) + df["e60091515r"].to_numpy(dtype=np.float64))
        for ph in range(14):
            m = fp_round_full == ph
            if m.sum() >= 5:
                disc_phase_accum[lbl][ph].append(float(np.nanmean(e9_mean_lr[m])))

        # Cruise-phase (phase == 6) longest contiguous block for Welch PSD, ACF, ADF
        cruise_idx = np.flatnonzero(fp_round_full == 6)
        if cruise_idx.size >= 256:
            splits = np.where(np.diff(cruise_idx) > 1)[0] + 1
            blocks = np.split(cruise_idx, splits)
            longest = max(blocks, key=len)
            if len(longest) >= 256:
                seg_slice = longest[: min(len(longest), 2048)]
                for s in spectral_sensors:
                    sig = df_ext[s].iloc[seg_slice].interpolate(limit_direction="both").to_numpy(dtype=np.float64)
                    if sig.size >= 256 and np.isfinite(sig).all():
                        sig_zm = sig - np.mean(sig)
                        std_s = np.std(sig_zm)
                        if std_s > 1e-10:
                            freqs, pxx = signal.welch(sig_zm, fs=1.0, nperseg=min(256, sig.size))
                            if psd_freqs is None:
                                psd_freqs = freqs
                            psd_accum[lbl][s].append(pxx)

                            denom = float(np.dot(sig_zm, sig_zm))
                            acf_accum[lbl][s].append(
                                {
                                    "lag1": float(np.dot(sig_zm[:-1], sig_zm[1:]) / denom),
                                    "lag5": float(np.dot(sig_zm[:-5], sig_zm[5:]) / denom),
                                    "lag30": float(np.dot(sig_zm[:-30], sig_zm[30:]) / denom),
                                    "lag60": float(np.dot(sig_zm[:-60], sig_zm[60:]) / denom) if len(sig_zm) > 60 else 0.0,
                                }
                            )
                            try:
                                res = adfuller(sig[:1000], autolag="AIC")
                                adf_accum[lbl][s].append(int(float(res[1]) < 0.05))
                            except Exception:
                                pass

        # Flight-level summary row
        frow: dict[str, Any] = {
            "flight_id": rec["flight_id"],
            "ordinal": rec["ordinal"],
            "label": lbl,
            "y": 1 if lbl == "fault_warning" else 0,
            "rows": n_rows,
            "duration_min": duration_min,
            "dt_median_s": float(np.median(dt_pos)) if dt_pos.size else np.nan,
            "dt_p99_s": float(np.percentile(dt_pos, 99)) if dt_pos.size else np.nan,
            "dt_non1s_frac": float(np.mean(np.abs(dt_s - 1.0) > 1e-3)) if dt_s.size else 0.0,
            "frac_phase_rate": frac_phase_rate,
            "std_window_ok": std_ok,
            "std_window_missing_all": std_missing,
            "std_window_missing_first": std_missing[0] if std_missing else "",
            **{f"{k}_ok": v for k, v in anchor_ok.items()},
            **{f"null_{k}": v for k, v in null_fracs.items()},
        }

        # Per-sensor flight stats (overall + cruise)
        cruise_mask = fp_round_full == 6
        for s in SENSORS + ["dp_l", "dp_r"]:
            arr = df_ext[s].to_numpy(dtype=np.float64)
            v = arr[np.isfinite(arr)]
            frow[f"mean_{s}"] = float(np.mean(v)) if v.size else np.nan
            frow[f"std_{s}"] = float(np.std(v, ddof=1)) if v.size > 1 else np.nan
            frow[f"p95_{s}"] = float(np.percentile(v, 95)) if v.size else np.nan
            frow[f"p99_{s}"] = float(np.percentile(v, 99)) if v.size else np.nan
            frow[f"p01_{s}"] = float(np.percentile(v, 1)) if v.size else np.nan
            if cruise_mask.sum() >= 30:
                vc = arr[cruise_mask]
                vc = vc[np.isfinite(vc)]
                frow[f"cruise_mean_{s}"] = float(np.mean(vc)) if vc.size else np.nan
                frow[f"cruise_std_{s}"] = float(np.std(vc, ddof=1)) if vc.size > 1 else np.nan
            else:
                frow[f"cruise_mean_{s}"] = np.nan
                frow[f"cruise_std_{s}"] = np.nan

        # Bilateral symmetry residuals (overall + cruise)
        for pname, c1, c2 in SYMMETRY_PAIRS + [("dp", "dp_l", "dp_r")]:
            diff = (df_ext[c1] - df_ext[c2]).to_numpy(dtype=np.float64)
            dv = diff[np.isfinite(diff)]
            adiff = np.abs(dv)
            frow[f"sym_{pname}_signed_mean"] = float(np.mean(dv)) if dv.size else np.nan
            frow[f"sym_{pname}_abs_mean"] = float(np.mean(adiff)) if adiff.size else np.nan
            frow[f"sym_{pname}_abs_p95"] = float(np.percentile(adiff, 95)) if adiff.size else np.nan
            frow[f"sym_{pname}_abs_max"] = float(np.max(adiff)) if adiff.size else np.nan
            frow[f"sym_{pname}_signed_std"] = float(np.std(dv, ddof=1)) if dv.size > 1 else np.nan
            if cruise_mask.sum() >= 30:
                dc = diff[cruise_mask]
                dc = dc[np.isfinite(dc)]
                adc = np.abs(dc)
                frow[f"cruise_sym_{pname}_abs_mean"] = float(np.mean(adc)) if adc.size else np.nan
                frow[f"cruise_sym_{pname}_abs_p95"] = float(np.percentile(adc, 95)) if adc.size else np.nan
            else:
                frow[f"cruise_sym_{pname}_abs_mean"] = np.nan
                frow[f"cruise_sym_{pname}_abs_p95"] = np.nan

        # Discrete e60091515 disagreement fraction & transition count
        e9l = df["e60091515l"].to_numpy(dtype=np.float64)
        e9r = df["e60091515r"].to_numpy(dtype=np.float64)
        frow["e60091515_disagree_frac"] = float(np.nanmean(np.abs(e9l - e9r) > 0.5))
        frow["e60091515l_switches"] = int(np.sum(np.abs(np.diff(np.nan_to_num(e9l))) > 0.5))
        frow["e60091515r_switches"] = int(np.sum(np.abs(np.diff(np.nan_to_num(e9r))) > 0.5))
        # High-pressure overpressure/underpressure excursions in e60041500 (>55 psi or <25 psi airborne)
        if airborne.sum() >= 30:
            p4l_air = df["e60041500l"].to_numpy(dtype=np.float64)[airborne]
            p4r_air = df["e60041500r"].to_numpy(dtype=np.float64)[airborne]
            frow["air_e6004_gt55_frac"] = float(np.mean((p4l_air > 55.0) | (p4r_air > 55.0)))
            frow["air_e6004_lt25_frac"] = float(np.mean((p4l_air < 25.0) | (p4r_air < 25.0)))
        else:
            frow["air_e6004_gt55_frac"] = np.nan
            frow["air_e6004_lt25_frac"] = np.nan

        per_flight_rows.append(frow)

        if rec["flight_id"] in pool_ids:
            sub_df = df[["flight_id", "label", "flight_phase", "col_0"] + SENSORS].copy()
            sub_df["dp_l"] = dp_l.astype(np.float32)
            sub_df["dp_r"] = dp_r.astype(np.float32)
            sub_df["ordinal"] = np.int32(rec["ordinal"])
            pooled_frames[lbl].append(sub_df)

    flight_df = pd.DataFrame(per_flight_rows)
    pool_norm = pd.concat(pooled_frames["normal"], ignore_index=True)
    pool_fault = pd.concat(pooled_frames["fault_warning"], ignore_index=True)
    del pooled_frames
    gc.collect()

    print(f"[3/5] Computing pooled & phase-stratified statistics ({len(pool_norm):,} N / {len(pool_fault):,} F rows)...")

    norm_f = flight_df[flight_df["label"] == "normal"]
    fault_f = flight_df[flight_df["label"] == "fault_warning"]

    # Sampling, missingness, quality
    all_miss_reasons_norm: dict[str, int] = {}
    for lst in norm_f["std_window_missing_all"]:
        for r in lst:
            all_miss_reasons_norm[r] = all_miss_reasons_norm.get(r, 0) + 1
    all_miss_reasons_fault: dict[str, int] = {}
    for lst in fault_f["std_window_missing_all"]:
        for r in lst:
            all_miss_reasons_fault[r] = all_miss_reasons_fault.get(r, 0) + 1

    window_eligibility = {
        "standard_windows_len": sum(pre + post for _, _, pre, post in STANDARD_WINDOWS),
        "normal_std_window_pct": round(100.0 * float(norm_f["std_window_ok"].mean()), 2),
        "fault_std_window_pct": round(100.0 * float(fault_f["std_window_ok"].mean()), 2),
        "normal_std_missing_reasons_all": dict(sorted(all_miss_reasons_norm.items(), key=lambda x: -x[1])),
        "fault_std_missing_reasons_all": dict(sorted(all_miss_reasons_fault.items(), key=lambda x: -x[1])),
        "normal_std_missing_first": norm_f.loc[~norm_f["std_window_ok"], "std_window_missing_first"].value_counts().to_dict(),
        "fault_std_missing_first": fault_f.loc[~fault_f["std_window_ok"], "std_window_missing_first"].value_counts().to_dict(),
        "forecast_anchors": {
            aname: {
                "normal_pct": round(100.0 * float(norm_f[f"{aname}_ok"].mean()), 2),
                "fault_pct": round(100.0 * float(fault_f[f"{aname}_ok"].mean()), 2),
            }
            for aname in FORECAST_ANCHORS
        },
    }

    sampling_quality = {
        "duration_min_normal": summarize_array(norm_f["duration_min"].to_numpy()),
        "duration_min_fault": summarize_array(fault_f["duration_min"].to_numpy()),
        "dt_median_s_normal": summarize_array(norm_f["dt_median_s"].to_numpy(), with_moments=False),
        "dt_median_s_fault": summarize_array(fault_f["dt_median_s"].to_numpy(), with_moments=False),
        "dt_non1s_frac_mean_normal": round(float(norm_f["dt_non1s_frac"].mean()), 6),
        "dt_non1s_frac_mean_fault": round(float(fault_f["dt_non1s_frac"].mean()), 6),
        "frac_phase_rate_mean_normal": round(float(norm_f["frac_phase_rate"].mean()), 6),
        "frac_phase_rate_mean_fault": round(float(fault_f["frac_phase_rate"].mean()), 6),
        "null_frac_mean_normal": {
            c: round(float(norm_f[f"null_{c}"].mean()), 6) for c in ["col_0", "flight_phase"] + SENSORS
        },
        "null_frac_mean_fault": {
            c: round(float(fault_f[f"null_{c}"].mean()), 6) for c in ["col_0", "flight_phase"] + SENSORS
        },
        "inf_counts_total": inf_counts,
        "zero_spikes_per_10k_rows": {
            s: {
                "normal_count": zero_spikes["normal"][s],
                "fault_count": zero_spikes["fault_warning"][s],
                "normal_per_10k": round(10000.0 * zero_spikes["normal"][s] / max(1, row_totals["normal"]), 4),
                "fault_per_10k": round(10000.0 * zero_spikes["fault_warning"][s] / max(1, row_totals["fault_warning"]), 4),
                "normal_max_air_flatline_s": int(max(max_air_flatlines["normal"][s])) if max_air_flatlines["normal"][s] else 0,
                "fault_max_air_flatline_s": int(max(max_air_flatlines["fault_warning"][s])) if max_air_flatlines["fault_warning"][s] else 0,
                "normal_median_air_flatline_s": float(np.median(max_air_flatlines["normal"][s])) if max_air_flatlines["normal"][s] else 0.0,
                "fault_median_air_flatline_s": float(np.median(max_air_flatlines["fault_warning"][s])) if max_air_flatlines["fault_warning"][s] else 0.0,
            }
            for s in SENSORS
        },
    }

    # Flight phase distributions
    n_tot = float(round_phase_counter["normal"].sum())
    f_tot = float(round_phase_counter["fault_warning"].sum())
    all_ph = sorted(set(round_phase_counter["normal"].index) | set(round_phase_counter["fault_warning"].index))
    phase_distribution = {
        str(int(ph)): {
            "normal_pct": round(100.0 * float(round_phase_counter["normal"].get(ph, 0)) / max(1.0, n_tot), 3),
            "fault_pct": round(100.0 * float(round_phase_counter["fault_warning"].get(ph, 0)) / max(1.0, f_tot), 3),
            "delta_pct_pts": round(
                100.0 * float(round_phase_counter["fault_warning"].get(ph, 0)) / max(1.0, f_tot)
                - 100.0 * float(round_phase_counter["normal"].get(ph, 0)) / max(1.0, n_tot),
                3,
            ),
        }
        for ph in all_ph
    }

    # Per-sensor stats & separability (timestep + flight-level + KSG MI)
    all_eval_cols = SENSORS + ["dp_l", "dp_r"]
    sensor_stats: dict[str, Any] = {}
    for s in all_eval_cols:
        xn = pool_norm[s].to_numpy(dtype=np.float64)
        xf = pool_fault[s].to_numpy(dtype=np.float64)
        ts_sep = separation_metrics(xf, xn, max_n=50000)
        fl_mean_sep = separation_metrics(fault_f[f"mean_{s}"].to_numpy(), norm_f[f"mean_{s}"].to_numpy())
        fl_std_sep = separation_metrics(fault_f[f"std_{s}"].to_numpy(), norm_f[f"std_{s}"].to_numpy())
        fl_cruise_mean_sep = separation_metrics(fault_f[f"cruise_mean_{s}"].to_numpy(), norm_f[f"cruise_mean_{s}"].to_numpy())
        fl_cruise_std_sep = separation_metrics(fault_f[f"cruise_std_{s}"].to_numpy(), norm_f[f"cruise_std_{s}"].to_numpy())
        sensor_stats[s] = {
            "normal": summarize_array(xn),
            "fault_warning": summarize_array(xf),
            "timestep_sep": ts_sep,
            "flight_mean_sep": fl_mean_sep,
            "flight_std_sep": fl_std_sep,
            "flight_cruise_mean_sep": fl_cruise_mean_sep,
            "flight_cruise_std_sep": fl_cruise_std_sep,
        }

    # Phase-stratified separability (every individual phase 0..13 + grouped + specifically Cruise)
    n_ph = np.floor(np.nan_to_num(pool_norm["flight_phase"].to_numpy(), nan=-1.0) + 0.5).astype(np.int64)
    f_ph = np.floor(np.nan_to_num(pool_fault["flight_phase"].to_numpy(), nan=-1.0) + 0.5).astype(np.int64)

    phase_effect_sizes: dict[str, dict[str, float]] = {}
    for ph in range(14):
        nm = n_ph == ph
        fm = f_ph == ph
        if nm.sum() >= 200 and fm.sum() >= 200:
            phase_effect_sizes[str(ph)] = {
                s: round(cohens_d(pool_fault[s].to_numpy()[fm], pool_norm[s].to_numpy()[nm]), 4)
                for s in all_eval_cols
            }

    phase_group_sep: dict[str, dict[str, Any]] = {}
    for gname, plist in PHASE_GROUPS.items():
        nm = np.isin(n_ph, plist)
        fm = np.isin(f_ph, plist)
        phase_group_sep[gname] = {
            s: separation_metrics(pool_fault[s].to_numpy()[fm], pool_norm[s].to_numpy()[nm], max_n=40000)
            for s in all_eval_cols
        }

    # Cruise-specific detailed stats
    cruise_n_mask = n_ph == 6
    cruise_f_mask = f_ph == 6
    cruise_sensor_stats: dict[str, Any] = {}
    for s in all_eval_cols:
        cn = pool_norm[s].to_numpy(dtype=np.float64)[cruise_n_mask]
        cf = pool_fault[s].to_numpy(dtype=np.float64)[cruise_f_mask]
        cruise_sensor_stats[s] = {
            "normal": summarize_array(cn),
            "fault_warning": summarize_array(cf),
            "sep": separation_metrics(cf, cn, max_n=50000),
        }

    # Symmetry residuals (overall + cruise + flight-level)
    symmetry_stats: dict[str, Any] = {}
    for pname, c1, c2 in SYMMETRY_PAIRS + [("dp", "dp_l", "dp_r")]:
        rn = (pool_norm[c1] - pool_norm[c2]).to_numpy(dtype=np.float64)
        rf = (pool_fault[c1] - pool_fault[c2]).to_numpy(dtype=np.float64)
        arn = np.abs(rn)
        arf = np.abs(rf)
        crn = np.abs(rn[cruise_n_mask])
        crf = np.abs(rf[cruise_f_mask])
        symmetry_stats[pname] = {
            "signed_normal": summarize_array(rn),
            "signed_fault": summarize_array(rf),
            "abs_normal": summarize_array(arn),
            "abs_fault": summarize_array(arf),
            "timestep_abs_sep": separation_metrics(arf, arn, max_n=50000),
            "cruise_abs_normal": summarize_array(crn),
            "cruise_abs_fault": summarize_array(crf),
            "cruise_abs_sep": separation_metrics(crf, crn, max_n=50000),
            "flight_abs_mean_sep": separation_metrics(
                fault_f[f"sym_{pname}_abs_mean"].to_numpy(), norm_f[f"sym_{pname}_abs_mean"].to_numpy()
            ),
            "flight_abs_p95_sep": separation_metrics(
                fault_f[f"sym_{pname}_abs_p95"].to_numpy(), norm_f[f"sym_{pname}_abs_p95"].to_numpy()
            ),
            "flight_cruise_abs_mean_sep": separation_metrics(
                fault_f[f"cruise_sym_{pname}_abs_mean"].to_numpy(), norm_f[f"cruise_sym_{pname}_abs_mean"].to_numpy()
            ),
        }

    # Discrete e60091515 phase-by-phase profile
    discrete_phase_profile = {}
    for ph in range(14):
        nv = disc_phase_accum["normal"][ph]
        fv = disc_phase_accum["fault_warning"][ph]
        discrete_phase_profile[str(ph)] = {
            "normal_mean": round(float(np.mean(nv)), 4) if nv else None,
            "fault_mean": round(float(np.mean(fv)), 4) if fv else None,
            "cohens_d": round(cohens_d(np.asarray(fv), np.asarray(nv)), 4) if (len(nv) > 5 and len(fv) > 5) else None,
        }

    # KSG Mutual Information on flight-level features + timestep subsample
    mi_cols = (
        [f"mean_{s}" for s in all_eval_cols]
        + [f"std_{s}" for s in all_eval_cols]
        + [f"cruise_mean_{s}" for s in all_eval_cols]
        + [f"cruise_std_{s}" for s in all_eval_cols]
        + [f"sym_{p[0]}_abs_mean" for p in SYMMETRY_PAIRS + [("dp", "dp_l", "dp_r")]]
        + [f"sym_{p[0]}_abs_p95" for p in SYMMETRY_PAIRS + [("dp", "dp_l", "dp_r")]]
        + [f"cruise_sym_{p[0]}_abs_mean" for p in SYMMETRY_PAIRS + [("dp", "dp_l", "dp_r")]]
        + ["e60091515_disagree_frac", "air_e6004_gt55_frac", "air_e6004_lt25_frac", "duration_min"]
    )
    X_mi = flight_df[mi_cols].to_numpy(dtype=np.float64)
    y_mi = flight_df["y"].to_numpy(dtype=np.int64)
    mi_scores = mutual_info_binary_ksg(X_mi, y_mi, k=5)

    # Also compute univariate AUROC and P@R10 on flight-level features (200N vs 200F)
    flight_feature_ranking = []
    for col, mi_val in zip(mi_cols, mi_scores):
        vals = flight_df[col].to_numpy(dtype=np.float64)
        sep = separation_metrics(vals[y_mi == 1], vals[y_mi == 0])
        # Choose sign direction based on signed AUROC
        score_dir = vals if sep["auroc_signed"] >= 0.5 else -vals
        score_clean = np.nan_to_num(score_dir, nan=np.nanmedian(score_dir))
        p_r10_fc = precision_at_recall(y_mi, score_clean, target_recall=0.10, rule="first_crossing")
        p_r10_bp = precision_at_recall(y_mi, score_clean, target_recall=0.10, rule="best_precision")
        flight_feature_ranking.append(
            {
                "feature": col,
                "mi_ksg": round(float(mi_val), 4),
                "cohens_d": sep["cohens_d"],
                "ks_stat": sep["ks_stat"],
                "auroc": sep["auroc"],
                "p_at_r10_fc_balanced": round(p_r10_fc, 4),
                "p_at_r10_bp_balanced": round(p_r10_bp, 4),
            }
        )
    flight_feature_ranking.sort(key=lambda d: (d["auroc"], d["mi_ksg"]), reverse=True)

    # Timestep KSG MI (balanced 20k + 20k subsample)
    rng = np.random.default_rng(42)
    idx_n_sub = rng.choice(len(pool_norm), size=min(20000, len(pool_norm)), replace=False)
    idx_f_sub = rng.choice(len(pool_fault), size=min(20000, len(pool_fault)), replace=False)
    X_ts = np.vstack(
        [
            pool_norm[all_eval_cols].iloc[idx_n_sub].to_numpy(dtype=np.float64),
            pool_fault[all_eval_cols].iloc[idx_f_sub].to_numpy(dtype=np.float64),
        ]
    )
    y_ts = np.r_[np.zeros(len(idx_n_sub), dtype=np.int64), np.ones(len(idx_f_sub), dtype=np.int64)]
    mi_ts = mutual_info_binary_ksg(X_ts, y_ts, k=5)
    timestep_mi = sorted(
        [{"sensor": s, "mi_ksg": round(float(m), 4)} for s, m in zip(all_eval_cols, mi_ts)],
        key=lambda d: -d["mi_ksg"],
    )

    # Cross-sensor correlations (Overall & Cruise)
    corr_cols = SENSORS + ["dp_l", "dp_r"]
    corr_norm = pool_norm[corr_cols].corr(method="pearson").fillna(0.0)
    corr_fault = pool_fault[corr_cols].corr(method="pearson").fillna(0.0)
    corr_diff = corr_fault - corr_norm

    step_n = max(1, len(pool_norm) // 60000)
    step_f = max(1, len(pool_fault) // 60000)
    scorr_norm = pool_norm[corr_cols].iloc[::step_n].corr(method="spearman").fillna(0.0)
    scorr_fault = pool_fault[corr_cols].iloc[::step_f].corr(method="spearman").fillna(0.0)
    scorr_diff = scorr_fault - scorr_norm

    cruise_corr_norm = pool_norm.loc[cruise_n_mask, corr_cols].corr(method="pearson").fillna(0.0)
    cruise_corr_fault = pool_fault.loc[cruise_f_mask, corr_cols].corr(method="pearson").fillna(0.0)
    cruise_corr_diff = cruise_corr_fault - cruise_corr_norm

    def extract_top_shifts(cn: pd.DataFrame, cf: pd.DataFrame, cd: pd.DataFrame) -> list[dict[str, Any]]:
        pairs = []
        for i in range(len(corr_cols)):
            for j in range(i + 1, len(corr_cols)):
                s1, s2 = corr_cols[i], corr_cols[j]
                pairs.append(
                    {
                        "pair": f"{s1} <-> {s2}",
                        "r_normal": round(float(cn.iloc[i, j]), 4),
                        "r_fault": round(float(cf.iloc[i, j]), 4),
                        "delta_r": round(float(cd.iloc[i, j]), 4),
                        "abs_delta_r": round(abs(float(cd.iloc[i, j])), 4),
                    }
                )
        pairs.sort(key=lambda d: d["abs_delta_r"], reverse=True)
        return pairs

    top_pearson_shifts = extract_top_shifts(corr_norm, corr_fault, corr_diff)
    top_spearman_shifts = extract_top_shifts(scorr_norm, scorr_fault, scorr_diff)
    top_cruise_pearson_shifts = extract_top_shifts(cruise_corr_norm, cruise_corr_fault, cruise_corr_diff)

    # Spectral PSD, ACF, ADF, rolling variance in Cruise
    rolling_var_stats = {}
    for s in SENSORS + ["dp_l", "dp_r"]:
        rn_s = np.asarray(roll_std_accum["normal"][s], dtype=np.float64)
        rf_s = np.asarray(roll_std_accum["fault_warning"][s], dtype=np.float64)
        rolling_var_stats[s] = {
            "normal_mean_roll30_std": round(float(np.mean(rn_s)), 5) if rn_s.size else 0.0,
            "fault_mean_roll30_std": round(float(np.mean(rf_s)), 5) if rf_s.size else 0.0,
            "ratio_fault_over_normal": round(float(np.mean(rf_s) / max(1e-9, np.mean(rn_s))), 4)
            if (rn_s.size and rf_s.size)
            else 1.0,
            "cohens_d": round(cohens_d(rf_s, rn_s), 4),
        }

    cruise_dynamics: dict[str, Any] = {"freqs": psd_freqs.tolist() if psd_freqs is not None else [], "sensors": {}}
    if psd_freqs is not None:
        hf_mask = psd_freqs >= 0.05
        lf_mask = (psd_freqs > 0) & (psd_freqs < 0.05)
        for s in spectral_sensors:
            pn_list = psd_accum["normal"][s]
            pf_list = psd_accum["fault_warning"][s]
            if not pn_list or not pf_list:
                continue
            pn = np.mean(pn_list, axis=0)
            pf_arr = np.mean(pf_list, axis=0)
            hf_n = float(np.trapezoid(pn[hf_mask], psd_freqs[hf_mask]))
            hf_f = float(np.trapezoid(pf_arr[hf_mask], psd_freqs[hf_mask]))
            lf_n = float(np.trapezoid(pn[lf_mask], psd_freqs[lf_mask]))
            lf_f = float(np.trapezoid(pf_arr[lf_mask], psd_freqs[lf_mask]))
            tot_n = hf_n + lf_n
            tot_f = hf_f + lf_f

            def spec_entropy(p: np.ndarray) -> float:
                ps = p[1:]
                s_sum = np.sum(ps)
                if s_sum <= 1e-15:
                    return 0.0
                prob = np.clip(ps / s_sum, 1e-15, None)
                return float(-np.sum(prob * np.log2(prob)) / np.log2(len(prob)))

            acf_n = acf_accum["normal"][s]
            acf_f = acf_accum["fault_warning"][s]
            adf_n = adf_accum["normal"][s]
            adf_f = adf_accum["fault_warning"][s]
            cruise_dynamics["sensors"][s] = {
                "n_segments_normal": len(pn_list),
                "n_segments_fault": len(pf_list),
                "normal_psd": pn.tolist(),
                "fault_psd": pf_arr.tolist(),
                "normal_hf_power": round(hf_n, 6),
                "fault_hf_power": round(hf_f, 6),
                "hf_ratio_fault_over_normal": round(hf_f / max(1e-12, hf_n), 4),
                "normal_hf_frac": round(hf_n / max(1e-12, tot_n), 4),
                "fault_hf_frac": round(hf_f / max(1e-12, tot_f), 4),
                "normal_spectral_entropy": round(spec_entropy(pn), 4),
                "fault_spectral_entropy": round(spec_entropy(pf_arr), 4),
                "normal_acf_lag1": round(float(np.mean([a["lag1"] for a in acf_n])), 4) if acf_n else None,
                "fault_acf_lag1": round(float(np.mean([a["lag1"] for a in acf_f])), 4) if acf_f else None,
                "normal_acf_lag5": round(float(np.mean([a["lag5"] for a in acf_n])), 4) if acf_n else None,
                "fault_acf_lag5": round(float(np.mean([a["lag5"] for a in acf_f])), 4) if acf_f else None,
                "normal_acf_lag30": round(float(np.mean([a["lag30"] for a in acf_n])), 4) if acf_n else None,
                "fault_acf_lag30": round(float(np.mean([a["lag30"] for a in acf_f])), 4) if acf_f else None,
                "normal_acf_lag60": round(float(np.mean([a["lag60"] for a in acf_n])), 4) if acf_n else None,
                "fault_acf_lag60": round(float(np.mean([a["lag60"] for a in acf_f])), 4) if acf_f else None,
                "normal_adf_stationary_pct": round(100.0 * float(np.mean(adf_n)), 1) if adf_n else None,
                "fault_adf_stationary_pct": round(100.0 * float(np.mean(adf_f)), 1) if adf_f else None,
            }

    # Chronological drift audit in NORMAL flights (Q1 earliest 25% vs Q4 latest 25%)
    norm_sorted = norm_f.sort_values("ordinal")
    q_n = max(5, len(norm_sorted) // 4)
    q1_flights = norm_sorted.iloc[:q_n]
    q4_flights = norm_sorted.iloc[-q_n:]

    pool_ords = np.sort(pool_norm["ordinal"].unique())
    q1_pool_max = int(np.percentile(pool_ords, 25))
    q4_pool_min = int(np.percentile(pool_ords, 75))
    q1_pool = pool_norm[pool_norm["ordinal"] <= q1_pool_max]
    q4_pool = pool_norm[pool_norm["ordinal"] >= q4_pool_min]

    chronological_drift: dict[str, Any] = {
        "flight_q1_ordinal_range": [int(q1_flights["ordinal"].min()), int(q1_flights["ordinal"].max())],
        "flight_q4_ordinal_range": [int(q4_flights["ordinal"].min()), int(q4_flights["ordinal"].max())],
        "pooled_q1_ordinal_max": q1_pool_max,
        "pooled_q4_ordinal_min": q4_pool_min,
        "sensors": {},
    }
    for s in all_eval_cols:
        xe = q1_pool[s].to_numpy(dtype=np.float64)
        xl = q4_pool[s].to_numpy(dtype=np.float64)
        ts_sep = separation_metrics(xl, xe, max_n=40000)
        fl_sep = separation_metrics(q4_flights[f"mean_{s}"].to_numpy(), q1_flights[f"mean_{s}"].to_numpy())
        chronological_drift["sensors"][s] = {
            "q1_mean": round(float(np.nanmean(xe)), 5),
            "q4_mean": round(float(np.nanmean(xl)), 5),
            "psi_timestep": round(psi_metric(xe, xl), 5),
            "cohens_d_timestep_q4_vs_q1": ts_sep["cohens_d"],
            "ks_timestep_q4_vs_q1": ts_sep["ks_stat"],
            "cohens_d_flight_mean_q4_vs_q1": fl_sep["cohens_d"],
            "psi_flight_mean": round(psi_metric(q1_flights[f"mean_{s}"].to_numpy(), q4_flights[f"mean_{s}"].to_numpy(), bins=5), 5),
        }

    # Chronological drift of fault flights too (early vs late faults)
    fault_sorted = fault_f.sort_values("ordinal")
    fq_n = max(5, len(fault_sorted) // 4)
    fq1 = fault_sorted.iloc[:fq_n]
    fq4 = fault_sorted.iloc[-fq_n:]
    fault_drift = {
        s: round(cohens_d(fq4[f"mean_{s}"].to_numpy(), fq1[f"mean_{s}"].to_numpy()), 4)
        for s in all_eval_cols
    }

    print("[4/5] Generating publication-grade matplotlib figures...")
    make_plots(
        inv=inv,
        flight_index=flight_index,
        flight_df=flight_df,
        phase_distribution=phase_distribution,
        window_eligibility=window_eligibility,
        sampling_quality=sampling_quality,
        sensor_stats=sensor_stats,
        phase_effect_sizes=phase_effect_sizes,
        symmetry_stats=symmetry_stats,
        discrete_phase_profile=discrete_phase_profile,
        corr_norm=corr_norm,
        corr_fault=corr_fault,
        corr_diff=corr_diff,
        cruise_corr_diff=cruise_corr_diff,
        cruise_dynamics=cruise_dynamics,
        rolling_var_stats=rolling_var_stats,
        chronological_drift=chronological_drift,
        pool_norm=pool_norm,
        pool_fault=pool_fault,
    )

    # Strip large PSD arrays from JSON if desired? Keep compact summary + freqs (129 pts is tiny!)
    results = {
        "subset": "777-PRSOV",
        "elapsed_sec": round(time.time() - t_start, 2),
        "sample_config": {
            "streaming_flights_normal": len(sampled_norm),
            "streaming_flights_fault": len(sampled_fault),
            "pooled_flights_normal": len(pool_norm_ids),
            "pooled_flights_fault": len(pool_fault_ids),
            "pooled_rows_normal": int(len(pool_norm)),
            "pooled_rows_fault": int(len(pool_fault)),
        },
        "inventory": inv,
        "sampling_and_quality": sampling_quality,
        "window_eligibility": window_eligibility,
        "flight_phase_distribution": phase_distribution,
        "sensor_stats": sensor_stats,
        "cruise_sensor_stats": cruise_sensor_stats,
        "phase_stratified_cohens_d": phase_effect_sizes,
        "phase_group_separation": phase_group_sep,
        "symmetry_residuals": symmetry_stats,
        "discrete_e60091515_phase_profile": discrete_phase_profile,
        "timestep_ksg_mi": timestep_mi,
        "flight_feature_ranking_top25": flight_feature_ranking[:25],
        "correlation_matrices": {
            "cols": corr_cols,
            "pearson_normal": corr_norm.round(4).to_dict(),
            "pearson_fault": corr_fault.round(4).to_dict(),
            "pearson_delta": corr_diff.round(4).to_dict(),
            "top_pearson_shifts": top_pearson_shifts[:15],
            "top_spearman_shifts": top_spearman_shifts[:15],
            "top_cruise_pearson_shifts": top_cruise_pearson_shifts[:15],
        },
        "rolling_30s_volatility": rolling_var_stats,
        "cruise_spectral_acf_adf": cruise_dynamics,
        "chronological_drift_normal_q1_vs_q4": chronological_drift,
        "chronological_drift_fault_q1_vs_q4_d": fault_drift,
    }

    json_path = OUT_DIR / "eda_b777.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[5/5] Saved {json_path} in {results['elapsed_sec']}s")
    return results


def make_plots(
    *,
    inv: dict[str, Any],
    flight_index: list[dict[str, Any]],
    flight_df: pd.DataFrame,
    phase_distribution: dict[str, Any],
    window_eligibility: dict[str, Any],
    sampling_quality: dict[str, Any],
    sensor_stats: dict[str, Any],
    phase_effect_sizes: dict[str, dict[str, float]],
    symmetry_stats: dict[str, Any],
    discrete_phase_profile: dict[str, Any],
    corr_norm: pd.DataFrame,
    corr_fault: pd.DataFrame,
    corr_diff: pd.DataFrame,
    cruise_corr_diff: pd.DataFrame,
    cruise_dynamics: dict[str, Any],
    rolling_var_stats: dict[str, Any],
    chronological_drift: dict[str, Any],
    pool_norm: pd.DataFrame,
    pool_fault: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )

    # ------------------------------------------------------------------
    # Fig 01: Full-Cohort Inventory, Flight Durations, & Ordinal Audit
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Shard rows & flights
    norm_ords = np.array([r["ordinal"] for r in flight_index if r["label"] == "normal"])
    fault_ords = np.array([r["ordinal"] for r in flight_index if r["label"] == "fault_warning"])
    norm_durs = np.array([r["rows"] / 60.0 for r in flight_index if r["label"] == "normal"])
    fault_durs = np.array([r["rows"] / 60.0 for r in flight_index if r["label"] == "fault_warning"])

    # Panel A: Duration histogram (minutes) across all 6,400 flights
    bins_dur = np.linspace(0, max(np.percentile(norm_durs, 99.5), np.percentile(fault_durs, 99.5)), 45)
    axes[0].hist(norm_durs, bins=bins_dur, density=True, alpha=0.55, color="#2b6cb0", label=f"Normal (n={len(norm_durs):,}, med={np.median(norm_durs):.0f}m)")
    axes[0].hist(fault_durs, bins=bins_dur, density=True, alpha=0.55, color="#c53030", label=f"Fault (n={len(fault_durs):,}, med={np.median(fault_durs):.0f}m)")
    axes[0].axvline(np.median(norm_durs), color="#2b6cb0", ls="--", lw=1.3)
    axes[0].axvline(np.median(fault_durs), color="#c53030", ls="--", lw=1.3)
    axes[0].set_xlabel("Flight Duration (minutes at 1 Hz)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("A. Full-Cohort Flight Duration (6,400 flights)")
    axes[0].legend(fontsize=8)

    # Panel B: Ordinal density across 1..6400
    bins_ord = np.linspace(0, max(norm_ords.max(), fault_ords.max()) + 1, 21)
    axes[1].hist(norm_ords, bins=bins_ord, density=True, alpha=0.5, color="#2b6cb0", label=f"Normal ({norm_ords.min()}..{norm_ords.max()})")
    axes[1].hist(fault_ords, bins=bins_ord, density=True, alpha=0.5, color="#c53030", label=f"Fault ({fault_ords.min()}..{fault_ords.max()})")
    axes[1].set_xlabel("Flight Ordinal (sample_XXXXXX)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("B. Chronological Ordinal Distribution")
    axes[1].legend(fontsize=8)

    # Panel C: Fault rate % by ordinal decile
    dec = inv["ordinal_decile_fault_density"]
    dx = [d["decile"] for d in dec]
    df_pct = [d["fault_pct"] for d in dec]
    axes[2].bar(dx, df_pct, color="#dd6b20", alpha=0.85, edgecolor="#7b341e")
    axes[2].axhline(inv["fault_rate_pct"], color="#2d3748", ls="--", lw=1.2, label=f"Overall {inv['fault_rate_pct']}%")
    for x_i, y_i in zip(dx, df_pct):
        axes[2].text(x_i, y_i + 0.3, f"{y_i:.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[2].set_xticks(dx)
    axes[2].set_xticklabels([f"D{i}" for i in dx])
    axes[2].set_xlabel("Chronological Ordinal Decile")
    axes[2].set_ylabel("Fault Rate (%)")
    axes[2].set_title("C. Fault Rate Across Ordinal Deciles (Confounder Check)")
    axes[2].set_ylim(0, max(df_pct) * 1.2)
    axes[2].legend(fontsize=8)

    fig.suptitle("Boeing 777-PRSOV Full-Shard Cohort Inventory & Confounder Audit", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig01_inventory_durations_ordinals.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 02: Flight Phase Occupancy, Pneuma Window Attrition, Quality
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7))

    ph_keys = [str(i) for i in range(14)]
    n_ph_pct = [phase_distribution.get(k, {}).get("normal_pct", 0.0) for k in ph_keys]
    f_ph_pct = [phase_distribution.get(k, {}).get("fault_pct", 0.0) for k in ph_keys]
    px = np.arange(14)
    w = 0.38
    axes[0].bar(px - w / 2, n_ph_pct, w, label="Normal", color="#2b6cb0")
    axes[0].bar(px + w / 2, f_ph_pct, w, label="Fault", color="#c53030")
    axes[0].set_xticks(px)
    axes[0].set_xlabel("Flight Phase (0..13)")
    axes[0].set_ylabel("Timestep Occupancy (%)")
    axes[0].set_title("A. Flight Phase Distribution (Normal vs Fault)")
    axes[0].legend(fontsize=8)

    # Panel B: Pneuma Window Eligibility
    win_names = ["_STANDARD\n(len=2235)", "predict_2_3\n(len=80)", "predict_4_5\n(len=80)", "predict_5_6\n(len=80)", "predict_8_9\n(len=80)"]
    n_el = [window_eligibility["normal_std_window_pct"]] + [window_eligibility["forecast_anchors"][k]["normal_pct"] for k in FORECAST_ANCHORS]
    f_el = [window_eligibility["fault_std_window_pct"]] + [window_eligibility["forecast_anchors"][k]["fault_pct"] for k in FORECAST_ANCHORS]
    wx = np.arange(len(win_names))
    axes[1].bar(wx - w / 2, n_el, w, label="Normal", color="#2b6cb0")
    axes[1].bar(wx + w / 2, f_el, w, label="Fault", color="#c53030")
    for i, (nv, fv) in enumerate(zip(n_el, f_el)):
        axes[1].text(i - w / 2 - 0.03, nv + 1.5, f"{nv:.1f}", ha="center", va="bottom", fontsize=6.5, color="#1a365d")
        axes[1].text(i + w / 2 + 0.03, fv + 1.5, f"{fv:.1f}", ha="center", va="bottom", fontsize=6.5, color="#742a2a")
    axes[1].set_xticks(wx)
    axes[1].set_xticklabels(win_names, fontsize=8)
    axes[1].set_ylim(0, 114)
    axes[1].set_ylabel("Eligible Flights (%)")
    axes[1].set_title("B. Pneuma Window Retention Rate (%)")
    axes[1].legend(fontsize=8)

    # Panel C: Zero-spike rates per 10k rows
    z_data = sampling_quality["zero_spikes_per_10k_rows"]
    sx = np.arange(len(SENSORS))
    zn = [z_data[s]["normal_per_10k"] for s in SENSORS]
    zf = [z_data[s]["fault_per_10k"] for s in SENSORS]
    axes[2].bar(sx - w / 2, zn, w, label="Normal", color="#2b6cb0")
    axes[2].bar(sx + w / 2, zf, w, label="Fault", color="#c53030")
    axes[2].set_xticks(sx)
    axes[2].set_xticklabels(SENSORS, rotation=35, ha="right", fontsize=8)
    axes[2].set_ylabel("Isolated Zero-Spikes / 10k rows")
    axes[2].set_title("C. Isolated Zero-Spike Rates Across Channels")
    axes[2].legend(fontsize=8)

    fig.suptitle("Boeing 777-PRSOV Flight Phases, Window Attrition & Telemetry Quality", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig02_phase_occupancy_and_windows.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 03: Phase-Stratified Effect Sizes Heatmap & Sensor Separability
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    eval_cols = SENSORS + ["dp_l", "dp_r"]
    phs_avail = sorted(phase_effect_sizes.keys(), key=int)
    mat = np.zeros((len(eval_cols), len(phs_avail)))
    for i, s in enumerate(eval_cols):
        for j, ph in enumerate(phs_avail):
            mat[i, j] = phase_effect_sizes[ph].get(s, 0.0)
    im = axes[0].imshow(mat, cmap="RdBu_r", vmin=-0.45, vmax=0.45, aspect="auto")
    axes[0].set_xticks(np.arange(len(phs_avail)))
    axes[0].set_xticklabels([f"Ph {p}" for p in phs_avail], fontsize=8)
    axes[0].set_yticks(np.arange(len(eval_cols)))
    axes[0].set_yticklabels(eval_cols, fontsize=8.5)
    for i in range(len(eval_cols)):
        for j in range(len(phs_avail)):
            val = mat[i, j]
            if abs(val) >= 0.08:
                axes[0].text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.8, color="white" if abs(val) > 0.25 else "black")
    fig.colorbar(im, ax=axes[0], fraction=0.04, pad=0.03, label="Cohen's d (Fault - Normal)")
    axes[0].set_title("A. Phase-Stratified Timestep Cohen's d")

    # Panel B: Flight-level AUROC vs Cruise Timestep KS
    fl_aucs = [sensor_stats[s]["flight_mean_sep"]["auroc"] for s in eval_cols]
    fl_cr_aucs = [sensor_stats[s]["flight_cruise_mean_sep"]["auroc"] for s in eval_cols]
    fl_std_aucs = [sensor_stats[s]["flight_std_sep"]["auroc"] for s in eval_cols]
    y_pos = np.arange(len(eval_cols))
    h = 0.26
    axes[1].barh(y_pos - h, fl_aucs, h, label="Flight Mean AUROC", color="#2b6cb0")
    axes[1].barh(y_pos, fl_cr_aucs, h, label="Cruise Mean AUROC", color="#38a169")
    axes[1].barh(y_pos + h, fl_std_aucs, h, label="Flight Std AUROC", color="#dd6b20")
    axes[1].axvline(0.5, color="black", ls="--", lw=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(eval_cols, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.45, max(0.75, max(fl_aucs + fl_cr_aucs + fl_std_aucs) + 0.05))
    axes[1].set_xlabel("Flight-Level AUROC (Symmetric)")
    axes[1].set_title("B. Flight-Level Univariate Discriminative Power")
    axes[1].legend(fontsize=8)

    fig.suptitle("Boeing 777-PRSOV Sensor Effect Sizes & Flight-Phase Stratification", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig03_sensor_distributions_and_effect_sizes.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 04: PRSOV Physics, Bilateral Symmetry & Discrete e60091515
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Cruise-only Bilateral |L - R| symmetry flight mean boxplots
    sym_names = ["n2", "e60031500", "e60041500", "dp"]
    box_d = []
    box_pos = []
    box_cols = []
    for idx, sn in enumerate(sym_names):
        vn = flight_df.loc[flight_df["label"] == "normal", f"cruise_sym_{sn}_abs_mean"].dropna().to_numpy()
        vf = flight_df.loc[flight_df["label"] == "fault_warning", f"cruise_sym_{sn}_abs_mean"].dropna().to_numpy()
        box_d.extend([vn, vf])
        box_pos.extend([idx * 2.5, idx * 2.5 + 0.9])
        box_cols.extend(["#2b6cb0", "#c53030"])
    bp = axes[0].boxplot(box_d, positions=box_pos, widths=0.7, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], box_cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
    axes[0].set_xticks([i * 2.5 + 0.45 for i in range(len(sym_names))])
    axes[0].set_xticklabels(["|n21-n22|", "|e6003_L-R|", "|e6004_L-R|", "|dP_L-R|"], fontsize=8.5)
    axes[0].set_ylabel("Cruise Flight-Mean |L - R| Residual")
    axes[0].set_title("A. Cruise Symmetry Residuals (Blue=N, Red=F)")

    # Panel B: Upstream (e60031500) vs Regulated Downstream (e60041500) by Phase
    ph_list = list(range(14))
    n_ph_full = np.floor(np.nan_to_num(pool_norm["flight_phase"].to_numpy(), nan=-1.0) + 0.5).astype(int)
    f_ph_full = np.floor(np.nan_to_num(pool_fault["flight_phase"].to_numpy(), nan=-1.0) + 0.5).astype(int)
    e3_n = [np.nanmean(pool_norm["e60031500l"].to_numpy()[n_ph_full == p]) if (n_ph_full == p).any() else np.nan for p in ph_list]
    e4_n = [np.nanmean(pool_norm["e60041500l"].to_numpy()[n_ph_full == p]) if (n_ph_full == p).any() else np.nan for p in ph_list]
    e3_f = [np.nanmean(pool_fault["e60031500l"].to_numpy()[f_ph_full == p]) if (f_ph_full == p).any() else np.nan for p in ph_list]
    e4_f = [np.nanmean(pool_fault["e60041500l"].to_numpy()[f_ph_full == p]) if (f_ph_full == p).any() else np.nan for p in ph_list]
    axes[1].plot(ph_list, e3_n, "o-", color="#2b6cb0", label="e60031500l (Normal)")
    axes[1].plot(ph_list, e3_f, "o--", color="#c53030", label="e60031500l (Fault)")
    axes[1].plot(ph_list, e4_n, "s-", color="#38a169", label="e60041500l (Normal)")
    axes[1].plot(ph_list, e4_f, "s--", color="#dd6b20", label="e60041500l (Fault)")
    axes[1].set_xticks(ph_list)
    axes[1].set_xlabel("Flight Phase (0..13)")
    axes[1].set_ylabel("Mean Pressure (psi)")
    axes[1].set_title("B. PRSOV Regulation Profile Across Phases")
    axes[1].legend(fontsize=7.5)

    # Panel C: Discrete e60091515 active fraction across phases 0..13
    d_n = [discrete_phase_profile[str(p)]["normal_mean"] or 0.0 for p in ph_list]
    d_f = [discrete_phase_profile[str(p)]["fault_mean"] or 0.0 for p in ph_list]
    axes[2].plot(ph_list, d_n, "o-", color="#2b6cb0", lw=1.8, label="Normal")
    axes[2].plot(ph_list, d_f, "s--", color="#c53030", lw=1.8, label="Fault Warning")
    axes[2].set_xticks(ph_list)
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].set_xlabel("Flight Phase (0..13)")
    axes[2].set_ylabel("Mean Active State (0..1)")
    axes[2].set_title("C. Discrete e60091515 State Across Phases")
    axes[2].legend(fontsize=8)

    fig.suptitle("Boeing 777-PRSOV Bleed Physics, Bilateral Symmetry & Valve States", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig04_prsov_physics_and_symmetry.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 05: Cross-Sensor Correlation Matrices & Shifts
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    cols = corr_norm.columns.tolist()
    im0 = axes[0].imshow(corr_norm.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_xticks(np.arange(len(cols)))
    axes[0].set_xticklabels(cols, rotation=45, ha="right", fontsize=7.5)
    axes[0].set_yticks(np.arange(len(cols)))
    axes[0].set_yticklabels(cols, fontsize=7.5)
    axes[0].set_title("A. Normal Pearson Correlation (All Phases)")
    fig.colorbar(im0, ax=axes[0], fraction=0.045, pad=0.03)

    im1 = axes[1].imshow(corr_diff.to_numpy(), cmap="PuOr_r", vmin=-0.25, vmax=0.25)
    axes[1].set_xticks(np.arange(len(cols)))
    axes[1].set_xticklabels(cols, rotation=45, ha="right", fontsize=7.5)
    axes[1].set_yticks(np.arange(len(cols)))
    axes[1].set_yticklabels(cols, fontsize=7.5)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr_diff.iloc[i, j]
            if abs(v) >= 0.05 and i != j:
                axes[1].text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.2)
    axes[1].set_title("B. Correlation Shift (Fault - Normal, All)")
    fig.colorbar(im1, ax=axes[1], fraction=0.045, pad=0.03)

    im2 = axes[2].imshow(cruise_corr_diff.to_numpy(), cmap="PuOr_r", vmin=-0.25, vmax=0.25)
    axes[2].set_xticks(np.arange(len(cols)))
    axes[2].set_xticklabels(cols, rotation=45, ha="right", fontsize=7.5)
    axes[2].set_yticks(np.arange(len(cols)))
    axes[2].set_yticklabels(cols, fontsize=7.5)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = cruise_corr_diff.iloc[i, j]
            if abs(v) >= 0.05 and i != j:
                axes[2].text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.2)
    axes[2].set_title("C. Cruise-Only Correlation Shift (Fault - Normal)")
    fig.colorbar(im2, ax=axes[2], fraction=0.045, pad=0.03)

    fig.suptitle("Boeing 777-PRSOV Cross-Sensor Correlation Structure & Fault Shifts", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig05_correlation_shifts.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 06: Cruise Welch PSD, ACF Decay, & Rolling 30s Volatility
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    freqs = np.array(cruise_dynamics["freqs"])
    psd_sensors = [("e60041500l", "#2b6cb0", "e60041500l"), ("e60031500l", "#38a169", "e60031500l"), ("dp_l", "#805ad5", "dp_l")]
    for s, col, lbl_s in psd_sensors:
        sd = cruise_dynamics["sensors"].get(s)
        if sd and len(freqs) > 1:
            axes[0].semilogy(freqs[1:], np.array(sd["normal_psd"])[1:], "-", color=col, lw=1.4, label=f"{lbl_s} N")
            axes[0].semilogy(freqs[1:], np.array(sd["fault_psd"])[1:], "--", color=col, lw=1.4, alpha=0.8, label=f"{lbl_s} F")
    axes[0].axvline(0.05, color="#c53030", ls=":", lw=1.2, label="0.05 Hz HF cutoff")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Welch PSD (log)")
    axes[0].set_title("A. Cruise Welch Power Spectral Density")
    axes[0].legend(fontsize=7, ncol=2)

    # Panel B: Cruise ACF decay across lags
    lags = [1, 5, 30, 60]
    for s, col in [("n21", "#2b6cb0"), ("e60031500l", "#38a169"), ("e60041500l", "#dd6b20"), ("dp_l", "#805ad5")]:
        sd = cruise_dynamics["sensors"].get(s)
        if sd:
            yn = [sd[f"normal_acf_lag{l}"] for l in lags]
            yf = [sd[f"fault_acf_lag{l}"] for l in lags]
            axes[1].plot(lags, yn, "o-", color=col, label=f"{s} N")
            axes[1].plot(lags, yf, "s--", color=col, alpha=0.75, label=f"{s} F")
    axes[1].set_xticks(lags)
    axes[1].set_xlabel("Lag (seconds)")
    axes[1].set_ylabel("Mean Autocorrelation")
    axes[1].set_title("B. Cruise ACF Decay (Normal vs Fault)")
    axes[1].legend(fontsize=7, ncol=2)

    # Panel C: Rolling 30s std ratio (Fault / Normal)
    r_cols = SENSORS + ["dp_l", "dp_r"]
    ratios = [rolling_var_stats[s]["ratio_fault_over_normal"] for s in r_cols]
    rx = np.arange(len(r_cols))
    bar_c = ["#c53030" if r > 1.05 else "#2b6cb0" if r < 0.95 else "#718096" for r in ratios]
    axes[2].bar(rx, ratios, color=bar_c, alpha=0.85)
    axes[2].axhline(1.0, color="black", ls="--", lw=1.0)
    for i, r in enumerate(ratios):
        axes[2].text(i, r + 0.015, f"{r:.2f}x", ha="center", va="bottom", fontsize=7)
    axes[2].set_xticks(rx)
    axes[2].set_xticklabels(r_cols, rotation=35, ha="right", fontsize=8)
    axes[2].set_ylabel("Fault / Normal Mean 30s Rolling Std")
    axes[2].set_title("C. Local 30s Volatility Ratio")
    axes[2].set_ylim(0, max(1.25, max(ratios) * 1.15))

    fig.suptitle("Boeing 777-PRSOV Spectral, Autocorrelation & Local Volatility Diagnostics", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig06_spectral_acf_and_rolling_var.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 07: Chronological Drift (Q1 vs Q4 Normal) & Tail Risk (Kurtosis)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))

    d_cols = SENSORS + ["dp_l", "dp_r"]
    psis = [chronological_drift["sensors"][s]["psi_timestep"] for s in d_cols]
    ds = [chronological_drift["sensors"][s]["cohens_d_timestep_q4_vs_q1"] for s in d_cols]
    dx = np.arange(len(d_cols))
    w = 0.38
    axes[0].bar(dx - w / 2, psis, w, label="PSI (Q4 vs Q1)", color="#dd6b20")
    axes[0].bar(dx + w / 2, np.abs(ds), w, label="|Cohen's d| (Q4 vs Q1)", color="#2b6cb0")
    axes[0].axhline(0.10, color="#c53030", ls="--", lw=1.0, label="PSI 0.10 watch threshold")
    axes[0].axhline(0.25, color="#742a2a", ls=":", lw=1.0, label="PSI 0.25 alert threshold")
    axes[0].set_xticks(dx)
    axes[0].set_xticklabels(d_cols, rotation=35, ha="right", fontsize=8)
    axes[0].set_ylabel("Drift Magnitude")
    axes[0].set_title("A. Normal-Cohort Chronological Drift (Q1 vs Q4)")
    axes[0].legend(fontsize=7.5)

    # Panel B: Excess Kurtosis (Normal vs Fault) on symlog scale so 4095 sentinel & normal tails are both visible
    kn = [sensor_stats[s]["normal"].get("kurtosis_excess", 0.0) for s in d_cols]
    kf = [sensor_stats[s]["fault_warning"].get("kurtosis_excess", 0.0) for s in d_cols]
    axes[1].bar(dx - w / 2, kn, w, label="Normal Excess Kurtosis", color="#2b6cb0")
    axes[1].bar(dx + w / 2, kf, w, label="Fault Excess Kurtosis", color="#c53030")
    axes[1].set_yscale("symlog", linthresh=5.0)
    axes[1].axhline(0.0, color="black", ls="-", lw=0.8)
    for i, (vn, vf) in enumerate(zip(kn, kf)):
        if vf > 1000:
            axes[1].text(i + w / 2, vf * 1.15, f"{vf:,.0f}", ha="center", va="bottom", fontsize=6.8, color="#742a2a", fontweight="bold")
    axes[1].set_ylim(-2.0, 2.0e5)
    axes[1].set_xticks(dx)
    axes[1].set_xticklabels(d_cols, rotation=35, ha="right", fontsize=8)
    axes[1].set_ylabel("Excess Kurtosis (symlog, Gaussian = 0)")
    axes[1].set_title("B. Heavy-Tail Risk Profile (4095 Sentinel & Tail Kurtosis)")
    axes[1].legend(fontsize=8, loc="upper left")

    fig.suptitle("Boeing 777-PRSOV Chronological Drift & Tail-Risk Profile", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig07_chronological_drift_and_tails.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Boeing 777-PRSOV EDA")
    parser.add_argument("--n-flights", type=int, default=200, help="Stratified flights per class for streaming EDA")
    parser.add_argument("--n-pooled", type=int, default=80, help="Stratified flights per class for pooled timestep EDA")
    args = parser.parse_args()
    run_eda(n_flights_per_class=args.n_flights, n_pooled_per_class=args.n_pooled)


if __name__ == "__main__":
    main()
