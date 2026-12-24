"""Comprehensive, bounded-RAM Exploratory Data Analysis for Boeing 787 (`787-CAC`).

Scans all 12 Zstd Parquet shards (~9.54 GB, 12,339 flights, 240.85M rows) using
streaming row-group and column-projected reads so memory stays strictly bounded.

Outputs:
  - `c:/Sensor Anomalies/eda/b787/eda_b787.json`
  - `c:/Sensor Anomalies/eda/b787/fig01_inventory_ordinals_phases.png`
  - `c:/Sensor Anomalies/eda/b787/fig02_data_quality_and_offline_cacs.png`
  - `c:/Sensor Anomalies/eda/b787/fig03_sensor_effect_sizes_and_tails.png`
  - `c:/Sensor Anomalies/eda/b787/fig04_fourway_cac_symmetry_residuals.png`
  - `c:/Sensor Anomalies/eda/b787/fig05_cruise_correlations_and_psd_acf.png`
  - `c:/Sensor Anomalies/eda/b787/fig06_chronological_drift_and_split_audit.png`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import signal, spatial, special, stats

DATA_DIR = Path(r"c:\Sensor Anomalies\data\parquet\787-CAC")
OUT_DIR = Path(r"c:\Sensor Anomalies\eda\b787")

# Exact 20-tuple from Pneuma/data_provider/pneuma_tsfile.py
PNEUMA_B787_TUPLE = (
    "caslcac1outempmp_01", "casrcac2outempmp_01", "casrcac2surgemp_c_01",
    "caslcac2rpmpm_ctl_01", "caslcac1rpmpm_ctl_01", "casrcac1oupresmp_01",
    "casrcac1rpmpm_ctl_01", "casrcac2rpmpm_ctl_01", "caslcac1oupresmp_01",
    "caslcac2outempmp_01", "casrcac1outempmp_01", "caslcac2oupresmp_01",
    "casrcac1surgemp_c_01", "casrpackcotempmp_01", "alt_std", "caslcac2surgemp_c_01",
    "casrcac2oupresmp_01", "ias", "caslcac1surgemp_c_01", "caslpackcotempmp_01",
)

SENSORS = [
    "alt_std",
    "ias",
    "caslcac1oupresmp_01",
    "caslcac1outempmp_01",
    "caslcac1rpmpm_ctl_01",
    "caslcac1surgemp_c_01",
    "caslcac2oupresmp_01",
    "caslcac2outempmp_01",
    "caslcac2rpmpm_ctl_01",
    "caslcac2surgemp_c_01",
    "caslpackcotempmp_01",
    "casrcac1oupresmp_01",
    "casrcac1outempmp_01",
    "casrcac1rpmpm_ctl_01",
    "casrcac1surgemp_c_01",
    "casrcac2oupresmp_01",
    "casrcac2outempmp_01",
    "casrcac2rpmpm_ctl_01",
    "casrcac2surgemp_c_01",
    "casrpackcotempmp_01",
]

SHORT_NAMES = {
    "alt_std": "alt_std",
    "ias": "ias",
    "caslcac1oupresmp_01": "L1_pres",
    "caslcac1outempmp_01": "L1_temp",
    "caslcac1rpmpm_ctl_01": "L1_rpm",
    "caslcac1surgemp_c_01": "L1_surge",
    "caslcac2oupresmp_01": "L2_pres",
    "caslcac2outempmp_01": "L2_temp",
    "caslcac2rpmpm_ctl_01": "L2_rpm",
    "caslcac2surgemp_c_01": "L2_surge",
    "caslpackcotempmp_01": "L_packT",
    "casrcac1oupresmp_01": "R1_pres",
    "casrcac1outempmp_01": "R1_temp",
    "casrcac1rpmpm_ctl_01": "R1_rpm",
    "casrcac1surgemp_c_01": "R1_surge",
    "casrcac2oupresmp_01": "R2_pres",
    "casrcac2outempmp_01": "R2_temp",
    "casrcac2rpmpm_ctl_01": "R2_rpm",
    "casrcac2surgemp_c_01": "R2_surge",
    "casrpackcotempmp_01": "R_packT",
}

CAC_GROUPS = {
    "oupres": ("caslcac1oupresmp_01", "caslcac2oupresmp_01", "casrcac1oupresmp_01", "casrcac2oupresmp_01"),
    "outemp": ("caslcac1outempmp_01", "caslcac2outempmp_01", "casrcac1outempmp_01", "casrcac2outempmp_01"),
    "rpm": ("caslcac1rpmpm_ctl_01", "caslcac2rpmpm_ctl_01", "casrcac1rpmpm_ctl_01", "casrcac2rpmpm_ctl_01"),
    "surge": ("caslcac1surgemp_c_01", "caslcac2surgemp_c_01", "casrcac1surgemp_c_01", "casrcac2surgemp_c_01"),
}

CAC_UNITS = [
    ("L1", "caslcac1oupresmp_01", "caslcac1outempmp_01", "caslcac1rpmpm_ctl_01", "caslcac1surgemp_c_01"),
    ("L2", "caslcac2oupresmp_01", "caslcac2outempmp_01", "caslcac2rpmpm_ctl_01", "caslcac2surgemp_c_01"),
    ("R1", "casrcac1oupresmp_01", "casrcac1outempmp_01", "casrcac1rpmpm_ctl_01", "casrcac1surgemp_c_01"),
    ("R2", "casrcac2oupresmp_01", "casrcac2outempmp_01", "casrcac2rpmpm_ctl_01", "casrcac2surgemp_c_01"),
]

# From Pneuma/data_provider/pneuma_tsfile.py
B787_WINDOWS = (
    (0, 1, 30, 100),
    (1, 2, 30, 80),
    (2, 3, 30, 80),
    (3, 4, 30, 80),
    (4, 5, 100, 500),
    (5, 6, 200, 200),
    (8, 9, 200, 300),
    (9, 10, 200, 300),
    (10, 11, 80, 80),
    (11, 12, 80, 80),
    (12, 13, 80, 60),
)

FORECAST_ANCHORS = {
    "predict_2_3": ((2, 3, 30, 50),),
    "predict_4_5": ((4, 5, 30, 50),),
    "predict_5_6": ((5, 6, 30, 50),),
    "predict_8_9": ((8, 9, 30, 50),),
}

PHASE_NAMES = {
    0: "0:Unknown/Pre",
    1: "1:PowerOn/Taxi",
    2: "2:Takeoff",
    3: "3:InitClimb",
    4: "4:ClimbTrans",
    5: "5:Climb",
    6: "6:Cruise",
    7: "7:InitDesc",
    8: "8:Descent",
    9: "9:Approach",
    10: "10:FinalApp",
    11: "11:Landing",
    12: "12:Rollout",
    13: "13:TaxiIn",
}


def parse_ordinal(fid: str) -> int:
    m = re.search(r"(\d+)$", str(fid))
    return int(m.group(1)) if m else -1


def arr_quantiles(a: np.ndarray) -> dict[str, float]:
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


def full_moments(a: np.ndarray) -> dict[str, float]:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {}
    d = arr_quantiles(a)
    if a.size > 2 and d["std"] > 1e-12:
        d["skew"] = float(stats.skew(a, bias=False))
        d["kurtosis_excess"] = float(stats.kurtosis(a, fisher=True, bias=False))
    else:
        d["skew"] = 0.0
        d["kurtosis_excess"] = 0.0
    return d


def cohens_d(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    x1 = x_pos[np.isfinite(x_pos)]
    x0 = x_neg[np.isfinite(x_neg)]
    if x1.size < 2 or x0.size < 2:
        return 0.0
    v1 = float(np.var(x1, ddof=1))
    v0 = float(np.var(x0, ddof=1))
    pooled = math.sqrt(((x1.size - 1) * v1 + (x0.size - 1) * v0) / max(1, x1.size + x0.size - 2))
    if pooled < 1e-12:
        return 0.0
    return float((np.mean(x1) - np.mean(x0)) / pooled)


def safe_auroc(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    x1 = x_pos[np.isfinite(x_pos)]
    x0 = x_neg[np.isfinite(x_neg)]
    n1, n0 = x1.size, x0.size
    if n1 < 2 or n0 < 2:
        return 0.5
    if np.std(x1) < 1e-12 and np.std(x0) < 1e-12 and abs(np.mean(x1) - np.mean(x0)) < 1e-12:
        return 0.5
    ranks = stats.rankdata(np.concatenate([x1, x0]), method="average")
    u1 = float(np.sum(ranks[:n1]) - n1 * (n1 + 1) / 2.0)
    auc = u1 / (n1 * n0)
    return max(auc, 1.0 - auc)


def ksg_mi_binary(x: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42) -> float:
    """Ross (2014) KSG mutual information between continuous 1D x and binary y (nats)."""
    mask = np.isfinite(x)
    x = x[mask].astype(np.float64)
    y = y[mask]
    n = x.size
    if n < 50 or np.std(x) < 1e-12:
        return 0.0
    rng = np.random.default_rng(seed)
    std = np.std(x)
    x = x / std + rng.normal(0.0, 1e-10, size=n)
    x_sorted = np.sort(x)
    radii = np.empty(n, dtype=np.float64)
    n_y = np.empty(n, dtype=np.float64)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        if idx.size <= k:
            return 0.0
        tree_c = spatial.cKDTree(x[idx, None])
        dists, _ = tree_c.query(x[idx, None], k=k + 1, p=np.inf)
        radii[idx] = np.nextafter(dists[:, -1], 0.0)
        n_y[idx] = float(idx.size)
    hi = np.searchsorted(x_sorted, x + radii, side="right")
    lo = np.searchsorted(x_sorted, x - radii, side="left")
    m_i = np.maximum(1, (hi - lo) - 1).astype(np.float64)
    mi = float(special.digamma(n) - np.mean(special.digamma(n_y)) + special.digamma(k) - np.mean(special.digamma(m_i)))
    return max(0.0, mi)


def safe_ks(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    x1 = x_pos[np.isfinite(x_pos)]
    x0 = x_neg[np.isfinite(x_neg)]
    if x1.size < 5 or x0.size < 5:
        return 0.0
    return float(stats.ks_2samp(x1, x0, method="asymp").statistic)


def compute_psi(base: np.ndarray, curr: np.ndarray, bins: int = 10) -> float:
    b = base[np.isfinite(base)]
    c = curr[np.isfinite(curr)]
    if b.size < 20 or c.size < 20:
        return 0.0
    edges = np.unique(np.percentile(b, np.linspace(0, 100, bins + 1)))
    if edges.size < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    bp = np.clip(np.histogram(b, bins=edges)[0] / b.size, 1e-6, None)
    cp = np.clip(np.histogram(c, bins=edges)[0] / c.size, 1e-6, None)
    return float(np.sum((cp - bp) * np.log(cp / bp)))


def check_window_eligibility(phases_raw: np.ndarray, windows: tuple[tuple[int, int, int, int], ...]) -> tuple[bool, list[str]]:
    valid = np.isfinite(phases_raw)
    if not valid.any():
        return False, ["all_nan"]
    p = np.where(valid, phases_raw, 0.0)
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


def scan_full_cohort() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Scan 100% of all 12 shards for metadata, flight ordinals, phase occupancy, and window attrition."""
    print("[1/5] Scanning all 12 Parquet shards (metadata + flight_phase + flight_id)...")
    t0 = time.time()
    shards_info = []
    flight_index: list[dict[str, Any]] = []
    schema_info = None

    phase_counts = {"normal": Counter(), "fault_warning": Counter()}
    frac_phase_rows = {"normal": 0, "fault_warning": 0}
    total_phase_rows = {"normal": 0, "fault_warning": 0}
    b787_win_ok = {"normal": 0, "fault_warning": 0}
    b787_win_reasons = {"normal": Counter(), "fault_warning": Counter()}
    anchor_ok = {k: {"normal": 0, "fault_warning": 0} for k in FORECAST_ANCHORS}

    for label_name in ("normal", "fault_warning"):
        for path in sorted(DATA_DIR.glob(f"{label_name}_shard_*.parquet")):
            pf = pq.ParquetFile(path)
            if schema_info is None:
                schema_info = [
                    {"name": f.name, "type": str(f.type), "nullable": f.nullable}
                    for f in pf.schema_arrow
                ]
            meta = pf.metadata
            tbl = pf.read(columns=["flight_id", "flight_phase"])
            fids = tbl["flight_id"].to_numpy(zero_copy_only=False)
            phases = tbl["flight_phase"].to_numpy(zero_copy_only=False)

            offset = 0
            rg_fids = set()
            for rg_idx in range(meta.num_row_groups):
                rg_rows = meta.row_group(rg_idx).num_rows
                fid = str(fids[offset]) if rg_rows > 0 else ""
                rg_fids.add(fid)
                ph_slice = phases[offset : offset + rg_rows]
                offset += rg_rows

                flight_index.append({
                    "shard": path.name,
                    "path": str(path),
                    "rg_idx": rg_idx,
                    "label": label_name,
                    "flight_id": fid,
                    "ordinal": parse_ordinal(fid),
                    "rows": int(rg_rows),
                })

                valid = np.isfinite(ph_slice)
                ph_v = ph_slice[valid]
                total_phase_rows[label_name] += int(rg_rows)
                if ph_v.size:
                    frac_phase_rows[label_name] += int(np.sum(np.abs(ph_v - np.round(ph_v)) > 1e-4))
                    ph_r = np.floor(ph_v.astype(np.float64) + 0.5).astype(np.int64)
                    vals, cnts = np.unique(ph_r, return_counts=True)
                    for v, c in zip(vals, cnts):
                        phase_counts[label_name][int(v)] += int(c)

                ok, miss = check_window_eligibility(ph_slice, B787_WINDOWS)
                if ok:
                    b787_win_ok[label_name] += 1
                else:
                    for m in miss:
                        b787_win_reasons[label_name][m] += 1

                for ak, awin in FORECAST_ANCHORS.items():
                    aok, _ = check_window_eligibility(ph_slice, awin)
                    if aok:
                        anchor_ok[ak][label_name] += 1

            shards_info.append({
                "shard": path.name,
                "label": label_name,
                "bytes": int(path.stat().st_size),
                "size_mb": round(path.stat().st_size / 1e6, 2),
                "num_row_groups": int(meta.num_row_groups),
                "num_unique_flights": len(rg_fids),
                "num_rows": int(meta.num_rows),
            })
            del tbl, fids, phases
            gc.collect()

    norm_fids = {r["flight_id"] for r in flight_index if r["label"] == "normal"}
    fault_fids = {r["flight_id"] for r in flight_index if r["label"] == "fault_warning"}
    norm_ords = sorted(r["ordinal"] for r in flight_index if r["label"] == "normal")
    fault_ords = sorted(r["ordinal"] for r in flight_index if r["label"] == "fault_warning")
    norm_rows = np.array([r["rows"] for r in flight_index if r["label"] == "normal"], dtype=np.float64)
    fault_rows = np.array([r["rows"] for r in flight_index if r["label"] == "fault_warning"], dtype=np.float64)

    # Check Pneuma _B787 tuple vs Parquet columns
    tuple_counts = Counter(PNEUMA_B787_TUPLE)
    tuple_dups = {k: v for k, v in tuple_counts.items() if v > 1}
    schema_cols = [c["name"] for c in schema_info]
    missing_from_parquet = [c for c in set(PNEUMA_B787_TUPLE) if c not in schema_cols]
    extra_in_parquet = [c for c in schema_cols if c not in set(PNEUMA_B787_TUPLE)]

    # Chronological 70/10/20 per-class split audit (mirroring Pneuma QARFlightDataset._split_by_flag_per_class)
    def split_ordinals(ords: list[int]) -> dict[str, Any]:
        n = len(ords)
        tr_end = int(n * 0.7)
        va_end = int(n * 0.8)
        return {
            "count": n,
            "train_n": tr_end,
            "val_n": va_end - tr_end,
            "test_n": n - va_end,
            "train_ord_range": [ords[0], ords[tr_end - 1]],
            "val_ord_range": [ords[tr_end], ords[va_end - 1]],
            "test_ord_range": [ords[va_end], ords[-1]],
        }

    phase_pct = {}
    for lbl in ("normal", "fault_warning"):
        tot = sum(phase_counts[lbl].values())
        phase_pct[lbl] = {
            str(k): round(100.0 * v / max(1, tot), 4)
            for k, v in sorted(phase_counts[lbl].items())
        }

    inv = {
        "subset": "787-CAC",
        "elapsed_s": round(time.time() - t0, 2),
        "schema": schema_info,
        "pneuma_b787_tuple_audit": {
            "tuple_len": len(PNEUMA_B787_TUPLE),
            "unique_len": len(set(PNEUMA_B787_TUPLE)),
            "duplicate_entries": tuple_dups,
            "missing_from_parquet": missing_from_parquet,
            "non_sensor_parquet_cols": extra_in_parquet,
            "note": "All 20 entries in _B787 are unique; caslcac2* vs casrcac2* share near-identical names differing only in l vs r.",
        },
        "shards": shards_info,
        "total_shards": len(shards_info),
        "total_parquet_mb": round(sum(s["bytes"] for s in shards_info) / 1e6, 2),
        "total_parquet_gb": round(sum(s["bytes"] for s in shards_info) / 1e9, 4),
        "total_rows": int(sum(s["num_rows"] for s in shards_info)),
        "total_flights": len(flight_index),
        "normal_flights": len(norm_fids),
        "fault_warning_flights": len(fault_fids),
        "fault_rate_pct": round(100.0 * len(fault_fids) / len(flight_index), 2),
        "flight_id_overlap_count": len(norm_fids & fault_fids),
        "row_group_equals_flight_everywhere": all(s["num_row_groups"] == s["num_unique_flights"] for s in shards_info),
        "ordinal_stats": {
            "normal": arr_quantiles(np.array(norm_ords, dtype=np.float64)),
            "fault_warning": arr_quantiles(np.array(fault_ords, dtype=np.float64)),
            "normal_before_first_fault": int(sum(1 for o in norm_ords if o < fault_ords[0])),
            "normal_before_first_fault_pct": round(100.0 * sum(1 for o in norm_ords if o < fault_ords[0]) / len(norm_ords), 2),
        },
        "pneuma_70_10_20_split_audit": {
            "normal": split_ordinals(norm_ords),
            "fault_warning": split_ordinals(fault_ords),
        },
        "row_count_and_duration_min": {
            "normal_rows": arr_quantiles(norm_rows),
            "fault_warning_rows": arr_quantiles(fault_rows),
            "normal_dur_min": arr_quantiles((norm_rows - 1.0) / 60.0),
            "fault_warning_dur_min": arr_quantiles((fault_rows - 1.0) / 60.0),
            "duration_cohens_d": round(cohens_d(fault_rows, norm_rows), 4),
            "duration_ks": round(safe_ks(fault_rows, norm_rows), 4),
        },
        "full_cohort_phase_occupancy_pct": phase_pct,
        "fractional_phase_rows_pct": {
            lbl: round(100.0 * frac_phase_rows[lbl] / max(1, total_phase_rows[lbl]), 6)
            for lbl in ("normal", "fault_warning")
        },
        "full_cohort_b787_windows_attrition": {
            "seq_len": sum(pre + post for _, _, pre, post in B787_WINDOWS),
            "normal_eligible": b787_win_ok["normal"],
            "normal_eligible_pct": round(100.0 * b787_win_ok["normal"] / len(norm_fids), 2),
            "fault_eligible": b787_win_ok["fault_warning"],
            "fault_eligible_pct": round(100.0 * b787_win_ok["fault_warning"] / len(fault_fids), 2),
            "normal_drop_reasons": dict(b787_win_reasons["normal"].most_common(15)),
            "fault_drop_reasons": dict(b787_win_reasons["fault_warning"].most_common(15)),
            "forecast_anchors_eligible_pct": {
                ak: {
                    "normal_pct": round(100.0 * anchor_ok[ak]["normal"] / len(norm_fids), 2),
                    "fault_pct": round(100.0 * anchor_ok[ak]["fault_warning"] / len(fault_fids), 2),
                }
                for ak in FORECAST_ANCHORS
            },
        },
    }
    print(f"  Full scan done in {inv['elapsed_s']}s: {inv['total_flights']} flights, {inv['total_rows']:,} rows.")
    print(f"  _B787_WINDOWS eligibility: normal={inv['full_cohort_b787_windows_attrition']['normal_eligible_pct']}%, fault={inv['full_cohort_b787_windows_attrition']['fault_eligible_pct']}%")
    return inv, flight_index


def stratified_sample(flight_index: list[dict[str, Any]], label: str, n: int) -> list[dict[str, Any]]:
    grp = sorted((r for r in flight_index if r["label"] == label), key=lambda r: r["ordinal"])
    if len(grp) <= n:
        return grp
    idx = np.linspace(0, len(grp) - 1, n, dtype=int)
    return [grp[i] for i in idx]


def compute_4way_features(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute physical 4-way CAC symmetry, within-pack, cross-pack, and dispersion arrays."""
    feats: dict[str, np.ndarray] = {}
    for gname, (l1, l2, r1, r2) in CAC_GROUPS.items():
        v_l1 = df[l1].to_numpy(dtype=np.float32)
        v_l2 = df[l2].to_numpy(dtype=np.float32)
        v_r1 = df[r1].to_numpy(dtype=np.float32)
        v_r2 = df[r2].to_numpy(dtype=np.float32)
        mat = np.column_stack([v_l1, v_l2, v_r1, v_r2])
        feats[f"{gname}_std4"] = np.std(mat, axis=1)
        feats[f"{gname}_range4"] = np.max(mat, axis=1) - np.min(mat, axis=1)
        feats[f"{gname}_abs_L1_L2"] = np.abs(v_l1 - v_l2)
        feats[f"{gname}_abs_R1_R2"] = np.abs(v_r1 - v_r2)
        feats[f"{gname}_abs_L_R_mean"] = np.abs(0.5 * (v_l1 + v_l2) - 0.5 * (v_r1 + v_r2))
    lpack = df["caslpackcotempmp_01"].to_numpy(dtype=np.float32)
    rpack = df["casrpackcotempmp_01"].to_numpy(dtype=np.float32)
    feats["pack_cotemp_abs_L_R"] = np.abs(lpack - rpack)
    feats["pack_cotemp_signed_L_R"] = lpack - rpack
    return feats


def analyze_samples(
    flight_index: list[dict[str, Any]],
    n_flight: int = 250,
    n_pool: int = 80,
) -> dict[str, Any]:
    """Stream 250+250 stratified flights for flight-level/PSD/quality stats and 80+80 for pooled analysis."""
    print(f"[2/5] Streaming {n_flight} normal + {n_flight} fault_warning flights (pooled={n_pool}+{n_pool})...")
    t0 = time.time()

    samp_norm = stratified_sample(flight_index, "normal", n_flight)
    samp_fault = stratified_sample(flight_index, "fault_warning", n_flight)
    sampled = samp_norm + samp_fault

    # Also build a dedicated 25+25 balanced sample index
    samp25_norm = stratified_sample(flight_index, "normal", 25)
    samp25_fault = stratified_sample(flight_index, "fault_warning", 25)
    sample_25v25 = [
        {"flight_id": r["flight_id"], "label": r["label"], "ordinal": r["ordinal"], "rows": r["rows"], "shard": r["shard"]}
        for r in (samp25_norm + samp25_fault)
    ]

    pool_ids = (
        {samp_norm[i]["flight_id"] for i in np.linspace(0, len(samp_norm) - 1, min(n_pool, len(samp_norm)), dtype=int)}
        | {samp_fault[i]["flight_id"] for i in np.linspace(0, len(samp_fault) - 1, min(n_pool, len(samp_fault)), dtype=int)}
    )

    pf_cache: dict[str, pq.ParquetFile] = {}
    for rec in sampled:
        if rec["path"] not in pf_cache:
            pf_cache[rec["path"]] = pq.ParquetFile(rec["path"])

    per_flight_rows: list[dict[str, Any]] = []
    pooled_frames: dict[str, list[pd.DataFrame]] = {"normal": [], "fault_warning": []}

    # Cruise spectral & ACF accumulators
    spec_channels = [
        "caslcac1oupresmp_01", "caslcac2oupresmp_01", "casrcac1oupresmp_01", "casrcac2oupresmp_01",
        "caslcac1outempmp_01", "casrcac1outempmp_01",
        "caslcac1rpmpm_ctl_01", "casrcac1rpmpm_ctl_01",
        "caslcac1surgemp_c_01", "casrcac1surgemp_c_01",
        "caslpackcotempmp_01", "casrpackcotempmp_01",
        "oupres_std4", "outemp_std4", "rpm_std4", "surge_std4", "pack_cotemp_abs_L_R",
    ]
    psd_accum = {lbl: {c: [] for c in spec_channels} for lbl in ("normal", "fault_warning")}
    acf_accum = {lbl: {c: [] for c in spec_channels} for lbl in ("normal", "fault_warning")}
    psd_freqs: np.ndarray | None = None
    acf_lags = [1, 5, 10, 30, 60]

    # Duplicate value check on first 10 flights
    col_exact_dup_pairs = Counter()

    for idx_f, rec in enumerate(sampled):
        pf = pf_cache[rec["path"]]
        df = pf.read_row_group(rec["rg_idx"]).to_pandas()
        lbl = rec["label"]

        # Exact column equality check on first 10 flights
        if idx_f < 10:
            for i in range(len(SENSORS)):
                for j in range(i + 1, len(SENSORS)):
                    a = df[SENSORS[i]].to_numpy()
                    b = df[SENSORS[j]].to_numpy()
                    if np.allclose(a, b, rtol=0.0, atol=1e-6, equal_nan=True):
                        col_exact_dup_pairs[(SENSORS[i], SENSORS[j])] += 1

        t_ns = df["time"].to_numpy(dtype=np.int64)
        dt_ms = np.diff(t_ns) / 1e6
        dt_non1s = int(np.sum(np.abs(dt_ms - 1000.0) > 1.0)) if dt_ms.size else 0

        ph = np.floor(df["flight_phase"].to_numpy(dtype=np.float64) + 0.5).astype(np.int64)
        airborne_mask = np.isin(ph, [5, 6, 7, 8])
        cruise_mask = ph == 6

        row_meta: dict[str, Any] = {
            "flight_id": rec["flight_id"],
            "label": lbl,
            "ordinal": rec["ordinal"],
            "rows": len(df),
            "duration_min": float((t_ns[-1] - t_ns[0]) / 60e9) if len(t_ns) > 1 else 0.0,
            "dt_median_ms": float(np.median(dt_ms)) if dt_ms.size else 0.0,
            "dt_non1s": dt_non1s,
            "col0_null_frac": float(df["col_0"].isna().mean()),
            "sensor_max_null_frac": float(max(df[s].isna().mean() for s in SENSORS + ["flight_phase"])),
        }

        # Per-sensor flight summary & frozen/zero-spike diagnostics
        frozen_any = 0
        airborne_offline_cacs = 0
        for s in SENSORS:
            v = df[s].to_numpy(dtype=np.float64)
            vf = v[np.isfinite(v)]
            row_meta[f"{s}__mean"] = float(np.mean(vf)) if vf.size else np.nan
            row_meta[f"{s}__std"] = float(np.std(vf, ddof=1)) if vf.size > 1 else 0.0
            row_meta[f"{s}__p01"] = float(np.percentile(vf, 1)) if vf.size else np.nan
            row_meta[f"{s}__p99"] = float(np.percentile(vf, 99)) if vf.size else np.nan
            row_meta[f"{s}__zero_frac"] = float(np.mean(vf == 0.0)) if vf.size else np.nan
            if len(vf) > 2:
                z_spikes = int(np.sum((vf[1:-1] == 0.0) & (vf[:-2] != 0.0) & (vf[2:] != 0.0)))
                row_meta[f"{s}__zspike_per10k"] = 10000.0 * z_spikes / len(vf)
            else:
                row_meta[f"{s}__zspike_per10k"] = 0.0
            if s.startswith("cas") and row_meta[f"{s}__std"] < 0.05:
                frozen_any += 1

        row_meta["frozen_cas_channels"] = frozen_any

        # Per-CAC airborne offline / high-surge / frozen status
        for cname, c_pres, c_temp, c_rpm, c_surge in CAC_UNITS:
            rpm_v = df[c_rpm].to_numpy(dtype=np.float64)
            srg_v = df[c_surge].to_numpy(dtype=np.float64)
            tmp_v = df[c_temp].to_numpy(dtype=np.float64)
            is_frozen = float(np.std(rpm_v) < 1.0)
            if airborne_mask.any():
                air_rpm0 = float(np.mean(rpm_v[airborne_mask] < 100.0))
                air_srg95 = float(np.mean(srg_v[airborne_mask] >= 95.0))
                air_temp_max = float(np.max(tmp_v[airborne_mask]))
            else:
                air_rpm0, air_srg95, air_temp_max = 0.0, 0.0, np.nan
            if air_rpm0 > 0.05 or is_frozen > 0.5:
                airborne_offline_cacs += 1
            row_meta[f"cac_{cname}_frozen"] = is_frozen
            row_meta[f"cac_{cname}_air_rpm0_frac"] = air_rpm0
            row_meta[f"cac_{cname}_air_srg95_frac"] = air_srg95
            row_meta[f"cac_{cname}_air_temp_max"] = air_temp_max

        row_meta["airborne_offline_cac_count"] = airborne_offline_cacs

        # 4-way CAC symmetry features
        feats4 = compute_4way_features(df)
        for fk, fv in feats4.items():
            row_meta[f"sym_{fk}__mean"] = float(np.mean(fv))
            row_meta[f"sym_{fk}__p99"] = float(np.percentile(fv, 99))
            if cruise_mask.any():
                row_meta[f"sym_{fk}__cruise_mean"] = float(np.mean(fv[cruise_mask]))
            else:
                row_meta[f"sym_{fk}__cruise_mean"] = np.nan

        # Cruise spectral Welch PSD & ACF
        if np.sum(cruise_mask) >= 512:
            # Take longest contiguous cruise block
            c_idx = np.flatnonzero(cruise_mask)
            splits = np.where(np.diff(c_idx) > 1)[0] + 1
            blocks = np.split(c_idx, splits)
            longest = max(blocks, key=len)
            if len(longest) >= 512:
                for sc in spec_channels:
                    sig = df[sc].to_numpy(dtype=np.float64)[longest] if sc in df.columns else feats4[sc][longest].astype(np.float64)
                    sig_dm = sig - np.mean(sig)
                    if np.std(sig_dm) > 1e-8:
                        f_welch, pxx = signal.welch(sig_dm, fs=1.0, nperseg=256, noverlap=128)
                        if psd_freqs is None:
                            psd_freqs = f_welch
                        psd_accum[lbl][sc].append(pxx)
                        # ACF
                        acfs = []
                        denom = float(np.dot(sig_dm, sig_dm))
                        for lag in acf_lags:
                            if lag < len(sig_dm):
                                acfs.append(float(np.dot(sig_dm[:-lag], sig_dm[lag:]) / denom))
                            else:
                                acfs.append(np.nan)
                        acf_accum[lbl][sc].append(acfs)

        per_flight_rows.append(row_meta)

        if rec["flight_id"] in pool_ids:
            sub = df[["flight_phase"] + SENSORS].copy()
            for fk, fv in feats4.items():
                sub[f"sym_{fk}"] = fv
            pooled_frames[lbl].append(sub)

    pf_df = pd.DataFrame(per_flight_rows)
    pool_norm = pd.concat(pooled_frames["normal"], ignore_index=True)
    pool_fault = pd.concat(pooled_frames["fault_warning"], ignore_index=True)
    del pooled_frames
    gc.collect()

    print(f"  Streamed {len(pf_df)} flights in {time.time() - t0:.1f}s. Pooled rows: normal={len(pool_norm):,}, fault={len(pool_fault):,}")

    # 1. Data quality & offline CAC summary
    quality = {
        "n_sampled_per_class": n_flight,
        "n_pooled_per_class": n_pool,
        "pooled_rows_normal": int(len(pool_norm)),
        "pooled_rows_fault": int(len(pool_fault)),
        "dt_median_ms_all": float(pf_df["dt_median_ms"].median()),
        "dt_non1s_total": int(pf_df["dt_non1s"].sum()),
        "col0_null_frac_mean": float(pf_df["col0_null_frac"].mean()),
        "sensor_max_null_frac": float(pf_df["sensor_max_null_frac"].max()),
        "exact_duplicate_col_pairs_in_first10": [list(k) for k, v in col_exact_dup_pairs.items() if v == 10],
        "zero_spike_per10k_mean": {
            lbl: {s: round(float(pf_df.loc[pf_df["label"] == lbl, f"{s}__zspike_per10k"].mean()), 3) for s in SENSORS}
            for lbl in ("normal", "fault_warning")
        },
        "frozen_or_offline_cac_rates": {},
    }
    for lbl in ("normal", "fault_warning"):
        sub = pf_df[pf_df["label"] == lbl]
        quality["frozen_or_offline_cac_rates"][lbl] = {
            "flights_with_any_frozen_cas_pct": round(100.0 * float((sub["frozen_cas_channels"] > 0).mean()), 2),
            "flights_with_airborne_offline_cac_pct": round(100.0 * float((sub["airborne_offline_cac_count"] > 0).mean()), 2),
            "per_cac": {
                cname: {
                    "frozen_pct": round(100.0 * float(sub[f"cac_{cname}_frozen"].mean()), 2),
                    "air_rpm0_gt5pct_flights_pct": round(100.0 * float((sub[f"cac_{cname}_air_rpm0_frac"] > 0.05).mean()), 2),
                    "air_srg95_mean_pct": round(100.0 * float(sub[f"cac_{cname}_air_srg95_frac"].mean()), 3),
                    "air_temp_max_mean": round(float(sub[f"cac_{cname}_air_temp_max"].mean()), 2),
                }
                for cname, *_ in CAC_UNITS
            },
        }

    # 2. Per-sensor pooled moments + effect sizes (timestep, flight-mean, flight-std, flight-p99, MI, phase-stratified)
    # Balanced subsample of 25k rows/class for fast KSG Mutual Information via cKDTree
    rng = np.random.default_rng(42)
    n_mi = min(25000, len(pool_norm), len(pool_fault))
    mi_idx_n = rng.choice(len(pool_norm), size=n_mi, replace=False)
    mi_idx_f = rng.choice(len(pool_fault), size=n_mi, replace=False)
    X_mi = np.vstack([
        pool_norm[SENSORS].to_numpy(dtype=np.float32)[mi_idx_n],
        pool_fault[SENSORS].to_numpy(dtype=np.float32)[mi_idx_f],
    ])
    y_mi = np.concatenate([np.zeros(n_mi, dtype=np.int8), np.ones(n_mi, dtype=np.int8)])
    mi_scores = [ksg_mi_binary(X_mi[:, col_i], y_mi, k=5, seed=42 + col_i) for col_i in range(len(SENSORS))]

    ph_n = np.floor(pool_norm["flight_phase"].to_numpy(dtype=np.float64) + 0.5).astype(np.int64)
    ph_f = np.floor(pool_fault["flight_phase"].to_numpy(dtype=np.float64) + 0.5).astype(np.int64)

    sensor_stats: dict[str, Any] = {}
    phase_subsets = {
        "takeoff_2": (ph_n == 2, ph_f == 2),
        "climb_5": (ph_n == 5, ph_f == 5),
        "cruise_6": (ph_n == 6, ph_f == 6),
        "descent_8": (ph_n == 8, ph_f == 8),
        "approach_9_12": (np.isin(ph_n, [9, 10, 11, 12]), np.isin(ph_f, [9, 10, 11, 12])),
    }

    for i_s, s in enumerate(SENSORS):
        xn = pool_norm[s].to_numpy(dtype=np.float64)
        xf = pool_fault[s].to_numpy(dtype=np.float64)

        f_mn_n = pf_df.loc[pf_df["label"] == "normal", f"{s}__mean"].to_numpy()
        f_mn_f = pf_df.loc[pf_df["label"] == "fault_warning", f"{s}__mean"].to_numpy()
        f_sd_n = pf_df.loc[pf_df["label"] == "normal", f"{s}__std"].to_numpy()
        f_sd_f = pf_df.loc[pf_df["label"] == "fault_warning", f"{s}__std"].to_numpy()
        f_p99_n = pf_df.loc[pf_df["label"] == "normal", f"{s}__p99"].to_numpy()
        f_p99_f = pf_df.loc[pf_df["label"] == "fault_warning", f"{s}__p99"].to_numpy()

        phase_eff = {}
        for pname, (mn, mf) in phase_subsets.items():
            phase_eff[pname] = {
                "d": round(cohens_d(xf[mf], xn[mn]), 4),
                "ks": round(safe_ks(xf[mf], xn[mn]), 4),
                "auroc": round(safe_auroc(xf[mf], xn[mn]), 4),
            }

        sensor_stats[s] = {
            "short_name": SHORT_NAMES[s],
            "normal": full_moments(xn),
            "fault_warning": full_moments(xf),
            "timestep_effect": {
                "cohens_d": round(cohens_d(xf, xn), 4),
                "ks": round(safe_ks(xf, xn), 4),
                "auroc": round(safe_auroc(xf, xn), 4),
                "mutual_info": round(float(mi_scores[i_s]), 5),
            },
            "flight_level_effect": {
                "mean_d": round(cohens_d(f_mn_f, f_mn_n), 4),
                "mean_ks": round(safe_ks(f_mn_f, f_mn_n), 4),
                "mean_auroc": round(safe_auroc(f_mn_f, f_mn_n), 4),
                "std_d": round(cohens_d(f_sd_f, f_sd_n), 4),
                "std_auroc": round(safe_auroc(f_sd_f, f_sd_n), 4),
                "p99_d": round(cohens_d(f_p99_f, f_p99_n), 4),
                "p99_auroc": round(safe_auroc(f_p99_f, f_p99_n), 4),
            },
            "phase_effect": phase_eff,
        }

    # 3. 4-Way CAC symmetry & cross-pack residual analysis
    sym_cols = [c for c in pool_norm.columns if c.startswith("sym_")]
    sym_stats: dict[str, Any] = {}
    cr_n = ph_n == 6
    cr_f = ph_f == 6
    for sc in sym_cols:
        base_k = sc.replace("sym_", "")
        xn = pool_norm[sc].to_numpy(dtype=np.float64)
        xf = pool_fault[sc].to_numpy(dtype=np.float64)
        fn = pf_df.loc[pf_df["label"] == "normal", f"sym_{base_k}__mean"].to_numpy()
        ff = pf_df.loc[pf_df["label"] == "fault_warning", f"sym_{base_k}__mean"].to_numpy()
        fn_c = pf_df.loc[pf_df["label"] == "normal", f"sym_{base_k}__cruise_mean"].to_numpy()
        ff_c = pf_df.loc[pf_df["label"] == "fault_warning", f"sym_{base_k}__cruise_mean"].to_numpy()
        fn_p99 = pf_df.loc[pf_df["label"] == "normal", f"sym_{base_k}__p99"].to_numpy()
        ff_p99 = pf_df.loc[pf_df["label"] == "fault_warning", f"sym_{base_k}__p99"].to_numpy()
        sym_stats[base_k] = {
            "normal_ts": arr_quantiles(xn),
            "fault_ts": arr_quantiles(xf),
            "ts_d": round(cohens_d(xf, xn), 4),
            "ts_ks": round(safe_ks(xf, xn), 4),
            "ts_auroc": round(safe_auroc(xf, xn), 4),
            "cruise_ts_d": round(cohens_d(xf[cr_f], xn[cr_n]), 4),
            "cruise_ts_auroc": round(safe_auroc(xf[cr_f], xn[cr_n]), 4),
            "flight_mean_d": round(cohens_d(ff, fn), 4),
            "flight_mean_auroc": round(safe_auroc(ff, fn), 4),
            "flight_cruise_mean_d": round(cohens_d(ff_c, fn_c), 4),
            "flight_cruise_mean_auroc": round(safe_auroc(ff_c, fn_c), 4),
            "flight_p99_d": round(cohens_d(ff_p99, fn_p99), 4),
            "flight_p99_auroc": round(safe_auroc(ff_p99, fn_p99), 4),
        }

    # 4. Cruise Correlation Matrices & Shifts
    corr_n = pool_norm.loc[cr_n, SENSORS].corr().fillna(0.0).to_numpy()
    corr_f = pool_fault.loc[cr_f, SENSORS].corr().fillna(0.0).to_numpy()
    corr_diff = corr_f - corr_n
    top_corr_shifts = []
    for i in range(len(SENSORS)):
        for j in range(i + 1, len(SENSORS)):
            top_corr_shifts.append({
                "s1": SHORT_NAMES[SENSORS[i]],
                "s2": SHORT_NAMES[SENSORS[j]],
                "r_normal": round(float(corr_n[i, j]), 4),
                "r_fault": round(float(corr_f[i, j]), 4),
                "delta_r": round(float(corr_diff[i, j]), 4),
                "abs_delta_r": round(float(abs(corr_diff[i, j])), 4),
            })
    top_corr_shifts.sort(key=lambda x: -x["abs_delta_r"])

    # 5. Cruise Spectral (Welch PSD) & ACF summary
    spectral_summary: dict[str, Any] = {"lags": acf_lags, "channels": {}}
    psd_curves: dict[str, Any] = {"freqs": psd_freqs.tolist() if psd_freqs is not None else [], "channels": {}}
    if psd_freqs is not None:
        hf_mask = psd_freqs >= 0.05
        lf_mask = (psd_freqs > 0.0) & (psd_freqs < 0.05)
        for sc in spec_channels:
            pn_list = psd_accum["normal"][sc]
            pf_list = psd_accum["fault_warning"][sc]
            if pn_list and pf_list:
                pn_med = np.median(np.vstack(pn_list), axis=0)
                pf_med = np.median(np.vstack(pf_list), axis=0)
                pn_mean = np.mean(np.vstack(pn_list), axis=0)
                pf_mean = np.mean(np.vstack(pf_list), axis=0)
                hf_n = float(np.trapezoid(pn_mean[hf_mask], psd_freqs[hf_mask]))
                hf_f = float(np.trapezoid(pf_mean[hf_mask], psd_freqs[hf_mask]))
                lf_n = float(np.trapezoid(pn_mean[lf_mask], psd_freqs[lf_mask]))
                lf_f = float(np.trapezoid(pf_mean[lf_mask], psd_freqs[lf_mask]))
                acf_n = np.nanmean(np.vstack(acf_accum["normal"][sc]), axis=0) if acf_accum["normal"][sc] else np.zeros(len(acf_lags))
                acf_f = np.nanmean(np.vstack(acf_accum["fault_warning"][sc]), axis=0) if acf_accum["fault_warning"][sc] else np.zeros(len(acf_lags))
                spectral_summary["channels"][sc] = {
                    "lf_power_normal": round(lf_n, 5),
                    "lf_power_fault": round(lf_f, 5),
                    "lf_ratio_fault_to_norm": round(lf_f / max(1e-12, lf_n), 3),
                    "hf_power_normal": round(hf_n, 5),
                    "hf_power_fault": round(hf_f, 5),
                    "hf_ratio_fault_to_norm": round(hf_f / max(1e-12, hf_n), 3),
                    "acf_normal": [round(float(x), 4) for x in acf_n],
                    "acf_fault": [round(float(x), 4) for x in acf_f],
                }
                psd_curves["channels"][sc] = {
                    "normal_med": pn_med.tolist(),
                    "fault_med": pf_med.tolist(),
                }

    # 6. Chronological Drift (Normal Q1 vs Q4 + Fault Q1 vs Q4 + PSI)
    norm_pf = pf_df[pf_df["label"] == "normal"].sort_values("ordinal").reset_index(drop=True)
    fault_pf = pf_df[pf_df["label"] == "fault_warning"].sort_values("ordinal").reset_index(drop=True)
    q_n = len(norm_pf) // 4
    q_f = len(fault_pf) // 4
    n_q1, n_q4 = norm_pf.iloc[:q_n], norm_pf.iloc[-q_n:]
    f_q1, f_q4 = fault_pf.iloc[:q_f], fault_pf.iloc[-q_f:]

    drift_stats = {}
    for s in SENSORS:
        v_q1 = n_q1[f"{s}__mean"].to_numpy()
        v_q4 = n_q4[f"{s}__mean"].to_numpy()
        fv_q1 = f_q1[f"{s}__mean"].to_numpy()
        fv_q4 = f_q4[f"{s}__mean"].to_numpy()
        drift_stats[s] = {
            "short_name": SHORT_NAMES[s],
            "normal_q1_mean": round(float(np.nanmean(v_q1)), 3),
            "normal_q4_mean": round(float(np.nanmean(v_q4)), 3),
            "normal_q1_vs_q4_d": round(cohens_d(v_q4, v_q1), 4),
            "normal_q1_vs_q4_ks": round(safe_ks(v_q4, v_q1), 4),
            "normal_q1_vs_q4_psi": round(compute_psi(v_q1, v_q4), 4),
            "fault_q1_vs_q4_d": round(cohens_d(fv_q4, fv_q1), 4),
        }

    # Quartile offline/frozen CAC breakdown (explains Right-Pack chronological drift)
    quartile_offline = {}
    for lbl_k, df_k in (("normal", norm_pf), ("fault_warning", fault_pf)):
        qs = np.array_split(np.arange(len(df_k)), 4)
        q_out = {}
        for qi, idx_q in enumerate(qs, 1):
            sub_q = df_k.iloc[idx_q]
            q_out[f"Q{qi}"] = {
                "ord_min": int(sub_q["ordinal"].min()),
                "ord_max": int(sub_q["ordinal"].max()),
                "L1_air_rpm0_gt5_pct": round(100.0 * float((sub_q["cac_L1_air_rpm0_frac"] > 0.05).mean()), 1),
                "L2_air_rpm0_gt5_pct": round(100.0 * float((sub_q["cac_L2_air_rpm0_frac"] > 0.05).mean()), 1),
                "R1_air_rpm0_gt5_pct": round(100.0 * float((sub_q["cac_R1_air_rpm0_frac"] > 0.05).mean()), 1),
                "R2_air_rpm0_gt5_pct": round(100.0 * float((sub_q["cac_R2_air_rpm0_frac"] > 0.05).mean()), 1),
                "R1_frozen_pct": round(100.0 * float(sub_q["cac_R1_frozen"].mean()), 1),
                "R2_frozen_pct": round(100.0 * float(sub_q["cac_R2_frozen"].mean()), 1),
            }
        quartile_offline[lbl_k] = q_out

    return {
        "sample_25v25": sample_25v25,
        "quality": quality,
        "sensor_stats": sensor_stats,
        "symmetry_stats": sym_stats,
        "cruise_corr": {
            "sensors": [SHORT_NAMES[s] for s in SENSORS],
            "normal": corr_n.tolist(),
            "fault_warning": corr_f.tolist(),
            "delta": corr_diff.tolist(),
            "top_shifts": top_corr_shifts[:20],
        },
        "spectral_summary": spectral_summary,
        "chronological_drift": {
            "normal_q1_ord_range": [int(n_q1["ordinal"].min()), int(n_q1["ordinal"].max())],
            "normal_q4_ord_range": [int(n_q4["ordinal"].min()), int(n_q4["ordinal"].max())],
            "fault_q1_ord_range": [int(f_q1["ordinal"].min()), int(f_q1["ordinal"].max())],
            "fault_q4_ord_range": [int(f_q4["ordinal"].min()), int(f_q4["ordinal"].max())],
            "sensors": drift_stats,
            "quartile_offline_cac_pct": quartile_offline,
        },
        "_plot_data": {
            "pf_df": pf_df,
            "psd_curves": psd_curves,
            "pool_norm": pool_norm,
            "pool_fault": pool_fault,
        },
    }


def generate_figures(inv: dict[str, Any], eda: dict[str, Any], flight_index: list[dict[str, Any]]) -> None:
    """Generate 6 clean, publication-grade matplotlib PNG figures in OUT_DIR."""
    print("[3/5] Generating 6 matplotlib PNG figures...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    })

    pdata = eda["_plot_data"]
    pf_df: pd.DataFrame = pdata["pf_df"]
    C_NORM = "#2b6cb0"
    C_FAULT = "#c53030"

    # --- FIG 01: Inventory, Ordinals, Durations, Phases, Attrition ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    fig.suptitle("Boeing 787-CAC Full-Cohort Inventory, Ordinal Distribution, Phase Occupancy & Window Attrition", fontsize=12.5, fontweight="bold")

    ax = axes[0, 0]
    norm_ords = [r["ordinal"] for r in flight_index if r["label"] == "normal"]
    fault_ords = [r["ordinal"] for r in flight_index if r["label"] == "fault_warning"]
    bins = np.linspace(1, 12340, 32)
    ax.hist(norm_ords, bins=bins, alpha=0.65, color=C_NORM, label=f"Normal (n={len(norm_ords):,})")
    ax.hist(fault_ords, bins=bins, alpha=0.70, color=C_FAULT, label=f"Fault Warning (n={len(fault_ords):,})")
    ax.axvline(2006, color="black", linestyle="--", linewidth=1.2, label="First Fault Ordinal (2006)")
    ax.set_title("Flight Ordinal Distribution (100% Cohort, n=12,339)")
    ax.set_xlabel("sample_XXXXXX Ordinal")
    ax.set_ylabel("Flight Count")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    norm_dur = [(r["rows"] - 1) / 60.0 for r in flight_index if r["label"] == "normal"]
    fault_dur = [(r["rows"] - 1) / 60.0 for r in flight_index if r["label"] == "fault_warning"]
    dbins = np.linspace(0, 800, 40)
    ax.hist(norm_dur, bins=dbins, density=True, alpha=0.55, color=C_NORM, label=f"Normal med={np.median(norm_dur):.1f}m")
    ax.hist(fault_dur, bins=dbins, density=True, alpha=0.55, color=C_FAULT, label=f"Fault med={np.median(fault_dur):.1f}m")
    ax.set_title("Flight Duration Density (1 Hz, min)")
    ax.set_xlabel("Duration (minutes)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ph_keys = sorted(set(inv["full_cohort_phase_occupancy_pct"]["normal"].keys()) | set(inv["full_cohort_phase_occupancy_pct"]["fault_warning"].keys()), key=lambda x: int(x))
    x = np.arange(len(ph_keys))
    y_n = [inv["full_cohort_phase_occupancy_pct"]["normal"].get(k, 0.0) for k in ph_keys]
    y_f = [inv["full_cohort_phase_occupancy_pct"]["fault_warning"].get(k, 0.0) for k in ph_keys]
    w = 0.38
    ax.bar(x - w / 2, y_n, w, color=C_NORM, label="Normal")
    ax.bar(x + w / 2, y_f, w, color=C_FAULT, label="Fault Warning")
    ax.set_xticks(x)
    ax.set_xticklabels(ph_keys)
    ax.set_title("Full-Cohort Flight Phase Occupancy (240.85M rows)")
    ax.set_xlabel("Rounded Flight Phase (6 = Cruise, 10 = Final Approach)")
    ax.set_ylabel("Share of Timesteps (%)")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    att = inv["full_cohort_b787_windows_attrition"]
    cats = ["_B787_WINDOWS\n(seq=2920)"] + list(att["forecast_anchors_eligible_pct"].keys())
    e_n = [att["normal_eligible_pct"]] + [att["forecast_anchors_eligible_pct"][k]["normal_pct"] for k in FORECAST_ANCHORS]
    e_f = [att["fault_eligible_pct"]] + [att["forecast_anchors_eligible_pct"][k]["fault_pct"] for k in FORECAST_ANCHORS]
    x2 = np.arange(len(cats))
    ax.bar(x2 - w / 2, e_n, w, color=C_NORM, label="Normal")
    ax.bar(x2 + w / 2, e_f, w, color=C_FAULT, label="Fault Warning")
    for xi, (vn, vf) in enumerate(zip(e_n, e_f)):
        ax.text(xi - w / 2, vn + 1.2, f"{vn:.1f}%", ha="center", fontsize=7.5)
        ax.text(xi + w / 2, vf + 1.2, f"{vf:.1f}%", ha="center", fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_title("Window Eligibility Across All 12,339 Flights")
    ax.set_ylabel("Eligible Flights (%)")
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "fig01_inventory_ordinals_phases.png", dpi=170)
    plt.close(fig)

    # --- FIG 02: Data Quality, Zero-Spikes & Airborne Offline/Frozen CACs ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    fig.suptitle("787-CAC Signal Quality: Zero-Spike Artifacts & Airborne Offline / Frozen Compressor Events", fontsize=12, fontweight="bold")

    ax = axes[0]
    zs_n = eda["quality"]["zero_spike_per10k_mean"]["normal"]
    zs_f = eda["quality"]["zero_spike_per10k_mean"]["fault_warning"]
    s_sorted = sorted(SENSORS, key=lambda s: max(zs_n[s], zs_f[s]), reverse=True)[:10]
    y_pos = np.arange(len(s_sorted))
    ax.barh(y_pos - 0.18, [zs_n[s] for s in s_sorted], 0.36, color=C_NORM, label="Normal")
    ax.barh(y_pos + 0.18, [zs_f[s] for s in s_sorted], 0.36, color=C_FAULT, label="Fault Warning")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([SHORT_NAMES[s] for s in s_sorted])
    ax.invert_yaxis()
    ax.set_xlabel("Isolated Zero-Spikes / 10k rows")
    ax.set_title("Top-10 Channels by Isolated Zero-Spikes")
    ax.legend(fontsize=8)

    ax = axes[1]
    cacs = [u[0] for u in CAC_UNITS]
    xc = np.arange(len(cacs))
    off_n = [eda["quality"]["frozen_or_offline_cac_rates"]["normal"]["per_cac"][c]["air_rpm0_gt5pct_flights_pct"] for c in cacs]
    off_f = [eda["quality"]["frozen_or_offline_cac_rates"]["fault_warning"]["per_cac"][c]["air_rpm0_gt5pct_flights_pct"] for c in cacs]
    ax.bar(xc - 0.18, off_n, 0.36, color=C_NORM, label="Normal")
    ax.bar(xc + 0.18, off_f, 0.36, color=C_FAULT, label="Fault Warning")
    for xi, (vn, vf) in enumerate(zip(off_n, off_f)):
        ax.text(xi - 0.18, vn + 0.3, f"{vn:.1f}%", ha="center", fontsize=8)
        ax.text(xi + 0.18, vf + 0.3, f"{vf:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(xc)
    ax.set_xticklabels([f"CAC {c}" for c in cacs])
    ax.set_ylabel("% of Flights with Airborne RPM=0 (>5% time)")
    ax.set_title("Airborne Single-CAC Shutdown / Offline Rate")
    ax.legend(fontsize=8)

    ax = axes[2]
    srg_n = [eda["quality"]["frozen_or_offline_cac_rates"]["normal"]["per_cac"][c]["air_srg95_mean_pct"] for c in cacs]
    srg_f = [eda["quality"]["frozen_or_offline_cac_rates"]["fault_warning"]["per_cac"][c]["air_srg95_mean_pct"] for c in cacs]
    ax.bar(xc - 0.18, srg_n, 0.36, color=C_NORM, label="Normal")
    ax.bar(xc + 0.18, srg_f, 0.36, color=C_FAULT, label="Fault Warning")
    ax.set_xticks(xc)
    ax.set_xticklabels([f"CAC {c}" for c in cacs])
    ax.set_ylabel("Mean % Airborne Time with Surge Cmd >= 95%")
    ax.set_title("Airborne High Surge-Control Activity (>=95%)")
    ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "fig02_data_quality_and_offline_cacs.png", dpi=170)
    plt.close(fig)

    # --- FIG 03: Sensor Effect Sizes (Overall, Flight-Level, Phase Heatmap) & Tail Kurtosis ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.1, 1.25, 0.95]})
    fig.suptitle("787-CAC Univariate & Phase-Stratified Fault Separation + Heavy-Tail Risk", fontsize=12, fontweight="bold")

    ss = eda["sensor_stats"]
    ordered_s = sorted(SENSORS, key=lambda s: max(abs(ss[s]["flight_level_effect"]["mean_d"]), abs(ss[s]["flight_level_effect"]["std_d"]), abs(ss[s]["phase_effect"]["cruise_6"]["d"])), reverse=True)
    y = np.arange(len(ordered_s))

    ax = axes[0]
    d_ts = [ss[s]["timestep_effect"]["cohens_d"] for s in ordered_s]
    d_fm = [ss[s]["flight_level_effect"]["mean_d"] for s in ordered_s]
    d_fs = [ss[s]["flight_level_effect"]["std_d"] for s in ordered_s]
    ax.barh(y - 0.25, d_ts, 0.25, color="#718096", label="Timestep d")
    ax.barh(y, d_fm, 0.25, color=C_NORM, label="Flight-Mean d")
    ax.barh(y + 0.25, d_fs, 0.25, color=C_FAULT, label="Flight-Std d")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_NAMES[s] for s in ordered_s], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Cohen's d (Fault - Normal)")
    ax.set_title("Univariate Effect Sizes")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    ph_cols = ["takeoff_2", "climb_5", "cruise_6", "descent_8", "approach_9_12"]
    mat_d = np.array([[ss[s]["phase_effect"][p]["d"] for p in ph_cols] for s in ordered_s])
    im = ax.imshow(mat_d, aspect="auto", cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax.set_xticks(np.arange(len(ph_cols)))
    ax.set_xticklabels(["Takeoff(2)", "Climb(5)", "Cruise(6)", "Descent(8)", "App(9-12)"], fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_NAMES[s] for s in ordered_s], fontsize=8)
    for r in range(mat_d.shape[0]):
        for c in range(mat_d.shape[1]):
            val = mat_d[r, c]
            ax.text(c, r, f"{val:+.2f}", ha="center", va="center", fontsize=6.8, color="white" if abs(val) > 0.28 else "black")
    ax.set_title("Phase-Stratified Cohen's d")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[2]
    k_n = [min(50.0, max(-5.0, ss[s]["normal"]["kurtosis_excess"])) for s in ordered_s]
    k_f = [min(50.0, max(-5.0, ss[s]["fault_warning"]["kurtosis_excess"])) for s in ordered_s]
    ax.barh(y - 0.18, k_n, 0.36, color=C_NORM, label="Normal Kurtosis")
    ax.barh(y + 0.18, k_f, 0.36, color=C_FAULT, label="Fault Kurtosis")
    ax.axvline(3.0, color="gray", linestyle="--", linewidth=0.9, label="Excess Kurtosis=3")
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_NAMES[s] for s in ordered_s], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Excess Kurtosis (clipped at 50)")
    ax.set_title("Heavy-Tail Risk (Kurtosis)")
    ax.legend(fontsize=7.5)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig03_sensor_effect_sizes_and_tails.png", dpi=170)
    plt.close(fig)

    # --- FIG 04: 4-Way CAC Symmetry & Cross-Pack Residuals ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    fig.suptitle("4-Way CAC Symmetry & Cross-Pack Residuals (Canceling Altitude/Flight-Phase Common Mode)", fontsize=12, fontweight="bold")

    sym = eda["symmetry_stats"]
    sym_keys = sorted(sym.keys(), key=lambda k: max(sym[k]["flight_mean_auroc"], sym[k]["flight_p99_auroc"], sym[k]["cruise_ts_auroc"]), reverse=True)[:14]
    ys = np.arange(len(sym_keys))

    ax = axes[0]
    auc_fm = [sym[k]["flight_mean_auroc"] for k in sym_keys]
    auc_p99 = [sym[k]["flight_p99_auroc"] for k in sym_keys]
    auc_cr = [sym[k]["flight_cruise_mean_auroc"] for k in sym_keys]
    ax.barh(ys - 0.25, auc_fm, 0.25, color=C_NORM, label="Flight-Mean AUROC")
    ax.barh(ys, auc_cr, 0.25, color="#2f855a", label="Cruise-Mean AUROC")
    ax.barh(ys + 0.25, auc_p99, 0.25, color=C_FAULT, label="Flight-P99 AUROC")
    ax.axvline(0.5, color="black", linestyle="--", linewidth=0.9)
    ax.set_yticks(ys)
    ax.set_yticklabels(sym_keys, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.45, max(0.85, max(auc_fm + auc_p99 + auc_cr) + 0.05))
    ax.set_xlabel("Flight-Level AUROC (Normal vs Fault Warning)")
    ax.set_title("Top Symmetry & 4-Way Spread Features by AUROC")
    ax.legend(fontsize=8)

    ax = axes[1]
    top6 = ["outemp_std4", "oupres_std4", "rpm_std4", "surge_std4", "outemp_abs_L_R_mean", "pack_cotemp_abs_L_R"]
    box_data_n = [pf_df.loc[pf_df["label"] == "normal", f"sym_{k}__cruise_mean"].dropna().to_numpy() for k in top6]
    box_data_f = [pf_df.loc[pf_df["label"] == "fault_warning", f"sym_{k}__cruise_mean"].dropna().to_numpy() for k in top6]
    # Normalize each by normal median so all 6 fit on one relative log/ratio axis
    rel_n = [np.log1p(v / max(1e-6, np.median(v))) for v in box_data_n]
    rel_f = [np.log1p(vf / max(1e-6, np.median(vn))) for vn, vf in zip(box_data_n, box_data_f)]
    pos = np.arange(len(top6))
    bp1 = ax.boxplot(rel_n, positions=pos - 0.18, widths=0.32, patch_artist=True, showfliers=False)
    bp2 = ax.boxplot(rel_f, positions=pos + 0.18, widths=0.32, patch_artist=True, showfliers=False)
    for b in bp1["boxes"]:
        b.set_facecolor(C_NORM); b.set_alpha(0.65)
    for b in bp2["boxes"]:
        b.set_facecolor(C_FAULT); b.set_alpha(0.65)
    ax.set_xticks(pos)
    ax.set_xticklabels(top6, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("log(1 + residual / normal_median)")
    ax.set_title("Cruise Symmetry Spread Distributions (Normalized)")
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Normal", "Fault Warning"], fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "fig04_fourway_cac_symmetry_residuals.png", dpi=170)
    plt.close(fig)

    # --- FIG 05: Cruise Correlation Shift + Welch PSD & ACF ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle("Cruise Regime Physics: Cross-Sensor Correlation Shift (Delta r) & Spectral/ACF Signatures", fontsize=12, fontweight="bold")

    ax = axes[0]
    delta_mat = np.array(eda["cruise_corr"]["delta"])
    s_labels = eda["cruise_corr"]["sensors"]
    im = ax.imshow(delta_mat, cmap="RdBu_r", vmin=-0.35, vmax=0.35)
    ax.set_xticks(np.arange(len(s_labels)))
    ax.set_xticklabels(s_labels, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(s_labels)))
    ax.set_yticklabels(s_labels, fontsize=7)
    ax.set_title("Cruise Correlation Shift (r_fault - r_normal)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    freqs = np.array(pdata["psd_curves"]["freqs"])
    psd_ch = pdata["psd_curves"]["channels"]
    plot_psds = [
        ("caslcac1oupresmp_01", "L1_pres", "#2b6cb0"),
        ("oupres_std4", "oupres_std4", "#2f855a"),
        ("outemp_std4", "outemp_std4", "#b7791f"),
    ]
    if freqs.size > 1:
        f_pos = freqs > 0
        for ch, lbl_txt, col in plot_psds:
            if ch in psd_ch:
                ax.loglog(freqs[f_pos], np.array(psd_ch[ch]["normal_med"])[f_pos], linestyle="--", color=col, alpha=0.85, label=f"{lbl_txt} (N)")
                ax.loglog(freqs[f_pos], np.array(psd_ch[ch]["fault_med"])[f_pos], linestyle="-", color=col, linewidth=1.8, label=f"{lbl_txt} (F)")
    ax.axvline(0.05, color="gray", linestyle=":", linewidth=1.0, label="0.05 Hz")
    ax.set_title("Cruise Median Welch PSD (1 Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD")
    ax.legend(fontsize=7.2, ncol=2)

    ax = axes[2]
    lags = eda["spectral_summary"]["lags"]
    acf_ch = eda["spectral_summary"]["channels"]
    for ch, lbl_txt, col in [
        ("caslcac1oupresmp_01", "L1_pres", "#2b6cb0"),
        ("caslcac1outempmp_01", "L1_temp", "#c53030"),
        ("outemp_std4", "outemp_std4", "#2f855a"),
        ("rpm_std4", "rpm_std4", "#805ad5"),
    ]:
        if ch in acf_ch:
            ax.plot(lags, acf_ch[ch]["acf_normal"], marker="o", linestyle="--", color=col, alpha=0.8, label=f"{lbl_txt} (N)")
            ax.plot(lags, acf_ch[ch]["acf_fault"], marker="s", linestyle="-", color=col, linewidth=1.8, label=f"{lbl_txt} (F)")
    ax.set_title("Cruise Mean Autocorrelation Function (ACF)")
    ax.set_xlabel("Lag (seconds)")
    ax.set_ylabel("ACF")
    ax.legend(fontsize=7.2, ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "fig05_cruise_correlations_and_psd_acf.png", dpi=170)
    plt.close(fig)

    # --- FIG 06: Chronological Drift (Q1 vs Q4 Normal) & Pneuma 70/10/20 Split Audit ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    fig.suptitle("787-CAC Chronological Drift (Normal Q1 vs Q4) & Pneuma 70/10/20 Split Audit", fontsize=12, fontweight="bold")

    drift = eda["chronological_drift"]["sensors"]
    d_ord = sorted(SENSORS, key=lambda s: drift[s]["normal_q1_vs_q4_psi"], reverse=True)
    yd = np.arange(len(d_ord))

    ax = axes[0]
    psis = [drift[s]["normal_q1_vs_q4_psi"] for s in d_ord]
    ax.barh(yd, psis, color=["#c53030" if p >= 0.2 else "#d69e2e" if p >= 0.1 else C_NORM for p in psis])
    ax.axvline(0.1, color="#d69e2e", linestyle="--", linewidth=1.0, label="PSI=0.10 (warn)")
    ax.axvline(0.2, color="#c53030", linestyle="--", linewidth=1.0, label="PSI=0.20 (shift)")
    ax.set_yticks(yd)
    ax.set_yticklabels([SHORT_NAMES[s] for s in d_ord], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Population Stability Index (Q1 vs Q4 Normal)")
    ax.set_title("Chronological Feature Drift (PSI)")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    ds_q = [drift[s]["normal_q1_vs_q4_d"] for s in d_ord]
    ax.barh(yd, ds_q, color=C_NORM)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(yd)
    ax.set_yticklabels([SHORT_NAMES[s] for s in d_ord], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Cohen's d (Normal Q4 - Q1)")
    ax.set_title("Directional Mean Drift Across Time")

    ax = axes[2]
    sp = inv["pneuma_70_10_20_split_audit"]
    # Plot train/val/test ordinal spans for normal vs fault_warning with staggered labels
    for row_i, (lbl, col, y_pos) in enumerate([("Normal", C_NORM, 1.0), ("Fault Warning", C_FAULT, 0.0)]):
        key = "normal" if lbl == "Normal" else "fault_warning"
        seg_offsets = [
            ("train_ord_range", 0.45, "", 0.0),
            ("val_ord_range", 0.70, "//", 0.36 if row_i == 0 else -0.36),
            ("test_ord_range", 0.95, "..", -0.36 if row_i == 0 else 0.36),
        ]
        for seg, alpha, hatch, dy in seg_offsets:
            a, b = sp[key][seg]
            ax.barh(y_pos, b - a, left=a, height=0.42, color=col, alpha=alpha, edgecolor="black", hatch=hatch)
            txt_col = "white" if seg == "train_ord_range" and row_i == 0 else "black"
            ax.text((a + b) / 2, y_pos + dy, f"{seg.split('_')[0].upper()}\n[{a}..{b}]",
                    ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_col if dy == 0 else "black")
    ax.axvline(2006, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["Fault Warning", "Normal"])
    ax.set_ylim(-0.65, 1.65)
    ax.set_xlim(0, 12800)
    ax.set_xlabel("sample_XXXXXX Ordinal")
    ax.set_title("Pneuma Per-Class 70/10/20 Split Ranges")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "fig06_chronological_drift_and_split_audit.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded-RAM Boeing 787-CAC EDA")
    parser.add_argument("--n-flight", type=int, default=250, help="Stratified flights per class for flight-level stats")
    parser.add_argument("--n-pool", type=int, default=80, help="Stratified flights per class for pooled timestep stats")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inv, flight_index = scan_full_cohort()
    eda = analyze_samples(flight_index, n_flight=args.n_flight, n_pool=args.n_pool)
    generate_figures(inv, eda, flight_index)

    # Strip internal plotting frames before JSON dump
    eda_clean = {k: v for k, v in eda.items() if k != "_plot_data"}
    out_json = {
        "inventory": inv,
        **eda_clean,
    }
    json_path = OUT_DIR / "eda_b787.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"[4/5] Saved JSON summary to {json_path}")
    print("[5/5] Done!")


if __name__ == "__main__":
    main()
