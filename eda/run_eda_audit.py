"""Independent Re-Audit of All 4 Pneuma EDAs (A320, A321, B777, B787).

Performs:
  1. Full 108-shard Parquet structural & integrity verification across all 9 subsets:
     - Exact 1 row group = 1 flight check (within-RG uniqueness + cross-shard/class duplicate check).
     - Cross-subset normal cohort identity check (A320 Cohort A: DIFF/HPV/PRV, Cohort B: WEAV/LOW).
     - Full-cohort B777 4095.0 sentinel scan across all 6,400 flights (column-projected).
  2. Large-scale verification sample (200 flights/subset = 1,800 flights total, 100N + 100F per subset):
     - Timestamp monotonicity, duplicate timestamps, backward jumps, >1s gaps, col_0 100% NaN.
     - Re-verification of top physics/symmetry/drift/spectral claims vs original EDAs.
     - Direct reproduction of bugs discovered in the original EDA scripts:
       * A321 `321-DIFF` missing ffill on 0.5 Hz ram doors (eval on 140 rows vs 1.6M rows)
       * A321 Cruise Welch PSD non-contiguous slice bug
       * A320 small-N (25v25) symmetric AUROC inflation & normal drift fragility (12v13 vs 50v50)
       * B787 pooled Cruise correlation flip (`L1_rpm <-> L2_surge`) offline-CAC mixture artifact check
       * B777 balanced vs natural-prevalence (12.5%) & contemporaneous P@R10 audit
  3. Critical Label Semantics & Temporal Localization Check (within-flight Early/Mid/Late & Cruise Early/Mid/Late).
  4. Saves `c:/Sensor Anomalies/eda/audit/eda_audit.json` + diagnostic PNG figures.

Usage:
    C:\\Users\\harsi\\.conda\\envs\\ai\\python.exe "c:\\Sensor Anomalies\\eda\\run_eda_audit.py"
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import signal, stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

DATA_ROOT = Path(r"c:\Sensor Anomalies\data\parquet")
OUT_DIR = Path(r"c:\Sensor Anomalies\eda\audit")

ALL_SUBSETS = [
    "320-DIFF", "320-HPV", "320-PRV", "320-WEAV", "320-LOW",
    "321-DIFF", "321-WEAV",
    "777-PRSOV",
    "787-CAC",
]

AIRBUS_RAM_COLS = ("pack1_ram_i_dr", "pack1_ram_o_dr", "pack2_ram_i_dr", "pack2_ram_o_dr")

STANDARD_WINDOWS = (
    (0, 1, 30, 100), (1, 2, 30, 80), (2, 3, 30, 30), (4, 5, 30, 500),
    (5, 6, 200, 200), (8, 9, 200, 250), (9, 11, 200, 80),
    (11, 12, 5, 40), (12, 13, 30, 200),
)


def parse_ordinal(fid: str) -> int:
    m = re.search(r"(\d+)$", str(fid))
    return int(m.group(1)) if m else -1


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


def auroc_metrics(x_pos: np.ndarray, x_neg: np.ndarray, n_boot: int = 0, seed: int = 42) -> dict[str, float]:
    x1 = x_pos[np.isfinite(x_pos)]
    x0 = x_neg[np.isfinite(x_neg)]
    n1, n0 = x1.size, x0.size
    if n1 < 2 or n0 < 2:
        return {"auroc_signed": 0.5, "auroc_sym": 0.5, "cohens_d": 0.0, "ks": 0.0}
    ranks = stats.rankdata(np.concatenate([x1, x0]), method="average")
    u1 = float(np.sum(ranks[:n1]) - n1 * (n1 + 1) / 2.0)
    auc = u1 / (n1 * n0)
    auc_sym = max(auc, 1.0 - auc)
    d = cohens_d(x1, x0)
    ks_s = float(stats.ks_2samp(x1, x0).statistic)
    out = {
        "auroc_signed": round(auc, 4),
        "auroc_sym": round(auc_sym, 4),
        "cohens_d": round(d, 4),
        "ks": round(ks_s, 4),
    }
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            b1 = rng.choice(x1, size=n1, replace=True)
            b0 = rng.choice(x0, size=n0, replace=True)
            r = stats.rankdata(np.concatenate([b1, b0]), method="average")
            u = float(np.sum(r[:n1]) - n1 * (n1 + 1) / 2.0)
            a = u / (n1 * n0)
            boots[b] = a if auc >= 0.5 else (1.0 - a)
        out["auroc_ci95_lo"] = round(float(np.percentile(boots, 2.5)), 4)
        out["auroc_ci95_hi"] = round(float(np.percentile(boots, 97.5)), 4)
    return out


def precision_at_recall(labels: np.ndarray, scores: np.ndarray, target_recall: float = 0.10, rule: str = "first_crossing") -> float:
    y = np.asarray(labels).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    s = np.where(np.isfinite(s), s, -np.inf)
    pos = int(y.sum())
    if pos == 0:
        return 0.0
    req = max(1, int(math.ceil(target_recall * pos)))
    order = np.argsort(-s, kind="stable")
    ss = s[order]
    ends = np.r_[np.flatnonzero(ss[:-1] != ss[1:]), y.size - 1]
    cum_tp = np.cumsum(y[order])[ends]
    precs = cum_tp / (ends + 1)
    first = int(np.searchsorted(cum_tp, req))
    best = first + int(np.argmax(precs[first:]))
    idx = first if rule == "first_crossing" else best
    return float(precs[idx])


def check_standard_windows(phase_arr: np.ndarray) -> bool:
    valid = np.isfinite(phase_arr)
    if not valid.any():
        return False
    p = np.where(valid, phase_arr, 0.0)
    phase = np.floor(p.astype(np.float64) + 0.5).astype(np.int64)
    changes = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    first = {}
    for i in changes:
        first.setdefault((int(phase[i - 1]), int(phase[i])), int(i))
    for a, b, pre, post in STANDARD_WINDOWS:
        i = first.get((a, b))
        if i is None and (a, b) == (9, 11):
            i = first.get((10, 11))
        if i is None or i < pre or len(phase) - i < post:
            return False
    return True


def ffill_causal_airbus(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal forward-fill of 0.5 Hz ram-air door channels (no backward lookahead)."""
    out = df.copy()
    for col in AIRBUS_RAM_COLS:
        if col in out.columns:
            out[col] = out[col].ffill()
    return out


# ---------------------------------------------------------------------------
# 1. FULL 108-SHARD INTEGRITY AUDIT
# ---------------------------------------------------------------------------
def audit_all_108_shards() -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    print("[1/4] Auditing all 108 Parquet shards across 9 subsets (1 RG = 1 flight, duplicates, splits)...")
    t0 = time.time()
    shard_audit: dict[str, Any] = {}
    flight_indices: dict[str, list[dict[str, Any]]] = {}
    normal_fid_sets: dict[str, set[str]] = {}
    normal_fid_rows: dict[str, dict[str, int]] = {}

    total_shards_checked = 0
    total_rgs_checked = 0
    total_rows_checked = 0

    for sub in ALL_SUBSETS:
        sub_dir = DATA_ROOT / sub
        shards = sorted(sub_dir.glob("normal_shard_*.parquet")) + sorted(sub_dir.glob("fault_warning_shard_*.parquet"))
        records: list[dict[str, Any]] = []
        schema_set = set()
        rg_gt1_fid = 0
        rg_missing_stats = 0
        total_bytes = 0

        for sp in shards:
            total_shards_checked += 1
            total_bytes += sp.stat().st_size
            lbl = "normal" if sp.name.startswith("normal_") else "fault_warning"
            pf = pq.ParquetFile(sp)
            schema_set.add(tuple((f.name, str(f.type)) for f in pf.schema_arrow))
            meta = pf.metadata
            fid_col_idx = pf.schema_arrow.get_field_index("flight_id")

            # Verify within-RG uniqueness via metadata stats when available, fallback to column read
            need_col_read = False
            for rg_idx in range(meta.num_row_groups):
                cm = meta.row_group(rg_idx).column(fid_col_idx)
                if not (cm.is_stats_set and cm.statistics.has_min_max):
                    need_col_read = True
                    break

            fids_col = pf.read(columns=["flight_id"])["flight_id"].to_numpy(zero_copy_only=False) if need_col_read else None
            offset = 0
            for rg_idx in range(meta.num_row_groups):
                total_rgs_checked += 1
                rg = meta.row_group(rg_idx)
                n_rows = int(rg.num_rows)
                total_rows_checked += n_rows
                cm = rg.column(fid_col_idx)
                if cm.is_stats_set and cm.statistics.has_min_max:
                    fmin, fmax = str(cm.statistics.min), str(cm.statistics.max)
                    if fmin != fmax:
                        rg_gt1_fid += 1
                    fid = fmin
                else:
                    rg_missing_stats += 1
                    seg = fids_col[offset : offset + n_rows]
                    uniq = np.unique(seg)
                    if len(uniq) != 1:
                        rg_gt1_fid += 1
                    fid = str(uniq[0]) if len(uniq) else ""
                offset += n_rows
                records.append({
                    "shard": sp.name,
                    "path": str(sp),
                    "rg_idx": rg_idx,
                    "label": lbl,
                    "flight_id": fid,
                    "ordinal": parse_ordinal(fid),
                    "rows": n_rows,
                })

        norm_recs = [r for r in records if r["label"] == "normal"]
        fault_recs = [r for r in records if r["label"] == "fault_warning"]
        n_fids = [r["flight_id"] for r in norm_recs]
        f_fids = [r["flight_id"] for r in fault_recs]
        n_set, f_set = set(n_fids), set(f_fids)
        all_set = n_set | f_set

        normal_fid_sets[sub] = n_set
        normal_fid_rows[sub] = {r["flight_id"]: r["rows"] for r in norm_recs}
        flight_indices[sub] = records

        shard_audit[sub] = {
            "shards": len(shards),
            "row_groups": len(records),
            "normal_flights": len(norm_recs),
            "normal_unique_fids": len(n_set),
            "normal_dup_fids_within_class": len(n_fids) - len(n_set),
            "fault_flights": len(fault_recs),
            "fault_unique_fids": len(f_set),
            "fault_dup_fids_within_class": len(f_fids) - len(f_set),
            "overlap_normal_vs_fault": len(n_set & f_set),
            "total_unique_fids": len(all_set),
            "rg_gt1_flight_id": rg_gt1_fid,
            "rg_missing_stats": rg_missing_stats,
            "one_rg_equals_one_unique_flight": (rg_gt1_fid == 0) and (len(all_set) == len(records)),
            "schema_variants": len(schema_set),
            "total_rows": sum(r["rows"] for r in records),
            "bytes": total_bytes,
            "gib": round(total_bytes / (1024**3), 4),
            "gb_decimal": round(total_bytes / 1e9, 4),
            "normal_ord_min": min(r["ordinal"] for r in norm_recs),
            "normal_ord_max": max(r["ordinal"] for r in norm_recs),
            "fault_ord_min": min(r["ordinal"] for r in fault_recs),
            "fault_ord_max": max(r["ordinal"] for r in fault_recs),
        }

    # Verify A320 Cohort A (DIFF/HPV/PRV) and Cohort B (WEAV/LOW) normal identity beyond duration multiset
    diff_rows_sorted = sorted(normal_fid_rows["320-DIFF"].values())
    hpv_rows_sorted = sorted(normal_fid_rows["320-HPV"].values())
    prv_rows_sorted = sorted(normal_fid_rows["320-PRV"].values())
    weav_rows_sorted = sorted(normal_fid_rows["320-WEAV"].values())
    low_rows_sorted = sorted(normal_fid_rows["320-LOW"].values())

    cohort_checks = {
        "diff_vs_hpv_normal_fid_set_equal": normal_fid_sets["320-DIFF"] == normal_fid_sets["320-HPV"],
        "diff_vs_prv_normal_fid_set_equal": normal_fid_sets["320-DIFF"] == normal_fid_sets["320-PRV"],
        "weav_vs_low_normal_fid_set_equal": normal_fid_sets["320-WEAV"] == normal_fid_sets["320-LOW"],
        "diff_vs_hpv_normal_row_multiset_identical": diff_rows_sorted == hpv_rows_sorted,
        "diff_vs_prv_normal_row_multiset_identical": diff_rows_sorted == prv_rows_sorted,
        "weav_vs_low_normal_row_multiset_identical": weav_rows_sorted == low_rows_sorted,
    }

    # Spot-check 5 matching normal flights (matched by unique row count) across DIFF/HPV/PRV and WEAV/LOW
    def spot_check_identical_by_unique_rows(sub_a: str, sub_b: str, n_check: int = 5) -> dict[str, Any]:
        cnt_a = Counter(r["rows"] for r in flight_indices[sub_a] if r["label"] == "normal")
        cnt_b = Counter(r["rows"] for r in flight_indices[sub_b] if r["label"] == "normal")
        uniq_a = {r["rows"]: r for r in flight_indices[sub_a] if r["label"] == "normal" and cnt_a[r["rows"]] == 1}
        uniq_b = {r["rows"]: r for r in flight_indices[sub_b] if r["label"] == "normal" and cnt_b[r["rows"]] == 1}
        common_rows = sorted(set(uniq_a.keys()) & set(uniq_b.keys()))[:n_check]
        exact_matches = 0
        fid_pairs = []
        for nrows in common_rows:
            ra, rb = uniq_a[nrows], uniq_b[nrows]
            dfa = pq.ParquetFile(ra["path"]).read_row_group(ra["rg_idx"]).to_pandas()
            dfb = pq.ParquetFile(rb["path"]).read_row_group(rb["rg_idx"]).to_pandas()
            ok = all(
                np.allclose(dfa[col].to_numpy(), dfb[col].to_numpy(), rtol=0, atol=1e-6, equal_nan=True)
                for col in ("bmps1", "precool_press1", "precool_temp1", "n21")
            )
            if ok:
                exact_matches += 1
            fid_pairs.append((ra["flight_id"], rb["flight_id"], nrows, ok))
        return {"checked": len(common_rows), "exact_sensor_matches": exact_matches, "examples": fid_pairs}

    cohort_checks["diff_vs_hpv_spot5_by_rows"] = spot_check_identical_by_unique_rows("320-DIFF", "320-HPV")
    cohort_checks["diff_vs_prv_spot5_by_rows"] = spot_check_identical_by_unique_rows("320-DIFF", "320-PRV")
    cohort_checks["weav_vs_low_spot5_by_rows"] = spot_check_identical_by_unique_rows("320-WEAV", "320-LOW")

    # Full-cohort B777 4095.0 sentinel verification across ALL 6,400 flights
    b777_sentinel = {"normal": {"flights_gt500": 0, "rows_gt500": 0, "rows_eq4095": 0, "by_col": Counter()},
                     "fault_warning": {"flights_gt500": 0, "rows_gt500": 0, "rows_eq4095": 0, "by_col": Counter()}}
    pcols = ["e60031500l", "e60031500r", "e60041500l", "e60041500r"]
    for sp in sorted((DATA_ROOT / "777-PRSOV").glob("*.parquet")):
        lbl = "normal" if sp.name.startswith("normal_") else "fault_warning"
        pf = pq.ParquetFile(sp)
        for rg_idx in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=pcols)
            fl_hit = False
            for c in pcols:
                arr = tbl[c].to_numpy(zero_copy_only=False)
                m500 = arr > 500.0
                if m500.any():
                    fl_hit = True
                    cnt500 = int(m500.sum())
                    cnt4095 = int((arr == 4095.0).sum())
                    b777_sentinel[lbl]["rows_gt500"] += cnt500
                    b777_sentinel[lbl]["rows_eq4095"] += cnt4095
                    b777_sentinel[lbl]["by_col"][c] += cnt500
            if fl_hit:
                b777_sentinel[lbl]["flights_gt500"] += 1
    for lbl in ("normal", "fault_warning"):
        b777_sentinel[lbl]["by_col"] = dict(b777_sentinel[lbl]["by_col"])

    summary = {
        "total_shards_checked": total_shards_checked,
        "total_row_groups_checked": total_rgs_checked,
        "total_rows_checked": total_rows_checked,
        "elapsed_sec": round(time.time() - t0, 2),
        "subsets": shard_audit,
        "a320_cohort_checks": cohort_checks,
        "b777_full_cohort_4095_sentinel": b777_sentinel,
    }
    print(f"  Done in {summary['elapsed_sec']}s: {total_shards_checked} shards, {total_rgs_checked:,} flights, {total_rows_checked:,} rows.")
    return summary, flight_indices


# ---------------------------------------------------------------------------
# 2. LARGE-SCALE VERIFICATION SAMPLE (200 flights/subset = 1,800 flights)
# ---------------------------------------------------------------------------
def stratified_sample(records: list[dict[str, Any]], label: str, n: int) -> list[dict[str, Any]]:
    grp = sorted((r for r in records if r["label"] == label), key=lambda r: r["ordinal"])
    if len(grp) <= n:
        return grp
    idx = np.unique(np.linspace(0, len(grp) - 1, n, dtype=int))
    return [grp[int(i)] for i in idx]


def run_large_scale_audit(flight_indices: dict[str, list[dict[str, Any]]], n_per_class: int = 100) -> dict[str, Any]:
    print(f"[2/4] Streaming {n_per_class}N + {n_per_class}F per subset ({2*n_per_class*len(ALL_SUBSETS):,} flights total)...")
    t0 = time.time()

    timestamp_audit: dict[str, Any] = {}
    label_constancy_audit: dict[str, Any] = {}
    col0_audit: dict[str, Any] = {}
    subset_verifications: dict[str, Any] = {}
    temporal_localization: dict[str, Any] = {}

    for sub in ALL_SUBSETS:
        t_sub = time.time()
        recs = stratified_sample(flight_indices[sub], "normal", n_per_class) + stratified_sample(flight_indices[sub], "fault_warning", n_per_class)
        pf_cache: dict[str, pq.ParquetFile] = {}
        for r in recs:
            if r["path"] not in pf_cache:
                pf_cache[r["path"]] = pq.ParquetFile(r["path"])

        ts_stats = {"flights": 0, "rows": 0, "backward_jumps": 0, "duplicate_ts": 0, "gaps_gt_1s": 0, "steps_lt_1s": 0, "flights_with_any_non_1s": 0, "dt_median_ns_set": set()}
        lbl_const = {"flights_checked": 0, "flights_mixed_labels": 0, "flights_label_mismatch": 0}
        col0_null_fracs = []

        # Per-subset collectors
        fl_rows = []
        # Temporal localization accumulators: store per-flight Early/Mid/Late & Cruise-Early/Mid/Late means
        loc_rows = []

        # A321 bug-repro accumulators
        a321_raw_sym_diffs_n, a321_raw_sym_diffs_f = [], []
        a321_ff_sym_diffs_n, a321_ff_sym_diffs_f = [], []
        a321_raw_pack_pairs_n, a321_raw_pack_pairs_f = [], []
        a321_ff_pack_pairs_n, a321_ff_pack_pairs_f = [], []
        a321_psd_buggy = {"normal": {}, "fault_warning": {}}
        a321_psd_fixed = {"normal": {}, "fault_warning": {}}

        # A320 cruise HF power
        a320_hf_p1 = {"normal": [], "fault_warning": []}
        a320_bmps1_acf30 = {"normal": [], "fault_warning": []}

        # B777 Cruise correlations & P@R10
        b777_cruise_corr_samples = {"normal": [], "fault_warning": []}

        # B787 Cruise correlations (pooled all vs active-only vs within-flight median)
        b787_cruise_all = {"normal": [], "fault_warning": []}
        b787_cruise_active_L = {"normal": [], "fault_warning": []}
        b787_within_flight_r = {"normal": [], "fault_warning": []}

        for r in recs:
            df = pf_cache[r["path"]].read_row_group(r["rg_idx"]).to_pandas()
            lbl_str = r["label"]
            y_expected = 0 if lbl_str == "normal" else 1
            n_rows = len(df)

            # 1. Timestamp audit
            t_ns = df["time"].to_numpy(dtype=np.int64)
            dt = np.diff(t_ns)
            ts_stats["flights"] += 1
            ts_stats["rows"] += n_rows
            if dt.size:
                ts_stats["dt_median_ns_set"].add(int(np.median(dt)))
                bj = int(np.sum(dt < 0))
                dup = int(np.sum(dt == 0))
                g1 = int(np.sum(dt > 1_000_000_000))
                l1 = int(np.sum((dt > 0) & (dt < 1_000_000_000)))
                ts_stats["backward_jumps"] += bj
                ts_stats["duplicate_ts"] += dup
                ts_stats["gaps_gt_1s"] += g1
                ts_stats["steps_lt_1s"] += l1
                if bj + dup + g1 + l1 > 0:
                    ts_stats["flights_with_any_non_1s"] += 1

            # 2. Label constancy audit
            lbl_vals = df["label"].to_numpy()
            uniq_lbl = np.unique(lbl_vals)
            lbl_const["flights_checked"] += 1
            if len(uniq_lbl) != 1:
                lbl_const["flights_mixed_labels"] += 1
            elif int(uniq_lbl[0]) != y_expected:
                lbl_const["flights_label_mismatch"] += 1

            # 3. col_0 audit
            col0_null_fracs.append(float(df["col_0"].isna().mean()))

            # 4. Phase rounding & contiguous Cruise block
            fp_raw = df["flight_phase"].to_numpy(dtype=np.float64)
            ph = np.floor(np.nan_to_num(fp_raw, nan=-1.0) + 0.5).astype(np.int64)
            cruise_mask = ph == 6

            # Relative flight segments: Early [0, 0.2), Mid [0.3, 0.7), Late [0.8, 1.0]
            e_end = max(1, int(0.2 * n_rows))
            m_lo, m_hi = int(0.3 * n_rows), max(int(0.3 * n_rows) + 1, int(0.7 * n_rows))
            l_lo = min(n_rows - 1, int(0.8 * n_rows))

            # Cruise-only relative segments
            c_idx = np.flatnonzero(cruise_mask)
            if c_idx.size >= 50:
                ce_idx = c_idx[: max(1, int(0.2 * c_idx.size))]
                cm_idx = c_idx[int(0.3 * c_idx.size) : max(int(0.3 * c_idx.size) + 1, int(0.7 * c_idx.size))]
                cl_idx = c_idx[int(0.8 * c_idx.size) :]
            else:
                ce_idx = cm_idx = cl_idx = np.array([], dtype=np.int64)

            row_rec: dict[str, Any] = {
                "flight_id": r["flight_id"],
                "ordinal": r["ordinal"],
                "y": y_expected,
                "rows": n_rows,
            }
            loc_rec: dict[str, Any] = {"y": y_expected, "ordinal": r["ordinal"]}

            if sub.startswith("320-") or sub.startswith("321-"):
                row_rec["std_win_ok"] = int(check_standard_windows(fp_raw))
                df_ff = ffill_causal_airbus(df)

                p1 = df["precool_press1"].to_numpy(dtype=np.float64)
                p2 = df["precool_press2"].to_numpy(dtype=np.float64)
                sym_pp = np.abs(p1 - p2)
                t1 = df["precool_temp1"].to_numpy(dtype=np.float64)
                t2 = df["precool_temp2"].to_numpy(dtype=np.float64)
                sym_pt = np.abs(t1 - t2)
                r1 = df_ff["pack1_ram_i_dr"].to_numpy(dtype=np.float64)
                r2 = df_ff["pack2_ram_i_dr"].to_numpy(dtype=np.float64)
                sym_ram = np.abs(r1 - r2)

                row_rec["sym_precool_press_abs_mean"] = float(np.nanmean(sym_pp))
                row_rec["sym_pack_ram_i_abs_mean"] = float(np.nanmean(sym_ram))
                row_rec["precool_press1_mean"] = float(np.nanmean(p1))
                row_rec["precool_press2_mean"] = float(np.nanmean(p2))
                row_rec["precool_temp1_mean"] = float(np.nanmean(t1))
                row_rec["precool_temp2_mean"] = float(np.nanmean(t2))
                row_rec["precool_temp2_std"] = float(np.nanstd(t2))
                row_rec["n21_mean"] = float(np.nanmean(df["n21"].to_numpy(dtype=np.float64)))
                row_rec["bmps1_mean"] = float(np.nanmean(df["bmps1"].to_numpy(dtype=np.float64)))
                row_rec["prv_eng1_r_mean"] = float(np.nanmean(df["prv_eng1_r"].to_numpy(dtype=np.float64)))
                row_rec["pack1_ram_i_dr_mean"] = float(np.nanmean(r1))

                # Localization signals
                target_sigs = {
                    "sym_precool_press": sym_pp,
                    "precool_press1": p1,
                    "precool_temp2": t2,
                    "sym_precool_temp": sym_pt,
                    "pack1_ram_i_dr": r1,
                }
                for sk, arr in target_sigs.items():
                    loc_rec[f"{sk}__early"] = float(np.nanmean(arr[:e_end]))
                    loc_rec[f"{sk}__mid"] = float(np.nanmean(arr[m_lo:m_hi]))
                    loc_rec[f"{sk}__late"] = float(np.nanmean(arr[l_lo:]))
                    loc_rec[f"{sk}__cr_early"] = float(np.nanmean(arr[ce_idx])) if ce_idx.size else np.nan
                    loc_rec[f"{sk}__cr_mid"] = float(np.nanmean(arr[cm_idx])) if cm_idx.size else np.nan
                    loc_rec[f"{sk}__cr_late"] = float(np.nanmean(arr[cl_idx])) if cl_idx.size else np.nan

                # A320 spectral & ACF check
                if sub.startswith("320-") and c_idx.size >= 150:
                    splits = np.where(np.diff(c_idx) > 1)[0] + 1
                    longest = max(np.split(c_idx, splits), key=len)
                    if len(longest) >= 150:
                        sig = p1[longest]
                        sig = sig[np.isfinite(sig)]
                        if len(sig) >= 120 and np.std(sig) > 1e-8:
                            sz = sig - np.mean(sig)
                            psd = np.abs(np.fft.rfft(sz)) ** 2
                            freqs = np.fft.rfftfreq(len(sz), d=1.0)
                            psd[0] = 0.0
                            tp = np.sum(psd)
                            if tp > 1e-12:
                                a320_hf_p1[lbl_str].append(float(np.sum(psd[freqs >= 0.05]) / tp))
                        b1 = df["bmps1"].to_numpy(dtype=np.float64)[longest]
                        b1 = b1[np.isfinite(b1)]
                        if len(b1) > 35 and np.std(b1) > 1e-8:
                            bz = b1 - np.mean(b1)
                            a320_bmps1_acf30[lbl_str].append(float(np.dot(bz[:-30], bz[30:]) / np.dot(bz, bz)))

                # A321 bug reproductions
                if sub.startswith("321-"):
                    raw_diff = (df["pack1_ram_i_dr"] - df["pack2_ram_i_dr"]).to_numpy(dtype=np.float64)
                    raw_valid = raw_diff[np.isfinite(raw_diff)]
                    ff_valid = sym_ram[np.isfinite(sym_ram)]
                    if lbl_str == "normal":
                        a321_raw_sym_diffs_n.append(float(np.mean(np.abs(raw_valid))) if raw_valid.size else np.nan)
                        a321_ff_sym_diffs_n.append(float(np.mean(ff_valid)) if ff_valid.size else np.nan)
                        if len(a321_raw_pack_pairs_n) < 500000:
                            m_raw = df["pack1_ram_i_dr"].notna() & df["pack2_ram_i_dr"].notna()
                            if m_raw.any():
                                a321_raw_pack_pairs_n.append(df.loc[m_raw, ["pack1_ram_i_dr", "pack2_ram_i_dr"]].to_numpy())
                            a321_ff_pack_pairs_n.append(df_ff[["pack1_ram_i_dr", "pack2_ram_i_dr"]].dropna().to_numpy()[::10])
                    else:
                        a321_raw_sym_diffs_f.append(float(np.mean(np.abs(raw_valid))) if raw_valid.size else np.nan)
                        a321_ff_sym_diffs_f.append(float(np.mean(ff_valid)) if ff_valid.size else np.nan)
                        if len(a321_raw_pack_pairs_f) < 500000:
                            m_raw = df["pack1_ram_i_dr"].notna() & df["pack2_ram_i_dr"].notna()
                            if m_raw.any():
                                a321_raw_pack_pairs_f.append(df.loc[m_raw, ["pack1_ram_i_dr", "pack2_ram_i_dr"]].to_numpy())
                            a321_ff_pack_pairs_f.append(df_ff[["pack1_ram_i_dr", "pack2_ram_i_dr"]].dropna().to_numpy()[::10])

                    # Buggy slice vs contiguous cruise Welch PSD for prv_eng1_r, pack1_ram_i_dr, bmps1
                    if c_idx.size >= 512:
                        seg_buggy = slice(int(c_idx[0]), int(c_idx[min(c_idx.size - 1, 2048)]))
                        splits = np.where(np.diff(c_idx) > 1)[0] + 1
                        longest = max(np.split(c_idx, splits), key=len)
                        seg_fixed = longest[: min(len(longest), 2048)]
                        for s_spec in ("prv_eng1_r", "pack1_ram_i_dr", "bmps1", "precool_press1"):
                            # Buggy
                            arr_b = df[s_spec].iloc[seg_buggy].interpolate(limit_direction="both").to_numpy(dtype=np.float64)
                            if arr_b.size >= 256 and np.isfinite(arr_b).all():
                                fr_b, pxx_b = signal.welch(arr_b - np.mean(arr_b), fs=1.0, nperseg=min(256, arr_b.size))
                                hf_b = float(np.trapezoid(pxx_b[fr_b >= 0.05], fr_b[fr_b >= 0.05]))
                                a321_psd_buggy[lbl_str].setdefault(s_spec, []).append(hf_b)
                            # Fixed (contiguous + causal ffill)
                            if len(seg_fixed) >= 256:
                                arr_f = df_ff[s_spec].iloc[seg_fixed].to_numpy(dtype=np.float64)
                                arr_f = arr_f[np.isfinite(arr_f)]
                                if arr_f.size >= 256:
                                    fr_f, pxx_f = signal.welch(arr_f - np.mean(arr_f), fs=1.0, nperseg=min(256, arr_f.size))
                                    hf_f = float(np.trapezoid(pxx_f[fr_f >= 0.05], fr_f[fr_f >= 0.05]))
                                    a321_psd_fixed[lbl_str].setdefault(s_spec, []).append(hf_f)

            elif sub == "777-PRSOV":
                e3l = df["e60031500l"].to_numpy(dtype=np.float64)
                e3r = df["e60031500r"].to_numpy(dtype=np.float64)
                e4l = df["e60041500l"].to_numpy(dtype=np.float64)
                e4r = df["e60041500r"].to_numpy(dtype=np.float64)
                n21 = df["n21"].to_numpy(dtype=np.float64)
                dp_l = e3l - e4l
                dp_r = e3r - e4r
                dp_sym = np.abs(dp_l - dp_r)
                e4_sym = np.abs(e4l - e4r)
                # Clipped (desentinelized <=250) versions
                e3l_c = np.clip(e3l, 0, 250)
                e3r_c = np.clip(e3r, 0, 250)
                dp_l_c = e3l_c - np.clip(e4l, 0, 250)
                dp_r_c = e3r_c - np.clip(e4r, 0, 250)

                row_rec["mean_dp_l"] = float(np.mean(dp_l))
                row_rec["mean_dp_r"] = float(np.mean(dp_r))
                row_rec["mean_dp_r_clipped"] = float(np.mean(dp_r_c))
                row_rec["cruise_mean_dp_r"] = float(np.mean(dp_r[cruise_mask])) if cruise_mask.sum() >= 30 else np.nan
                row_rec["cruise_mean_dp_l"] = float(np.mean(dp_l[cruise_mask])) if cruise_mask.sum() >= 30 else np.nan
                row_rec["climb5_mean_dp_r"] = float(np.mean(dp_r[ph == 5])) if (ph == 5).sum() >= 10 else np.nan
                row_rec["cruise_sym_e6004_abs_mean"] = float(np.mean(e4_sym[cruise_mask])) if cruise_mask.sum() >= 30 else np.nan
                row_rec["cruise_sym_dp_abs_mean"] = float(np.mean(dp_sym[cruise_mask])) if cruise_mask.sum() >= 30 else np.nan
                row_rec["mean_e60041500r"] = float(np.mean(e4r))

                if cruise_mask.sum() >= 100:
                    c_sub = np.column_stack([n21[cruise_mask], e4l[cruise_mask], dp_l_c[cruise_mask], dp_r_c[cruise_mask]])
                    b777_cruise_corr_samples[lbl_str].append(c_sub[::5])

                for sk, arr in {"dp_l": dp_l_c, "dp_r": dp_r_c, "sym_dp": np.abs(dp_l_c - dp_r_c), "e60041500r": e4r}.items():
                    loc_rec[f"{sk}__early"] = float(np.nanmean(arr[:e_end]))
                    loc_rec[f"{sk}__mid"] = float(np.nanmean(arr[m_lo:m_hi]))
                    loc_rec[f"{sk}__late"] = float(np.nanmean(arr[l_lo:]))
                    loc_rec[f"{sk}__cr_early"] = float(np.nanmean(arr[ce_idx])) if ce_idx.size else np.nan
                    loc_rec[f"{sk}__cr_mid"] = float(np.nanmean(arr[cm_idx])) if cm_idx.size else np.nan
                    loc_rec[f"{sk}__cr_late"] = float(np.nanmean(arr[cl_idx])) if cl_idx.size else np.nan

            elif sub == "787-CAC":
                l1_rpm = df["caslcac1rpmpm_ctl_01"].to_numpy(dtype=np.float64)
                l2_rpm = df["caslcac2rpmpm_ctl_01"].to_numpy(dtype=np.float64)
                r1_rpm = df["casrcac1rpmpm_ctl_01"].to_numpy(dtype=np.float64)
                r2_rpm = df["casrcac2rpmpm_ctl_01"].to_numpy(dtype=np.float64)
                l1_temp = df["caslcac1outempmp_01"].to_numpy(dtype=np.float64)
                l2_temp = df["caslcac2outempmp_01"].to_numpy(dtype=np.float64)
                l2_pres = df["caslcac2oupresmp_01"].to_numpy(dtype=np.float64)
                l2_srg = df["caslcac2surgemp_c_01"].to_numpy(dtype=np.float64)
                r1_srg = df["casrcac1surgemp_c_01"].to_numpy(dtype=np.float64)
                l_pt = df["caslpackcotempmp_01"].to_numpy(dtype=np.float64)

                air = np.isin(ph, [5, 6, 7, 8])
                row_rec["r1_off"] = int((np.std(r1_rpm) < 1.0) or (air.any() and np.mean(r1_rpm[air] < 100.0) > 0.05))
                row_rec["r2_off"] = int((np.std(r2_rpm) < 1.0) or (air.any() and np.mean(r2_rpm[air] < 100.0) > 0.05))
                row_rec["l1_off"] = int((np.std(l1_rpm) < 1.0) or (air.any() and np.mean(l1_rpm[air] < 100.0) > 0.05))
                row_rec["l2_off"] = int((np.std(l2_rpm) < 1.0) or (air.any() and np.mean(l2_rpm[air] < 100.0) > 0.05))
                row_rec["r1_surge_mean"] = float(np.mean(r1_srg))
                row_rec["cruise_l2_temp_mean"] = float(np.mean(l2_temp[cruise_mask])) if cruise_mask.sum() >= 30 else np.nan
                row_rec["descent_l2_pres_mean"] = float(np.mean(l2_pres[ph == 8])) if (ph == 8).sum() >= 10 else np.nan
                row_rec["cruise_abs_l1_l2_temp"] = float(np.mean(np.abs(l1_temp - l2_temp)[cruise_mask])) if cruise_mask.sum() >= 30 else np.nan

                if cruise_mask.sum() >= 100:
                    mat_c = np.column_stack([l1_rpm[cruise_mask], l2_rpm[cruise_mask], l2_srg[cruise_mask], l2_temp[cruise_mask], l_pt[cruise_mask]])
                    b787_cruise_all[lbl_str].append(mat_c[::4])
                    act = (l1_rpm[cruise_mask] > 5000.0) & (l2_rpm[cruise_mask] > 5000.0)
                    if act.sum() >= 50:
                        b787_cruise_active_L[lbl_str].append(mat_c[act][::4])
                        # Within-flight Pearson correlations when both L1 & L2 active
                        sub_a = mat_c[act]
                        if np.std(sub_a[:, 0]) > 1e-3 and np.std(sub_a[:, 2]) > 1e-3 and np.std(sub_a[:, 1]) > 1e-3:
                            r_rpm = float(np.corrcoef(sub_a[:, 0], sub_a[:, 1])[0, 1])
                            r_srg = float(np.corrcoef(sub_a[:, 0], sub_a[:, 2])[0, 1])
                            b787_within_flight_r[lbl_str].append((r_rpm, r_srg))

                for sk, arr in {"L2_temp": l2_temp, "L2_pres": l2_pres, "abs_L1_L2_temp": np.abs(l1_temp - l2_temp), "R1_surge": r1_srg}.items():
                    loc_rec[f"{sk}__early"] = float(np.nanmean(arr[:e_end]))
                    loc_rec[f"{sk}__mid"] = float(np.nanmean(arr[m_lo:m_hi]))
                    loc_rec[f"{sk}__late"] = float(np.nanmean(arr[l_lo:]))
                    loc_rec[f"{sk}__cr_early"] = float(np.nanmean(arr[ce_idx])) if ce_idx.size else np.nan
                    loc_rec[f"{sk}__cr_mid"] = float(np.nanmean(arr[cm_idx])) if cm_idx.size else np.nan
                    loc_rec[f"{sk}__cr_late"] = float(np.nanmean(arr[cl_idx])) if cl_idx.size else np.nan

            fl_rows.append(row_rec)
            loc_rows.append(loc_rec)

        fdf = pd.DataFrame(fl_rows)
        ldf = pd.DataFrame(loc_rows)

        ts_stats["dt_median_ns_set"] = sorted(ts_stats["dt_median_ns_set"])
        timestamp_audit[sub] = ts_stats
        label_constancy_audit[sub] = lbl_const
        col0_audit[sub] = {
            "min_null_frac": float(np.min(col0_null_fracs)),
            "mean_null_frac": float(np.mean(col0_null_fracs)),
            "all_100pct_nan": bool(np.all(np.array(col0_null_fracs) == 1.0)),
        }

        # Summarize subset-specific verifications
        ver: dict[str, Any] = {"n_normal": int((fdf["y"] == 0).sum()), "n_fault": int((fdf["y"] == 1).sum())}
        n_mask = fdf["y"].to_numpy() == 0
        f_mask = fdf["y"].to_numpy() == 1

        if sub.startswith("320-"):
            ver["sym_precool_press"] = auroc_metrics(fdf.loc[f_mask, "sym_precool_press_abs_mean"].to_numpy(), fdf.loc[n_mask, "sym_precool_press_abs_mean"].to_numpy(), n_boot=1000)
            ver["sym_pack_ram_i_causal_ffill"] = auroc_metrics(fdf.loc[f_mask, "sym_pack_ram_i_abs_mean"].to_numpy(), fdf.loc[n_mask, "sym_pack_ram_i_abs_mean"].to_numpy(), n_boot=1000)
            ver["precool_temp2_std"] = auroc_metrics(fdf.loc[f_mask, "precool_temp2_std"].to_numpy(), fdf.loc[n_mask, "precool_temp2_std"].to_numpy())
            ver["n21_mean"] = auroc_metrics(fdf.loc[f_mask, "n21_mean"].to_numpy(), fdf.loc[n_mask, "n21_mean"].to_numpy())
            ver["std_windows_eligible_pct"] = {
                "normal": round(100.0 * float(fdf.loc[n_mask, "std_win_ok"].mean()), 1),
                "fault": round(100.0 * float(fdf.loc[f_mask, "std_win_ok"].mean()), 1),
            }
            ver["cruise_precool_press1_hf_ratio"] = {
                "normal": round(float(np.mean(a320_hf_p1["normal"])), 4) if a320_hf_p1["normal"] else None,
                "fault": round(float(np.mean(a320_hf_p1["fault_warning"])), 4) if a320_hf_p1["fault_warning"] else None,
            }
            ver["cruise_bmps1_acf30"] = {
                "normal": round(float(np.mean(a320_bmps1_acf30["normal"])), 4) if a320_bmps1_acf30["normal"] else None,
                "fault": round(float(np.mean(a320_bmps1_acf30["fault_warning"])), 4) if a320_bmps1_acf30["fault_warning"] else None,
            }
            # Normal chronological drift (early 50 vs late 50)
            nf_sorted = fdf.loc[n_mask].sort_values("ordinal")
            half = len(nf_sorted) // 2
            e_df, l_df = nf_sorted.iloc[:half], nf_sorted.iloc[-half:]
            ver["normal_drift_early50_vs_late50"] = {
                col: auroc_metrics(l_df[f"{col}_mean"].to_numpy(), e_df[f"{col}_mean"].to_numpy())
                for col in ("precool_temp1", "precool_temp2", "prv_eng1_r", "bmps1", "n21")
            }

        elif sub.startswith("321-"):
            ver["sym_precool_press"] = auroc_metrics(fdf.loc[f_mask, "sym_precool_press_abs_mean"].to_numpy(), fdf.loc[n_mask, "sym_precool_press_abs_mean"].to_numpy(), n_boot=1000)
            ver["sym_pack_ram_i_causal_ffill"] = auroc_metrics(fdf.loc[f_mask, "sym_pack_ram_i_abs_mean"].to_numpy(), fdf.loc[n_mask, "sym_pack_ram_i_abs_mean"].to_numpy(), n_boot=1000)
            ver["sym_pack_ram_i_RAW_NO_FFILL_BUG"] = auroc_metrics(np.array(a321_raw_sym_diffs_f), np.array(a321_raw_sym_diffs_n))
            # Raw vs ffill correlation between pack1 & pack2
            rn_raw = np.vstack(a321_raw_pack_pairs_n) if a321_raw_pack_pairs_n else np.empty((0, 2))
            rf_raw = np.vstack(a321_raw_pack_pairs_f) if a321_raw_pack_pairs_f else np.empty((0, 2))
            rn_ff = np.vstack(a321_ff_pack_pairs_n) if a321_ff_pack_pairs_n else np.empty((0, 2))
            rf_ff = np.vstack(a321_ff_pack_pairs_f) if a321_ff_pack_pairs_f else np.empty((0, 2))
            ver["pack1_pack2_corr_comparison"] = {
                "raw_no_ffill_n_rows": int(len(rn_raw)),
                "raw_no_ffill_f_rows": int(len(rf_raw)),
                "raw_r_normal": round(float(np.corrcoef(rn_raw[:, 0], rn_raw[:, 1])[0, 1]), 4) if len(rn_raw) > 10 else None,
                "raw_r_fault": round(float(np.corrcoef(rf_raw[:, 0], rf_raw[:, 1])[0, 1]), 4) if len(rf_raw) > 10 else None,
                "ffill_r_normal": round(float(np.corrcoef(rn_ff[:, 0], rn_ff[:, 1])[0, 1]), 4) if len(rn_ff) > 10 else None,
                "ffill_r_fault": round(float(np.corrcoef(rf_ff[:, 0], rf_ff[:, 1])[0, 1]), 4) if len(rf_ff) > 10 else None,
            }
            # Buggy slice vs contiguous cruise Welch PSD comparison
            psd_cmp = {}
            for s_spec in ("prv_eng1_r", "pack1_ram_i_dr", "bmps1", "precool_press1"):
                bn = np.mean(a321_psd_buggy["normal"].get(s_spec, [0.0]))
                bf = np.mean(a321_psd_buggy["fault_warning"].get(s_spec, [0.0]))
                fn = np.mean(a321_psd_fixed["normal"].get(s_spec, [0.0]))
                ff = np.mean(a321_psd_fixed["fault_warning"].get(s_spec, [0.0]))
                psd_cmp[s_spec] = {
                    "buggy_slice_hf_normal": round(float(bn), 5),
                    "buggy_slice_hf_fault": round(float(bf), 5),
                    "buggy_ratio": round(float(bf / max(1e-12, bn)), 3),
                    "contiguous_hf_normal": round(float(fn), 5),
                    "contiguous_hf_fault": round(float(ff), 5),
                    "contiguous_ratio": round(float(ff / max(1e-12, fn)), 3),
                }
            ver["cruise_psd_buggy_vs_contiguous"] = psd_cmp
            if sub == "321-DIFF":
                # Contemporaneous check (ordinal <= 4309)
                contemp = fdf[fdf["ordinal"] <= 4309]
                ver["contemp_ord_le_4309_sym_precool_press"] = auroc_metrics(
                    contemp.loc[contemp["y"] == 1, "sym_precool_press_abs_mean"].to_numpy(),
                    contemp.loc[contemp["y"] == 0, "sym_precool_press_abs_mean"].to_numpy(),
                )
                ver["contemp_counts"] = {"normal": int((contemp["y"] == 0).sum()), "fault": int((contemp["y"] == 1).sum())}

        elif sub == "777-PRSOV":
            ver["mean_dp_r"] = auroc_metrics(fdf.loc[f_mask, "mean_dp_r"].to_numpy(), fdf.loc[n_mask, "mean_dp_r"].to_numpy(), n_boot=1000)
            ver["mean_dp_r_clipped"] = auroc_metrics(fdf.loc[f_mask, "mean_dp_r_clipped"].to_numpy(), fdf.loc[n_mask, "mean_dp_r_clipped"].to_numpy())
            ver["climb5_mean_dp_r"] = auroc_metrics(fdf.loc[f_mask, "climb5_mean_dp_r"].to_numpy(), fdf.loc[n_mask, "climb5_mean_dp_r"].to_numpy())
            ver["cruise_mean_dp_r"] = auroc_metrics(fdf.loc[f_mask, "cruise_mean_dp_r"].to_numpy(), fdf.loc[n_mask, "cruise_mean_dp_r"].to_numpy())
            ver["cruise_sym_dp_abs_mean"] = auroc_metrics(fdf.loc[f_mask, "cruise_sym_dp_abs_mean"].to_numpy(), fdf.loc[n_mask, "cruise_sym_dp_abs_mean"].to_numpy())
            ver["cruise_sym_e6004_abs_mean"] = auroc_metrics(fdf.loc[f_mask, "cruise_sym_e6004_abs_mean"].to_numpy(), fdf.loc[n_mask, "cruise_sym_e6004_abs_mean"].to_numpy())
            ver["duration_rows"] = auroc_metrics(fdf.loc[f_mask, "rows"].to_numpy(dtype=np.float64), fdf.loc[n_mask, "rows"].to_numpy(dtype=np.float64))

            # Cruise correlation n21 <-> e60041500l and dp_l <-> dp_r
            cn_mat = np.vstack(b777_cruise_corr_samples["normal"])
            cf_mat = np.vstack(b777_cruise_corr_samples["fault_warning"])
            ver["cruise_correlations"] = {
                "n21_e6004l_normal": round(float(np.corrcoef(cn_mat[:, 0], cn_mat[:, 1])[0, 1]), 4),
                "n21_e6004l_fault": round(float(np.corrcoef(cf_mat[:, 0], cf_mat[:, 1])[0, 1]), 4),
                "dp_l_dp_r_clipped_normal": round(float(np.corrcoef(cn_mat[:, 2], cn_mat[:, 3])[0, 1]), 4),
                "dp_l_dp_r_clipped_fault": round(float(np.corrcoef(cf_mat[:, 2], cf_mat[:, 3])[0, 1]), 4),
            }

            # Balanced (50%) vs Natural-prevalence (12.5%) P@R10 for key features
            y_bal = fdf["y"].to_numpy()
            # To simulate exact 12.5% base rate (1:7), repeat normal flights 7x (deterministic prevalence reweighting)
            idx_n = np.flatnonzero(y_bal == 0)
            idx_f = np.flatnonzero(y_bal == 1)
            idx_nat = np.concatenate([np.tile(idx_n, 7), idx_f])
            y_nat = y_bal[idx_nat]
            p_r10_cmp = {}
            for col, sign in [("mean_dp_r", -1.0), ("cruise_mean_dp_r", -1.0), ("mean_dp_l", -1.0), ("cruise_sym_e6004_abs_mean", -1.0), ("rows", 1.0)]:
                sc = sign * np.nan_to_num(fdf[col].to_numpy(dtype=np.float64), nan=np.nanmedian(fdf[col]))
                p_r10_cmp[col] = {
                    "balanced_50pct_p_at_r10_fc": round(precision_at_recall(y_bal, sc, 0.10, "first_crossing"), 4),
                    "natural_12_5pct_p_at_r10_fc": round(precision_at_recall(y_nat, sc[idx_nat], 0.10, "first_crossing"), 4),
                }
            ver["p_at_r10_prevalence_audit"] = p_r10_cmp

        elif sub == "787-CAC":
            ver["offline_rates_pct"] = {
                "normal": {c: round(100.0 * float(fdf.loc[n_mask, f"{c}_off"].mean()), 2) for c in ("l1", "l2", "r1", "r2")},
                "fault_warning": {c: round(100.0 * float(fdf.loc[f_mask, f"{c}_off"].mean()), 2) for c in ("l1", "l2", "r1", "r2")},
            }
            # Quartile R1/R2 offline rates in normal
            nf_q = fdf.loc[n_mask].sort_values("ordinal")
            qs = np.array_split(np.arange(len(nf_q)), 4)
            ver["normal_quartile_r1_off_pct"] = {f"Q{qi}": round(100.0 * float(nf_q.iloc[ix]["r1_off"].mean()), 1) for qi, ix in enumerate(qs, 1)}
            ver["normal_quartile_r2_off_pct"] = {f"Q{qi}": round(100.0 * float(nf_q.iloc[ix]["r2_off"].mean()), 1) for qi, ix in enumerate(qs, 1)}
            ver["cruise_l2_temp"] = auroc_metrics(fdf.loc[f_mask, "cruise_l2_temp_mean"].to_numpy(), fdf.loc[n_mask, "cruise_l2_temp_mean"].to_numpy())
            ver["descent_l2_pres"] = auroc_metrics(fdf.loc[f_mask, "descent_l2_pres_mean"].to_numpy(), fdf.loc[n_mask, "descent_l2_pres_mean"].to_numpy())
            ver["r1_surge_mean"] = auroc_metrics(fdf.loc[f_mask, "r1_surge_mean"].to_numpy(), fdf.loc[n_mask, "r1_surge_mean"].to_numpy())

            # CRITICAL CHECK: Pooled All vs Active-CAC-Only vs Within-Flight Median Cruise Correlations
            all_n = np.vstack(b787_cruise_all["normal"])
            all_f = np.vstack(b787_cruise_all["fault_warning"])
            act_n = np.vstack(b787_cruise_active_L["normal"])
            act_f = np.vstack(b787_cruise_active_L["fault_warning"])
            wf_n = np.array(b787_within_flight_r["normal"])
            wf_f = np.array(b787_within_flight_r["fault_warning"])
            ver["cruise_corr_audit_offline_cac_artifact"] = {
                "pooled_all_L1_rpm_vs_L2_rpm": {"normal": round(float(np.corrcoef(all_n[:, 0], all_n[:, 1])[0, 1]), 4),
                                                "fault": round(float(np.corrcoef(all_f[:, 0], all_f[:, 1])[0, 1]), 4)},
                "pooled_all_L1_rpm_vs_L2_surge": {"normal": round(float(np.corrcoef(all_n[:, 0], all_n[:, 2])[0, 1]), 4),
                                                  "fault": round(float(np.corrcoef(all_f[:, 0], all_f[:, 2])[0, 1]), 4)},
                "pooled_all_L2_temp_vs_L_packT": {"normal": round(float(np.corrcoef(all_n[:, 3], all_n[:, 4])[0, 1]), 4),
                                                  "fault": round(float(np.corrcoef(all_f[:, 3], all_f[:, 4])[0, 1]), 4)},
                "pooled_ACTIVE_ONLY_L1_rpm_vs_L2_rpm": {"normal": round(float(np.corrcoef(act_n[:, 0], act_n[:, 1])[0, 1]), 4),
                                                        "fault": round(float(np.corrcoef(act_f[:, 0], act_f[:, 1])[0, 1]), 4)},
                "pooled_ACTIVE_ONLY_L1_rpm_vs_L2_surge": {"normal": round(float(np.corrcoef(act_n[:, 0], act_n[:, 2])[0, 1]), 4),
                                                          "fault": round(float(np.corrcoef(act_f[:, 0], act_f[:, 2])[0, 1]), 4)},
                "pooled_ACTIVE_ONLY_L2_temp_vs_L_packT": {"normal": round(float(np.corrcoef(act_n[:, 3], act_n[:, 4])[0, 1]), 4),
                                                          "fault": round(float(np.corrcoef(act_f[:, 3], act_f[:, 4])[0, 1]), 4)},
                "within_flight_median_ACTIVE_L1_rpm_vs_L2_rpm": {"normal": round(float(np.nanmedian(wf_n[:, 0])), 4),
                                                                 "fault": round(float(np.nanmedian(wf_f[:, 0])), 4)},
                "within_flight_median_ACTIVE_L1_rpm_vs_L2_surge": {"normal": round(float(np.nanmedian(wf_n[:, 1])), 4),
                                                                   "fault": round(float(np.nanmedian(wf_f[:, 1])), 4)},
            }

        subset_verifications[sub] = ver

        # Summarize temporal localization (Early/Mid/Late & Cruise Early/Mid/Late)
        loc_out = {}
        sig_names = sorted({c.rsplit("__", 1)[0] for c in ldf.columns if "__" in c})
        ly = ldf["y"].to_numpy()
        for sk in sig_names:
            loc_out[sk] = {}
            for seg in ("early", "mid", "late", "cr_early", "cr_mid", "cr_late"):
                col = f"{sk}__{seg}"
                if col in ldf.columns:
                    loc_out[sk][seg] = auroc_metrics(ldf.loc[ly == 1, col].to_numpy(), ldf.loc[ly == 0, col].to_numpy())
        temporal_localization[sub] = loc_out

        del pf_cache, fdf, ldf
        gc.collect()
        print(f"  [{sub}] audited in {time.time() - t_sub:.1f}s")

    # N=500+500 confirmation on 320-DIFF/HPV/PRV sym_precool_press (resolving N=25v25 fragility)
    a320_n1000_check: dict[str, Any] = {}
    for sub in ("320-DIFF", "320-HPV", "320-PRV"):
        n_samp = stratified_sample(flight_indices[sub], "normal", 500)
        f_samp = stratified_sample(flight_indices[sub], "fault_warning", 500)
        vals_n, vals_f = [], []
        for grp, out_list in ((n_samp, vals_n), (f_samp, vals_f)):
            by_f: dict[str, list[int]] = {}
            for rec in grp:
                by_f.setdefault(rec["path"], []).append(rec["rg_idx"])
            for pstr, rgs in by_f.items():
                pf = pq.ParquetFile(pstr)
                for rg in rgs:
                    tbl = pf.read_row_group(rg, columns=["precool_press1", "precool_press2"])
                    p1 = tbl["precool_press1"].to_numpy(zero_copy_only=False)
                    p2 = tbl["precool_press2"].to_numpy(zero_copy_only=False)
                    out_list.append(float(np.nanmean(np.abs(p1 - p2))))
        a320_n1000_check[sub] = {
            "n_normal": len(vals_n),
            "n_fault": len(vals_f),
            "norm_mean": round(float(np.mean(vals_n)), 4),
            "fault_mean": round(float(np.mean(vals_f)), 4),
            **auroc_metrics(np.array(vals_f), np.array(vals_n), n_boot=500),
        }

    return {
        "n_per_class_per_subset": n_per_class,
        "total_flights_sampled": 2 * n_per_class * len(ALL_SUBSETS),
        "elapsed_sec": round(time.time() - t0, 2),
        "timestamp_integrity": timestamp_audit,
        "label_constancy_within_flight": label_constancy_audit,
        "col0_nullness": col0_audit,
        "subset_verifications": subset_verifications,
        "a320_cohortA_n1000_sym_precool_press": a320_n1000_check,
        "temporal_localization": temporal_localization,
    }


# ---------------------------------------------------------------------------
# 3. DIAGNOSTIC AUDIT FIGURES
# ---------------------------------------------------------------------------
def make_audit_plots(shard_summary: dict[str, Any], large_audit: dict[str, Any]) -> list[str]:
    print("[3/4] Generating audit diagnostic plots...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
    saved = []

    # Fig 01: Original Small-N vs Re-Audit N=200 Symmetry & Key Signal Verification + 95% CI
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ver = large_audit["subset_verifications"]
    pairs = [
        ("320-DIFF\nsym_precool_press", 0.848, ver["320-DIFF"]["sym_precool_press"]),
        ("320-HPV\nsym_precool_press", 0.792, ver["320-HPV"]["sym_precool_press"]),
        ("320-PRV\nsym_precool_press", 0.853, ver["320-PRV"]["sym_precool_press"]),
        ("320-LOW\nsym_pack_ram_i", 0.779, ver["320-LOW"]["sym_pack_ram_i_causal_ffill"]),
        ("320-WEAV\nn21_mean", 0.720, ver["320-WEAV"]["n21_mean"]),
        ("321-DIFF\nsym_precool_press", np.nan, ver["321-DIFF"]["sym_precool_press"]),
        ("777-PRSOV\nmean_dp_r", 0.660, ver["777-PRSOV"]["mean_dp_r"]),
    ]
    labels = [p[0] for p in pairs]
    orig_vals = [p[1] for p in pairs]
    audit_vals = [p[2]["auroc_sym"] for p in pairs]
    lo_err = [p[2]["auroc_sym"] - p[2].get("auroc_ci95_lo", p[2]["auroc_sym"]) for p in pairs]
    hi_err = [p[2].get("auroc_ci95_hi", p[2]["auroc_sym"]) - p[2]["auroc_sym"] for p in pairs]

    x = np.arange(len(pairs))
    w = 0.36
    axes[0].bar(x - w / 2, orig_vals, w, label="Original EDA (N=25+25 for A320)", color="#a0aec0")
    axes[0].bar(x + w / 2, audit_vals, w, yerr=[lo_err, hi_err], capsize=4, label="Re-Audit (N=100+100, 95% CI)", color="#2b6cb0")
    axes[0].axhline(0.5, color="black", ls="--", lw=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.5, rotation=22, ha="right")
    axes[0].set_ylim(0.42, 1.0)
    axes[0].set_ylabel("Flight-Level AUROC")
    axes[0].set_title("A. Key Signal Re-Verification at N=200/Subset (with 95% CI)")
    axes[0].legend(fontsize=8)

    # Panel B: Bug Audits (A321 ffill bug & B787 offline-CAC correlation artifact)
    ax = axes[1]
    categories = [
        "321-DIFF pack1<->2\n(Buggy no-ffill N=100)",
        "321-DIFF pack1<->2\n(Fixed causal ffill)",
        "787-CAC L1_rpm<->L2_srg\n(Pooled All: N vs F)",
        "787-CAC L1_rpm<->L2_srg\n(Active-CAC Only: N vs F)",
        "787-CAC L1_rpm<->L2_rpm\n(Fault: Pooled All vs Active)",
    ]
    c_321 = ver["321-DIFF"]["pack1_pack2_corr_comparison"]
    c_787 = ver["787-CAC"]["cruise_corr_audit_offline_cac_artifact"]
    vals_n = [
        c_321["raw_r_normal"] or 0.0,
        c_321["ffill_r_normal"] or 0.0,
        c_787["pooled_all_L1_rpm_vs_L2_surge"]["normal"],
        c_787["pooled_ACTIVE_ONLY_L1_rpm_vs_L2_surge"]["normal"],
        c_787["pooled_all_L1_rpm_vs_L2_rpm"]["fault"],
    ]
    vals_f = [
        c_321["raw_r_fault"] or 0.0,
        c_321["ffill_r_fault"] or 0.0,
        c_787["pooled_all_L1_rpm_vs_L2_surge"]["fault"],
        c_787["pooled_ACTIVE_ONLY_L1_rpm_vs_L2_surge"]["fault"],
        c_787["pooled_ACTIVE_ONLY_L1_rpm_vs_L2_rpm"]["fault"],
    ]
    y2 = np.arange(len(categories))
    ax.barh(y2 - 0.18, vals_n, 0.35, label="Normal (or Fault Pooled All)", color="#3182ce")
    ax.barh(y2 + 0.18, vals_f, 0.35, label="Fault (or Fault Active-CAC)", color="#e53e3e")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y2)
    ax.set_yticklabels(categories, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Pearson r")
    ax.set_title("B. EDA Code Bug & Mixture-Artifact Discrepancies")
    ax.legend(fontsize=8)

    fig.tight_layout()
    p1 = OUT_DIR / "audit_fig01_signal_reverification_and_bugs.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # Fig 02: Temporal Localization Check (Early vs Mid vs Late Cruise Divergence in Fault Flights)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    loc = large_audit["temporal_localization"]
    loc_specs = [
        ("320-DIFF", "sym_precool_press"),
        ("320-HPV", "sym_precool_press"),
        ("320-PRV", "sym_precool_press"),
        ("320-WEAV", "precool_temp2"),
        ("320-LOW", "pack1_ram_i_dr"),
        ("321-DIFF", "sym_precool_press"),
        ("321-WEAV", "precool_temp2"),
        ("777-PRSOV", "dp_r"),
        ("787-CAC", "L2_temp"),
    ]
    y_l = np.arange(len(loc_specs))
    for ax_i, (prefix, title) in enumerate([
        ("", "A. Full-Flight Segments: Early (0-20%) vs Mid (30-70%) vs Late (80-100%)"),
        ("cr_", "B. Cruise-Only (Phase 6) Segments: Early vs Mid vs Late"),
    ]):
        ax = axes[ax_i]
        e_d = [abs(loc[s][sig][f"{prefix}early"]["cohens_d"]) for s, sig in loc_specs]
        m_d = [abs(loc[s][sig][f"{prefix}mid"]["cohens_d"]) for s, sig in loc_specs]
        l_d = [abs(loc[s][sig][f"{prefix}late"]["cohens_d"]) for s, sig in loc_specs]
        ax.barh(y_l - 0.25, e_d, 0.25, label="Early (0-20%)", color="#3182ce")
        ax.barh(y_l, m_d, 0.25, label="Mid (30-70%)", color="#38a169")
        ax.barh(y_l + 0.25, l_d, 0.25, label="Late (80-100%)", color="#dd6b20")
        ax.set_yticks(y_l)
        ax.set_yticklabels([f"{s}: {sig}" for s, sig in loc_specs], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("|Cohen's d| (Fault vs Normal)")
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.suptitle("Label Semantics Audit: Are Fault Signatures Present Whole-Flight or Onset Mid-Flight?", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p2 = OUT_DIR / "audit_fig02_within_flight_temporal_localization.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Re-Audit of all 4 Pneuma EDAs")
    parser.add_argument("--n-per-class", type=int, default=100, help="Flights per class per subset (100N+100F * 9 = 1,800)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shard_summary, flight_indices = audit_all_108_shards()
    large_audit = run_large_scale_audit(flight_indices, n_per_class=args.n_per_class)
    plots = make_audit_plots(shard_summary, large_audit)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "shard_integrity_108": shard_summary,
        "large_scale_verification": large_audit,
        "plots": plots,
    }
    json_path = OUT_DIR / "eda_audit.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[4/4] Saved {json_path} and {len(plots)} figures.")


if __name__ == "__main__":
    main()
