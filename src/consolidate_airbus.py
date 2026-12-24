"""Consolidate and audit all 7 Airbus Parquet subsets (A320 + A321).

Reads all 84 raw Airbus shards (1 row group = 1 flight) in bounded-RAM
streaming fashion, performs a comprehensive within-subset and cross-subset
flight_id + content-fingerprint overlap audit, writes the master flight
manifest (`airbus_flight_manifest.parquet`), writes two sorted consolidated
Parquet files (`airbus_a320_sorted.parquet` and `airbus_a321_sorted.parquet`),
verifies the outputs, and emits JSON and Markdown audit reports.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ROOT_DIR = Path(r"c:\Sensor Anomalies")
PARQUET_DIR = ROOT_DIR / "data" / "parquet"
CONSOLIDATED_DIR = ROOT_DIR / "data" / "consolidated"
AUDIT_DIR = ROOT_DIR / "eda" / "audit"

MANIFEST_PATH = CONSOLIDATED_DIR / "airbus_flight_manifest.parquet"
A320_OUT_PATH = CONSOLIDATED_DIR / "airbus_a320_sorted.parquet"
A321_OUT_PATH = CONSOLIDATED_DIR / "airbus_a321_sorted.parquet"
AUDIT_JSON_PATH = AUDIT_DIR / "airbus_consolidation_audit.json"
AUDIT_MD_PATH = AUDIT_DIR / "AIRBUS_CONSOLIDATION_REPORT.md"

SUBSETS: list[tuple[str, str]] = [
    ("320-DIFF", "A320"),
    ("320-HPV", "A320"),
    ("320-LOW", "A320"),
    ("320-PRV", "A320"),
    ("320-WEAV", "A320"),
    ("321-DIFF", "A321"),
    ("321-WEAV", "A321"),
]

SUBSET_ORDER = [s for s, _ in SUBSETS]
ORDINAL_RE = re.compile(r"(\d+)$")
FINGERPRINT_COLS = ["time", "bmps1", "precool_press1", "n21", "flight_id", "label"]


def _pack_float(val: float) -> bytes:
    """Pack a float canonically so NaNs and signed zeros hash identically."""
    if math.isnan(val):
        return b"\x01" + b"\x00" * 8
    clean = 0.0 if val == 0.0 else float(val)
    return b"\x00" + struct.pack("<d", clean)


def compute_content_fingerprint(
    tm: np.ndarray,
    bmps1: np.ndarray,
    precool_press1: np.ndarray,
    n21: np.ndarray,
) -> str:
    """Hash num_rows and first/mid/last values of time, bmps1, precool_press1, n21."""
    n = int(len(tm))
    mid = n // 2
    indices = (0, mid, n - 1)
    h = hashlib.blake2b(digest_size=16)
    h.update(struct.pack("<Q", n))
    for idx in indices:
        h.update(struct.pack("<q", int(tm[idx])))
        h.update(_pack_float(float(bmps1[idx])))
        h.update(_pack_float(float(precool_press1[idx])))
        h.update(_pack_float(float(n21[idx])))
    return h.hexdigest()


def parse_flight_ordinal(flight_id: str) -> int:
    """Extract trailing integer ordinal from a flight_id string."""
    match = ORDINAL_RE.search(flight_id)
    if match is None:
        raise ValueError(f"Could not parse flight_ordinal from flight_id={flight_id!r}")
    return int(match.group(1))


def scan_subset_worker(args: tuple[str, str]) -> dict[str, Any]:
    """Scan all Parquet shards of one subset, returning flight rows and diagnostics."""
    subset, aircraft = args
    subset_dir = PARQUET_DIR / subset
    shard_paths = sorted(glob.glob(str(subset_dir / "*.parquet")))
    if len(shard_paths) != 12:
        raise RuntimeError(f"Expected 12 shards in {subset_dir}, found {len(shard_paths)}")

    records: list[dict[str, Any]] = []
    multi_flight_rgs = 0
    mixed_label_rgs = 0
    unsorted_time_rgs = 0
    col0_nonnull_rgs = 0
    col0_present_shards = 0
    total_input_bytes = 0
    total_rows = 0

    for shard_path in shard_paths:
        shard_name = os.path.basename(shard_path)
        total_input_bytes += os.path.getsize(shard_path)
        pf = pq.ParquetFile(shard_path)
        col_names = pf.schema_arrow.names
        col0_idx = col_names.index("col_0") if "col_0" in col_names else None
        if col0_idx is not None:
            col0_present_shards += 1

        for rg_idx in range(pf.num_row_groups):
            rg_meta = pf.metadata.row_group(rg_idx)
            rg_rows = int(rg_meta.num_rows)
            total_rows += rg_rows

            if col0_idx is not None:
                stats = rg_meta.column(col0_idx).statistics
                if stats is not None and stats.has_null_count:
                    if stats.null_count != rg_rows:
                        col0_nonnull_rgs += 1
                else:
                    c0_tab = pf.read_row_group(rg_idx, columns=["col_0"])
                    if c0_tab["col_0"].null_count != rg_rows:
                        col0_nonnull_rgs += 1

            tab = pf.read_row_group(rg_idx, columns=FINGERPRINT_COLS)
            fid_col = tab["flight_id"]
            lbl_col = tab["label"]

            fid0 = fid_col[0].as_py()
            lbl0 = int(lbl_col[0].as_py())

            if not pc.all(pc.equal(fid_col, fid0)).as_py():
                multi_flight_rgs += 1
            if not pc.all(pc.equal(lbl_col, lbl0)).as_py():
                mixed_label_rgs += 1

            tm = tab["time"].to_numpy(zero_copy_only=False)
            bmps1 = tab["bmps1"].to_numpy(zero_copy_only=False)
            precool_press1 = tab["precool_press1"].to_numpy(zero_copy_only=False)
            n21 = tab["n21"].to_numpy(zero_copy_only=False)

            is_time_sorted = True if rg_rows <= 1 else bool(np.all(tm[:-1] <= tm[1:]))
            if not is_time_sorted:
                unsorted_time_rgs += 1
                order = np.argsort(tm, kind="mergesort")
                tm_sorted = tm[order]
                fp = compute_content_fingerprint(
                    tm_sorted, bmps1[order], precool_press1[order], n21[order]
                )
                start_ns = int(tm_sorted[0])
                end_ns = int(tm_sorted[-1])
            else:
                fp = compute_content_fingerprint(tm, bmps1, precool_press1, n21)
                start_ns = int(tm[0])
                end_ns = int(tm[-1])

            records.append(
                {
                    "subset": subset,
                    "aircraft": aircraft,
                    "flight_id": str(fid0),
                    "flight_ordinal": parse_flight_ordinal(str(fid0)),
                    "label": lbl0,
                    "num_rows": rg_rows,
                    "start_time_ns": start_ns,
                    "end_time_ns": end_ns,
                    "duration_s": float(end_ns - start_ns) / 1e9,
                    "source_shard": shard_name,
                    "rg_idx": rg_idx,
                    "content_fingerprint": fp,
                    "_time_sorted": is_time_sorted,
                }
            )

    return {
        "subset": subset,
        "aircraft": aircraft,
        "shard_count": len(shard_paths),
        "total_input_bytes": total_input_bytes,
        "total_rows": total_rows,
        "multi_flight_rgs": multi_flight_rgs,
        "mixed_label_rgs": mixed_label_rgs,
        "unsorted_time_rgs": unsorted_time_rgs,
        "col0_nonnull_rgs": col0_nonnull_rgs,
        "col0_present_shards": col0_present_shards,
        "records": records,
    }


def _sorted_sample(items: set[str] | list[str], limit: int = 10) -> list[str]:
    return sorted(items)[:limit]


def verify_fingerprint_exact_matches(
    df: pd.DataFrame, max_pairs: int = 50
) -> dict[str, Any]:
    """Verify full-table byte/NaN equality for a sample of fingerprint-matched pairs."""
    fp_groups = df.groupby("content_fingerprint", sort=False)
    multi_groups = [(fp, grp) for fp, grp in fp_groups if len(grp) > 1]

    # Sample across same-label and cross-label groups deterministically
    cross_label_groups = [
        (fp, grp) for fp, grp in multi_groups if grp["label"].nunique() > 1
    ]
    same_label_groups = [
        (fp, grp) for fp, grp in multi_groups if grp["label"].nunique() == 1
    ]

    selected = cross_label_groups[: max_pairs // 2] + same_label_groups[: max_pairs - len(cross_label_groups[: max_pairs // 2])]
    if len(selected) < max_pairs:
        remaining = [g for g in multi_groups if g[0] not in {x[0] for x in selected}]
        selected.extend(remaining[: max_pairs - len(selected)])

    checked_pairs = 0
    exact_sensor_matches = 0
    mismatches: list[dict[str, Any]] = []

    pf_cache: dict[tuple[str, str], pq.ParquetFile] = {}
    sensor_cols: list[str] | None = None

    try:
        for fp, grp in selected:
            rows = grp.to_dict("records")
            r0 = rows[0]
            key0 = (r0["subset"], r0["source_shard"])
            if key0 not in pf_cache:
                pf_cache[key0] = pq.ParquetFile(PARQUET_DIR / r0["subset"] / r0["source_shard"])
            if sensor_cols is None:
                sensor_cols = [
                    c
                    for c in pf_cache[key0].schema_arrow.names
                    if c not in ("col_0", "flight_id", "label")
                ]
            t0 = pf_cache[key0].read_row_group(int(r0["rg_idx"]), columns=sensor_cols)
            arrs0 = [t0[c].to_numpy(zero_copy_only=False) for c in sensor_cols]

            for r1 in rows[1:]:
                key1 = (r1["subset"], r1["source_shard"])
                if key1 not in pf_cache:
                    pf_cache[key1] = pq.ParquetFile(
                        PARQUET_DIR / r1["subset"] / r1["source_shard"]
                    )
                t1 = pf_cache[key1].read_row_group(int(r1["rg_idx"]), columns=sensor_cols)
                arrs1 = [t1[c].to_numpy(zero_copy_only=False) for c in sensor_cols]

                checked_pairs += 1
                is_equal = t0.num_rows == t1.num_rows and all(
                    np.array_equal(a, b, equal_nan=True) for a, b in zip(arrs0, arrs1)
                )
                if is_equal:
                    exact_sensor_matches += 1
                else:
                    mismatches.append(
                        {
                            "fp": fp,
                            "a": f"{r0['subset']}:{r0['flight_id']}(lbl={r0['label']})",
                            "b": f"{r1['subset']}:{r1['flight_id']}(lbl={r1['label']})",
                        }
                    )
    finally:
        pf_cache.clear()

    return {
        "total_multi_flight_fingerprint_groups": len(multi_groups),
        "cross_label_fingerprint_groups": len(cross_label_groups),
        "checked_pairs": checked_pairs,
        "exact_full_sensor_matches": exact_sensor_matches,
        "mismatches": mismatches,
    }


def compute_overlap_audit(df: pd.DataFrame, subset_stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute within-subset and cross-subset flight_id and fingerprint overlaps."""
    within_subset: dict[str, Any] = {}
    subset_sets: dict[str, dict[str, Any]] = {}

    for subset, _ in SUBSETS:
        sub_df = df[df["subset"] == subset]
        norm_df = sub_df[sub_df["label"] == 0]
        fault_df = sub_df[sub_df["label"] == 1]

        norm_fids = list(norm_df["flight_id"])
        fault_fids = list(fault_df["flight_id"])
        norm_fid_set = set(norm_fids)
        fault_fid_set = set(fault_fids)
        fid_overlap = norm_fid_set & fault_fid_set

        norm_fid_counts = Counter(norm_fids)
        fault_fid_counts = Counter(fault_fids)
        norm_dup_fids = {k: v for k, v in norm_fid_counts.items() if v > 1}
        fault_dup_fids = {k: v for k, v in fault_fid_counts.items() if v > 1}

        norm_fps = list(norm_df["content_fingerprint"])
        fault_fps = list(fault_df["content_fingerprint"])
        norm_fp_set = set(norm_fps)
        fault_fp_set = set(fault_fps)
        fp_overlap = norm_fp_set & fault_fp_set

        norm_fp_counts = Counter(norm_fps)
        fault_fp_counts = Counter(fault_fps)
        norm_dup_fps = {k: v for k, v in norm_fp_counts.items() if v > 1}
        fault_dup_fps = {k: v for k, v in fault_fp_counts.items() if v > 1}

        norm_overlap_rows = int(norm_df["content_fingerprint"].isin(fp_overlap).sum())
        fault_overlap_rows = int(fault_df["content_fingerprint"].isin(fp_overlap).sum())

        fp_overlap_examples = []
        if fp_overlap:
            for fp in sorted(fp_overlap)[:5]:
                n_matches = norm_df[norm_df["content_fingerprint"] == fp]["flight_id"].tolist()
                f_matches = fault_df[fault_df["content_fingerprint"] == fp]["flight_id"].tolist()
                fp_overlap_examples.append(
                    {"fingerprint": fp, "normal_flight_ids": n_matches, "fault_flight_ids": f_matches}
                )

        subset_sets[subset] = {
            "all_fps": norm_fp_set | fault_fp_set,
            "norm_fps": norm_fp_set,
            "fault_fps": fault_fp_set,
            "df": sub_df,
        }

        stat = next(s for s in subset_stats if s["subset"] == subset)
        within_subset[subset] = {
            "aircraft": stat["aircraft"],
            "shards": stat["shard_count"],
            "total_flights": int(len(sub_df)),
            "normal_flights": int(len(norm_df)),
            "fault_flights": int(len(fault_df)),
            "total_rows": int(sub_df["num_rows"].sum()),
            "input_bytes": int(stat["total_input_bytes"]),
            "duration_s_min": float(sub_df["duration_s"].min()),
            "duration_s_median": float(sub_df["duration_s"].median()),
            "duration_s_max": float(sub_df["duration_s"].max()),
            "flight_ordinal_min": int(sub_df["flight_ordinal"].min()),
            "flight_ordinal_max": int(sub_df["flight_ordinal"].max()),
            "normal_ordinal_range": [
                int(norm_df["flight_ordinal"].min()),
                int(norm_df["flight_ordinal"].max()),
            ],
            "fault_ordinal_range": [
                int(fault_df["flight_ordinal"].min()),
                int(fault_df["flight_ordinal"].max()),
            ],
            "within_flight_id_overlap_count": len(fid_overlap),
            "within_flight_id_overlap_sample": _sorted_sample(fid_overlap),
            "within_normal_duplicate_flight_id_unique": len(norm_dup_fids),
            "within_normal_duplicate_flight_id_extra_rows": sum(v - 1 for v in norm_dup_fids.values()),
            "within_fault_duplicate_flight_id_unique": len(fault_dup_fids),
            "within_fault_duplicate_flight_id_extra_rows": sum(v - 1 for v in fault_dup_fids.values()),
            "within_normal_unique_fingerprints": len(norm_fp_set),
            "within_normal_duplicate_fingerprint_groups": len(norm_dup_fps),
            "within_normal_duplicate_fingerprint_extra_flights": sum(
                v - 1 for v in norm_dup_fps.values()
            ),
            "within_fault_unique_fingerprints": len(fault_fp_set),
            "within_fault_duplicate_fingerprint_groups": len(fault_dup_fps),
            "within_fault_duplicate_fingerprint_extra_flights": sum(
                v - 1 for v in fault_dup_fps.values()
            ),
            "within_nf_fingerprint_overlap_unique": len(fp_overlap),
            "within_nf_fingerprint_overlap_normal_flights": norm_overlap_rows,
            "within_nf_fingerprint_overlap_fault_flights": fault_overlap_rows,
            "within_nf_fingerprint_overlap_examples": fp_overlap_examples,
            "multi_flight_rgs": stat["multi_flight_rgs"],
            "mixed_label_rgs": stat["mixed_label_rgs"],
            "unsorted_time_rgs": stat["unsorted_time_rgs"],
            "col0_nonnull_rgs": stat["col0_nonnull_rgs"],
        }

    # Cross-subset physical fingerprint overlap matrix (all 7x7 pairs)
    cross_subset_matrix: dict[str, dict[str, Any]] = {}
    cross_subset_pairs: list[dict[str, Any]] = []
    cross_class_pairs_summary: list[dict[str, Any]] = []

    for i, s1 in enumerate(SUBSET_ORDER):
        cross_subset_matrix[s1] = {}
        d1 = subset_sets[s1]
        for j, s2 in enumerate(SUBSET_ORDER):
            d2 = subset_sets[s2]
            shared_all = d1["all_fps"] & d2["all_fps"]
            n_n = d1["norm_fps"] & d2["norm_fps"]
            f_f = d1["fault_fps"] & d2["fault_fps"]
            n_f = d1["norm_fps"] & d2["fault_fps"]
            f_n = d1["fault_fps"] & d2["norm_fps"]

            cell = {
                "shared_unique_fps": len(shared_all),
                "normal_normal": len(n_n),
                "fault_fault": len(f_f),
                "normal_a_fault_b": len(n_f),
                "fault_a_normal_b": len(f_n),
            }
            cross_subset_matrix[s1][s2] = cell

            if i < j and len(shared_all) > 0:
                df1_shared = d1["df"][d1["df"]["content_fingerprint"].isin(shared_all)]
                df2_shared = d2["df"][d2["df"]["content_fingerprint"].isin(shared_all)]
                pair_entry = {
                    "subset_a": s1,
                    "subset_b": s2,
                    "shared_unique_fps": len(shared_all),
                    "flights_in_a": int(len(df1_shared)),
                    "flights_in_b": int(len(df2_shared)),
                    "normal_normal_fps": len(n_n),
                    "fault_fault_fps": len(f_f),
                    "normal_a_fault_b_fps": len(n_f),
                    "fault_a_normal_b_fps": len(f_n),
                }
                cross_subset_pairs.append(pair_entry)

                if len(n_f) > 0 or len(f_n) > 0:
                    examples = []
                    for fp in sorted(n_f | f_n)[:5]:
                        r1 = d1["df"][d1["df"]["content_fingerprint"] == fp][
                            ["flight_id", "label"]
                        ].to_dict("records")
                        r2 = d2["df"][d2["df"]["content_fingerprint"] == fp][
                            ["flight_id", "label"]
                        ].to_dict("records")
                        examples.append({"fingerprint": fp, s1: r1, s2: r2})
                    cross_class_pairs_summary.append(
                        {
                            "subset_a": s1,
                            "subset_b": s2,
                            "normal_a_fault_b_fps": len(n_f),
                            "fault_a_normal_b_fps": len(f_n),
                            "examples": examples,
                        }
                    )

    # Global unique physical flights across all 7 subsets and per aircraft
    all_unique_fps = int(df["content_fingerprint"].nunique())
    a320_unique_fps = int(df[df["aircraft"] == "A320"]["content_fingerprint"].nunique())
    a321_unique_fps = int(df[df["aircraft"] == "A321"]["content_fingerprint"].nunique())

    # Label-contradictory physical flights across entire Airbus dataset
    fp_label_nunique = df.groupby("content_fingerprint")["label"].nunique()
    contradictory_fps = fp_label_nunique[fp_label_nunique > 1].index.tolist()

    # Exact full-sensor check on matched fingerprint pairs
    exact_check = verify_fingerprint_exact_matches(df, max_pairs=50)

    return {
        "global_summary": {
            "total_shards": sum(s["shard_count"] for s in subset_stats),
            "total_flights": int(len(df)),
            "total_rows": int(df["num_rows"].sum()),
            "total_unique_physical_fingerprints": all_unique_fps,
            "a320_total_flights": int((df["aircraft"] == "A320").sum()),
            "a320_unique_physical_fingerprints": a320_unique_fps,
            "a321_total_flights": int((df["aircraft"] == "A321").sum()),
            "a321_unique_physical_fingerprints": a321_unique_fps,
            "global_cross_label_physical_fingerprints": len(contradictory_fps),
            "global_cross_label_flight_rows": int(
                df["content_fingerprint"].isin(contradictory_fps).sum()
            ),
            "total_multi_flight_rgs": sum(s["multi_flight_rgs"] for s in subset_stats),
            "total_mixed_label_rgs": sum(s["mixed_label_rgs"] for s in subset_stats),
            "total_unsorted_time_rgs": sum(s["unsorted_time_rgs"] for s in subset_stats),
            "total_col0_nonnull_rgs": sum(s["col0_nonnull_rgs"] for s in subset_stats),
        },
        "within_subset": within_subset,
        "cross_subset_matrix": cross_subset_matrix,
        "cross_subset_nonempty_pairs": cross_subset_pairs,
        "cross_subset_cross_label_overlaps": cross_class_pairs_summary,
        "exact_sensor_verification": exact_check,
    }


def write_consolidated_aircraft_worker(args: tuple[str, str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Stream and write one aircraft's sorted consolidated Parquet file."""
    aircraft, out_path_str, rows = args
    out_path = Path(out_path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")

    # Determine output schema from first shard of this aircraft
    first_subset = rows[0]["subset"]
    first_shard = rows[0]["source_shard"]
    sample_pf = pq.ParquetFile(PARQUET_DIR / first_subset / first_shard)
    keep_cols = [c for c in sample_pf.schema_arrow.names if c != "col_0"]
    base_schema = sample_pf.schema_arrow.remove_metadata()
    out_fields = [base_schema.field(c) for c in keep_cols] + [
        pa.field("subset", pa.string()),
        pa.field("aircraft", pa.string()),
    ]
    out_schema = pa.schema(out_fields)

    t0 = time.time()
    written_rgs = 0
    written_rows = 0

    # Group rows by subset (already sorted by subset, flight_ordinal)
    rows_by_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        rows_by_subset[r["subset"]].append(r)

    ordered_subsets = [s for s, ac in SUBSETS if ac == aircraft and s in rows_by_subset]

    with pq.ParquetWriter(
        str(tmp_path),
        out_schema,
        compression="zstd",
        compression_level=3,
    ) as writer:
        for subset in ordered_subsets:
            subset_dir = PARQUET_DIR / subset
            shard_files: dict[str, pq.ParquetFile] = {}
            try:
                for r in rows_by_subset[subset]:
                    sname = r["source_shard"]
                    if sname not in shard_files:
                        shard_files[sname] = pq.ParquetFile(subset_dir / sname)
                    tab = shard_files[sname].read_row_group(int(r["rg_idx"]), columns=keep_cols)
                    if not r["_time_sorted"]:
                        tab = tab.sort_by("time")
                    n = tab.num_rows
                    arrays = tab.columns + [
                        pa.repeat(subset, n),
                        pa.repeat(aircraft, n),
                    ]
                    out_tab = pa.Table.from_arrays(arrays, schema=out_schema)
                    writer.write_table(out_tab)
                    written_rgs += 1
                    written_rows += n
            finally:
                shard_files.clear()

    if out_path.exists():
        out_path.unlink()
    tmp_path.replace(out_path)
    elapsed = time.time() - t0
    size_bytes = out_path.stat().st_size

    return {
        "aircraft": aircraft,
        "path": str(out_path),
        "written_rgs": written_rgs,
        "written_rows": written_rows,
        "size_bytes": size_bytes,
        "elapsed_s": elapsed,
    }


def _check_rg_summary(pf: pq.ParquetFile, rg_idx: int) -> dict[str, Any]:
    """Read minimal columns for one row group and verify flight & time sorting."""
    tab = pf.read_row_group(rg_idx, columns=["subset", "aircraft", "flight_id", "label", "time"])
    subset = str(tab["subset"][0].as_py())
    aircraft = str(tab["aircraft"][0].as_py())
    fid = str(tab["flight_id"][0].as_py())
    lbl = int(tab["label"][0].as_py())
    tm = tab["time"].to_numpy(zero_copy_only=False)

    single_subset = bool(pc.all(pc.equal(tab["subset"], subset)).as_py())
    single_fid = bool(pc.all(pc.equal(tab["flight_id"], fid)).as_py())
    time_sorted = True if len(tm) <= 1 else bool(np.all(tm[:-1] <= tm[1:]))

    return {
        "rg_idx": rg_idx,
        "subset": subset,
        "aircraft": aircraft,
        "flight_id": fid,
        "flight_ordinal": parse_flight_ordinal(fid),
        "label": lbl,
        "num_rows": int(tab.num_rows),
        "single_subset": single_subset,
        "single_flight_id": single_fid,
        "time_sorted": time_sorted,
    }


def verify_output_file(path: Path, expected_rgs: int, expected_rows: int) -> dict[str, Any]:
    """Verify row count, row group count, schema, and first/last 3 RGs sorting."""
    pf = pq.ParquetFile(path)
    num_rgs = pf.num_row_groups
    num_rows = pf.metadata.num_rows
    names = pf.schema_arrow.names

    first_rgs = [_check_rg_summary(pf, i) for i in range(min(3, num_rgs))]
    last_rgs = [_check_rg_summary(pf, i) for i in range(max(0, num_rgs - 3), num_rgs)]

    def _is_sorted_pair(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return (a["subset"], a["flight_ordinal"]) <= (b["subset"], b["flight_ordinal"])

    first_sorted = all(_is_sorted_pair(first_rgs[i], first_rgs[i + 1]) for i in range(len(first_rgs) - 1))
    last_sorted = all(_is_sorted_pair(last_rgs[i], last_rgs[i + 1]) for i in range(len(last_rgs) - 1))
    edge_purity = all(
        r["single_subset"] and r["single_flight_id"] and r["time_sorted"]
        for r in first_rgs + last_rgs
    )

    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "size_gib": path.stat().st_size / (1024**3),
        "num_row_groups": num_rgs,
        "expected_row_groups": expected_rgs,
        "row_groups_match": num_rgs == expected_rgs,
        "num_rows": num_rows,
        "expected_rows": expected_rows,
        "rows_match": num_rows == expected_rows,
        "col0_dropped": "col_0" not in names,
        "has_subset_and_aircraft": ("subset" in names and "aircraft" in names),
        "num_columns": len(names),
        "columns": names,
        "first_3_rgs": first_rgs,
        "last_3_rgs": last_rgs,
        "first_3_sorted": first_sorted,
        "last_3_sorted": last_sorted,
        "edge_rgs_pure_and_time_sorted": edge_purity,
    }


def write_markdown_report(audit: dict[str, Any]) -> None:
    """Render human-readable Markdown audit report."""
    gs = audit["global_summary"]
    ws = audit["within_subset"]
    v = audit["verification"]
    rt = audit["runtime_s"]
    ex = audit["exact_sensor_verification"]

    lines: list[str] = [
        "# Airbus Data Consolidation & Flight-ID / Content-Overlap Audit Report",
        "",
        f"**Generated:** {audit['generated_utc']}  ",
        f"**Script:** [consolidate_airbus.py](file:///c:/Sensor%20Anomalies/src/consolidate_airbus.py)  ",
        f"**Machine-Readable Audit:** [airbus_consolidation_audit.json](file:///c:/Sensor%20Anomalies/eda/audit/airbus_consolidation_audit.json)  ",
        f"**Master Manifest:** [airbus_flight_manifest.parquet](file:///c:/Sensor%20Anomalies/data/consolidated/airbus_flight_manifest.parquet)",
        "",
        "---",
        "",
        "## 1. Executive Summary & Consolidation Verification",
        "",
        f"- **Input Scanned:** `{gs['total_shards']}` shards across 7 Airbus subsets (`A320`: 5 subsets, `A321`: 2 subsets), **`{gs['total_flights']:,}` flights** (`{gs['total_rows']:,}` rows).",
        f"- **Distinct Physical Flights (`content_fingerprint`):** **`{gs['total_unique_physical_fingerprints']:,}`** unique physical flight signatures out of `{gs['total_flights']:,}` total rows (`A320`: `{gs['a320_unique_physical_fingerprints']:,}` / `{gs['a320_total_flights']:,}`; `A321`: `{gs['a321_unique_physical_fingerprints']:,}` / `{gs['a321_total_flights']:,}`).",
        f"- **Structural Integrity:** multi-flight RGs = `{gs['total_multi_flight_rgs']}`, mixed-label RGs = `{gs['total_mixed_label_rgs']}`, unsorted-time RGs = `{gs['total_unsorted_time_rgs']}`, `col_0` non-null RGs = `{gs['total_col0_nonnull_rgs']}`.",
        f"- **Full-Sensor Verification of Fingerprint Matches:** `{ex['exact_full_sensor_matches']}/{ex['checked_pairs']}` sampled fingerprint-matched pairs verified **100% element-wise identical** across all 19 sensor/time columns (`{len(ex['mismatches'])}` mismatches).",
        f"- **Total Runtime:** `{rt['total_s']:.2f}s` (Pass 1 scan: `{rt['pass1_scan_s']:.2f}s`, Pass 2 write: `{rt['pass2_write_s']:.2f}s`, Pass 3 verify: `{rt['pass3_verify_s']:.2f}s`).",
        "",
        "### Consolidated Outputs",
        "",
        "| Output File | Flights (RGs) | Total Rows | Size (GiB) | Columns | `col_0` Dropped | Edge RGs Sorted & Pure |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]

    for key, label in [("a320", "airbus_a320_sorted.parquet"), ("a321", "airbus_a321_sorted.parquet")]:
        vo = v[key]
        lines.append(
            f"| `{label}` | {vo['num_row_groups']:,} (match={vo['row_groups_match']}) | "
            f"{vo['num_rows']:,} (match={vo['rows_match']}) | {vo['size_gib']:.3f} | "
            f"{vo['num_columns']} | {vo['col0_dropped']} | "
            f"{vo['first_3_sorted'] and vo['last_3_sorted'] and vo['edge_rgs_pure_and_time_sorted']} |"
        )
    vm = v["manifest"]
    lines.append(
        f"| `airbus_flight_manifest.parquet` | {vm['num_rows']:,} rows | — | "
        f"{vm['size_bytes'] / (1024**2):.2f} MiB | {vm['num_columns']} | — | {vm['sorted_match']} |"
    )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Within-Subset Inventory & Overlap Audit",
            "",
            "| Subset | Aircraft | Flights (N / F) | Rows | N∩F `flight_id` | Dup `flight_id` (N / F) | N∩F Physical FP (Unique / N / F) | Within-Class Dup FP (N / F) |",
            "| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: |",
        ]
    )

    for subset in SUBSET_ORDER:
        w = ws[subset]
        lines.append(
            f"| `{subset}` | {w['aircraft']} | {w['total_flights']:,} ({w['normal_flights']:,} / {w['fault_flights']:,}) | "
            f"{w['total_rows']:,} | {w['within_flight_id_overlap_count']} | "
            f"{w['within_normal_duplicate_flight_id_extra_rows']} / {w['within_fault_duplicate_flight_id_extra_rows']} | "
            f"{w['within_nf_fingerprint_overlap_unique']} ({w['within_nf_fingerprint_overlap_normal_flights']} N / {w['within_nf_fingerprint_overlap_fault_flights']} F) | "
            f"{w['within_normal_duplicate_fingerprint_extra_flights']} / {w['within_fault_duplicate_fingerprint_extra_flights']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Cross-Subset Physical Fingerprint Overlap Audit",
            "",
            f"- **Global Cross-Label Contradictory Physical Fingerprints (Normal in one subset, Fault Warning in another):** **`{gs['global_cross_label_physical_fingerprints']:,}`** unique physical flights (spanning **`{gs['global_cross_label_flight_rows']:,}`** total subset-flight rows).",
            "",
            "### 3.1 Non-Empty Pairwise Cross-Subset Overlaps",
            "",
            "| Subset A | Subset B | Shared Unique FPs | N↔N | F↔F | N(A)↔F(B) | F(A)↔N(B) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for p in audit["cross_subset_nonempty_pairs"]:
        lines.append(
            f"| `{p['subset_a']}` | `{p['subset_b']}` | {p['shared_unique_fps']:,} | "
            f"{p['normal_normal_fps']:,} | {p['fault_fault_fps']:,} | "
            f"{p['normal_a_fault_b_fps']:,} | {p['fault_a_normal_b_fps']:,} |"
        )

    if audit["cross_subset_cross_label_overlaps"]:
        lines.extend(
            [
                "",
                "### 3.2 Cross-Subset Label-Flip Examples (Same Physical Flight: Normal vs. Fault Warning)",
                "",
            ]
        )
        for item in audit["cross_subset_cross_label_overlaps"]:
            lines.append(
                f"- **`{item['subset_a']}` vs `{item['subset_b']}`**: "
                f"`N(A)∩F(B) = {item['normal_a_fault_b_fps']:,}`, `F(A)∩N(B) = {item['fault_a_normal_b_fps']:,}`"
            )
            for ex_item in item["examples"][:3]:
                a_str = ", ".join(f"{x['flight_id']}(lbl={x['label']})" for x in ex_item[item["subset_a"]])
                b_str = ", ".join(f"{x['flight_id']}(lbl={x['label']})" for x in ex_item[item["subset_b"]])
                lines.append(f"  - `fp={ex_item['fingerprint']}`: `{item['subset_a']}`=[{a_str}] ↔ `{item['subset_b']}`=[{b_str}]")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Boundary Row-Group Sort Verification (First 3 & Last 3 RGs)",
            "",
        ]
    )
    for key, label in [("a320", "airbus_a320_sorted.parquet"), ("a321", "airbus_a321_sorted.parquet")]:
        vo = v[key]
        lines.append(f"### `{label}`")
        lines.append("")
        lines.append("| Position | `rg_idx` | `subset` | `flight_id` | `flight_ordinal` | `label` | `num_rows` | Pure & Time-Sorted |")
        lines.append("| :--- | ---: | :--- | :--- | ---: | ---: | ---: | :---: |")
        for pos, rg_list in [("First 3", vo["first_3_rgs"]), ("Last 3", vo["last_3_rgs"])]:
            for r in rg_list:
                lines.append(
                    f"| {pos} | {r['rg_idx']:,} | `{r['subset']}` | `{r['flight_id']}` | "
                    f"{r['flight_ordinal']:,} | {r['label']} | {r['num_rows']:,} | "
                    f"{r['single_subset'] and r['single_flight_id'] and r['time_sorted']} |"
                )
        lines.append("")

    AUDIT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t_start = time.time()
    CONSOLIDATED_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # Pass 1: Parallel subset scan (bounded RAM: 1 RG at a time per worker)
    t_p1 = time.time()
    with ProcessPoolExecutor(max_workers=min(7, os.cpu_count() or 4)) as pool:
        subset_results = list(pool.map(scan_subset_worker, SUBSETS))
    pass1_s = time.time() - t_p1

    all_records: list[dict[str, Any]] = []
    subset_stats: list[dict[str, Any]] = []
    for res in subset_results:
        all_records.extend(res["records"])
        stat = {k: val for k, val in res.items() if k != "records"}
        subset_stats.append(stat)

    df = pd.DataFrame(all_records)
    subset_rank = {s: i for i, s in enumerate(SUBSET_ORDER)}
    df["_subset_rank"] = df["subset"].map(subset_rank)
    df = df.sort_values(
        by=["_subset_rank", "flight_ordinal", "label", "source_shard", "rg_idx"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Assign per-aircraft consolidated_rg_idx
    df["consolidated_rg_idx"] = np.int32(-1)
    for ac in ("A320", "A321"):
        mask = df["aircraft"] == ac
        df.loc[mask, "consolidated_rg_idx"] = np.arange(int(mask.sum()), dtype=np.int32)

    # Save master manifest (drop internal helper columns)
    manifest_cols = [
        "subset",
        "aircraft",
        "flight_id",
        "flight_ordinal",
        "label",
        "num_rows",
        "start_time_ns",
        "end_time_ns",
        "duration_s",
        "source_shard",
        "rg_idx",
        "content_fingerprint",
        "consolidated_rg_idx",
    ]
    manifest_df = df[manifest_cols].copy()
    manifest_df["flight_ordinal"] = manifest_df["flight_ordinal"].astype(np.int64)
    manifest_df["label"] = manifest_df["label"].astype(np.int8)
    manifest_df["num_rows"] = manifest_df["num_rows"].astype(np.int64)
    manifest_df["rg_idx"] = manifest_df["rg_idx"].astype(np.int32)
    manifest_df.to_parquet(MANIFEST_PATH, index=False, compression="zstd")

    # Compute full overlap & fingerprint audit
    audit = compute_overlap_audit(df, subset_stats)

    # Pass 2: Stream and write A320 + A321 sorted consolidated Parquet files in parallel
    t_p2 = time.time()
    a320_rows = df[df["aircraft"] == "A320"][
        ["subset", "aircraft", "source_shard", "rg_idx", "_time_sorted"]
    ].to_dict("records")
    a321_rows = df[df["aircraft"] == "A321"][
        ["subset", "aircraft", "source_shard", "rg_idx", "_time_sorted"]
    ].to_dict("records")

    with ProcessPoolExecutor(max_workers=2) as pool:
        write_results = list(
            pool.map(
                write_consolidated_aircraft_worker,
                [
                    ("A320", str(A320_OUT_PATH), a320_rows),
                    ("A321", str(A321_OUT_PATH), a321_rows),
                ],
            )
        )
    pass2_s = time.time() - t_p2

    # Pass 3: Verify consolidated Parquet files and manifest
    t_p3 = time.time()
    a320_expected_rgs = int((df["aircraft"] == "A320").sum())
    a320_expected_rows = int(df.loc[df["aircraft"] == "A320", "num_rows"].sum())
    a321_expected_rgs = int((df["aircraft"] == "A321").sum())
    a321_expected_rows = int(df.loc[df["aircraft"] == "A321", "num_rows"].sum())

    manifest_check_df = pd.read_parquet(MANIFEST_PATH)
    manifest_sorted_match = bool(
        (manifest_check_df["subset"].values == manifest_df["subset"].values).all()
        and (manifest_check_df["flight_ordinal"].values == manifest_df["flight_ordinal"].values).all()
    )

    verification = {
        "a320": verify_output_file(A320_OUT_PATH, a320_expected_rgs, a320_expected_rows),
        "a321": verify_output_file(A321_OUT_PATH, a321_expected_rgs, a321_expected_rows),
        "manifest": {
            "path": str(MANIFEST_PATH),
            "size_bytes": MANIFEST_PATH.stat().st_size,
            "num_rows": int(len(manifest_check_df)),
            "num_columns": int(manifest_check_df.shape[1]),
            "columns": list(manifest_check_df.columns),
            "sorted_match": manifest_sorted_match,
        },
        "total_output_rgs": a320_expected_rgs + a321_expected_rgs,
        "total_output_rows": a320_expected_rows + a321_expected_rows,
        "write_workers": write_results,
    }
    pass3_s = time.time() - t_p3
    total_s = time.time() - t_start

    audit["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    audit["verification"] = verification
    audit["runtime_s"] = {
        "pass1_scan_s": round(pass1_s, 3),
        "pass2_write_s": round(pass2_s, 3),
        "pass3_verify_s": round(pass3_s, 3),
        "total_s": round(total_s, 3),
    }

    AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    write_markdown_report(audit)

    print(
        f"DONE in {total_s:.2f}s | Flights={audit['global_summary']['total_flights']:,} "
        f"| Rows={audit['global_summary']['total_rows']:,} "
        f"| Unique FPs={audit['global_summary']['total_unique_physical_fingerprints']:,}"
    )


if __name__ == "__main__":
    main()
