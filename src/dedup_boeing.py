"""Strict, Leakage-Free Deduplication of Consolidated Boeing (777-PRSOV & 787-CAC) Parquets.

Reads `boeing_flight_manifest.parquet`, `boeing_777_sorted.parquet`, and `boeing_787_sorted.parquet`
streaming 1 row group (flight) at a time with strictly bounded RAM:
  1. Drops ALL contradictory-label physical traces (`normal ∩ fault_warning` content_fingerprint
     overlaps: 304 fingerprints / 689 flights in 787-CAC).
  2. For remaining non-contradictory within-class duplicate traces, keeps ONLY the copy with
     the earliest `flight_ordinal` and drops later duplicates (13 in 777-PRSOV, 2,049 in 787-CAC).
  3. Verifies full row-by-row equality across all sensor/time/phase columns for every dropped
     duplicate against its kept exemplar (or contradictory partner).
  4. Streams kept flights into `boeing_777_dedup.parquet` and `boeing_787_dedup.parquet`
     (sorted by `(flight_ordinal, time)`, 1 RG = 1 flight, Zstd).
  5. Re-reads both dedup Parquet files with `pq.ParquetFile` to independently verify 0 N∩F
     fingerprint overlaps, 0 duplicate fingerprints, exact flight/row conservation, and strict
     monotonic `flight_ordinal` ordering.

Usage:
    C:\\Users\\harsi\\.conda\\envs\\ai\\python.exe "c:\\Sensor Anomalies\\src\\dedup_boeing.py"
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ROOT = Path(r"c:\Sensor Anomalies")
CONSOLIDATED_DIR = REPO_ROOT / "data" / "consolidated"
DEDUP_DIR = REPO_ROOT / "data" / "dedup"
AUDIT_DIR = REPO_ROOT / "eda" / "audit"

IN_MANIFEST_PATH = CONSOLIDATED_DIR / "boeing_flight_manifest.parquet"
OUT_MANIFEST_PATH = DEDUP_DIR / "boeing_dedup_manifest.parquet"
AUDIT_JSON_PATH = AUDIT_DIR / "boeing_dedup_audit.json"
AUDIT_MD_PATH = AUDIT_DIR / "BOEING_DEDUP_REPORT.md"

ZSTD_LEVEL = 3

SUBSETS: dict[str, dict[str, Any]] = {
    "777-PRSOV": {
        "aircraft": "B777",
        "input_file": CONSOLIDATED_DIR / "boeing_777_sorted.parquet",
        "output_file": DEDUP_DIR / "boeing_777_dedup.parquet",
        "core_sensors": ("n21", "e60031500l", "e60041500l"),
    },
    "787-CAC": {
        "aircraft": "B787",
        "input_file": CONSOLIDATED_DIR / "boeing_787_sorted.parquet",
        "output_file": DEDUP_DIR / "boeing_787_dedup.parquet",
        "core_sensors": ("alt_std", "ias", "caslcac1oupresmp_01"),
    },
}


def _pack_canonical_float(hasher: "hashlib._Hash", val: float) -> None:
    """Feed a canonicalized IEEE-754 float64 (or NAN tag) into a SHA-256 hasher."""
    fval = float(val)
    if math.isnan(fval):
        hasher.update(b"NAN")
    else:
        if fval == 0.0:
            fval = 0.0
        hasher.update(struct.pack("<d", fval))


def compute_content_fingerprint(
    num_rows: int,
    time_arr: np.ndarray,
    phase_arr: np.ndarray,
    sensor_arrays: list[np.ndarray],
) -> str:
    """Compute canonical 5-point SHA-256 content fingerprint matching consolidation."""
    indices = [0, num_rows // 4, num_rows // 2, (3 * num_rows) // 4, num_rows - 1]
    h = hashlib.sha256()
    h.update(struct.pack("<q", num_rows))
    for idx in indices:
        h.update(struct.pack("<q", int(time_arr[idx])))
        _pack_canonical_float(h, float(phase_arr[idx]))
        for s_arr in sensor_arrays:
            _pack_canonical_float(h, float(s_arr[idx]))
    return h.hexdigest()


def tables_sensor_equal(tbl_a: pa.Table, tbl_b: pa.Table) -> bool:
    """Check element-wise equality across all time/phase/sensor columns (ignoring IDs/label)."""
    if tbl_a.num_rows != tbl_b.num_rows:
        return False
    skip = {"col_0", "flight_id", "flight_ordinal", "label"}
    for col in tbl_a.column_names:
        if col in skip:
            continue
        arr_a = tbl_a[col].to_numpy(zero_copy_only=False)
        arr_b = tbl_b[col].to_numpy(zero_copy_only=False)
        if not np.array_equal(arr_a, arr_b, equal_nan=True):
            return False
    return True


def plan_subset_dedup(
    subset: str,
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Determine kept and dropped flights for one subset according to strict dedup rules."""
    records_sorted = sorted(records, key=lambda r: (r["flight_ordinal"], r["sorted_rg_idx"]))

    by_fp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records_sorted:
        by_fp[r["content_fingerprint"]].append(r)

    contradictory_fps = {
        fp for fp, grp in by_fp.items() if len({g["label"] for g in grp}) > 1
    }

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    dup_groups_to_verify: dict[str, list[dict[str, Any]]] = {}

    for fp, grp in by_fp.items():
        if len(grp) > 1:
            dup_groups_to_verify[fp] = grp

        if fp in contradictory_fps:
            for g in grp:
                dropped.append(
                    {
                        "subset": subset,
                        "flight_id": g["flight_id"],
                        "flight_ordinal": g["flight_ordinal"],
                        "label": g["label"],
                        "num_rows": g["num_rows"],
                        "reason": "contradictory_nf_overlap",
                        "kept_exemplar_flight_id": None,
                        "content_fingerprint": fp,
                        "consolidated_rg_idx": g["sorted_rg_idx"],
                    }
                )
        else:
            exemplar = grp[0]
            kept.append(exemplar)
            for dup in grp[1:]:
                dropped.append(
                    {
                        "subset": subset,
                        "flight_id": dup["flight_id"],
                        "flight_ordinal": dup["flight_ordinal"],
                        "label": dup["label"],
                        "num_rows": dup["num_rows"],
                        "reason": "within_class_duplicate",
                        "kept_exemplar_flight_id": exemplar["flight_id"],
                        "content_fingerprint": fp,
                        "consolidated_rg_idx": dup["sorted_rg_idx"],
                    }
                )

    kept.sort(key=lambda r: (r["flight_ordinal"], r["sorted_rg_idx"]))
    dropped.sort(key=lambda r: (r["flight_ordinal"], r["consolidated_rg_idx"]))
    for dedup_idx, r in enumerate(kept):
        r["dedup_rg_idx"] = dedup_idx

    return kept, dropped, dup_groups_to_verify


def verify_duplicate_groups_full_trace(
    subset: str,
    input_path: Path,
    dup_groups: dict[str, list[dict[str, Any]]],
) -> dict[str, int]:
    """Verify full row-by-row equality across all columns for every candidate duplicate group."""
    t0 = time.perf_counter()
    pf = pq.ParquetFile(input_path)
    groups_checked = 0
    pairs_checked = 0
    exact_matches = 0
    hash_only_mismatches = 0

    for fp, grp in dup_groups.items():
        groups_checked += 1
        ref_tbl = pf.read_row_group(grp[0]["sorted_rg_idx"])
        for other in grp[1:]:
            pairs_checked += 1
            other_tbl = pf.read_row_group(other["sorted_rg_idx"])
            if tables_sensor_equal(ref_tbl, other_tbl):
                exact_matches += 1
            else:
                hash_only_mismatches += 1
                raise RuntimeError(
                    f"{subset}: fingerprint {fp} matched on 5 points but differed on full trace: "
                    f"{grp[0]['flight_id']} vs {other['flight_id']}"
                )
        del ref_tbl

    elapsed_s = round(time.perf_counter() - t0, 3)
    print(
        f"[full-trace-check:{subset}] {groups_checked} groups, {pairs_checked} pairs: "
        f"{exact_matches}/{pairs_checked} exact full-trace matches in {elapsed_s:.1f}s",
        flush=True,
    )
    return {
        "duplicate_groups_checked": groups_checked,
        "duplicate_pairs_checked": pairs_checked,
        "exact_full_trace_matches": exact_matches,
        "hash_only_mismatches": hash_only_mismatches,
        "elapsed_s": elapsed_s,
    }


def stream_write_dedup_parquet(
    subset: str,
    cfg: dict[str, Any],
    kept_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Stream kept row groups 1-by-1 from consolidated sorted Parquet into dedup Parquet."""
    t0 = time.perf_counter()
    in_path: Path = cfg["input_file"]
    out_path: Path = cfg["output_file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(in_path)
    writer: pq.ParquetWriter | None = None
    rows_written = 0
    rgs_written = 0

    try:
        for idx, rec in enumerate(kept_records):
            tbl = pf.read_row_group(rec["sorted_rg_idx"])
            if writer is None:
                writer = pq.ParquetWriter(
                    out_path,
                    tbl.schema,
                    compression="zstd",
                    compression_level=ZSTD_LEVEL,
                    use_dictionary=True,
                    write_statistics=True,
                )
            writer.write_table(tbl)
            rows_written += tbl.num_rows
            rgs_written += 1

            if (idx + 1) % 1000 == 0 or (idx + 1) == len(kept_records):
                elapsed = time.perf_counter() - t0
                rate = (idx + 1) / max(elapsed, 1e-6)
                print(
                    f"[write:{subset}] {idx + 1}/{len(kept_records)} flights "
                    f"({rows_written:,} rows, {elapsed:.1f}s, {rate:.1f} fl/s)",
                    flush=True,
                )
    finally:
        if writer is not None:
            writer.close()
        gc.collect()

    return {
        "output_path": str(out_path),
        "output_size_bytes": out_path.stat().st_size,
        "flights_written": rgs_written,
        "rows_written": rows_written,
        "write_elapsed_s": round(time.perf_counter() - t0, 3),
    }


def verify_dedup_parquet(
    subset: str,
    cfg: dict[str, Any],
    kept_records: list[dict[str, Any]],
    orig_flights: int,
    orig_rows: int,
    dropped_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Independently verify dedup Parquet structure, fingerprints, zero leakage, and ordering."""
    t0 = time.perf_counter()
    out_path: Path = cfg["output_file"]
    core_sensors = list(cfg["core_sensors"])
    scan_cols = ["flight_ordinal", "flight_id", "label", "time", "flight_phase", *core_sensors]

    pf = pq.ParquetFile(out_path)
    num_rgs = pf.num_row_groups
    num_rows = pf.metadata.num_rows

    assert num_rgs == len(kept_records), f"{subset}: RG count {num_rgs} != {len(kept_records)}"
    expected_rows = sum(r["num_rows"] for r in kept_records)
    assert num_rows == expected_rows, f"{subset}: row count {num_rows} != {expected_rows}"

    dropped_flights = len(dropped_records)
    dropped_rows = sum(d["num_rows"] for d in dropped_records)
    assert num_rgs + dropped_flights == orig_flights
    assert num_rows + dropped_rows == orig_rows

    rg0_meta = pf.metadata.row_group(0)
    compressions = {rg0_meta.column(i).compression for i in range(rg0_meta.num_columns)}

    prev_ord: int | None = None
    strict_monotonic_ordinal = True
    multi_flight_rgs = 0
    multi_label_rgs = 0
    unsorted_time_rgs = 0
    manifest_mismatches = 0

    fps_by_label: dict[int, set[str]] = {0: set(), 1: set()}
    all_fps: list[str] = []
    all_fids: set[str] = set()

    for rg_idx in range(num_rgs):
        tbl = pf.read_row_group(rg_idx, columns=scan_cols)
        n = tbl.num_rows

        ords = pc.unique(tbl["flight_ordinal"]).to_pylist()
        fids = pc.unique(tbl["flight_id"]).to_pylist()
        lbls = pc.unique(tbl["label"]).to_pylist()
        if len(ords) != 1 or len(fids) != 1:
            multi_flight_rgs += 1
        if len(lbls) != 1:
            multi_label_rgs += 1

        curr_ord = int(ords[0])
        curr_fid = str(fids[0])
        curr_lbl = int(lbls[0])

        if prev_ord is not None and curr_ord <= prev_ord:
            strict_monotonic_ordinal = False
        prev_ord = curr_ord

        time_np = tbl["time"].to_numpy(zero_copy_only=False)
        if n > 1 and not bool(np.all(np.diff(time_np) >= 0)):
            unsorted_time_rgs += 1

        phase_np = tbl["flight_phase"].to_numpy(zero_copy_only=False)
        sensor_nps = [tbl[s].to_numpy(zero_copy_only=False) for s in core_sensors]
        fp = compute_content_fingerprint(n, time_np, phase_np, sensor_nps)

        exp = kept_records[rg_idx]
        if (
            curr_ord != exp["flight_ordinal"]
            or curr_fid != exp["flight_id"]
            or curr_lbl != exp["label"]
            or n != exp["num_rows"]
            or fp != exp["content_fingerprint"]
        ):
            manifest_mismatches += 1

        fps_by_label[curr_lbl].add(fp)
        all_fps.append(fp)
        all_fids.add(curr_fid)

    nf_fp_overlap = len(fps_by_label[0] & fps_by_label[1])
    dup_fp_count = len(all_fps) - len(set(all_fps))
    dup_fid_count = num_rgs - len(all_fids)

    assert multi_flight_rgs == 0
    assert multi_label_rgs == 0
    assert strict_monotonic_ordinal
    assert unsorted_time_rgs == 0
    assert manifest_mismatches == 0
    assert nf_fp_overlap == 0
    assert dup_fp_count == 0
    assert dup_fid_count == 0

    return {
        "file_path": str(out_path),
        "file_size_bytes": out_path.stat().st_size,
        "file_size_gb_decimal": round(out_path.stat().st_size / 1e9, 4),
        "file_size_gib": round(out_path.stat().st_size / (1024**3), 4),
        "num_row_groups": num_rgs,
        "num_rows": num_rows,
        "num_columns": len(pf.schema_arrow.names),
        "compressions_observed": sorted(compressions),
        "one_row_group_per_flight": multi_flight_rgs == 0,
        "strict_monotonic_flight_ordinal": strict_monotonic_ordinal,
        "unsorted_time_rgs": unsorted_time_rgs,
        "manifest_mismatches": manifest_mismatches,
        "nf_content_fingerprint_overlap": nf_fp_overlap,
        "within_subset_duplicate_fingerprints": dup_fp_count,
        "within_subset_duplicate_flight_ids": dup_fid_count,
        "flight_conservation_check": num_rgs + dropped_flights == orig_flights,
        "row_conservation_check": num_rows + dropped_rows == orig_rows,
        "verify_elapsed_s": round(time.perf_counter() - t0, 3),
    }


def write_dedup_manifest(kept_all: list[dict[str, Any]]) -> dict[str, Any]:
    """Write `boeing_dedup_manifest.parquet` and verify it via `pq.ParquetFile`."""
    OUT_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            pa.field("subset", pa.string()),
            pa.field("aircraft", pa.string()),
            pa.field("flight_id", pa.string()),
            pa.field("flight_ordinal", pa.int32()),
            pa.field("label", pa.int8()),
            pa.field("num_rows", pa.int64()),
            pa.field("start_time_ns", pa.int64()),
            pa.field("end_time_ns", pa.int64()),
            pa.field("duration_s", pa.float64()),
            pa.field("source_shard", pa.string()),
            pa.field("rg_idx", pa.int32()),
            pa.field("consolidated_rg_idx", pa.int32()),
            pa.field("dedup_rg_idx", pa.int32()),
            pa.field("content_fingerprint", pa.string()),
        ]
    )
    tbl = pa.table(
        {
            "subset": pa.array([r["subset"] for r in kept_all], type=pa.string()),
            "aircraft": pa.array([r["aircraft"] for r in kept_all], type=pa.string()),
            "flight_id": pa.array([r["flight_id"] for r in kept_all], type=pa.string()),
            "flight_ordinal": pa.array([r["flight_ordinal"] for r in kept_all], type=pa.int32()),
            "label": pa.array([r["label"] for r in kept_all], type=pa.int8()),
            "num_rows": pa.array([r["num_rows"] for r in kept_all], type=pa.int64()),
            "start_time_ns": pa.array([r["start_time_ns"] for r in kept_all], type=pa.int64()),
            "end_time_ns": pa.array([r["end_time_ns"] for r in kept_all], type=pa.int64()),
            "duration_s": pa.array([r["duration_s"] for r in kept_all], type=pa.float64()),
            "source_shard": pa.array([r["source_shard"] for r in kept_all], type=pa.string()),
            "rg_idx": pa.array([r["rg_idx"] for r in kept_all], type=pa.int32()),
            "consolidated_rg_idx": pa.array([r["sorted_rg_idx"] for r in kept_all], type=pa.int32()),
            "dedup_rg_idx": pa.array([r["dedup_rg_idx"] for r in kept_all], type=pa.int32()),
            "content_fingerprint": pa.array([r["content_fingerprint"] for r in kept_all], type=pa.string()),
        },
        schema=schema,
    )
    pq.write_table(tbl, OUT_MANIFEST_PATH, compression="zstd", compression_level=ZSTD_LEVEL)
    pf = pq.ParquetFile(OUT_MANIFEST_PATH)
    assert pf.metadata.num_rows == len(kept_all)
    return {
        "manifest_path": str(OUT_MANIFEST_PATH),
        "num_rows": pf.metadata.num_rows,
        "file_size_bytes": OUT_MANIFEST_PATH.stat().st_size,
        "columns": pf.schema_arrow.names,
    }


def render_markdown_report(audit: dict[str, Any]) -> str:
    """Generate human-readable Markdown summary of Boeing deduplication."""
    s777 = audit["subsets"]["777-PRSOV"]
    s787 = audit["subsets"]["787-CAC"]
    lines = [
        "# Boeing Deduplication & Leakage-Removal Report (`777-PRSOV` + `787-CAC`)",
        "",
        f"**Script:** [dedup_boeing.py](file:///c:/Sensor%20Anomalies/src/dedup_boeing.py)  ",
        f"**Audit JSON:** [boeing_dedup_audit.json](file:///c:/Sensor%20Anomalies/eda/audit/boeing_dedup_audit.json)  ",
        f"**Total Wall-Clock Runtime:** `{audit['total_runtime_s']:.2f} s`",
        "",
        "## 1. Before vs. After Counts & Conservation Math",
        "",
        "| Metric | `777-PRSOV` (`B777`) | `787-CAC` (`B787`) |",
        "| :--- | ---: | ---: |",
        f"| Original flights (`N` / `F` / Total) | {s777['before']['normal_flights']:,} / {s777['before']['fault_warning_flights']:,} / **{s777['before']['total_flights']:,}** | {s787['before']['normal_flights']:,} / {s787['before']['fault_warning_flights']:,} / **{s787['before']['total_flights']:,}** |",
        f"| Original rows | {s777['before']['total_rows']:,} | {s787['before']['total_rows']:,} |",
        f"| Dropped `N ∩ F` contradictory flights (`N` / `F` / Total) | 0 / 0 / **0** | {s787['dropped_summary']['contradictory_nf_normal']:,} / {s787['dropped_summary']['contradictory_nf_fault']:,} / **{s787['dropped_summary']['contradictory_nf_total']:,}** ({s787['dropped_summary']['contradictory_nf_fingerprints']:,} fps) |",
        f"| Dropped `N ∩ F` rows | 0 | {s787['dropped_summary']['contradictory_nf_rows']:,} |",
        f"| Dropped within-class duplicates (`N` / `F` / Total) | {s777['dropped_summary']['within_class_dup_normal']:,} / {s777['dropped_summary']['within_class_dup_fault']:,} / **{s777['dropped_summary']['within_class_dup_total']:,}** | {s787['dropped_summary']['within_class_dup_normal']:,} / {s787['dropped_summary']['within_class_dup_fault']:,} / **{s787['dropped_summary']['within_class_dup_total']:,}** |",
        f"| Dropped within-class duplicate rows | {s777['dropped_summary']['within_class_dup_rows']:,} | {s787['dropped_summary']['within_class_dup_rows']:,} |",
        f"| **Clean kept flights (`N` / `F` / Total)** | {s777['after']['normal_flights']:,} / {s777['after']['fault_warning_flights']:,} / **{s777['after']['total_flights']:,}** | {s787['after']['normal_flights']:,} / {s787['after']['fault_warning_flights']:,} / **{s787['after']['total_flights']:,}** |",
        f"| **Clean kept rows** | **{s777['after']['total_rows']:,}** | **{s787['after']['total_rows']:,}** |",
        f"| Clean fault prevalence | {s777['after']['fault_prevalence_pct']:.2f}% | {s787['after']['fault_prevalence_pct']:.2f}% |",
        f"| Full-trace equality verified on dropped groups | {s777['full_trace_verification']['exact_full_trace_matches']}/{s777['full_trace_verification']['duplicate_pairs_checked']} pairs | {s787['full_trace_verification']['exact_full_trace_matches']}/{s787['full_trace_verification']['duplicate_pairs_checked']} pairs |",
        "",
        "## 2. Verified Clean Dedup Outputs (`pq.ParquetFile`)",
        "",
        "| File | Flights (RGs) | Rows | Size (GiB / GB) | `N ∩ F` FPs | Dup FPs | Strict `flight_ordinal` | `kept + dropped == orig` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for sub in ("777-PRSOV", "787-CAC"):
        v = audit["subsets"][sub]["verify_stats"]
        fname = Path(v["file_path"]).name
        cons_ok = v["flight_conservation_check"] and v["row_conservation_check"]
        lines.append(
            f"| `{fname}` | {v['num_row_groups']:,} | {v['num_rows']:,} | "
            f"{v['file_size_gib']:.4f} GiB ({v['file_size_gb_decimal']:.4f} GB) | "
            f"{v['nf_content_fingerprint_overlap']} | {v['within_subset_duplicate_fingerprints']} | "
            f"{'PASS' if v['strict_monotonic_flight_ordinal'] else 'FAIL'} | "
            f"{'PASS' if cons_ok else 'FAIL'} |"
        )
    m = audit["manifest"]
    lines.extend(
        [
            f"| `boeing_dedup_manifest.parquet` | — | {m['num_rows']:,} | {m['file_size_bytes'] / (1024**2):.2f} MiB | — | — | — | PASS |",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Execute strict deduplication, full-trace check, streaming write, and verification."""
    t_total = time.perf_counter()
    DEDUP_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_tbl = pq.read_table(IN_MANIFEST_PATH)
    manifest_rows = manifest_tbl.to_pylist()
    rows_by_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in manifest_rows:
        rows_by_subset[r["subset"]].append(r)

    kept_all: list[dict[str, Any]] = []
    subset_results: dict[str, Any] = {}

    for subset, cfg in SUBSETS.items():
        records = rows_by_subset[subset]
        orig_flights = len(records)
        orig_norm = sum(1 for r in records if r["label"] == 0)
        orig_fault = sum(1 for r in records if r["label"] == 1)
        orig_rows = sum(r["num_rows"] for r in records)

        kept, dropped, dup_groups = plan_subset_dedup(subset, records)
        full_trace_stats = verify_duplicate_groups_full_trace(subset, cfg["input_file"], dup_groups)

        write_stats = stream_write_dedup_parquet(subset, cfg, kept)
        verify_stats = verify_dedup_parquet(subset, cfg, kept, orig_flights, orig_rows, dropped)

        contra_n = sum(1 for d in dropped if d["reason"] == "contradictory_nf_overlap" and d["label"] == 0)
        contra_f = sum(1 for d in dropped if d["reason"] == "contradictory_nf_overlap" and d["label"] == 1)
        contra_rows = sum(d["num_rows"] for d in dropped if d["reason"] == "contradictory_nf_overlap")
        contra_fps = len({d["content_fingerprint"] for d in dropped if d["reason"] == "contradictory_nf_overlap"})

        dup_n = sum(1 for d in dropped if d["reason"] == "within_class_duplicate" and d["label"] == 0)
        dup_f = sum(1 for d in dropped if d["reason"] == "within_class_duplicate" and d["label"] == 1)
        dup_rows = sum(d["num_rows"] for d in dropped if d["reason"] == "within_class_duplicate")

        kept_norm = sum(1 for r in kept if r["label"] == 0)
        kept_fault = sum(1 for r in kept if r["label"] == 1)
        kept_rows = sum(r["num_rows"] for r in kept)

        kept_all.extend(kept)
        subset_results[subset] = {
            "before": {
                "normal_flights": orig_norm,
                "fault_warning_flights": orig_fault,
                "total_flights": orig_flights,
                "total_rows": orig_rows,
                "fault_prevalence_pct": round(100.0 * orig_fault / orig_flights, 4),
            },
            "dropped_summary": {
                "contradictory_nf_fingerprints": contra_fps,
                "contradictory_nf_normal": contra_n,
                "contradictory_nf_fault": contra_f,
                "contradictory_nf_total": contra_n + contra_f,
                "contradictory_nf_rows": contra_rows,
                "within_class_dup_normal": dup_n,
                "within_class_dup_fault": dup_f,
                "within_class_dup_total": dup_n + dup_f,
                "within_class_dup_rows": dup_rows,
                "total_dropped_flights": len(dropped),
                "total_dropped_rows": contra_rows + dup_rows,
            },
            "after": {
                "normal_flights": kept_norm,
                "fault_warning_flights": kept_fault,
                "total_flights": len(kept),
                "total_rows": kept_rows,
                "fault_prevalence_pct": round(100.0 * kept_fault / len(kept), 4),
            },
            "full_trace_verification": full_trace_stats,
            "write_stats": write_stats,
            "verify_stats": verify_stats,
            "dropped_flights": [
                {
                    "subset": d["subset"],
                    "flight_id": d["flight_id"],
                    "flight_ordinal": d["flight_ordinal"],
                    "label": d["label"],
                    "num_rows": d["num_rows"],
                    "reason": d["reason"],
                    "kept_exemplar_flight_id": d["kept_exemplar_flight_id"],
                    "content_fingerprint": d["content_fingerprint"],
                }
                for d in dropped
            ],
        }
        print(
            f"[verify:{subset}] PASS: {verify_stats['num_row_groups']} RGs, "
            f"{verify_stats['num_rows']:,} rows, 0 N∩F, 0 dups",
            flush=True,
        )

    manifest_info = write_dedup_manifest(kept_all)
    total_runtime_s = round(time.perf_counter() - t_total, 3)

    audit_payload = {
        "total_runtime_s": total_runtime_s,
        "zstd_level": ZSTD_LEVEL,
        "manifest": manifest_info,
        "subsets": subset_results,
    }
    AUDIT_JSON_PATH.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    AUDIT_MD_PATH.write_text(render_markdown_report(audit_payload), encoding="utf-8")
    print(f"[done] total runtime: {total_runtime_s:.2f}s", flush=True)


if __name__ == "__main__":
    main()
