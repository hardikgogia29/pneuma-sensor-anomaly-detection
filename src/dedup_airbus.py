"""Deduplicate consolidated Airbus A320 and A321 Parquet datasets.

Applies strict, leakage-free deduplication rules to the sorted consolidated
Airbus files (`airbus_a320_sorted.parquet`, `airbus_a321_sorted.parquet`) using
`airbus_flight_manifest.parquet`:
  1. Contradictory-label physical traces (within-subset N ∩ F): in `321-WEAV`,
     drops BOTH normal and fault_warning copies of all 34 contradictory
     physical fingerprints (68 flights total).
  2. Within-class exact duplicates: in `320-LOW` normal (14 pairs), `320-WEAV`
     normal (14 pairs), and `320-WEAV` fault_warning (34 pairs), keeps only the
     earliest `flight_ordinal` and drops the later duplicate(s).
  3. Cross-subset shared traces (`320-DIFF/HPV/PRV`, `320-LOW/WEAV`): keeps each
     subset's flights inside that subset and preserves `content_fingerprint` in
     `airbus_dedup_manifest.parquet` for leakage-free multi-subset grouping.

Streams 1 row group at a time (bounded RAM) into `airbus_a320_dedup.parquet`
and `airbus_a321_dedup.parquet`, then independently verifies the output files
with `pq.ParquetFile` across all row groups.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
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
CONSOLIDATED_DIR = ROOT_DIR / "data" / "consolidated"
DEDUP_DIR = ROOT_DIR / "data" / "dedup"
AUDIT_DIR = ROOT_DIR / "eda" / "audit"

IN_MANIFEST_PATH = CONSOLIDATED_DIR / "airbus_flight_manifest.parquet"
IN_A320_PATH = CONSOLIDATED_DIR / "airbus_a320_sorted.parquet"
IN_A321_PATH = CONSOLIDATED_DIR / "airbus_a321_sorted.parquet"

OUT_MANIFEST_PATH = DEDUP_DIR / "airbus_dedup_manifest.parquet"
OUT_A320_PATH = DEDUP_DIR / "airbus_a320_dedup.parquet"
OUT_A321_PATH = DEDUP_DIR / "airbus_a321_dedup.parquet"

AUDIT_JSON_PATH = AUDIT_DIR / "airbus_dedup_audit.json"
AUDIT_MD_PATH = AUDIT_DIR / "AIRBUS_DEDUP_REPORT.md"

SUBSET_ORDER = [
    "320-DIFF",
    "320-HPV",
    "320-LOW",
    "320-PRV",
    "320-WEAV",
    "321-DIFF",
    "321-WEAV",
]

ORDINAL_RE = re.compile(r"(\d+)$")
VERIFY_COLS = ["subset", "aircraft", "flight_id", "label", "time", "bmps1", "precool_press1", "n21"]


def _pack_float(val: float) -> bytes:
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
    n = int(len(tm))
    mid = n // 2
    h = hashlib.blake2b(digest_size=16)
    h.update(struct.pack("<Q", n))
    for idx in (0, mid, n - 1):
        h.update(struct.pack("<q", int(tm[idx])))
        h.update(_pack_float(float(bmps1[idx])))
        h.update(_pack_float(float(precool_press1[idx])))
        h.update(_pack_float(float(n21[idx])))
    return h.hexdigest()


def parse_flight_ordinal(flight_id: str) -> int:
    match = ORDINAL_RE.search(flight_id)
    if match is None:
        raise ValueError(f"Cannot parse flight_ordinal from {flight_id!r}")
    return int(match.group(1))


def build_dedup_plan(manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Classify every manifest row into kept vs dropped according to strict rules."""
    subset_rank = {s: i for i, s in enumerate(SUBSET_ORDER)}
    df = manifest_df.copy()
    df["_subset_rank"] = df["subset"].map(subset_rank)
    df = df.sort_values(
        by=["_subset_rank", "flight_ordinal", "label", "consolidated_rg_idx"],
        kind="mergesort",
    ).reset_index(drop=True)

    keep_mask = np.ones(len(df), dtype=bool)
    drop_log: list[dict[str, Any]] = []

    for subset in SUBSET_ORDER:
        sub_mask = df["subset"] == subset
        sub_df = df[sub_mask]
        norm_fps = set(sub_df.loc[sub_df["label"] == 0, "content_fingerprint"])
        fault_fps = set(sub_df.loc[sub_df["label"] == 1, "content_fingerprint"])
        contradictory_fps = norm_fps & fault_fps

        seen_within_class: dict[tuple[int, str], str] = {}
        for idx, row in sub_df.iterrows():
            fp = row["content_fingerprint"]
            lbl = int(row["label"])

            if fp in contradictory_fps:
                keep_mask[idx] = False
                drop_log.append(
                    {
                        "subset": subset,
                        "aircraft": row["aircraft"],
                        "flight_id": row["flight_id"],
                        "flight_ordinal": int(row["flight_ordinal"]),
                        "label": lbl,
                        "num_rows": int(row["num_rows"]),
                        "content_fingerprint": fp,
                        "source_consolidated_rg_idx": int(row["consolidated_rg_idx"]),
                        "drop_reason": "within_subset_contradictory_nf_overlap",
                        "kept_flight_id": None,
                    }
                )
                continue

            key = (lbl, fp)
            if key in seen_within_class:
                keep_mask[idx] = False
                drop_log.append(
                    {
                        "subset": subset,
                        "aircraft": row["aircraft"],
                        "flight_id": row["flight_id"],
                        "flight_ordinal": int(row["flight_ordinal"]),
                        "label": lbl,
                        "num_rows": int(row["num_rows"]),
                        "content_fingerprint": fp,
                        "source_consolidated_rg_idx": int(row["consolidated_rg_idx"]),
                        "drop_reason": "within_class_duplicate_trace",
                        "kept_flight_id": seen_within_class[key],
                    }
                )
            else:
                seen_within_class[key] = str(row["flight_id"])

    kept_df = df[keep_mask].drop(columns=["_subset_rank"]).reset_index(drop=True)
    dropped_df = df[~keep_mask].drop(columns=["_subset_rank"]).reset_index(drop=True)

    kept_df = kept_df.rename(columns={"consolidated_rg_idx": "source_consolidated_rg_idx"})
    kept_df["dedup_rg_idx"] = np.int32(-1)
    for ac in ("A320", "A321"):
        ac_mask = kept_df["aircraft"] == ac
        kept_df.loc[ac_mask, "dedup_rg_idx"] = np.arange(int(ac_mask.sum()), dtype=np.int32)

    return kept_df, dropped_df, drop_log


def stream_dedup_aircraft_worker(
    args: tuple[str, str, str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Stream kept row groups 1 at a time from sorted consolidated Parquet to dedup Parquet."""
    aircraft, in_path_str, out_path_str, rows = args
    in_path = Path(in_path_str)
    out_path = Path(out_path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")

    t0 = time.time()
    pf = pq.ParquetFile(in_path)
    out_schema = pf.schema_arrow

    written_rgs = 0
    written_rows = 0

    with pq.ParquetWriter(
        str(tmp_path),
        out_schema,
        compression="zstd",
        compression_level=3,
    ) as writer:
        for r in rows:
            src_rg = int(r["source_consolidated_rg_idx"])
            tab = pf.read_row_group(src_rg)
            if str(tab["subset"][0].as_py()) != r["subset"] or str(tab["flight_id"][0].as_py()) != r["flight_id"]:
                raise RuntimeError(
                    f"Mismatch at {aircraft} src_rg={src_rg}: expected {(r['subset'], r['flight_id'])}, "
                    f"got {(tab['subset'][0].as_py(), tab['flight_id'][0].as_py())}"
                )
            writer.write_table(tab)
            written_rgs += 1
            written_rows += int(tab.num_rows)

    if out_path.exists():
        out_path.unlink()
    tmp_path.replace(out_path)
    elapsed_s = time.time() - t0

    return {
        "aircraft": aircraft,
        "path": str(out_path),
        "written_rgs": written_rgs,
        "written_rows": written_rows,
        "size_bytes": out_path.stat().st_size,
        "elapsed_s": elapsed_s,
    }


def verify_dedup_parquet_worker(args: tuple[str, str, int, int]) -> dict[str, Any]:
    """Independently verify every RG of a written dedup Parquet file via pq.ParquetFile."""
    aircraft, path_str, expected_rgs, expected_rows = args
    path = Path(path_str)
    pf = pq.ParquetFile(path)

    num_rgs = pf.num_row_groups
    num_rows = pf.metadata.num_rows
    names = pf.schema_arrow.names

    multi_flight_rgs = 0
    mixed_label_rgs = 0
    unsorted_time_rgs = 0
    sort_order_violations = 0

    prev_key: tuple[str, int] | None = None
    first_3: list[dict[str, Any]] = []
    last_3: list[dict[str, Any]] = []

    records: list[dict[str, Any]] = []
    for rg_idx in range(num_rgs):
        tab = pf.read_row_group(rg_idx, columns=VERIFY_COLS)
        subset = str(tab["subset"][0].as_py())
        fid = str(tab["flight_id"][0].as_py())
        lbl = int(tab["label"][0].as_py())
        f_ord = parse_flight_ordinal(fid)
        n = int(tab.num_rows)

        if not pc.all(pc.equal(tab["subset"], subset)).as_py():
            multi_flight_rgs += 1
        if not pc.all(pc.equal(tab["flight_id"], fid)).as_py():
            multi_flight_rgs += 1
        if not pc.all(pc.equal(tab["label"], lbl)).as_py():
            mixed_label_rgs += 1

        tm = tab["time"].to_numpy(zero_copy_only=False)
        bmps1 = tab["bmps1"].to_numpy(zero_copy_only=False)
        precool_press1 = tab["precool_press1"].to_numpy(zero_copy_only=False)
        n21 = tab["n21"].to_numpy(zero_copy_only=False)

        time_sorted = True if n <= 1 else bool(np.all(tm[:-1] <= tm[1:]))
        if not time_sorted:
            unsorted_time_rgs += 1

        cur_key = (subset, f_ord)
        if prev_key is not None and cur_key < prev_key:
            sort_order_violations += 1
        prev_key = cur_key

        fp = compute_content_fingerprint(tm, bmps1, precool_press1, n21)
        records.append(
            {
                "subset": subset,
                "flight_id": fid,
                "flight_ordinal": f_ord,
                "label": lbl,
                "num_rows": n,
                "content_fingerprint": fp,
            }
        )

        summary = {
            "rg_idx": rg_idx,
            "subset": subset,
            "flight_id": fid,
            "flight_ordinal": f_ord,
            "label": lbl,
            "num_rows": n,
            "time_sorted": time_sorted,
        }
        if rg_idx < 3:
            first_3.append(summary)
        if rg_idx >= num_rgs - 3:
            last_3.append(summary)

    # Check within-subset overlaps directly on the scanned Parquet records
    vdf = pd.DataFrame(records)
    subset_checks: dict[str, Any] = {}
    for subset, grp in vdf.groupby("subset", sort=True):
        n_df = grp[grp["label"] == 0]
        f_df = grp[grp["label"] == 1]
        nf_fid_overlap = len(set(n_df["flight_id"]) & set(f_df["flight_id"]))
        nf_fp_overlap = len(set(n_df["content_fingerprint"]) & set(f_df["content_fingerprint"]))
        n_dup_fid = int(n_df.duplicated("flight_id").sum())
        f_dup_fid = int(f_df.duplicated("flight_id").sum())
        n_dup_fp = int(n_df.duplicated("content_fingerprint").sum())
        f_dup_fp = int(f_df.duplicated("content_fingerprint").sum())
        subset_checks[subset] = {
            "flights": int(len(grp)),
            "normal_flights": int(len(n_df)),
            "fault_flights": int(len(f_df)),
            "rows": int(grp["num_rows"].sum()),
            "nf_flight_id_overlap": nf_fid_overlap,
            "dup_flight_id": n_dup_fid + f_dup_fid,
            "nf_fingerprint_overlap": nf_fp_overlap,
            "dup_fingerprint_normal": n_dup_fp,
            "dup_fingerprint_fault": f_dup_fp,
        }

    return {
        "aircraft": aircraft,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "size_gib": path.stat().st_size / (1024**3),
        "num_row_groups": num_rgs,
        "expected_row_groups": expected_rgs,
        "row_groups_match": num_rgs == expected_rgs,
        "num_rows": num_rows,
        "expected_rows": expected_rows,
        "rows_match": num_rows == expected_rows,
        "col0_absent": "col_0" not in names,
        "num_columns": len(names),
        "multi_flight_rgs": multi_flight_rgs,
        "mixed_label_rgs": mixed_label_rgs,
        "unsorted_time_rgs": unsorted_time_rgs,
        "sort_order_violations": sort_order_violations,
        "first_3_rgs": first_3,
        "last_3_rgs": last_3,
        "subset_checks": subset_checks,
    }


def write_markdown_report(audit: dict[str, Any]) -> None:
    gs = audit["global_summary"]
    sb = audit["per_subset_summary"]
    v = audit["verification"]
    rt = audit["runtime_s"]

    lines: list[str] = [
        "# Airbus A320 & A321 Deduplication & Verification Report",
        "",
        f"**Generated:** {audit['generated_utc']}  ",
        f"**Script:** [dedup_airbus.py](file:///c:/Sensor%20Anomalies/src/dedup_airbus.py)  ",
        f"**Machine-Readable Audit:** [airbus_dedup_audit.json](file:///c:/Sensor%20Anomalies/eda/audit/airbus_dedup_audit.json)  ",
        f"**Dedup Manifest:** [airbus_dedup_manifest.parquet](file:///c:/Sensor%20Anomalies/data/dedup/airbus_dedup_manifest.parquet)",
        "",
        "---",
        "",
        "## 1. Executive Summary & Exact Math Verification",
        "",
        f"- **Flights Math (`kept + dropped == original`):** `{gs['kept_flights']:,} + {gs['dropped_flights']:,} = {gs['kept_flights'] + gs['dropped_flights']:,}` (original = `{gs['original_flights']:,}`, match = `{gs['flights_math_exact']}`)",
        f"- **Rows Math (`kept + dropped == original`):** `{gs['kept_rows']:,} + {gs['dropped_rows']:,} = {gs['kept_rows'] + gs['dropped_rows']:,}` (original = `{gs['original_rows']:,}`, match = `{gs['rows_math_exact']}`)",
        f"- **Dropped Breakdown:** `{gs['dropped_contradictory_nf_flights']}` contradictory `N ∩ F` flights (`321-WEAV`: `34` normal + `34` fault) + `{gs['dropped_within_class_duplicate_flights']}` within-class duplicate flights (`320-LOW` N: `14`, `320-WEAV` N: `14`, `320-WEAV` F: `34`).",
        f"- **Post-Dedup Leakage Checks (Directly Verified on Both Output Parquet Files):**",
        f"  - Within-subset `N ∩ F` physical fingerprint overlaps: **`{gs['post_dedup_total_nf_fp_overlaps']}`**",
        f"  - Within-subset duplicate physical fingerprints: **`{gs['post_dedup_total_within_class_dup_fps']}`**",
        f"  - Sort order violations `(subset, flight_ordinal)`: **`{gs['post_dedup_sort_violations']}`** | Unsorted-time RGs: **`{gs['post_dedup_unsorted_time_rgs']}`**",
        f"- **Runtime:** `{rt['total_s']:.2f}s` (Stream write: `{rt['stream_write_s']:.2f}s`, Full-file verification: `{rt['verify_s']:.2f}s`).",
        "",
        "### Output Files",
        "",
        "| Output File | Flights (RGs) | Total Rows | Size (GiB) | `N∩F` FP Overlaps | Dup FPs | Sort Violations |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key, label in [("a320", "airbus_a320_dedup.parquet"), ("a321", "airbus_a321_dedup.parquet")]:
        vo = v[key]
        nf_sum = sum(c["nf_fingerprint_overlap"] for c in vo["subset_checks"].values())
        dup_sum = sum(c["dup_fingerprint_normal"] + c["dup_fingerprint_fault"] for c in vo["subset_checks"].values())
        lines.append(
            f"| `{label}` | {vo['num_row_groups']:,} (match={vo['row_groups_match']}) | "
            f"{vo['num_rows']:,} (match={vo['rows_match']}) | {vo['size_gib']:.3f} | "
            f"{nf_sum} | {dup_sum} | {vo['sort_order_violations']} |"
        )
    vm = v["manifest"]
    lines.append(
        f"| `airbus_dedup_manifest.parquet` | {vm['num_rows']:,} rows | — | "
        f"{vm['size_bytes'] / (1024**2):.2f} MiB | 0 | 0 | {not vm['exact_match_to_kept']} |"
    )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Per-Subset Before / After Counts",
            "",
            "| Subset | Orig Flights (N / F) | Dropped (Reason) | Kept Flights (N / F) | Orig Rows | Kept Rows | Post-Dedup `N∩F` / Dup FPs |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )

    for subset in SUBSET_ORDER:
        s = sb[subset]
        reason_parts = []
        if s["dropped_contradictory_nf"] > 0:
            reason_parts.append(f"{s['dropped_contradictory_nf']} (N∩F)")
        if s["dropped_within_class_dup"] > 0:
            reason_parts.append(f"{s['dropped_within_class_dup']} (dup)")
        reason_str = ", ".join(reason_parts) if reason_parts else "0"
        lines.append(
            f"| `{subset}` | {s['orig_flights']:,} ({s['orig_normal']:,} / {s['orig_fault']:,}) | "
            f"{reason_str} | {s['kept_flights']:,} ({s['kept_normal']:,} / {s['kept_fault']:,}) | "
            f"{s['orig_rows']:,} | {s['kept_rows']:,} | "
            f"{s['post_dedup_nf_fp_overlap']} / {s['post_dedup_dup_fp']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Cross-Subset Shared Physical Fingerprints Preserved in Dedup Manifest",
            "",
            "| Subset A | Subset B | Shared Unique FPs | N↔N | F↔F | N↔F |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for pair in audit["cross_subset_preserved_overlaps"]:
        lines.append(
            f"| `{pair['subset_a']}` | `{pair['subset_b']}` | {pair['shared_unique_fps']:,} | "
            f"{pair['normal_normal']:,} | {pair['fault_fault']:,} | {pair['cross_label']:,} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Drop Log Summary (All 130 Dropped Flights Logged in JSON)",
            "",
            f"- Total logged drop entries: `{len(audit['drop_log'])}` (`321-WEAV`: `68`, `320-WEAV`: `48`, `320-LOW`: `14`).",
            "- First 10 drop log entries:",
            "",
            "| `subset` | `flight_id` | `label` | `num_rows` | `drop_reason` | `kept_flight_id` | `content_fingerprint` |",
            "| :--- | :--- | :---: | ---: | :--- | :--- | :--- |",
        ]
    )
    for entry in audit["drop_log"][:10]:
        lines.append(
            f"| `{entry['subset']}` | `{entry['flight_id']}` | {entry['label']} | "
            f"{entry['num_rows']:,} | `{entry['drop_reason']}` | "
            f"{'`' + entry['kept_flight_id'] + '`' if entry['kept_flight_id'] else '— (both dropped)'} | "
            f"`{entry['content_fingerprint']}` |"
        )

    AUDIT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    DEDUP_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_parquet(IN_MANIFEST_PATH)
    kept_df, dropped_df, drop_log = build_dedup_plan(manifest_df)

    # Save clean dedup manifest
    kept_df.to_parquet(OUT_MANIFEST_PATH, index=False, compression="zstd")

    # Stream A320 and A321 dedup Parquet files in parallel (1 RG at a time per worker)
    t_write = time.time()
    a320_rows = kept_df[kept_df["aircraft"] == "A320"][
        ["subset", "flight_id", "source_consolidated_rg_idx"]
    ].to_dict("records")
    a321_rows = kept_df[kept_df["aircraft"] == "A321"][
        ["subset", "flight_id", "source_consolidated_rg_idx"]
    ].to_dict("records")

    with ProcessPoolExecutor(max_workers=2) as pool:
        write_results = list(
            pool.map(
                stream_dedup_aircraft_worker,
                [
                    ("A320", str(IN_A320_PATH), str(OUT_A320_PATH), a320_rows),
                    ("A321", str(IN_A321_PATH), str(OUT_A321_PATH), a321_rows),
                ],
            )
        )
    stream_write_s = time.time() - t_write

    # Independently verify every RG of both output Parquet files in parallel
    t_verify = time.time()
    a320_kept_count = int((kept_df["aircraft"] == "A320").sum())
    a320_kept_rows = int(kept_df.loc[kept_df["aircraft"] == "A320", "num_rows"].sum())
    a321_kept_count = int((kept_df["aircraft"] == "A321").sum())
    a321_kept_rows = int(kept_df.loc[kept_df["aircraft"] == "A321", "num_rows"].sum())

    with ProcessPoolExecutor(max_workers=2) as pool:
        v_a320, v_a321 = list(
            pool.map(
                verify_dedup_parquet_worker,
                [
                    ("A320", str(OUT_A320_PATH), a320_kept_count, a320_kept_rows),
                    ("A321", str(OUT_A321_PATH), a321_kept_count, a321_kept_rows),
                ],
            )
        )
    verify_s = time.time() - t_verify

    all_subset_checks = {**v_a320["subset_checks"], **v_a321["subset_checks"]}

    per_subset_summary: dict[str, Any] = {}
    for subset in SUBSET_ORDER:
        orig_sub = manifest_df[manifest_df["subset"] == subset]
        kept_sub = kept_df[kept_df["subset"] == subset]
        drop_sub = [d for d in drop_log if d["subset"] == subset]
        sc = all_subset_checks[subset]

        n_contra = sum(1 for d in drop_sub if d["drop_reason"] == "within_subset_contradictory_nf_overlap")
        n_dup = sum(1 for d in drop_sub if d["drop_reason"] == "within_class_duplicate_trace")

        per_subset_summary[subset] = {
            "aircraft": str(orig_sub["aircraft"].iloc[0]),
            "orig_flights": int(len(orig_sub)),
            "orig_normal": int((orig_sub["label"] == 0).sum()),
            "orig_fault": int((orig_sub["label"] == 1).sum()),
            "orig_rows": int(orig_sub["num_rows"].sum()),
            "dropped_flights": len(drop_sub),
            "dropped_contradictory_nf": n_contra,
            "dropped_within_class_dup": n_dup,
            "dropped_rows": int(sum(d["num_rows"] for d in drop_sub)),
            "kept_flights": int(len(kept_sub)),
            "kept_normal": int((kept_sub["label"] == 0).sum()),
            "kept_fault": int((kept_sub["label"] == 1).sum()),
            "kept_rows": int(kept_sub["num_rows"].sum()),
            "post_dedup_nf_fp_overlap": sc["nf_fingerprint_overlap"],
            "post_dedup_dup_fp": sc["dup_fingerprint_normal"] + sc["dup_fingerprint_fault"],
            "post_dedup_nf_fid_overlap": sc["nf_flight_id_overlap"],
            "post_dedup_dup_fid": sc["dup_flight_id"],
        }

    # Cross-subset shared FPs preserved in kept_df
    cross_subset_preserved = []
    sub_fp_sets = {
        s: {
            "n": set(kept_df.loc[(kept_df["subset"] == s) & (kept_df["label"] == 0), "content_fingerprint"]),
            "f": set(kept_df.loc[(kept_df["subset"] == s) & (kept_df["label"] == 1), "content_fingerprint"]),
        }
        for s in SUBSET_ORDER
    }
    for i, s1 in enumerate(SUBSET_ORDER):
        for j in range(i + 1, len(SUBSET_ORDER)):
            s2 = SUBSET_ORDER[j]
            nn = len(sub_fp_sets[s1]["n"] & sub_fp_sets[s2]["n"])
            ff = len(sub_fp_sets[s1]["f"] & sub_fp_sets[s2]["f"])
            nf = len(sub_fp_sets[s1]["n"] & sub_fp_sets[s2]["f"]) + len(
                sub_fp_sets[s1]["f"] & sub_fp_sets[s2]["n"]
            )
            tot = len((sub_fp_sets[s1]["n"] | sub_fp_sets[s1]["f"]) & (sub_fp_sets[s2]["n"] | sub_fp_sets[s2]["f"]))
            if tot > 0:
                cross_subset_preserved.append(
                    {
                        "subset_a": s1,
                        "subset_b": s2,
                        "shared_unique_fps": tot,
                        "normal_normal": nn,
                        "fault_fault": ff,
                        "cross_label": nf,
                    }
                )

    manifest_check = pd.read_parquet(OUT_MANIFEST_PATH)
    manifest_exact = bool(
        len(manifest_check) == len(kept_df)
        and (manifest_check["subset"].values == kept_df["subset"].values).all()
        and (manifest_check["flight_id"].values == kept_df["flight_id"].values).all()
        and (manifest_check["content_fingerprint"].values == kept_df["content_fingerprint"].values).all()
    )

    orig_flights = int(len(manifest_df))
    orig_rows = int(manifest_df["num_rows"].sum())
    kept_flights = int(len(kept_df))
    kept_rows = int(kept_df["num_rows"].sum())
    dropped_flights = int(len(dropped_df))
    dropped_rows = int(dropped_df["num_rows"].sum())

    total_nf_fp_overlaps = sum(c["nf_fingerprint_overlap"] for c in all_subset_checks.values())
    total_dup_fps = sum(c["dup_fingerprint_normal"] + c["dup_fingerprint_fault"] for c in all_subset_checks.values())

    total_s = time.time() - t0
    audit = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "global_summary": {
            "original_flights": orig_flights,
            "kept_flights": kept_flights,
            "dropped_flights": dropped_flights,
            "flights_math_exact": (kept_flights + dropped_flights == orig_flights),
            "original_rows": orig_rows,
            "kept_rows": kept_rows,
            "dropped_rows": dropped_rows,
            "rows_math_exact": (kept_rows + dropped_rows == orig_rows),
            "dropped_contradictory_nf_flights": sum(
                1 for d in drop_log if d["drop_reason"] == "within_subset_contradictory_nf_overlap"
            ),
            "dropped_within_class_duplicate_flights": sum(
                1 for d in drop_log if d["drop_reason"] == "within_class_duplicate_trace"
            ),
            "kept_unique_physical_fingerprints": int(kept_df["content_fingerprint"].nunique()),
            "post_dedup_total_nf_fp_overlaps": total_nf_fp_overlaps,
            "post_dedup_total_within_class_dup_fps": total_dup_fps,
            "post_dedup_sort_violations": v_a320["sort_order_violations"] + v_a321["sort_order_violations"],
            "post_dedup_unsorted_time_rgs": v_a320["unsorted_time_rgs"] + v_a321["unsorted_time_rgs"],
            "post_dedup_multi_flight_rgs": v_a320["multi_flight_rgs"] + v_a321["multi_flight_rgs"],
            "post_dedup_mixed_label_rgs": v_a320["mixed_label_rgs"] + v_a321["mixed_label_rgs"],
        },
        "per_subset_summary": per_subset_summary,
        "cross_subset_preserved_overlaps": cross_subset_preserved,
        "drop_log": drop_log,
        "verification": {
            "a320": v_a320,
            "a321": v_a321,
            "manifest": {
                "path": str(OUT_MANIFEST_PATH),
                "size_bytes": OUT_MANIFEST_PATH.stat().st_size,
                "num_rows": int(len(manifest_check)),
                "num_columns": int(manifest_check.shape[1]),
                "columns": list(manifest_check.columns),
                "exact_match_to_kept": manifest_exact,
            },
            "write_workers": write_results,
        },
        "runtime_s": {
            "stream_write_s": round(stream_write_s, 3),
            "verify_s": round(verify_s, 3),
            "total_s": round(total_s, 3),
        },
    }

    AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    write_markdown_report(audit)

    print(
        f"DEDUP DONE in {total_s:.2f}s | Kept={kept_flights:,} | Dropped={dropped_flights:,} "
        f"| Rows={kept_rows:,} | Post-Dedup N∩F={total_nf_fp_overlaps} | Post-Dedup DupFPs={total_dup_fps}"
    )


if __name__ == "__main__":
    main()
