"""Optimized zero-IPC Pneuma downloader, EDA profiler, and Parquet shard converter.

Improvements over colab_eda_and_convert.py:
  - Eliminates multiprocessing DataFrame pickling & huge pd.concat() calls.
  - Each worker opens its own pyarrow.parquet.ParquetWriter and streams flights
    straight to disk with bounded memory and Zstd compression.
  - Uses high-concurrency authenticated HF download (dl_workers=64 by default).
  - Supports subset sharding (`--subsets 320-DIFF 320-HPV 320-PRV`) so multiple
    cheap CPU Colab VMs can finish ALL 9 subsets in ~45-55 min (< 1 compute unit total).
  - Includes `--smoke-local` to verify ParquetWriter, schema casting, EDA JSON,
    and cleanup locally without requiring the Linux-only `tsfile` native DLL.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ALL_SUBSETS = [
    "320-DIFF",
    "320-HPV",
    "320-PRV",
    "320-WEAV",
    "320-LOW",
    "321-DIFF",
    "321-WEAV",
    "787-CAC",
    "777-PRSOV",
]


def _ensure_remote_deps() -> None:
    try:
        import huggingface_hub  # noqa: F401
        import tsfile  # noqa: F401
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "tsfile==2.5.0", "pyarrow", "tqdm"]
        )


def read_tsfile_frame(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read a single Apache TsFile into a pandas DataFrame + metadata."""
    from tsfile import TsFileReader

    meta = {
        "file": path.name,
        "bytes": path.stat().st_size,
        "devices": [],
        "columns": [],
        "dtypes": {},
        "rows": 0,
        "dt_median_ms": None,
        "duration_min": None,
    }
    with TsFileReader(str(path)) as reader:
        schemas = reader.get_all_timeseries_schemas()
        table_schemas = reader.get_all_table_schemas()
        meta["devices"] = list(schemas.keys())

        col_meta = []
        for dev, schema in schemas.items():
            for ts in schema.timeseries_list:
                col_meta.append((dev, ts.timeseries_name, str(ts.data_type)))

        meta["columns"] = [c[1] for c in col_meta]
        meta["dtypes"] = {c[1]: c[2] for c in col_meta}

        if len(schemas) == 1:
            dev = next(iter(schemas))
            names = [c[1] for c in col_meta]
            res = (
                reader.query_table(dev, names, -(2**63), 2**63 - 1)
                if dev in table_schemas
                else reader.query_table_on_tree(names)
            )
            chunks = []
            with res:
                while True:
                    df = res.read_data_frame(65536)
                    if len(df) == 0:
                        break
                    chunks.append(df)
            frame = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        else:
            parts = []
            for dev in meta["devices"]:
                names = [n for d, n, _ in col_meta if d == dev]
                res = reader.query_timeseries(dev, names, -(2**63), 2**63 - 1)
                chunks = []
                with res:
                    while True:
                        df = res.read_data_frame(65536)
                        if len(df) == 0:
                            break
                        chunks.append(df)
                if chunks:
                    block = pd.concat(chunks, ignore_index=True)
                    if "time" in block.columns:
                        block = block.set_index("time")
                    block.columns = [c.rsplit(".", 1)[-1] for c in block.columns]
                    parts.append(block)
            frame = pd.concat(parts, axis=1).sort_index().reset_index() if parts else pd.DataFrame()

    meta["rows"] = int(len(frame))
    if "time" in frame.columns and len(frame) > 1:
        t = pd.to_numeric(frame["time"], errors="coerce").dropna().to_numpy()
        if len(t) > 1:
            diffs = np.diff(np.sort(t))
            diffs = diffs[diffs > 0]
            if len(diffs):
                meta["dt_median_ms"] = float(np.median(diffs))
                meta["duration_min"] = float((t.max() - t.min()) / 60000.0)
    return frame, meta


def _normalize_frame(df: pd.DataFrame, flight_id: str, label_id: int) -> pd.DataFrame:
    """Standardize column names, deduplicate columns, and downcast numeric types."""
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    if out.columns.duplicated().any():
        out = out.loc[:, ~out.columns.duplicated()]
    for col in out.columns:
        if col == "time":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(np.int64)
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    out["flight_id"] = flight_id
    out["label"] = np.int8(label_id)
    return out


def _align_table_to_schema(df: pd.DataFrame, target_schema: pa.Schema) -> pa.Table:
    """Align a flight DataFrame to an existing ParquetWriter schema (adding/dropping cols cleanly)."""
    for field in target_schema:
        if field.name not in df.columns:
            if pa.types.is_string(field.type):
                df[field.name] = ""
            elif pa.types.is_integer(field.type):
                df[field.name] = np.zeros(len(df), dtype=np.int64 if field.type == pa.int64() else np.int8)
            else:
                df[field.name] = np.full(len(df), np.nan, dtype=np.float32)
    ordered = df[[f.name for f in target_schema]]
    return pa.Table.from_pandas(ordered, schema=target_schema, preserve_index=False)


def _write_worker_shard(task: tuple[str, str, int, list[str], str, bool]) -> dict:
    """Worker: decode assigned files and stream directly to one Parquet shard (zero IPC pickle)."""
    subset, label, label_id, file_paths, out_path_str, synthetic = task
    out_path = Path(out_path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")

    writer: pq.ParquetWriter | None = None
    target_schema: pa.Schema | None = None
    rows_written = 0
    files_ok = 0
    errors: list[str] = []
    t0 = time.time()

    try:
        for i, fp in enumerate(file_paths, start=1):
            p = Path(fp)
            try:
                if synthetic:
                    rng = np.random.default_rng(abs(hash(p.name)) % (2**32))
                    n = 128
                    raw = pd.DataFrame({
                        "time": np.arange(n, dtype=np.int64) * 1000,
                        "flight_phase": rng.integers(0, 12, size=n),
                        "n21": rng.normal(80.0, 2.0, size=n),
                        "precool_press1": rng.normal(40.0, 1.5, size=n),
                    })
                    if i % 3 == 0:
                        raw["extra_sensor"] = rng.normal(1.0, 0.1, size=n)
                else:
                    raw, _ = read_tsfile_frame(p)

                if len(raw) == 0:
                    continue
                df = _normalize_frame(raw, p.stem, label_id)
                if writer is None:
                    tbl = pa.Table.from_pandas(df, preserve_index=False)
                    target_schema = tbl.schema
                    writer = pq.ParquetWriter(str(tmp_path), target_schema, compression="zstd", compression_level=3)
                else:
                    tbl = _align_table_to_schema(df, target_schema)
                writer.write_table(tbl)
                rows_written += len(df)
                files_ok += 1

                if i == 1 or i % 100 == 0 or i == len(file_paths):
                    elapsed = time.time() - t0
                    rate = files_ok / elapsed if elapsed > 0 else 0.0
                    print(
                        f"  [WORKER] {subset}/{label} -> {out_path.name}: "
                        f"{i}/{len(file_paths)} files | {rows_written:,} rows | {rate:.1f} files/s",
                        flush=True,
                    )
            except Exception as exc:
                errors.append(f"{p.name}: {type(exc).__name__}: {exc}")
    finally:
        if writer is not None:
            writer.close()

    size_mb = 0.0
    if tmp_path.exists():
        tmp_path.replace(out_path)
        size_mb = out_path.stat().st_size / 1e6

    return {
        "shard": out_path.name,
        "label": label,
        "files_ok": files_ok,
        "rows": rows_written,
        "size_mb": round(size_mb, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "errors": errors,
    }


def _chunk_list(items: list[str], n_chunks: int) -> list[list[str]]:
    if not items:
        return []
    k = max(1, min(n_chunks, len(items)))
    return [items[i::k] for i in range(k)]


def run_smoke_local(out_dir: Path) -> None:
    """Verify zero-IPC ParquetWriter sharding, schema alignment, and JSON summary locally."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_dir = out_dir / "parquet" / "SMOKE-320"
    pq_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for label_id, label in enumerate(("normal", "fault_warning")):
        fake_files = [f"sample_{i:06d}.tsfile" for i in range(1, 21)]
        for w_idx, chunk in enumerate(_chunk_list(fake_files, 2)):
            dest = pq_dir / f"{label}_worker_{w_idx:02d}.parquet"
            tasks.append(("SMOKE-320", label, label_id, chunk, str(dest), True))

    results = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=mp_ctx) as pool:
        for fut in as_completed([pool.submit(_write_worker_shard, t) for t in tasks]):
            results.append(fut.result())

    # Verify Parquet files read back cleanly
    total_rows = 0
    for r in sorted(results, key=lambda x: x["shard"]):
        p = pq_dir / r["shard"]
        tbl = pq.read_table(p)
        assert len(tbl) == r["rows"], f"Row mismatch in {p.name}"
        assert "flight_id" in tbl.column_names and "label" in tbl.column_names
        total_rows += len(tbl)

    summary = {"smoke": True, "shards": len(results), "total_rows": total_rows, "elapsed_s": round(time.time() - t0, 2)}
    (out_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SMOKE PASS] {summary}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/content/pneuma_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/pneuma_out"))
    ap.add_argument("--subsets", nargs="+", default=["ALL"])
    ap.add_argument("--samples-per-label", type=int, default=8)
    ap.add_argument("--dl-workers", type=int, default=64)
    ap.add_argument("--cpu-workers", type=int, default=max(2, (os.cpu_count() or 4)))
    ap.add_argument("--cleanup-raw", action="store_true")
    ap.add_argument("--smoke-local", action="store_true")
    args = ap.parse_args()

    if args.smoke_local:
        run_smoke_local(args.out_dir)
        return

    _ensure_remote_deps()
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    subsets = ALL_SUBSETS if args.subsets == ["ALL"] else args.subsets
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "eda_summary.json"

    print(
        f"[START] subsets={subsets} | auth={bool(token)} | dl_workers={args.dl_workers} | cpu_workers={args.cpu_workers}",
        flush=True,
    )

    report: dict = {"subsets": {}, "totals": {}}
    total_files = total_normal = total_fault = total_bytes = 0
    total_pq_mb = 0.0

    for idx_sub, subset in enumerate(subsets, start=1):
        t0 = time.time()
        print(f"\n[{idx_sub}/{len(subsets)}] === {subset}: DOWNLOADING ===", flush=True)
        snapshot_download(
            repo_id="IndustrialAIGroup/Pneuma",
            repo_type="dataset",
            local_dir=str(args.data_dir),
            allow_patterns=[f"pneuma/{subset}/*/*.tsfile"],
            max_workers=args.dl_workers,
            token=token,
        )
        t_dl = time.time() - t0
        sdir = args.data_dir / "pneuma" / subset
        if not sdir.exists():
            print(f"[WARN] {subset} missing after download!", flush=True)
            continue

        # EDA sample pass
        print(f"[{idx_sub}/{len(subsets)}] === {subset}: EDA (dl={t_dl:.1f}s) ===", flush=True)
        info: dict = {
            "normal_files": 0,
            "fault_warning_files": 0,
            "total_files": 0,
            "total_gb": 0.0,
            "fault_rate_pct": 0.0,
            "columns": [],
            "dtypes": {},
            "schema_variants": 0,
            "samples": [],
            "dl_s": round(t_dl, 1),
            "convert_s": 0.0,
            "parquet_shards": [],
            "parquet_mb": 0.0,
            "parquet_rows": 0,
        }
        sigs = Counter()
        sub_bytes = 0
        worker_tasks = []
        out_pq = args.out_dir / "parquet" / subset
        out_pq.mkdir(parents=True, exist_ok=True)

        for label_id, label in enumerate(("normal", "fault_warning")):
            ldir = sdir / label
            if not ldir.exists():
                continue
            files = sorted(ldir.glob("*.tsfile"))
            info[f"{label}_files"] = len(files)
            sub_bytes += sum(f.stat().st_size for f in files)
            total_files += len(files)
            if label == "normal":
                total_normal += len(files)
            else:
                total_fault += len(files)

            if files:
                idxs = np.unique(
                    np.linspace(0, len(files) - 1, min(args.samples_per_label, len(files)), dtype=int)
                )
                for i in idxs:
                    try:
                        df, meta = read_tsfile_frame(files[i])
                        meta["label"] = label
                        meta["null_frac"] = {
                            c: round(float(df[c].isna().mean()), 4) for c in df.columns if c.lower() != "time"
                        }
                        if "flight_phase" in [c.lower() for c in df.columns]:
                            pcol = next(c for c in df.columns if c.lower() == "flight_phase")
                            meta["flight_phases"] = sorted(
                                pd.to_numeric(df[pcol], errors="coerce").dropna().unique().tolist()
                            )
                        info["samples"].append(meta)
                        sigs[tuple(sorted(meta["columns"]))] += 1
                        if not info["columns"] and meta["columns"]:
                            info["columns"] = meta["columns"]
                            info["dtypes"] = meta["dtypes"]
                    except Exception as exc:
                        info["samples"].append({"file": files[i].name, "label": label, "error": str(exc)})

                # Split evenly across workers; each worker streams straight to its own Parquet shard
                n_shards = max(1, args.cpu_workers // 2) if label == "fault_warning" else args.cpu_workers
                for w_idx, chunk in enumerate(_chunk_list([str(f) for f in files], n_shards)):
                    dest = out_pq / f"{label}_shard_{w_idx:02d}.parquet"
                    worker_tasks.append((subset, label, label_id, chunk, str(dest), False))

        info["total_files"] = info["normal_files"] + info["fault_warning_files"]
        info["total_gb"] = round(sub_bytes / (1024**3), 4)
        total_bytes += sub_bytes
        if info["total_files"]:
            info["fault_rate_pct"] = round(100.0 * info["fault_warning_files"] / info["total_files"], 2)
        info["schema_variants"] = len(sigs)

        # Zero-IPC parallel Parquet conversion
        tc0 = time.time()
        print(
            f"[{idx_sub}/{len(subsets)}] === {subset}: CONVERTING ({len(worker_tasks)} shards, {args.cpu_workers} workers) ===",
            flush=True,
        )
        errors = []
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.cpu_workers, mp_context=mp_ctx) as pool:
            for fut in as_completed([pool.submit(_write_worker_shard, t) for t in worker_tasks]):
                res = fut.result()
                info["parquet_shards"].append(
                    {k: v for k, v in res.items() if k != "errors"}
                )
                info["parquet_mb"] += res["size_mb"]
                info["parquet_rows"] += res["rows"]
                errors.extend(res["errors"])

        info["parquet_mb"] = round(info["parquet_mb"], 2)
        info["convert_s"] = round(time.time() - tc0, 1)
        total_pq_mb += info["parquet_mb"]

        if errors:
            (out_pq / "errors.log").write_text("\n".join(errors), encoding="utf-8")
            print(f"  [WARN] {subset}: {len(errors)} read errors logged", flush=True)

        if args.cleanup_raw:
            shutil.rmtree(sdir, ignore_errors=True)
            print(f"  [CLEANUP] Deleted raw .tsfile for {subset}", flush=True)

        report["subsets"][subset] = info
        report["totals"] = {
            "files": total_files,
            "normal_files": total_normal,
            "fault_warning_files": total_fault,
            "fault_rate_pct": round(100.0 * total_fault / total_files, 2) if total_files else 0.0,
            "raw_gb": round(total_bytes / (1024**3), 4),
            "parquet_mb": round(total_pq_mb, 2),
        }
        summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"[{idx_sub}/{len(subsets)}] DONE {subset} | dl={info['dl_s']}s conv={info['convert_s']}s | "
            f"rows={info['parquet_rows']:,} | parquet={info['parquet_mb']:.1f} MB",
            flush=True,
        )

    print(f"\nALL DONE ({subsets})! Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
