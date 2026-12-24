"""Generalized BaselineAnomalyTransformer trainer, evaluator & ONNX exporter for ALL 9 subsets.

Follows strict Pneuma leakage-free rules:
  - Trains ONLY on `split == "train"` & `label == 0` (ALL Normal Train flights by default!).
  - Fits `PhaseRobustScaler` strictly on Normal Train rows (auto-masking B787 offline CACs).
  - Calibrates alert threshold strictly on Normal-Val (`val` normal, or chronological tail 10%
    of `train` normal for walk-forward subsets `320-HPV` & `321-DIFF`).
  - Evaluates blind on FULL `split == "test"`, `audit_contemp_normal`, `audit_duration_matched`
    (`777-PRSOV`), and `late_normal_holdout` (`320-HPV`, `321-DIFF`).
  - Exports ONNX artifact + measures ORT p50/p95 latency.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.features import get_subset_config
from src.metrics import evaluate_predictions, false_alarms_per_100_fh
from src.models.baseline_at import BaselineAnomalyTransformer, ONNXScoreWrapper
from src.preprocess import PhaseRobustScaler, sanitize_flight_causal


def _slug(subset: str) -> str:
    return subset.lower().replace("-", "_")


def sample_windows(
    arr: np.ndarray,
    seq_len: int,
    max_windows: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample fixed-length contiguous sliding windows from a sanitized flight array."""
    n = len(arr)
    if n < seq_len:
        return np.empty((0, seq_len, arr.shape[1]), dtype=np.float32)
    stride = max(1, (n - seq_len) // max(1, max_windows))
    starts = np.arange(0, n - seq_len + 1, stride, dtype=np.int64)
    if len(starts) > max_windows:
        starts = rng.choice(starts, size=max_windows, replace=False)
        starts.sort()
    return np.stack([arr[s : s + seq_len] for s in starts], axis=0).astype(np.float32)


def _benchmark_onnx_latency(onnx_path: Path, seq_len: int, n_features: int, n_runs: int = 50) -> dict[str, float]:
    from src.serve import build_deterministic_ort_session

    sess = build_deterministic_ort_session(onnx_path, intra_threads=1, inter_threads=1)
    dummy = np.random.randn(1, seq_len, n_features).astype(np.float32)
    # Warmup to eliminate cold-start spike
    for _ in range(10):
        sess.run(None, {"window": dummy})
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {"window": dummy})
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "cpu_p50_ms": round(float(np.percentile(times, 50)), 3),
        "cpu_p95_ms": round(float(np.percentile(times, 95)), 3),
        "cpu_p99_ms": round(float(np.percentile(times, 99)), 3),
    }


def _pool_scores(arr: np.ndarray, pool: str) -> float:
    if pool == "mean":
        return float(np.mean(arr))
    if pool == "max":
        return float(np.max(arr))
    if pool == "p95":
        return float(np.percentile(arr, 95))
    return float(np.percentile(arr, 90))


def main() -> dict:
    parser = argparse.ArgumentParser(description="Train BaselineAnomalyTransformer on any Pneuma subset")
    parser.add_argument("--subset", default="320-DIFF")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--max-train-flights", type=int, default=0, help="0 = ALL Normal Train flights")
    parser.add_argument("--max-val-flights", type=int, default=0, help="0 = ALL Normal Val flights")
    parser.add_argument("--max-test-flights", type=int, default=0, help="0 = ALL Test flights")
    parser.add_argument("--windows-train", type=int, default=4)
    parser.add_argument("--windows-eval", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--e-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pool", choices=["p90", "p95", "mean", "max"], default="p90")
    parser.add_argument("--scaler-sample-stride", type=int, default=25)
    parser.add_argument("--no-export-onnx", action="store_true")
    parser.add_argument("--skip-late-normal", action="store_true")
    parser.add_argument("--out-suffix", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    subset = args.subset
    cfg = get_subset_config(subset)
    feature_cols: list[str] = list(cfg["feature_cols"])  # type: ignore[arg-type]

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[INFO] Device={device} | Subset={subset} | features={len(feature_cols)} | "
        f"seq_len={args.seq_len} | d_model={args.d_model} | epochs={args.epochs}",
        flush=True,
    )

    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    manifest = pd.read_parquet(str(cfg["manifest_path"]))
    manifest = manifest.loc[manifest["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    meta = splits.merge(manifest, on="flight_id", how="inner").sort_values("flight_ordinal").reset_index(drop=True)
    pf = pq.ParquetFile(str(cfg["parquet_path"]))

    tr_all = meta[(meta["split"] == "train") & (meta["label"] == 0)]
    va_all = meta[(meta["split"] == "val") & (meta["label"] == 0)]
    cal_source = "val_normal"
    if len(va_all) == 0:
        # Walk-forward subsets: hold out chronological last 10% of Normal Train for threshold calibration
        k_cal = max(20, int(0.10 * len(tr_all)))
        va_all = tr_all.iloc[-k_cal:]
        tr_all = tr_all.iloc[:-k_cal]
        cal_source = "train_tail_10pct_normal"

    te_all = meta[meta["split"] == "test"]
    ln_all = meta[meta["split"] == "late_normal_holdout"]

    def _maybe_cap(df_s: pd.DataFrame, k: int) -> pd.DataFrame:
        if k <= 0 or len(df_s) <= k:
            return df_s
        return df_s.iloc[np.linspace(0, len(df_s) - 1, k, dtype=int)]

    tr_df = _maybe_cap(tr_all, args.max_train_flights)
    va_df = _maybe_cap(va_all, args.max_val_flights)
    te_df = _maybe_cap(te_all, args.max_test_flights)

    print(
        f"[DATA] Train N={len(tr_df)}/{len(tr_all)} | Cal N ({cal_source})={len(va_df)}/{len(va_all)} | "
        f"Test={len(te_df)}/{len(te_all)} (fault={int(te_df['label'].sum())}, prev={100*te_df['label'].mean():.2f}%) | "
        f"LateN={len(ln_all)}",
        flush=True,
    )

    # 1. Fit PhaseRobustScaler strictly on Normal Train rows (bounded RAM via strided sub-rows)
    fit_chunks = []
    fit_step = max(1, len(tr_df) // 800)  # cap scaler fit to ~800 evenly spaced normal flights for RAM safety
    for i, rg_idx in enumerate(tr_df["dedup_rg_idx"].to_numpy()):
        if i % fit_step != 0:
            continue
        raw = pf.read_row_group(int(rg_idx)).to_pandas()
        clean = sanitize_flight_causal(raw, subset)
        keep_cols = ["flight_phase", *feature_cols]
        # Preserve B787 active-CAC mask columns for PhaseRobustScaler auto-masking
        keep_cols += [c for c in clean.columns if c.endswith("_active")]
        fit_chunks.append(clean[keep_cols].iloc[:: args.scaler_sample_stride])

    scaler = PhaseRobustScaler(feature_cols).fit(pd.concat(fit_chunks, ignore_index=True))
    del fit_chunks
    print(f"[SCALER] Fit complete on Normal Train ({subset})", flush=True)

    # 2. Extract training windows across ALL Normal Train flights
    tr_wins = []
    for i, rg_idx in enumerate(tr_df["dedup_rg_idx"].to_numpy(), start=1):
        raw = pf.read_row_group(int(rg_idx)).to_pandas()
        clean = sanitize_flight_causal(raw, subset)
        sc = scaler.transform(clean[feature_cols + ["flight_phase"]])[feature_cols].to_numpy(dtype=np.float32)
        np.nan_to_num(sc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(sc, -10.0, 10.0, out=sc)
        w = sample_windows(sc, seq_len=args.seq_len, max_windows=args.windows_train, rng=rng)
        if len(w):
            tr_wins.append(w)
        if i % 1000 == 0 or i == len(tr_df):
            print(f"  [WIN] Train windows extracted: {i}/{len(tr_df)} flights", flush=True)

    x_train = np.concatenate(tr_wins, axis=0)
    del tr_wins
    print(f"[TRAIN] Built {len(x_train):,} windows of shape ({args.seq_len}, {len(feature_cols)})", flush=True)

    # 3. Train BaselineAnomalyTransformer (MSE reconstruction on Normal Train)
    model = BaselineAnomalyTransformer(
        n_features=len(feature_cols),
        d_model=args.d_model,
        d_ff=args.d_ff,
        e_layers=args.e_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train)), batch_size=args.batch_size, shuffle=True)

    loss_history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for (bx,) in loader:
            bx = bx.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            _, score = model(bx)
            loss = score.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item()) * len(bx)
        ep_loss /= len(x_train)
        loss_history.append(round(ep_loss, 6))
        print(f"  epoch {ep:02d}/{args.epochs} | train_loss={ep_loss:.5f}", flush=True)

    del x_train
    model.eval()

    def score_flight_df(df_sub: pd.DataFrame, tag: str) -> pd.DataFrame:
        rows_out = []
        with torch.no_grad():
            for i, row in enumerate(df_sub.itertuples(index=False), start=1):
                raw = pf.read_row_group(int(row.dedup_rg_idx)).to_pandas()
                clean = sanitize_flight_causal(raw, subset)
                sc = scaler.transform(clean[feature_cols + ["flight_phase"]])[feature_cols].to_numpy(dtype=np.float32)
                np.nan_to_num(sc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                np.clip(sc, -10.0, 10.0, out=sc)
                w = sample_windows(sc, seq_len=args.seq_len, max_windows=args.windows_eval, rng=rng)
                if len(w) == 0:
                    continue
                bx = torch.from_numpy(w).to(device)
                _, sc_vec = model(bx)
                score_val = _pool_scores(sc_vec.cpu().numpy(), args.pool)
                rows_out.append(
                    {
                        "flight_id": row.flight_id,
                        "label": int(row.label),
                        "duration_s": float(row.duration_s),
                        "score": score_val,
                        "audit_contemp_normal": bool(getattr(row, "audit_contemp_normal", False)),
                        "audit_duration_matched": bool(getattr(row, "audit_duration_matched", False)),
                    }
                )
                if i % 500 == 0 or i == len(df_sub):
                    print(f"  [SCORE] {tag}: {i}/{len(df_sub)}", flush=True)
        return pd.DataFrame(rows_out)

    # 4. Score Normal-Val calibration + full Test + optional late_normal_holdout
    va_scored = score_flight_df(va_df, "val_norm")
    te_scored = score_flight_df(te_df, "test")

    va_norm_scores = va_scored["score"].to_numpy()
    metrics_test = evaluate_predictions(
        te_scored["label"], te_scored["score"], durations_s=te_scored["duration_s"], val_normal_scores=va_norm_scores
    )

    result: dict[str, object] = {
        "model": "BaselineAnomalyTransformer (Pneuma paper #1 unsupervised AD)",
        "subset": subset,
        "full_dataset": args.max_train_flights == 0 and args.max_test_flights == 0,
        "device": str(device),
        "n_features": len(feature_cols),
        "seq_len": args.seq_len,
        "d_model": args.d_model,
        "d_ff": args.d_ff,
        "e_layers": args.e_layers,
        "n_heads": args.n_heads,
        "dropout": args.dropout,
        "lr": args.lr,
        "pool": args.pool,
        "windows_train": args.windows_train,
        "windows_eval": args.windows_eval,
        "train_flights_normal": len(tr_df),
        "calibration_source": cal_source,
        "calibration_n": len(va_scored),
        "epochs": args.epochs,
        "loss_history": loss_history,
        "test_metrics": metrics_test,
    }

    # audit_contemp_normal slice
    cn_df = te_scored[(te_scored["label"] == 1) | te_scored["audit_contemp_normal"]]
    if len(cn_df) > 0 and cn_df["label"].nunique() == 2:
        result["audit_contemp_normal"] = evaluate_predictions(
            cn_df["label"], cn_df["score"], durations_s=cn_df["duration_s"], val_normal_scores=va_norm_scores
        )

    # audit_duration_matched (777-PRSOV)
    dm_df = te_scored[te_scored["audit_duration_matched"]]
    if len(dm_df) > 0 and dm_df["label"].nunique() == 2:
        result["audit_duration_matched"] = evaluate_predictions(
            dm_df["label"], dm_df["score"], durations_s=dm_df["duration_s"], val_normal_scores=va_norm_scores
        )

    # late_normal_holdout (320-HPV, 321-DIFF)
    if not args.skip_late_normal and len(ln_all) > 0:
        ln_scored = score_flight_df(ln_all, "late_normal_holdout")
        tau = float(np.percentile(va_norm_scores, 95.0))
        result["late_normal_holdout"] = {
            "n_samples": len(ln_scored),
            "total_fh": round(float(ln_scored["duration_s"].sum()) / 3600.0, 2),
            "threshold_p95_val": round(tau, 6),
            "fa_per_100_fh": round(
                false_alarms_per_100_fh(ln_scored["label"], ln_scored["score"], ln_scored["duration_s"], tau), 4
            ),
            "mean_score": round(float(ln_scored["score"].mean()), 5),
            "p95_score": round(float(np.percentile(ln_scored["score"], 95)), 5),
        }

    # 5. Optional ONNX export + parity gate + scaler/manifest bundling
    if not args.no_export_onnx:
        import onnx

        from src.serve import build_deterministic_ort_session, sha256_file

        art_dir = Path("artifacts")
        art_dir.mkdir(exist_ok=True)
        slug = _slug(subset)
        onnx_path = art_dir / f"baseline_at_{slug}{args.out_suffix}.onnx"
        scaler_path = art_dir / f"scaler_{slug}{args.out_suffix}.json"
        manifest_out_path = art_dir / f"manifest_{slug}{args.out_suffix}.json"

        # C1: Persist exact Normal-Train PhaseRobustScaler alongside the ONNX artifact
        scaler.save(scaler_path)

        wrapper = ONNXScoreWrapper(model.cpu()).eval()
        dummy = torch.randn(1, args.seq_len, len(feature_cols), dtype=torch.float32)
        with torch.no_grad():
            torch_ref = wrapper(dummy).numpy()
        torch.onnx.export(
            wrapper,
            dummy,
            str(onnx_path),
            input_names=["window"],
            output_names=["score"],
            dynamic_axes={"window": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        # H1: Structural check + PyTorch-vs-ORT numerical parity gate
        onnx.checker.check_model(onnx.load(str(onnx_path)))
        ort_sess = build_deterministic_ort_session(onnx_path, intra_threads=1, inter_threads=1)
        ort_ref = ort_sess.run(None, {"window": dummy.numpy()})[0]
        max_abs_diff = float(np.max(np.abs(torch_ref - ort_ref)))
        if max_abs_diff >= 1e-3:
            raise RuntimeError(f"ONNX parity gate failed: max_abs_diff={max_abs_diff}")

        onnx_sha = sha256_file(onnx_path)
        manifest_payload = {
            "subset": subset,
            "onnx_path": str(onnx_path),
            "onnx_sha256": onnx_sha,
            "scaler_path": str(scaler_path),
            "seq_len": args.seq_len,
            "n_features": len(feature_cols),
            "feature_cols": feature_cols,
            "threshold_p95_val": metrics_test.get("threshold_p95_val"),
            "clip_range": [-10.0, 10.0],
            "parity_max_abs_diff": round(max_abs_diff, 8),
        }
        manifest_out_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

        result["onnx_path"] = str(onnx_path)
        result["onnx_sha256"] = onnx_sha
        result["scaler_path"] = str(scaler_path)
        result["manifest_path"] = str(manifest_out_path)
        result["parity_max_abs_diff"] = round(max_abs_diff, 8)
        result["onnx_kb"] = round(onnx_path.stat().st_size / 1024, 1)
        result["onnx_latency"] = _benchmark_onnx_latency(onnx_path, args.seq_len, len(feature_cols))

    result["runtime_s"] = round(time.perf_counter() - t0, 2)
    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)
    out_json = res_dir / f"baseline_at_{_slug(subset)}{args.out_suffix}.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n[BASELINE DONE] {out_json}", flush=True)
    print(
        f"  AUROC={metrics_test.get('auroc')} AUPRC={metrics_test.get('auprc')} "
        f"P@R10_fc={metrics_test.get('p_at_r10_fc')} FA/100FH={metrics_test.get('fa_per_100_fh')} "
        f"({result['runtime_s']}s)",
        flush=True,
    )
    return result


if __name__ == "__main__":
    main()
