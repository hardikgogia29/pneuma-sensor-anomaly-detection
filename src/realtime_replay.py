"""Real-time causal streaming replay comparing all 3 deployed baselines side by side.

Replays real held-out Test flights (`split == "test"`) strictly causally (prefix `[:t]`,
zero future lookahead) and scores progressive in-flight checkpoints with:
  1. `BaselineAnomalyTransformer` (ONNX Runtime CPU sliding-window latency)
  2. `LightGBM` (causal expanding-prefix physics features)
  3. `nvidia/Kumo-Tabular` (ICL zero-shot, explicit column-name probability lookup)

Thresholds are strictly frozen Normal-Val P95 values from `results/`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
import pyarrow.parquet as pq
import sdm
import torch

from src.bench_tabular import (
    _extract_pos_probs,
    _meta_columns,
    _select_stratified_chronological,
    _slug,
    load_or_extract_features,
)
from src.features import extract_flight_features, get_subset_config
from src.preprocess import PhaseRobustScaler, sanitize_flight_causal


def _load_thresholds(subset: str) -> dict[str, float]:
    sl = _slug(subset)
    at_json = json.loads((Path("results") / f"baseline_at_{sl}.json").read_text(encoding="utf-8"))
    tb_json = json.loads((Path("results") / f"tabular_bench_{sl}.json").read_text(encoding="utf-8"))
    out = {"AT": float(at_json["test_metrics"]["threshold_p95_val"])}
    for m in tb_json["models"]:
        name = m.get("model", "")
        if name == "LightGBM":
            out["LGBM"] = float(m["test_metrics"]["threshold_p95_val"])
        elif "Kumo-Tabular" in name:
            out["KUMO"] = float(m["test_metrics"]["threshold_p95_val"])
    return out


def _pick_test_flights(subset: str, n_each: int = 3, seed: int = 42) -> pd.DataFrame:
    cfg = get_subset_config(subset)
    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    manifest = pd.read_parquet(str(cfg["manifest_path"]))
    manifest = manifest.loc[manifest["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    meta = splits.merge(manifest, on="flight_id", how="inner").sort_values("flight_ordinal")
    te = meta[meta["split"] == "test"]
    rng = np.random.default_rng(seed)
    picked = []
    for lbl in (0, 1):
        pool = te[te["label"] == lbl]
        if len(pool) > n_each:
            # Spread across early / mid / late test window
            idx = np.linspace(0, len(pool) - 1, n_each, dtype=int)
            picked.append(pool.iloc[idx])
        else:
            picked.append(pool)
    _ = rng
    return pd.concat(picked).sort_values("flight_ordinal").reset_index(drop=True)


def run_replay(subset: str = "320-DIFF", n_each: int = 3, kumo_ctx_cap: int = 1200) -> dict[str, object]:
    t_start = time.perf_counter()
    cfg = get_subset_config(subset)
    sl = _slug(subset)
    feature_cols: list[str] = list(cfg["feature_cols"])  # type: ignore[arg-type]
    taus = _load_thresholds(subset)

    print(f"\n[REPLAY] Subset={subset} | Frozen Val-P95 Thresholds: {taus}", flush=True)

    # 1. Load ONNX Runtime session + fit frozen Normal-Train PhaseRobustScaler for AT
    onnx_path = Path("artifacts") / f"baseline_at_{sl}.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    seq_len = int(sess.get_inputs()[0].shape[1])

    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    manifest = pd.read_parquet(str(cfg["manifest_path"]))
    manifest = manifest.loc[manifest["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    meta = splits.merge(manifest, on="flight_id", how="inner").sort_values("flight_ordinal")
    pf = pq.ParquetFile(str(cfg["parquet_path"]))

    tr_norm = meta[(meta["split"] == "train") & (meta["label"] == 0)]
    fit_step = max(1, len(tr_norm) // 200)
    fit_chunks = []
    for i, rg in enumerate(tr_norm["dedup_rg_idx"].to_numpy()):
        if i % fit_step != 0:
            continue
        raw = pf.read_row_group(int(rg)).to_pandas()
        clean = sanitize_flight_causal(raw, subset)
        keep = ["flight_phase", *feature_cols, *(c for c in clean.columns if c.endswith("_active"))]
        fit_chunks.append(clean[keep].iloc[::25])
    scaler = PhaseRobustScaler(feature_cols).fit(pd.concat(fit_chunks, ignore_index=True))
    del fit_chunks

    # 2. Load LightGBM booster & cached train context for NVIDIA Kumo-Tabular
    booster = lgb.Booster(model_file=str(Path("artifacts") / f"lgbm_{sl}.txt"))
    feat_df = load_or_extract_features(subset)
    tab_cols = _meta_columns(feat_df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx_raw = _select_stratified_chronological(feat_df[feat_df["split"] == "train"], cap=kumo_ctx_cap, seed=42)
    ctx_df = ctx_raw[tab_cols + ["label"]].copy()
    ctx_df["label"] = ctx_df["label"].map({0: "normal", 1: "fault_warning"})
    stypes = sdm.infer_stypes(ctx_df, overrides={"label": "categorical"})
    x_stypes = {k: v for k, v in stypes.items() if k != "label"}
    ctx_t = sdm.TableTensor.from_pandas(df=ctx_df, stypes=stypes, device=device)
    kumo = sdm.models.KumoTabular(task="classification", device=device)

    # 3. Replay each held-out Test flight causally at progressive checkpoints
    flights = _pick_test_flights(subset, n_each=n_each)
    fractions = (0.15, 0.35, 0.55, 0.75, 1.00)
    flight_traces = []

    for f_idx, row in enumerate(flights.itertuples(index=False), start=1):
        raw = pf.read_row_group(int(row.dedup_rg_idx)).to_pandas()
        n_rows = len(raw)
        label_str = "FAULT" if int(row.label) == 1 else "NORMAL"
        print(
            f"\n--- Flight {f_idx}/{len(flights)}: {row.flight_id} | TRUE={label_str} | "
            f"dur={row.duration_s/60:.1f} min ({n_rows} ticks @ 1 Hz) ---",
            flush=True,
        )
        print(
            f"  {'elapsed':>8} | {'AT(ONNX)':>10} {'ms':>6} | {'LightGBM':>10} {'ms':>6} | {'Kumo-ICL':>10} {'ms':>7}",
            flush=True,
        )

        # Pre-sanitize full flight causally (each tick t only depends on <= t)
        clean_full = sanitize_flight_causal(raw, subset)
        sc_full = scaler.transform(clean_full[feature_cols + ["flight_phase"]])[feature_cols].to_numpy(dtype=np.float32)
        np.nan_to_num(sc_full, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(sc_full, -10.0, 10.0, out=sc_full)

        checkpoints = []
        for frac in fractions:
            end = max(seq_len, round(frac * n_rows))
            end = min(end, n_rows)
            elapsed_min = round(end / 60.0, 1)

            # (A) BaselineAnomalyTransformer ONNX sliding window at tail [:end]
            win = np.expand_dims(sc_full[end - seq_len : end], axis=0)
            t0 = time.perf_counter()
            at_score = float(np.asarray(sess.run(None, {in_name: win})[0]).reshape(-1)[0])
            at_ms = (time.perf_counter() - t0) * 1000.0
            at_flag = at_score >= taus["AT"]

            # (B) Causal prefix feature vector from raw[:end] ONLY (zero future lookahead)
            f_vec = extract_flight_features(raw.iloc[:end], subset)
            q_df = pd.DataFrame([{c: f_vec.get(c, 0.0) for c in tab_cols}])

            t1 = time.perf_counter()
            lgb_score = float(booster.predict(q_df)[0])
            lgb_ms = (time.perf_counter() - t1) * 1000.0
            lgb_flag = lgb_score >= taus["LGBM"]

            # (C) NVIDIA Kumo-Tabular ICL zero-shot live query on same prefix
            t2 = time.perf_counter()
            q_t = sdm.TableTensor.from_pandas(df=q_df, stypes=x_stypes, device=device)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                preds = kumo(
                    x_context=ctx_t.drop_columns("label"),
                    y_context=ctx_t["label"],
                    x_query=q_t,
                    num_estimators=8,
                )
            kumo_score = float(_extract_pos_probs(preds, pos_col="fault_warning")[0])
            kumo_ms = (time.perf_counter() - t2) * 1000.0
            kumo_flag = kumo_score >= taus["KUMO"]

            print(
                f"  {elapsed_min:6.1f}m  | {at_score:8.4f}{'!' if at_flag else ' '} {at_ms:5.2f} | "
                f"{lgb_score:8.4f}{'!' if lgb_flag else ' '} {lgb_ms:5.2f} | "
                f"{kumo_score:8.4f}{'!' if kumo_flag else ' '} {kumo_ms:6.1f}",
                flush=True,
            )
            checkpoints.append(
                {
                    "frac": frac,
                    "elapsed_min": elapsed_min,
                    "at_score": round(at_score, 5),
                    "at_flag": bool(at_flag),
                    "at_ms": round(at_ms, 2),
                    "lgbm_score": round(lgb_score, 5),
                    "lgbm_flag": bool(lgb_flag),
                    "lgbm_ms": round(lgb_ms, 2),
                    "kumo_score": round(kumo_score, 5),
                    "kumo_flag": bool(kumo_flag),
                    "kumo_ms": round(kumo_ms, 2),
                }
            )

        flight_traces.append(
            {
                "flight_id": str(row.flight_id),
                "true_label": int(row.label),
                "duration_min": round(float(row.duration_s) / 60.0, 1),
                "checkpoints": checkpoints,
            }
        )

    out = {
        "subset": subset,
        "device_kumo": str(device),
        "kumo_ctx_n": len(ctx_df),
        "thresholds_val_p95": taus,
        "flights": flight_traces,
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
    }
    out_path = Path("results") / f"realtime_replay_{sl}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[REPLAY SAVED] {out_path} ({out['total_runtime_s']}s)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="320-DIFF")
    parser.add_argument("--n-each", type=int, default=3)
    args = parser.parse_args()
    run_replay(subset=args.subset, n_each=args.n_each)


if __name__ == "__main__":
    main()
