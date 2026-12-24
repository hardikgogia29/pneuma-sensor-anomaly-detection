"""End-to-end hardened alarm accuracy audit across ALL 1,379 blind Test flights of 320-DIFF.

Tests the REAL hardened serving path (`src/serve.py` + `manifest_320_diff.json` SHA-256 check
+ frozen `scaler_320_diff.json` + `AlarmStateMachine`) and reports exact confusion matrix
(TP, FP, TN, FN), Precision, Recall, F1, Balanced Accuracy, Raw Accuracy, FA/100FH, and
streaming latency (p50/p95/p99) for:
  1. `BaselineAnomalyTransformer` (ONNX via `create_app`, raw `dwell=1` vs `dwell=2` hysteresis)
  2. `LightGBM` (full 1,379 Test flights at `Val-P95`, `Val-P98`, `Val-P99`)
  3. `nvidia/Kumo-Tabular-Small` (full 1,379 Test flights at `Val-P95`, `Val-P98`, `Val-P99`)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sdm
import torch
from fastapi.testclient import TestClient

from src.bench_tabular import (
    _extract_pos_probs,
    _meta_columns,
    _select_stratified_chronological,
    load_or_extract_features,
)
from src.features import get_subset_config
from src.metrics import false_alarms_per_100_fh
from src.preprocess import PhaseRobustScaler, sanitize_flight_causal
from src.serve import create_app


def _alarm_stats(y: np.ndarray, pred: np.ndarray, durations_s: np.ndarray, label: str) -> dict[str, object]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(pred, dtype=int)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    acc = (tp + tn) / max(1, len(y))
    bal_acc = 0.5 * (rec + spec)
    norm_fh = float(durations_s[y == 0].sum()) / 3600.0
    fa_100 = 100.0 * fp / max(1e-12, norm_fh)
    return {
        "setting": label,
        "n_flights": len(y),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
        "fa_per_100_fh": round(fa_100, 3),
    }


def _print_row(row: dict[str, object]) -> None:
    print(
        f"  {row['setting']:34s} | TP={row['tp']:3d} FP={row['fp']:3d} TN={row['tn']:4d} FN={row['fn']:3d} | "
        f"Acc={row['accuracy']:.3f} BalAcc={row['balanced_accuracy']:.3f} "
        f"Prec={row['precision']:.3f} Rec={row['recall']:.3f} F1={row['f1']:.3f} "
        f"FA/100FH={row['fa_per_100_fh']:5.2f}",
        flush=True,
    )


def main() -> None:
    subset = "320-DIFF"
    cfg = get_subset_config(subset)
    feature_cols: list[str] = list(cfg["feature_cols"])  # type: ignore[arg-type]

    manifest_path = Path("artifacts/manifest_320_diff.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scaler = PhaseRobustScaler.load(manifest["scaler_path"])
    seq_len = int(manifest["seq_len"])
    tau_at = float(manifest["threshold_p95_val"])

    print(f"[ALARM AUDIT] Loaded manifest SHA-256={manifest['onnx_sha256'][:12]}... | tau_p95={tau_at:.5f}", flush=True)

    # 1. Hardened FastAPI /score_window alarm evaluation on ALL 1,379 Test flights (8 windows/flight)
    app_d1 = create_app(manifest_path=manifest_path, allow_threshold_override=False, dwell_ticks=1)
    app_d2 = create_app(manifest_path=manifest_path, allow_threshold_override=False, dwell_ticks=2)
    c1 = TestClient(app_d1)
    c2 = TestClient(app_d2)
    assert c1.get("/readyz").status_code == 200
    assert c2.get("/readyz").status_code == 200

    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    fman = pd.read_parquet(str(cfg["manifest_path"]))
    fman = fman.loc[fman["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    te_meta = (
        splits[splits["split"] == "test"]
        .merge(fman, on="flight_id", how="inner")
        .sort_values("flight_ordinal")
        .reset_index(drop=True)
    )
    pf = pq.ParquetFile(str(cfg["parquet_path"]))

    at_labels, at_durs, at_pred_d1, at_pred_d2, at_lats = [], [], [], [], []
    for i, r in enumerate(te_meta.itertuples(index=False), start=1):
        raw = pf.read_row_group(int(r.dedup_rg_idx)).to_pandas()
        clean = sanitize_flight_causal(raw, subset)
        sc = scaler.transform(clean[feature_cols + ["flight_phase"]])[feature_cols].to_numpy(dtype=np.float32)
        np.nan_to_num(sc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(sc, -10.0, 10.0, out=sc)
        if len(sc) < seq_len:
            continue
        stride = max(1, (len(sc) - seq_len) // 8)
        starts = np.arange(0, len(sc) - seq_len + 1, stride, dtype=np.int64)[:8]

        hit_d1 = False
        hit_d2 = False
        for s in starts:
            win_list = sc[s : s + seq_len].tolist()
            t0 = time.perf_counter()
            resp1 = c1.post("/score_window", json={"flight_id": str(r.flight_id), "window": win_list})
            at_lats.append((time.perf_counter() - t0) * 1000.0)
            assert resp1.status_code == 200
            if resp1.json()["is_anomaly"]:
                hit_d1 = True
            resp2 = c2.post("/score_window", json={"flight_id": str(r.flight_id), "window": win_list})
            assert resp2.status_code == 200
            if resp2.json()["is_anomaly"]:
                hit_d2 = True

        at_labels.append(int(r.label))
        at_durs.append(float(r.duration_s))
        at_pred_d1.append(int(hit_d1))
        at_pred_d2.append(int(hit_d2))
        if i % 400 == 0 or i == len(te_meta):
            print(f"  [ONNX TEST] {i}/{len(te_meta)} flights scored via /score_window", flush=True)

    at_y = np.array(at_labels)
    at_d = np.array(at_durs)
    print("\n=== ALARM ACCURACY ON FULL 320-DIFF BLIND TEST SET ===", flush=True)
    results_rows = [
        _alarm_stats(at_y, np.array(at_pred_d1), at_d, "AT(ONNX) raw (dwell=1, Val-P95)"),
        _alarm_stats(at_y, np.array(at_pred_d2), at_d, "AT(ONNX) hyst (dwell=2, Val-P95)"),
    ]
    for row in results_rows:
        _print_row(row)

    # 2. LightGBM on FULL 1,379 Test flights at Val-P95 / P98 / P99
    feat_df = load_or_extract_features(subset)
    tab_cols = _meta_columns(feat_df)
    va_n = feat_df[(feat_df["split"] == "val") & (feat_df["label"] == 0)]
    te_df = feat_df[feat_df["split"] == "test"]
    booster = lgb.Booster(model_file="artifacts/lgbm_320_diff.txt")
    va_lgb = booster.predict(va_n[tab_cols])
    te_lgb = booster.predict(te_df[tab_cols])
    for pct in (95, 98, 99):
        tau = float(np.percentile(va_lgb, pct))
        r = _alarm_stats(te_df["label"], te_lgb >= tau, te_df["duration_s"], f"LightGBM (Val-P{pct}, tau={tau:.3f})")
        results_rows.append(r)
        _print_row(r)

    # 3. Kumo-Tabular-Small on FULL 1,379 Test flights at Val-P95 / P98 / P99
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx_raw = _select_stratified_chronological(feat_df[feat_df["split"] == "train"], cap=1200, seed=42)
    ctx_df = ctx_raw[tab_cols + ["label"]].copy()
    ctx_df["label"] = ctx_df["label"].map({0: "normal", 1: "fault_warning"})
    stypes = sdm.infer_stypes(ctx_df, overrides={"label": "categorical"})
    x_stypes = {k: v for k, v in stypes.items() if k != "label"}
    ctx_t = sdm.TableTensor.from_pandas(df=ctx_df, stypes=stypes, device=device)
    kumo = sdm.models.KumoTabular(task="classification", size="small", device=device)

    def _score_kumo(sub_df: pd.DataFrame) -> np.ndarray:
        out = np.empty(len(sub_df), dtype=np.float64)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            for st in range(0, len(sub_df), 512):
                qt = sdm.TableTensor.from_pandas(df=sub_df.iloc[st : st + 512][tab_cols].copy(), stypes=x_stypes, device=device)
                preds = kumo(x_context=ctx_t.drop_columns("label"), y_context=ctx_t["label"], x_query=qt, num_estimators=8)
                out[st : st + 512] = _extract_pos_probs(preds, pos_col="fault_warning")
        return out

    va_kumo = _score_kumo(va_n)
    te_kumo = _score_kumo(te_df)
    for pct in (95, 98, 99):
        tau = float(np.percentile(va_kumo, pct))
        r = _alarm_stats(te_df["label"], te_kumo >= tau, te_df["duration_s"], f"Kumo-Small (Val-P{pct}, tau={tau:.3f})")
        results_rows.append(r)
        _print_row(r)

    _ = false_alarms_per_100_fh
    lat_summary = {
        "http_e2e_p50_ms": round(float(np.percentile(at_lats, 50)), 3),
        "http_e2e_p95_ms": round(float(np.percentile(at_lats, 95)), 3),
        "http_e2e_p99_ms": round(float(np.percentile(at_lats, 99)), 3),
    }
    print(f"\n[HTTP E2E /score_window LATENCY] {lat_summary}", flush=True)

    out_path = Path("results/hardened_alarm_accuracy_320_diff.json")
    out_path.write_text(
        json.dumps({"subset": subset, "onnx_sha256": manifest["onnx_sha256"], "http_latency": lat_summary, "rows": results_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
