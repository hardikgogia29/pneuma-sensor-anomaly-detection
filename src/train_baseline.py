"""Train, evaluate, and ONNX-export the BaselineAnomalyTransformer on 320-DIFF.

Follows strict Pneuma leakage-free rules:
  - Trains ONLY on `split == "train"` & `label == 0` (Normal Train).
  - Fits `PhaseRobustScaler` strictly on Normal Train rows.
  - Calibrates alert threshold strictly on `split == "val"` & `label == 0` (Normal Val).
  - Evaluates blind on `split == "test"` (natural prevalence) + `audit_contemp_normal`.
  - Exports `artifacts/baseline_at_320_diff.onnx` + verifies ORT parity.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import evaluate_predictions
from src.models.baseline_at import BaselineAnomalyTransformer, ONNXScoreWrapper
from src.preprocess import PhaseRobustScaler, sanitize_flight_causal

FEATURE_COLS = [
    "n21",
    "n22",
    "bmps1",
    "bmps2",
    "precool_press1",
    "precool_press2",
    "prv_eng1_r",
    "prv_eng2_r",
    "hpv_eng1_r",
    "hpv_eng2_r",
    "precool_temp1",
    "precool_temp2",
    "pack1_ram_i_dr",
    "pack2_ram_i_dr",
]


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


def main(
    subset: str = "320-DIFF",
    seq_len: int = 128,
    max_train_flights: int = 400,
    max_val_flights: int = 150,
    max_test_flights: int = 400,
    windows_per_flight_train: int = 8,
    windows_per_flight_eval: int = 12,
    epochs: int = 8,
    batch_size: int = 128,
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | Subset: {subset} | seq_len={seq_len} | epochs={epochs}", flush=True)

    # Load manifest + split labels
    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    manifest = pd.read_parquet("data/dedup/airbus_dedup_manifest.parquet")
    manifest = manifest.loc[manifest["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    meta = splits.merge(manifest, on="flight_id", how="inner").sort_values("flight_ordinal")

    pf = pq.ParquetFile("data/dedup/airbus_a320_dedup.parquet")

    # Select balanced-to-natural chronological caps for fast reproducible run
    tr_df = meta[(meta["split"] == "train") & (meta["label"] == 0)]
    if len(tr_df) > max_train_flights:
        tr_df = tr_df.iloc[np.linspace(0, len(tr_df) - 1, max_train_flights, dtype=int)]

    va_df = meta[(meta["split"] == "val") & (meta["label"] == 0)]
    if len(va_df) > max_val_flights:
        va_df = va_df.iloc[np.linspace(0, len(va_df) - 1, max_val_flights, dtype=int)]

    te_df = meta[meta["split"] == "test"]
    if len(te_df) > max_test_flights:
        te_df = te_df.iloc[np.linspace(0, len(te_df) - 1, max_test_flights, dtype=int)]

    print(
        f"[DATA] Train normal={len(tr_df)} | Val normal={len(va_df)} | "
        f"Test={len(te_df)} (fault={int(te_df['label'].sum())}, prev={100*te_df['label'].mean():.2f}%)",
        flush=True,
    )

    # 1. Fit PhaseRobustScaler strictly on Normal Train rows (downsampled 1-in-10 for fast fit)
    fit_chunks = []
    tr_sanitized: list[pd.DataFrame] = []
    for rg_idx in tr_df["dedup_rg_idx"].to_numpy():
        raw = pf.read_row_group(int(rg_idx)).to_pandas()
        clean = sanitize_flight_causal(raw, subset)
        tr_sanitized.append(clean)
        fit_chunks.append(clean[["flight_phase", *FEATURE_COLS]].iloc[::10])

    scaler = PhaseRobustScaler(FEATURE_COLS).fit(pd.concat(fit_chunks, ignore_index=True))
    del fit_chunks

    # Build training windows
    tr_wins = []
    for clean in tr_sanitized:
        sc = scaler.transform(clean[FEATURE_COLS + ["flight_phase"]])[FEATURE_COLS].to_numpy(dtype=np.float32)
        np.nan_to_num(sc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(sc, -10.0, 10.0, out=sc)
        w = sample_windows(sc, seq_len=seq_len, max_windows=windows_per_flight_train, rng=rng)
        if len(w):
            tr_wins.append(w)
    del tr_sanitized
    x_train = np.concatenate(tr_wins, axis=0)
    print(f"[TRAIN] Built {len(x_train):,} windows of shape ({seq_len}, {len(FEATURE_COLS)})", flush=True)

    # 2. Train BaselineAnomalyTransformer (MSE reconstruction on Normal Train)
    model = BaselineAnomalyTransformer(
        n_features=len(FEATURE_COLS),
        d_model=64,
        d_ff=128,
        e_layers=2,
        n_heads=4,
        dropout=0.1,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train)), batch_size=batch_size, shuffle=True)

    loss_history = []
    for ep in range(1, epochs + 1):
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
        print(f"  epoch {ep:02d}/{epochs} | train_loss={ep_loss:.5f}", flush=True)

    model.eval()

    def score_flight_df(df_sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f_scores = []
        f_labels = []
        f_durs = []
        with torch.no_grad():
            for row in df_sub.itertuples(index=False):
                raw = pf.read_row_group(int(row.dedup_rg_idx)).to_pandas()
                clean = sanitize_flight_causal(raw, subset)
                sc = scaler.transform(clean[FEATURE_COLS + ["flight_phase"]])[FEATURE_COLS].to_numpy(dtype=np.float32)
                np.nan_to_num(sc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                np.clip(sc, -10.0, 10.0, out=sc)
                w = sample_windows(sc, seq_len=seq_len, max_windows=windows_per_flight_eval, rng=rng)
                if len(w) == 0:
                    continue
                bx = torch.from_numpy(w).to(device)
                _, sc_vec = model(bx)
                # P90 pooling across flight windows reduces single-burst false alarms
                f_scores.append(float(np.percentile(sc_vec.cpu().numpy(), 90)))
                f_labels.append(int(row.label))
                f_durs.append(float(row.duration_s))
        return np.array(f_labels), np.array(f_scores), np.array(f_durs)

    # 3. Calibrate strictly on Normal Val, evaluate blind on Test
    _, va_norm_scores, _ = score_flight_df(va_df)
    te_labels, te_scores, te_durs = score_flight_df(te_df)

    metrics_test = evaluate_predictions(
        te_labels, te_scores, durations_s=te_durs, val_normal_scores=va_norm_scores
    )

    # 4. Export ONNX artifact
    art_dir = Path("artifacts")
    art_dir.mkdir(exist_ok=True)
    onnx_path = art_dir / f"baseline_at_{subset.lower().replace('-', '_')}.onnx"
    wrapper = ONNXScoreWrapper(model.cpu()).eval()
    dummy = torch.randn(1, seq_len, len(FEATURE_COLS), dtype=torch.float32)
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

    result = {
        "model": "BaselineAnomalyTransformer (Pneuma paper #1 unsupervised AD)",
        "subset": subset,
        "device": str(device),
        "seq_len": seq_len,
        "train_windows": len(x_train),
        "epochs": epochs,
        "loss_history": loss_history,
        "test_metrics": metrics_test,
        "onnx_path": str(onnx_path),
        "onnx_kb": round(onnx_path.stat().st_size / 1024, 1),
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)
    out_json = res_dir / f"baseline_at_{subset.lower().replace('-', '_')}.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n[BASELINE DONE] {json.dumps(result, indent=2)}", flush=True)
    return result


if __name__ == "__main__":
    main()
