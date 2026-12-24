"""Train, Val-calibrate, ONNX-export (w/ parity gate), and blind-test CausalCNN1D & CausalTCN.

Targets raw 1 Hz temporal waveforms on `321-WEAV` and `787-CAC` where flight-wide summary
features hit a ceiling (< 0.50 AUROC). Every model is verified strictly on the REAL exported
ONNX Runtime session (zero PyTorch-only shortcut!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import get_subset_config
from src.metrics import (
    bootstrap_metric_ci,
    brier_score,
    evaluate_predictions,
    expected_calibration_error,
    psi_score,
)
from src.models.causal_conv import CausalCNN1D, CausalTCN
from src.preprocess import PhaseRobustScaler, sanitize_flight_causal
from src.serve import build_deterministic_ort_session, sha256_file
from src.train_baseline import sample_windows


def _slug(s: str) -> str:
    return s.lower().replace("-", "_")


def _extract_flight_windows(
    pf: pq.ParquetFile,
    df_meta: pd.DataFrame,
    subset: str,
    feature_cols: list[str],
    scaler: PhaseRobustScaler,
    seq_len: int,
    windows_per_flight: int,
    rng: np.random.Generator,
    keep_flight_groups: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float, int]]]:
    wins = []
    labels = []
    groups: list[tuple[int, float, int]] = []
    for row in df_meta.itertuples(index=False):
        raw = pf.read_row_group(int(row.dedup_rg_idx)).to_pandas()
        clean = sanitize_flight_causal(raw, subset)
        sc = scaler.transform(clean[feature_cols + ["flight_phase"]])[feature_cols].to_numpy(dtype=np.float32)
        np.nan_to_num(sc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(sc, -10.0, 10.0, out=sc)
        w = sample_windows(sc, seq_len=seq_len, max_windows=windows_per_flight, rng=rng)
        if len(w) == 0:
            continue
        wins.append(w)
        labels.append(np.full(len(w), int(row.label), dtype=np.float32))
        if keep_flight_groups:
            groups.append((len(w), float(row.duration_s), int(row.label)))
    if not wins:
        return np.empty((0, seq_len, len(feature_cols)), dtype=np.float32), np.empty(0, dtype=np.float32), groups
    return np.concatenate(wins, axis=0), np.concatenate(labels, axis=0), groups


def _pool_flight_ort(
    sess,
    x_wins: np.ndarray,
    groups: list[tuple[int, float, int]],
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = np.empty(len(x_wins), dtype=np.float64)
    for st in range(0, len(x_wins), batch_size):
        out = sess.run(None, {"window": x_wins[st : st + batch_size]})[0]
        probs[st : st + batch_size] = out.reshape(-1)
    f_scores, f_labels, f_durs = [], [], []
    cur = 0
    for cnt, dur, lbl in groups:
        # P75 pooling captures localized fault bursts without single-tick noise
        f_scores.append(float(np.percentile(probs[cur : cur + cnt], 75)))
        f_durs.append(dur)
        f_labels.append(lbl)
        cur += cnt
    return np.array(f_labels), np.array(f_scores), np.array(f_durs)


def run_subset(
    subset: str,
    seq_len: int = 128,
    max_train: int = 2500,
    max_val: int = 400,
    max_test: int = 1200,
    win_train: int = 3,
    win_eval: int = 6,
    epochs: int = 8,
    seed: int = 42,
) -> list[dict[str, object]]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = get_subset_config(subset)
    feature_cols: list[str] = list(cfg["feature_cols"])  # type: ignore[arg-type]
    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    manifest = pd.read_parquet(str(cfg["manifest_path"]))
    manifest = manifest.loc[manifest["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    meta = splits.merge(manifest, on="flight_id", how="inner").sort_values("flight_ordinal").reset_index(drop=True)
    pf = pq.ParquetFile(str(cfg["parquet_path"]))

    def _cap(d: pd.DataFrame, k: int) -> pd.DataFrame:
        if k <= 0 or len(d) <= k:
            return d
        return d.iloc[np.linspace(0, len(d) - 1, k, dtype=int)]

    tr_df = _cap(meta[meta["split"] == "train"], max_train)
    va_n_df = _cap(meta[(meta["split"] == "val") & (meta["label"] == 0)], max_val)
    te_df = _cap(meta[meta["split"] == "test"], max_test)

    print(
        f"\n[RAW CONV] {subset} | train={len(tr_df)} (pos={int(tr_df['label'].sum())}) | "
        f"val_norm={len(va_n_df)} | test={len(te_df)} (pos={int(te_df['label'].sum())})",
        flush=True,
    )

    # 1. Fit PhaseRobustScaler strictly on Normal Train rows (auto-masks offline B787 CACs)
    trn = tr_df[tr_df["label"] == 0]
    fit_step = max(1, len(trn) // 300)
    fit_chunks = []
    for i, rg in enumerate(trn["dedup_rg_idx"].to_numpy()):
        if i % fit_step != 0:
            continue
        raw = pf.read_row_group(int(rg)).to_pandas()
        clean = sanitize_flight_causal(raw, subset)
        keep = ["flight_phase", *feature_cols, *(c for c in clean.columns if c.endswith("_active"))]
        fit_chunks.append(clean[keep].iloc[::25])
    scaler = PhaseRobustScaler(feature_cols).fit(pd.concat(fit_chunks, ignore_index=True))
    del fit_chunks

    # 2. Extract windows once and share across BOTH CausalCNN1D & CausalTCN
    x_tr, y_tr, _ = _extract_flight_windows(pf, tr_df, subset, feature_cols, scaler, seq_len, win_train, rng)
    x_va, _, g_va = _extract_flight_windows(pf, va_n_df, subset, feature_cols, scaler, seq_len, win_eval, rng, True)
    x_te, _, g_te = _extract_flight_windows(pf, te_df, subset, feature_cols, scaler, seq_len, win_eval, rng, True)
    print(f"  [WIN] train={len(x_tr):,} | val_norm={len(x_va):,} | test={len(x_te):,}", flush=True)

    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    pos_w = torch.tensor([max(1.0, neg / max(1.0, pos))], device=device)

    art_dir = Path("artifacts/causal_conv")
    art_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = art_dir / f"scaler_{_slug(subset)}.json"
    scaler.save(scaler_path)

    out_rows = []
    for kind, model in (
        ("CausalCNN1D", CausalCNN1D(len(feature_cols), hidden=48, dropout=0.25)),
        ("CausalTCN", CausalTCN(len(feature_cols), channels=48, dilations=(1, 2, 4, 8), dropout=0.25)),
    ):
        tm0 = time.perf_counter()
        torch.manual_seed(seed)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-3)
        loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True)
        for ep in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            for bx, by in loader:
                bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                logits = model.logits(bx)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, by, pos_weight=pos_w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item()) * len(bx)
            if ep in (1, epochs):
                print(f"    [{kind}] ep {ep}/{epochs} loss={ep_loss/len(x_tr):.4f}", flush=True)

        # Export to ONNX + structural check + PyTorch-vs-ORT parity gate
        model.eval().cpu()
        dummy = torch.randn(1, seq_len, len(feature_cols), dtype=torch.float32)
        with torch.no_grad():
            torch_ref = model(dummy).numpy()
        op = art_dir / f"{kind.lower()}_{_slug(subset)}.onnx"
        torch.onnx.export(
            model, dummy, str(op), input_names=["window"], output_names=["prob"],
            dynamic_axes={"window": {0: "batch"}}, opset_version=17, dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(op)))
        sess = build_deterministic_ort_session(op, intra_threads=1, inter_threads=1)
        ort_ref = sess.run(None, {"window": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(torch_ref - ort_ref)))
        if max_diff >= 1e-3:
            raise RuntimeError(f"ONNX parity failed for {kind} on {subset}: max_diff={max_diff}")

        # Measure real single-window CPU ONNX latency (100 runs after 10 warmup)
        xd = np.random.randn(1, seq_len, len(feature_cols)).astype(np.float32)
        for _ in range(10):
            sess.run(None, {"window": xd})
        lats = []
        for _ in range(100):
            tl = time.perf_counter()
            sess.run(None, {"window": xd})
            lats.append((time.perf_counter() - tl) * 1000.0)

        # Evaluate STRICTLY via the REAL exported ONNX Runtime session!
        _, va_scores, _ = _pool_flight_ort(sess, x_va, g_va)
        te_y, te_scores, te_d = _pool_flight_ort(sess, x_te, g_te)
        metrics = evaluate_predictions(te_y, te_scores, durations_s=te_d, val_normal_scores=va_scores)
        metrics["brier"] = round(brier_score(te_y, te_scores), 5)
        metrics["ece"] = round(expected_calibration_error(te_y, te_scores, n_bins=10), 5)
        metrics["psi_cal_to_test"] = round(psi_score(va_scores, te_scores[te_y == 0], n_bins=10), 4)
        metrics["auroc_ci95"] = bootstrap_metric_ci(te_y, te_scores, metric="auroc", n_boot=300, seed=seed)

        rec = {
            "subset": subset,
            "model": kind,
            "seq_len": seq_len,
            "n_features": len(feature_cols),
            "onnx_path": str(op),
            "onnx_sha256": sha256_file(op),
            "onnx_kb": round(op.stat().st_size / 1024.0, 1),
            "parity_max_abs_diff": round(max_diff, 8),
            "cpu_p50_ms": round(float(np.percentile(lats, 50)), 3),
            "cpu_p95_ms": round(float(np.percentile(lats, 95)), 3),
            "cpu_p99_ms": round(float(np.percentile(lats, 99)), 3),
            "runtime_s": round(time.perf_counter() - tm0, 2),
            "test_metrics": metrics,
        }
        out_rows.append(rec)
        print(
            f"  [ORT TEST] {subset} {kind:12s} | AUROC={metrics['auroc']} CI={metrics['auroc_ci95']} | "
            f"P@R10={metrics['p_at_r10_fc']} | FA={metrics['fa_per_100_fh']} | "
            f"ECE={metrics['ece']} | PSI={metrics['psi_cal_to_test']} | "
            f"{rec['onnx_kb']} KB | p99={rec['cpu_p99_ms']} ms",
            flush=True,
        )

    print(f"[SUBSET DONE] {subset} in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsets", nargs="+", default=["321-WEAV", "787-CAC"])
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    all_rows = []
    for sub in args.subsets:
        all_rows.extend(run_subset(sub, epochs=args.epochs))

    out_json = Path("results/causal_conv_hard_subsets.json")
    out_json.parent.mkdir(exist_ok=True)
    out_json.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_json}", flush=True)


if __name__ == "__main__":
    main()
