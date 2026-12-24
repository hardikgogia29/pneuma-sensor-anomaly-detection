"""Production-grade full-dataset, full-capacity training & blind ORT evaluation (ZERO distillation).

Scales our two winning contrastive + entropy-preserving architectures to:
  - 100% of deduplicated Train / Normal-Val / Blind-Test flights (zero sampling!)
  - Dense flight scanning (`K=16` phase-gated Climb/Cruise windows per flight)
  - Full model capacity (`R1RevINConvNeXt`: ch=96, L=6; `R3TS2VecMIL`: ch=64, d=5)
  - Pure-JSON scaler persistence + `.pt` checkpoint reload + ONNX parity gate + SHA-256 manifest
  - Full blind CPU ONNX Runtime test: confusion matrix, AUROC 95% CI, P@R10, FA/100FH, Brier, ECE, PSI.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.features import get_subset_config
from src.metrics import (
    bootstrap_metric_ci,
    brier_score,
    evaluate_predictions,
    expected_calibration_error,
    psi_score,
)
from src.models.contrastive_recipes import (
    R1RevINConvNeXt,
    R3TS2VecMIL,
    alignment_uniformity_loss,
    koleo_entropy_loss,
    logit_norm_bce,
    pairwise_rank_loss,
    supcon_loss,
)
from src.preprocess import PhaseRobustScaler, sanitize_flight_causal
from src.run_10_models import _sample_phase_gated_windows
from src.serve import build_deterministic_ort_session, sha256_file


def _slug(s: str) -> str:
    return s.lower().replace("-", "_")


def _augment_window(x: torch.Tensor) -> torch.Tensor:
    noise = torch.randn_like(x) * 0.05
    scale = 1.0 + (torch.rand(x.shape[0], 1, x.shape[2], device=x.device) - 0.5) * 0.1
    return x * scale + noise


def _alarm_cm(y: np.ndarray, scores: np.ndarray, tau: float) -> dict[str, float | int]:
    pred = (scores >= tau).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": round((tp + tn) / max(1, len(y)), 4),
        "balanced_accuracy": round(0.5 * (rec + spec), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _load_full_bags_fp16(
    subset: str,
    seq_len: int = 128,
    k_bag: int = 16,
    seed: int = 42,
    scaler_out: Path | None = None,
):
    rng = np.random.default_rng(seed)
    cfg = get_subset_config(subset)
    feat_cols: list[str] = list(cfg["feature_cols"])  # type: ignore[arg-type]
    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    man = pd.read_parquet(str(cfg["manifest_path"]))
    man = man.loc[man["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    meta = splits.merge(man, on="flight_id", how="inner").sort_values("flight_ordinal").reset_index(drop=True)
    pf = pq.ParquetFile(str(cfg["parquet_path"]))

    tr_df = meta[meta["split"] == "train"]
    va_df = meta[(meta["split"] == "val") & (meta["label"] == 0)]
    te_df = meta[meta["split"] == "test"]
    print(
        f"[FULL DATA] {subset}: train={len(tr_df):,} (pos={int(tr_df['label'].sum())}) | "
        f"val_norm={len(va_df):,} | test={len(te_df):,} (pos={int(te_df['label'].sum())}) | K={k_bag}",
        flush=True,
    )

    # Fit PhaseRobustScaler strictly on Normal Train rows (even stride for RAM bound)
    trn = tr_df[tr_df["label"] == 0]
    step = max(1, len(trn) // 600)
    chunks = []
    for i, rg in enumerate(trn["dedup_rg_idx"].to_numpy()):
        if i % step != 0:
            continue
        raw = pf.read_row_group(int(rg)).to_pandas()
        clean = sanitize_flight_causal(raw, subset)
        keep = ["flight_phase", *feat_cols, *(c for c in clean.columns if c.endswith("_active"))]
        chunks.append(clean[keep].iloc[::25])
    scaler = PhaseRobustScaler(feat_cols).fit(pd.concat(chunks, ignore_index=True))
    del chunks
    if scaler_out is not None:
        scaler.save(scaler_out)

    def _extract(df_sub: pd.DataFrame, name: str):
        t0 = time.perf_counter()
        bags, labels, durs = [], [], []
        for i, row in enumerate(df_sub.itertuples(index=False), start=1):
            raw = pf.read_row_group(int(row.dedup_rg_idx)).to_pandas()
            clean = sanitize_flight_causal(raw, subset)
            sc = scaler.transform(clean[feat_cols + ["flight_phase"]])[feat_cols].to_numpy(dtype=np.float32)
            np.nan_to_num(sc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(sc, -10.0, 10.0, out=sc)
            w = _sample_phase_gated_windows(clean, sc, seq_len=seq_len, max_wins=k_bag, rng=rng)
            if len(w) < k_bag:
                if len(w) == 0:
                    continue
                # Pad short flights cleanly by repeating last causal window
                pad_n = k_bag - len(w)
                w = np.concatenate([w, np.repeat(w[-1:], pad_n, axis=0)], axis=0)
            bags.append(w[:k_bag].astype(np.float16))
            labels.append(int(row.label))
            durs.append(float(row.duration_s))
            if i % 1500 == 0 or i == len(df_sub):
                print(f"  [EXTRACT {name}] {i:,}/{len(df_sub):,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return np.stack(bags, axis=0), np.array(labels, dtype=int), np.array(durs, dtype=np.float64)

    tr_b, tr_y, _ = _extract(tr_df, "train")
    va_b, _, _ = _extract(va_df, "val_norm")
    te_b, te_y, te_d = _extract(te_df, "test")
    print(f"[CACHE READY] {subset}: tr={tr_b.shape} ({tr_b.nbytes/1e6:.0f} MB fp16) | te={te_b.shape}", flush=True)
    return feat_cols, tr_b, tr_y, va_b, te_b, te_y, te_d


def _export_and_blind_test(
    subset: str,
    tag: str,
    model: torch.nn.Module,
    seq_len: int,
    n_ch: int,
    feat_cols: list[str],
    va_b: np.ndarray,
    te_b: np.ndarray,
    te_y: np.ndarray,
    te_d: np.ndarray,
    art_dir: Path,
    scaler_path: Path,
    pool_pct: float = 90.0,
) -> dict[str, object]:
    pt_path = art_dir / f"{tag}.pt"
    torch.save(model.state_dict(), pt_path)
    model.eval().cpu()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))

    dummy = torch.randn(1, seq_len, n_ch, dtype=torch.float32)
    with torch.no_grad():
        ref = model(dummy).numpy()
    op = art_dir / f"{tag}.onnx"
    torch.onnx.export(
        model, dummy, str(op), input_names=["window"], output_names=["prob"],
        dynamic_axes={"window": {0: "batch"}}, opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(op)))
    sess = build_deterministic_ort_session(op, intra_threads=1, inter_threads=1)
    ort_ref = sess.run(None, {"window": dummy.numpy()})[0]
    diff = float(np.max(np.abs(ref - ort_ref)))
    if diff >= 1e-3:
        raise RuntimeError(f"ONNX parity gate failed for {tag}: {diff}")

    xd = np.random.randn(1, seq_len, n_ch).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"window": xd})
    lats = []
    for _ in range(100):
        tl = time.perf_counter()
        sess.run(None, {"window": xd})
        lats.append((time.perf_counter() - tl) * 1000.0)

    def _score_ort(bags_fp16: np.ndarray) -> np.ndarray:
        bn, bk, _bl, _bc = bags_fp16.shape
        out = np.empty((bn, bk), dtype=np.float64)
        for i in range(bn):
            x_f = bags_fp16[i].astype(np.float32)
            out[i] = sess.run(None, {"window": x_f})[0].reshape(-1)
        return np.percentile(out, pool_pct, axis=1)

    va_s = _score_ort(va_b)
    te_s = _score_ort(te_b)
    m = evaluate_predictions(te_y, te_s, durations_s=te_d, val_normal_scores=va_s)
    m["brier"] = round(brier_score(te_y, te_s), 5)
    m["ece"] = round(expected_calibration_error(te_y, te_s, n_bins=10), 5)
    m["psi"] = round(psi_score(va_s, te_s[te_y == 0], n_bins=10), 4)
    m["auroc_ci95"] = bootstrap_metric_ci(te_y, te_s, metric="auroc", n_boot=300, seed=42)
    tau_p95 = float(np.percentile(va_s, 95.0))
    m["alarm_cm_p95"] = _alarm_cm(te_y, te_s, tau_p95)

    onnx_sha = sha256_file(op)
    man_path = art_dir / f"manifest_{tag}.json"
    man_path.write_text(
        json.dumps(
            {
                "subset": subset,
                "model": tag,
                "onnx_path": str(op),
                "onnx_sha256": onnx_sha,
                "scaler_path": str(scaler_path),
                "seq_len": seq_len,
                "n_features": n_ch,
                "feature_cols": feat_cols,
                "threshold_p95_val": round(tau_p95, 6),
                "clip_range": [-10.0, 10.0],
                "parity_max_abs_diff": round(diff, 8),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "subset": subset,
        "tag": tag,
        "onnx_kb": round(op.stat().st_size / 1024.0, 1),
        "onnx_sha256": onnx_sha[:12],
        "manifest_path": str(man_path),
        "parity_max_abs_diff": round(diff, 8),
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 3),
        "cpu_p95_ms": round(float(np.percentile(lats, 95)), 3),
        "cpu_p99_ms": round(float(np.percentile(lats, 99)), 3),
        "test_metrics": m,
    }


def run_subset(subset: str, k_bag: int = 16, seed: int = 42) -> list[dict[str, object]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    art_dir = Path("artifacts/production_full") / _slug(subset)
    art_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = art_dir / f"scaler_{_slug(subset)}.json"

    feat_cols, tr_b, tr_y, va_b, te_b, te_y, te_d = _load_full_bags_fp16(
        subset, seq_len=128, k_bag=k_bag, seed=seed, scaler_out=scaler_path
    )
    n, k, length, c = tr_b.shape
    pw = torch.tensor([max(1.0, float((tr_y == 0).sum()) / max(1.0, float(tr_y.sum())))], device=device)
    rows: list[dict[str, object]] = []

    # --- 1. Full-Capacity Recipe 1 (R1RevINConvNeXt: ch=96, L=6, SupCon + KoLeo + LogitNorm) ---
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    m1 = R1RevINConvNeXt(c, ch=96, n_blocks=6, k=7, proj_dim=64, dropout=0.25).to(device)
    p1 = sum(p.numel() for p in m1.parameters())
    opt1 = torch.optim.AdamW(m1.parameters(), lr=5e-4, weight_decay=3e-3)
    ep1 = 20
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=ep1)
    xw_flat = tr_b.reshape(n * k, length, c)
    yw_flat = np.repeat(tr_y, k).astype(np.float32)
    ld1 = DataLoader(TensorDataset(torch.from_numpy(xw_flat), torch.from_numpy(yw_flat)), batch_size=256, shuffle=True)

    print(f"\n[PROD-R1] {subset} | params={p1:,} | windows={len(xw_flat):,} | epochs={ep1}", flush=True)
    for ep in range(1, ep1 + 1):
        m1.train()
        for bx_h, by in ld1:
            bx = bx_h.to(device, dtype=torch.float32, non_blocking=True)
            by = by.to(device, non_blocking=True)
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits, z = m1.logits_and_proj(bx)
            loss = logit_norm_bce(logits.float(), by, pw, tau_l=0.10)
            loss = loss + 0.30 * supcon_loss(z.float(), by, tau=0.15) + 0.10 * koleo_entropy_loss(z.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m1.parameters(), 1.0)
            opt1.step()
        sch1.step()
        if ep in (1, 10, ep1):
            print(f"  [R1] ep {ep}/{ep1} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    r1 = _export_and_blind_test(subset, f"prod_r1_full_{_slug(subset)}", m1, length, c, feat_cols, va_b, te_b, te_y, te_d, art_dir, scaler_path, pool_pct=85.0)
    r1.update({"n_params": p1, "train_flights": n, "k_bag": k, "epochs": ep1, "runtime_s": round(time.perf_counter() - t0, 1)})
    rows.append(r1)
    tm = r1["test_metrics"]
    print(f"  [ORT FULL R1] {subset} | AUROC={tm['auroc']} CI={tm['auroc_ci95']} | P@R10={tm['p_at_r10_fc']} | FA={tm['fa_per_100_fh']} | ECE={tm['ece']} | PSI={tm['psi']} | Acc={tm['alarm_cm_p95']['accuracy']} BalAcc={tm['alarm_cm_p95']['balanced_accuracy']} | p99={r1['cpu_p99_ms']}ms", flush=True)
    del m1, opt1, ld1
    gc.collect()
    torch.cuda.empty_cache()

    # --- 2. Full-Capacity Recipe 3 (R3TS2VecMIL: ch=64, d=5, AlignUnif+KoLeo pretrain -> MIL) ---
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    m3 = R3TS2VecMIL(c, ch=64, dilations=(1, 2, 4, 8, 16), proj_dim=64, dropout=0.25).to(device)
    p3 = sum(p.numel() for p in m3.parameters())
    pre_ep, ft_ep = 10, 18
    print(f"\n[PROD-R3] {subset} | params={p3:,} | pre={pre_ep} + ft={ft_ep} | full bags={n:,}x{k}", flush=True)

    norm_w = tr_b[tr_y == 0].reshape(-1, length, c)
    pre_ld = DataLoader(TensorDataset(torch.from_numpy(norm_w)), batch_size=256, shuffle=True)
    opt_pre = torch.optim.AdamW(m3.parameters(), lr=5e-4, weight_decay=2e-3)
    for _ in range(pre_ep):
        m3.train()
        for (bx_h,) in pre_ld:
            bx = bx_h.to(device, dtype=torch.float32, non_blocking=True)
            opt_pre.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                z1 = m3.project(_augment_window(bx))
                z2 = m3.project(_augment_window(bx))
            loss = alignment_uniformity_loss(z1.float(), z2.float(), t=2.0) + 0.10 * koleo_entropy_loss(z1.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m3.parameters(), 1.0)
            opt_pre.step()
    del pre_ld, norm_w, opt_pre
    gc.collect()
    torch.cuda.empty_cache()

    ft_ld = DataLoader(TensorDataset(torch.from_numpy(tr_b), torch.from_numpy(tr_y.astype(np.float32))), batch_size=24, shuffle=True)
    opt_ft = torch.optim.AdamW(m3.parameters(), lr=3e-4, weight_decay=3e-3)
    sch3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=ft_ep)
    for ep in range(1, ft_ep + 1):
        m3.train()
        for bx_h, by in ft_ld:
            bx = bx_h.to(device, dtype=torch.float32, non_blocking=True)
            by = by.to(device, non_blocking=True)
            opt_ft.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = m3.bag_logits(bx)
            loss = logit_norm_bce(logits.float(), by, pw, tau_l=0.10) + 0.35 * pairwise_rank_loss(logits.float(), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m3.parameters(), 1.0)
            opt_ft.step()
        sch3.step()
        if ep in (1, 9, ft_ep):
            print(f"  [R3] ft ep {ep}/{ft_ep} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    r3 = _export_and_blind_test(subset, f"prod_r3_full_{_slug(subset)}", m3, length, c, feat_cols, va_b, te_b, te_y, te_d, art_dir, scaler_path, pool_pct=90.0)
    r3.update({"n_params": p3, "train_flights": n, "k_bag": k, "pre_epochs": pre_ep, "ft_epochs": ft_ep, "runtime_s": round(time.perf_counter() - t0, 1)})
    rows.append(r3)
    tm = r3["test_metrics"]
    print(f"  [ORT FULL R3] {subset} | AUROC={tm['auroc']} CI={tm['auroc_ci95']} | P@R10={tm['p_at_r10_fc']} | FA={tm['fa_per_100_fh']} | ECE={tm['ece']} | PSI={tm['psi']} | Acc={tm['alarm_cm_p95']['accuracy']} BalAcc={tm['alarm_cm_p95']['balanced_accuracy']} | p99={r3['cpu_p99_ms']}ms", flush=True)

    del m3, opt_ft, ft_ld, tr_b, va_b, te_b
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main() -> None:
    all_rows = []
    for sub in ("321-WEAV", "787-CAC"):
        all_rows.extend(run_subset(sub, k_bag=16, seed=42))
    out_p = Path("results/production_full_r1_r3.json")
    out_p.parent.mkdir(exist_ok=True)
    out_p.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\n[PRODUCTION FULL DONE] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
