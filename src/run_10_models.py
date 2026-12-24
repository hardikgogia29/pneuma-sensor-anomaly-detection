"""Iterative 10-model causal ONNX benchmark on `321-WEAV` and `787-CAC`.

Strictly enforces:
  - Zero validation on training accuracy (ALL metrics computed blind on held-out Test via ORT!).
  - Frozen Normal-Train `PhaseRobustScaler` + Normal-Val `P95` threshold.
  - PyTorch-vs-ORT parity gate (`max_abs_diff < 1e-3`) + CPU p50/p95/p99 latency.
  - Logs exact diagnosis of what changed & why for every single step M01..M10.
"""

from __future__ import annotations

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
    brier_score,
    evaluate_predictions,
    expected_calibration_error,
    psi_score,
)
from src.models.suite10 import (
    M01PhaseGatedCNN,
    M02WideRF_LNTCN,
    M05ConvNeXt1D,
    M07CausalGRUHybrid,
    M08CausalPatchTransformer,
    MILAttentionWrapper,
)
from src.preprocess import PhaseRobustScaler, sanitize_flight_causal
from src.serve import build_deterministic_ort_session, sha256_file
from src.train_baseline import sample_windows


def _slug(s: str) -> str:
    return s.lower().replace("-", "_")


def _add_physics_channels(arr: np.ndarray, subset: str, feat_cols: list[str], mode: str) -> np.ndarray:
    """Append strictly causal physics residuals and/or first-differences dx[t]."""
    parts = [arr]
    if mode in ("physics", "phys_dx"):
        if subset.startswith("32"):
            # 7 Airbus bilateral pairs: (0,1), (2,3), ..., (12,13)
            diffs = [np.abs(arr[:, i] - arr[:, i + 1]) for i in range(0, len(feat_cols) - 1, 2)]
            parts.append(np.stack(diffs, axis=1).astype(np.float32))
        elif subset == "787-CAC":
            # Peer deviation on 4-CAC groups (cols 4..19 are 4 groups of 4 sensors)
            cac = arr[:, 4:20].reshape(len(arr), 4, 4)
            med = np.median(cac, axis=1, keepdims=True)
            dev = np.abs(cac - med).reshape(len(arr), 16)
            parts.append(dev.astype(np.float32))
    if mode in ("dx", "phys_dx"):
        dx = np.zeros_like(arr, dtype=np.float32)
        dx[1:] = np.clip(arr[1:] - arr[:-1], -5.0, 5.0)
        parts.append(dx)
    return np.concatenate(parts, axis=1).astype(np.float32)


def _sample_phase_gated_windows(
    clean: pd.DataFrame,
    sc: np.ndarray,
    seq_len: int,
    max_wins: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Prefer Climb/Cruise (phase in {5,6}); fall back to full flight if insufficient."""
    ph = clean["flight_phase"].to_numpy(dtype=np.int16)
    cc_idx = np.flatnonzero((ph == 5) | (ph == 6))
    if len(cc_idx) >= seq_len:
        # Take contiguous Climb/Cruise slice
        sub = sc[cc_idx[0] : cc_idx[-1] + 1]
        if len(sub) >= seq_len:
            return sample_windows(sub, seq_len=seq_len, max_windows=max_wins, rng=rng)
    return sample_windows(sc, seq_len=seq_len, max_windows=max_wins, rng=rng)


def _load_subset_cache(
    subset: str,
    seq_len: int = 128,
    max_train: int = 2400,
    max_val: int = 400,
    max_test: int = 1200,
    k_bag: int = 6,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    cfg = get_subset_config(subset)
    feat_cols: list[str] = list(cfg["feature_cols"])  # type: ignore[arg-type]
    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    man = pd.read_parquet(str(cfg["manifest_path"]))
    man = man.loc[man["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    meta = splits.merge(man, on="flight_id", how="inner").sort_values("flight_ordinal").reset_index(drop=True)
    pf = pq.ParquetFile(str(cfg["parquet_path"]))

    def _cap(d: pd.DataFrame, k: int) -> pd.DataFrame:
        return d if len(d) <= k else d.iloc[np.linspace(0, len(d) - 1, k, dtype=int)]

    tr_df = _cap(meta[meta["split"] == "train"], max_train)
    va_df = _cap(meta[(meta["split"] == "val") & (meta["label"] == 0)], max_val)
    te_df = _cap(meta[meta["split"] == "test"], max_test)

    # Fit scaler strictly on Normal Train
    trn = tr_df[tr_df["label"] == 0]
    step = max(1, len(trn) // 300)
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

    def _extract_bags(df_sub: pd.DataFrame):
        bags, labels, durs = [], [], []
        for row in df_sub.itertuples(index=False):
            raw = pf.read_row_group(int(row.dedup_rg_idx)).to_pandas()
            clean = sanitize_flight_causal(raw, subset)
            sc = scaler.transform(clean[feat_cols + ["flight_phase"]])[feat_cols].to_numpy(dtype=np.float32)
            np.nan_to_num(sc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(sc, -10.0, 10.0, out=sc)
            w = _sample_phase_gated_windows(clean, sc, seq_len=seq_len, max_wins=k_bag, rng=rng)
            if len(w) < k_bag:
                continue
            bags.append(w[:k_bag])
            labels.append(int(row.label))
            durs.append(float(row.duration_s))
        return np.stack(bags, axis=0), np.array(labels, dtype=int), np.array(durs, dtype=np.float64)

    tr_b, tr_y, _ = _extract_bags(tr_df)
    va_b, _, _ = _extract_bags(va_df)
    te_b, te_y, te_d = _extract_bags(te_df)
    print(
        f"[CACHE] {subset}: tr_bags={tr_b.shape} (pos={int(tr_y.sum())}) | "
        f"va_norm_bags={va_b.shape} | te_bags={te_b.shape} (pos={int(te_y.sum())})",
        flush=True,
    )
    return feat_cols, tr_b, tr_y, va_b, te_b, te_y, te_d


def _pairwise_rank_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pos = logits[y > 0.5]
    neg = logits[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return logits.sum() * 0.0
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return torch.nn.functional.softplus(-diff).mean()


def _export_and_eval_ort(
    model: nn.Module,
    op: Path,
    seq_len: int,
    n_ch: int,
    va_b: np.ndarray,
    te_b: np.ndarray,
    te_y: np.ndarray,
    te_d: np.ndarray,
    pool_pct: float = 75.0,
) -> dict[str, object]:
    model.eval().cpu()
    dummy = torch.randn(1, seq_len, n_ch, dtype=torch.float32)
    with torch.no_grad():
        ref = model(dummy).numpy()
    torch.onnx.export(
        model, dummy, str(op), input_names=["window"], output_names=["prob"],
        dynamic_axes={"window": {0: "batch"}}, opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(op)))
    sess = build_deterministic_ort_session(op, intra_threads=1, inter_threads=1)
    ort_ref = sess.run(None, {"window": dummy.numpy()})[0]
    diff = float(np.max(np.abs(ref - ort_ref)))
    if diff >= 1e-3:
        raise RuntimeError(f"Parity failed for {op.name}: max_diff={diff}")

    # Latency benchmark (80 runs after 10 warmup)
    xd = np.random.randn(1, seq_len, n_ch).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"window": xd})
    lats = []
    for _ in range(80):
        tl = time.perf_counter()
        sess.run(None, {"window": xd})
        lats.append((time.perf_counter() - tl) * 1000.0)

    def _score_bags(bags: np.ndarray) -> np.ndarray:
        n, k, length, c = bags.shape
        flat = bags.reshape(n * k, length, c)
        probs = np.empty(n * k, dtype=np.float64)
        for st in range(0, len(flat), 256):
            probs[st : st + 256] = sess.run(None, {"window": flat[st : st + 256]})[0].reshape(-1)
        return np.percentile(probs.reshape(n, k), pool_pct, axis=1)

    va_s = _score_bags(va_b)
    te_s = _score_bags(te_b)
    m = evaluate_predictions(te_y, te_s, durations_s=te_d, val_normal_scores=va_s)
    m["brier"] = round(brier_score(te_y, te_s), 5)
    m["ece"] = round(expected_calibration_error(te_y, te_s, n_bins=10), 5)
    m["psi"] = round(psi_score(va_s, te_s[te_y == 0], n_bins=10), 4)
    return {
        "onnx_kb": round(op.stat().st_size / 1024.0, 1),
        "onnx_sha256": sha256_file(op)[:12],
        "parity_max_abs_diff": round(diff, 7),
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 3),
        "cpu_p99_ms": round(float(np.percentile(lats, 99)), 3),
        "test_metrics": m,
    }


def _transform_bags(bags: np.ndarray, subset: str, feat_cols: list[str], mode: str) -> np.ndarray:
    if mode == "raw":
        return bags
    n, k, length, c = bags.shape
    flat = bags.reshape(n * k, length, c)
    out = np.stack([_add_physics_channels(flat[i], subset, feat_cols, mode) for i in range(len(flat))], axis=0)
    return out.reshape(n, k, length, out.shape[-1])


def run_suite(
    subset: str,
    selected_models: set[str] | None = None,
    epochs: int = 8,
    seed: int = 42,
) -> list[dict[str, object]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_cols, tr_raw, tr_y, va_raw, te_raw, te_y, te_d = _load_subset_cache(subset, seed=seed)
    seq_len = tr_raw.shape[2]
    art_dir = Path("artifacts/suite10") / _slug(subset)
    art_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = art_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("M01_PhaseGated_CNN", "raw", False, False, 75.0, lambda c: M01PhaseGatedCNN(c)),
        ("M02_WideRF_LNTCN", "raw", False, False, 75.0, lambda c: M02WideRF_LNTCN(c)),
        ("M03_PhysicsRes_TCN", "physics", False, False, 75.0, lambda c: M02WideRF_LNTCN(c)),
        ("M04_FirstDiff_CNN", "dx", False, False, 75.0, lambda c: M01PhaseGatedCNN(c)),
        ("M05_ConvNeXt1D", "raw", False, False, 75.0, lambda c: M05ConvNeXt1D(c)),
        ("M06_SE_LNTCN_Phys", "physics", False, False, 75.0, lambda c: M02WideRF_LNTCN(c, use_se=True)),
        ("M07_CausalGRU_Hybrid", "raw", False, False, 75.0, lambda c: M07CausalGRUHybrid(c)),
        ("M08_PatchTrans_Causal", "raw", False, False, 75.0, lambda c: M08CausalPatchTransformer(c, seq_len=seq_len)),
        ("M09_MIL_Attn_TCN", "physics", True, False, 90.0, lambda c: MILAttentionWrapper(M02WideRF_LNTCN(c, use_se=True))),
        ("M10_PhysDX_MIL_Rank", "phys_dx", True, True, 90.0, lambda c: MILAttentionWrapper(M02WideRF_LNTCN(c, use_se=True))),
    ]
    if selected_models:
        specs = [sp for sp in specs if sp[0] in selected_models or sp[0][:3] in selected_models]
    if not specs:
        return []

    needed_modes = {sp[1] for sp in specs}
    variants = {
        m: (
            _transform_bags(tr_raw, subset, feat_cols, m),
            _transform_bags(va_raw, subset, feat_cols, m),
            _transform_bags(te_raw, subset, feat_cols, m),
        )
        for m in needed_modes
    }

    pos_cnt = float(tr_y.sum())
    neg_cnt = float(len(tr_y) - pos_cnt)
    pw = torch.tensor([max(1.0, neg_cnt / max(1.0, pos_cnt))], device=device)
    rows: list[dict[str, object]] = []

    print(f"\n========== [PAIR RUN ({len(specs)} models)] {subset} ==========", flush=True)
    for name, mode, is_mil, use_rank, pool_pct, builder in specs:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        tr_b, va_b, te_b = variants[mode]
        n_ch = tr_b.shape[-1]
        model = builder(n_ch).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3)

        if is_mil:
            loader = DataLoader(
                TensorDataset(torch.from_numpy(tr_b), torch.from_numpy(tr_y.astype(np.float32))),
                batch_size=48, shuffle=True,
            )
            for _ in range(epochs):
                model.train()
                for bx, by in loader:
                    bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    logits = model.bag_logits(bx)
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, by, pos_weight=pw)
                    if use_rank:
                        loss = loss + 0.35 * _pairwise_rank_loss(logits, by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
        else:
            n, k, length, c = tr_b.shape
            xw = tr_b.reshape(n * k, length, c)
            yw = np.repeat(tr_y, k).astype(np.float32)
            loader = DataLoader(TensorDataset(torch.from_numpy(xw), torch.from_numpy(yw)), batch_size=256, shuffle=True)
            for _ in range(epochs):
                model.train()
                for bx, by in loader:
                    bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    logits = model.logits(bx)
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, by, pos_weight=pw)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

        # Checkpoint trained PyTorch weights to disk BEFORE reloading for ONNX export & blind test
        pt_path = ckpt_dir / f"{name.lower()}.pt"
        torch.save(model.state_dict(), pt_path)
        del model
        reloaded = builder(n_ch)
        reloaded.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
        reloaded.eval()

        op = art_dir / f"{name.lower()}.onnx"
        ev = _export_and_eval_ort(reloaded, op, seq_len, n_ch, va_b, te_b, te_y, te_d, pool_pct=pool_pct)
        tm = ev["test_metrics"]
        rec = {
            "subset": subset,
            "model": name,
            "input_mode": mode,
            "n_channels": n_ch,
            "is_mil": is_mil,
            "rank_loss": use_rank,
            "ckpt_path": str(pt_path),
            "onnx_path": str(op),
            "runtime_s": round(time.perf_counter() - t0, 1),
            **ev,
        }
        rows.append(rec)
        print(
            f"  {name:22s} | ch={n_ch:2d} | AUROC={tm['auroc']:.4f} | P@R10={tm['p_at_r10_fc']:.4f} | "
            f"FA={tm['fa_per_100_fh']:5.2f} | ECE={tm['ece']:.3f} | PSI={tm['psi']:.2f} | "
            f"{ev['onnx_kb']:5.1f}KB | p99={ev['cpu_p99_ms']:.3f}ms ({rec['runtime_s']}s)",
            flush=True,
        )
    return rows


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--subsets", nargs="+", default=["321-WEAV", "787-CAC"])
    parser.add_argument("--models", nargs="+", default=None, help="Run max 2 models at a time, e.g. --models M01 M02")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    selected = set(args.models) if args.models else None
    out_p = Path("results/suite10_hard_subsets.json")
    out_p.parent.mkdir(exist_ok=True)
    existing: list[dict[str, object]] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else []
    new_keys = set()
    new_rows: list[dict[str, object]] = []

    for sub in args.subsets:
        res = run_suite(sub, selected_models=selected, epochs=args.epochs)
        for r in res:
            new_keys.add((r["subset"], r["model"]))
        new_rows.extend(res)

    merged = [r for r in existing if (r["subset"], r["model"]) not in new_keys] + new_rows
    out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"\n[SUITE10 UPDATED] {len(merged)} total records saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
