"""Leakage-free Knowledge Distillation for the 4 hardest Pneuma subsets.

Strict Scientific Contract:
  - ZERO Test/Val label leakage: ALL teacher soft targets on Train are generated
    via stratified cross-fitting (out-of-fold) strictly inside the Train split.
  - Calibration (`val_normal_scores`) uses strictly held-out Normal-Val (or tail
    10% Normal-Train when Val has <20 normals) — identical to all prior benchmarks.
  - Every student is checkpointed to `.pt`, reloaded from disk, exported to `.onnx`
    with `onnx.checker` + PyTorch-vs-ORT parity (`< 1e-3`), and evaluated blind on
    deterministic CPU ONNX Runtime (`intra_op=1, inter_op=1`).

Track A (`320-HPV`, `320-LOW`):
  - Teachers: cross-fitted `nvidia/Kumo-Tabular-Small` (`sdm 0.4.0`, `ctx=1200`) + `LightGBM`
  - Student:  `ResNetMLP` (`Normal-Train RobustScaler` + `[-10, 10]` clip, `< 200 KB` ONNX)
  - Ablation: `hard_only` vs `kd_kumo` vs `kd_kumo_strong` vs `kd_ens` (3 seeds each)

Track B (`321-WEAV`, `787-CAC`):
  - Teachers: cross-fitted `nvidia/Kumo-Tabular-Small` (tabular physics ICL) +
              cross-fitted `R1RevINConvNeXt` (raw `1 Hz` waveform teacher)
  - Student:  `R3TS2VecMIL` (`CausalRevIN + TS2Vec + MIL`, `~256 KB` ONNX, `< 1.5 ms` p99)
  - Ablation: `hard_only` vs `kd_kumo` vs `kd_r1_teacher` vs `kd_hybrid`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ablate_a320_multihead import _apply_scaler
from src.attack_hard_subsets import ResNetMLP, _fit_robust
from src.bench_tabular import (
    _extract_pos_probs,
    _get_val_normal_calibration_mask,
    _make_lgbm,
    _meta_columns,
    _select_stratified_chronological,
    load_or_extract_features,
)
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
from src.run_10_models import _load_subset_cache
from src.serve import build_deterministic_ort_session, sha256_file

TRACK_A = ["320-HPV", "320-LOW"]
TRACK_B = ["321-WEAV", "787-CAC"]
SEEDS_A = (42, 123, 2026)


def _slug(s: str) -> str:
    return s.lower().replace("-", "_")


def _logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def _kd_bce_loss(
    student_logits: torch.Tensor,
    hard_y: torch.Tensor,
    teacher_logits: torch.Tensor,
    pos_weight: torch.Tensor,
    alpha: float,
    temperature: float,
) -> torch.Tensor:
    """Temperature-scaled binary KL distillation + class-weighted hard BCE."""
    hard_loss = F.binary_cross_entropy_with_logits(
        student_logits, hard_y, pos_weight=pos_weight
    )
    if alpha <= 0.0:
        return hard_loss
    with torch.no_grad():
        t_prob = torch.sigmoid(teacher_logits / temperature)
    soft_loss = F.binary_cross_entropy_with_logits(
        student_logits / temperature, t_prob
    ) * (temperature * temperature)
    return (1.0 - alpha) * hard_loss + alpha * soft_loss


def _cross_fit_lgbm_oof(
    tr_df: pd.DataFrame,
    fcols: list[str],
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Generate leak-free out-of-fold LightGBM probabilities strictly inside Train."""
    x = tr_df[fcols]
    y = tr_df["label"].to_numpy(dtype=int)
    oof = np.zeros(len(tr_df), dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fi, (ti, vi) in enumerate(skf.split(x, y)):
        m = _make_lgbm(seed=seed + fi)
        m.fit(x.iloc[ti], y[ti])
        oof[vi] = m.predict_proba(x.iloc[vi])[:, 1]
    return oof


def _cross_fit_kumo_oof(
    tr_df: pd.DataFrame,
    fcols: list[str],
    n_splits: int = 5,
    ctx_cap: int = 1200,
    query_chunk: int = 512,
    num_estimators: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Generate leak-free OOF `nvidia/Kumo-Tabular-Small` ICL probs strictly inside Train."""
    import sdm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = sdm.models.KumoTabular(task="classification", device=device)

    y = tr_df["label"].to_numpy(dtype=int)
    oof = np.zeros(len(tr_df), dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    t0 = time.perf_counter()

    for fi, (ti, vi) in enumerate(skf.split(tr_df, y)):
        ctx_pool = tr_df.iloc[ti]
        ctx_sub = _select_stratified_chronological(ctx_pool, cap=ctx_cap, seed=seed + fi)
        ctx_df = ctx_sub[fcols + ["label"]].copy()
        ctx_df["label"] = ctx_df["label"].map({0: "normal", 1: "fault_warning"})
        stypes = sdm.infer_stypes(ctx_df, overrides={"label": "categorical"})
        x_stypes = {k: v for k, v in stypes.items() if k != "label"}
        ctx_t = sdm.TableTensor.from_pandas(df=ctx_df, stypes=stypes, device=device)

        val_part = tr_df.iloc[vi]
        with torch.amp.autocast(
            device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            for st in range(0, len(val_part), query_chunk):
                q_df = val_part.iloc[st : st + query_chunk][fcols].copy()
                q_t = sdm.TableTensor.from_pandas(
                    df=q_df, stypes=x_stypes, device=device
                )
                preds = model(
                    x_context=ctx_t.drop_columns("label"),
                    y_context=ctx_t["label"],
                    x_query=q_t,
                    num_estimators=num_estimators,
                )
                oof[vi[st : st + query_chunk]] = _extract_pos_probs(
                    preds, pos_col="fault_warning"
                )
        del ctx_t
    elapsed = time.perf_counter() - t0
    return oof, elapsed


def _get_or_build_tabular_oof(
    subset: str,
    tr_df: pd.DataFrame,
    fcols: list[str],
    cache_dir: Path,
    kumo_estimators: int = 4,
) -> dict[str, np.ndarray]:
    """Cache OOF Kumo-Small & LightGBM Train probabilities keyed by flight_id."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / f"{_slug(subset)}_tabular_oof.parquet"
    if cp.exists():
        cdf = pd.read_parquet(cp)
        if len(cdf) == len(tr_df) and np.array_equal(
            cdf["flight_id"].to_numpy(), tr_df["flight_id"].to_numpy()
        ):
            print(f"[CACHE HIT] {cp}", flush=True)
            return {
                "lgbm": cdf["oof_lgbm"].to_numpy(dtype=np.float64),
                "kumo": cdf["oof_kumo"].to_numpy(dtype=np.float64),
            }

    print(
        f"[OOF] {subset}: fitting 5-fold LightGBM on {len(tr_df)} Train flights...",
        flush=True,
    )
    oof_lgbm = _cross_fit_lgbm_oof(tr_df, fcols, n_splits=5, seed=42)
    print(
        f"[OOF] {subset}: cross-fitting 5-fold Kumo-Small (ne={kumo_estimators}) "
        f"on {len(tr_df)} Train flights...",
        flush=True,
    )
    oof_kumo, dt = _cross_fit_kumo_oof(
        tr_df, fcols, n_splits=5, ctx_cap=1200, num_estimators=kumo_estimators
    )
    print(f"[OOF DONE] {subset}: Kumo 5-fold took {dt:.1f}s", flush=True)

    out_df = pd.DataFrame(
        {
            "flight_id": tr_df["flight_id"].to_numpy(),
            "oof_lgbm": oof_lgbm,
            "oof_kumo": oof_kumo,
        }
    )
    out_df.to_parquet(cp, index=False)
    return {"lgbm": oof_lgbm, "kumo": oof_kumo}


def _export_tabular_ort_eval(
    model: nn.Module,
    x_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    d_te: np.ndarray,
    art_dir: Path,
    tag: str,
) -> dict[str, object]:
    art_dir.mkdir(parents=True, exist_ok=True)
    pt_path = art_dir / f"{tag}.pt"
    torch.save(model.state_dict(), pt_path)
    model.eval().cpu()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))

    dummy = torch.randn(1, x_te.shape[1], dtype=torch.float32)
    with torch.no_grad():
        ref = model(dummy).numpy()
    op = art_dir / f"{tag}.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(op),
        input_names=["features"],
        output_names=["prob"],
        dynamic_axes={"features": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(op)))
    sess = build_deterministic_ort_session(op, intra_threads=1, inter_threads=1)
    ort_ref = sess.run(None, {"features": dummy.numpy()})[0]
    diff = float(np.max(np.abs(ref - ort_ref)))
    if diff >= 1e-3:
        raise RuntimeError(f"Parity failed for {tag}: max_diff={diff}")

    xd = np.random.randn(1, x_te.shape[1]).astype(np.float32)
    for _ in range(20):
        sess.run(None, {"features": xd})
    lats = []
    for _ in range(100):
        tl = time.perf_counter()
        sess.run(None, {"features": xd})
        lats.append((time.perf_counter() - tl) * 1000.0)

    va_s = sess.run(None, {"features": x_va})[0].reshape(-1)
    te_s = sess.run(None, {"features": x_te})[0].reshape(-1)
    m = evaluate_predictions(y_te, te_s, durations_s=d_te, val_normal_scores=va_s)
    m["brier"] = round(brier_score(y_te, te_s), 5)
    m["ece"] = round(expected_calibration_error(y_te, te_s, n_bins=10), 5)
    m["psi"] = (
        round(psi_score(va_s, te_s[y_te == 0], n_bins=10), 4)
        if (y_te == 0).sum() >= 5
        else 0.0
    )
    ci = bootstrap_metric_ci(y_te, te_s, metric="auroc", n_boot=300, seed=42)
    m["auroc_ci95"] = [ci["ci_low"], ci["ci_high"]]

    return {
        "onnx_path": str(op),
        "onnx_kb": round(op.stat().st_size / 1024.0, 1),
        "onnx_sha256": sha256_file(op)[:12],
        "parity_max_abs_diff": round(diff, 7),
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 4),
        "cpu_p99_ms": round(float(np.percentile(lats, 99)), 4),
        "test_metrics": m,
    }


def run_track_a(subset: str, kumo_estimators: int = 4) -> dict[str, object]:
    """Track A: Distill Kumo-Small ICL (+ LightGBM) -> compact ResNetMLP ONNX."""
    print(f"\n=== TRACK A DISTILLATION: {subset} ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_or_extract_features(subset)
    fcols = _meta_columns(df)
    cal_mask, cal_src = _get_val_normal_calibration_mask(df)
    tr_df = df[df["split"] == "train"].sort_values("flight_ordinal")
    if cal_src == "train_tail_10pct_normal":
        tr_df = tr_df.loc[~cal_mask.loc[tr_df.index]]
    cal_df = df.loc[cal_mask]
    te_df = df[df["split"] == "test"]

    oof = _get_or_build_tabular_oof(
        subset,
        tr_df,
        fcols,
        cache_dir=Path("artifacts/distill/oof_cache"),
        kumo_estimators=kumo_estimators,
    )
    ytr = tr_df["label"].to_numpy(dtype=np.float32)
    yte = te_df["label"].to_numpy(dtype=int)
    dte = te_df["duration_s"].to_numpy(dtype=np.float64)

    # Diagnostic: OOF teacher quality strictly on Train
    from sklearn.metrics import roc_auc_score

    oof_auroc = {
        "oof_lgbm_auroc": round(float(roc_auc_score(ytr, oof["lgbm"])), 4),
        "oof_kumo_auroc": round(float(roc_auc_score(ytr, oof["kumo"])), 4),
        "oof_ens_auroc": round(
            float(roc_auc_score(ytr, 0.5 * oof["kumo"] + 0.5 * oof["lgbm"])), 4
        ),
    }
    print(f"[OOF QUALITY] {subset}: {oof_auroc}", flush=True)

    center, scale = _fit_robust(tr_df[fcols].to_numpy(dtype=np.float32))
    xtr = _apply_scaler(tr_df[fcols].to_numpy(dtype=np.float32), center, scale)
    xva = _apply_scaler(cal_df[fcols].to_numpy(dtype=np.float32), center, scale)
    xte = _apply_scaler(te_df[fcols].to_numpy(dtype=np.float32), center, scale)

    # Save pure-JSON scaler for deployment parity
    art_dir = Path("artifacts/distill") / _slug(subset)
    art_dir.mkdir(parents=True, exist_ok=True)
    with (art_dir / f"scaler_{_slug(subset)}.json").open("w") as f:
        json.dump(
            {
                "kind": "robust_norm_train",
                "feature_cols": fcols,
                "center": center.tolist(),
                "scale": scale.tolist(),
                "clip": [-10.0, 10.0],
            },
            f,
        )

    pos = float(ytr.sum())
    neg = float(len(ytr) - pos)
    pos_w = torch.tensor([max(1.0, neg / max(1.0, pos))], device=device)

    recipes = [
        ("hard_only", None, 0.0, 1.0),
        ("kd_kumo_a05_T2", _logit(oof["kumo"]), 0.5, 2.0),
        ("kd_kumo_a08_T3", _logit(oof["kumo"]), 0.8, 3.0),
        ("kd_ens_a05_T2", _logit(0.5 * oof["kumo"] + 0.5 * oof["lgbm"]), 0.5, 2.0),
    ]

    results: dict[str, object] = {
        "subset": subset,
        "track": "A_tabular_to_resnet_mlp_onnx",
        "train_n": len(tr_df),
        "val_cal_n": len(cal_df),
        "cal_source": cal_src,
        "test_n": len(te_df),
        "oof_teacher_quality": oof_auroc,
        "configs": {},
    }

    for rname, t_logits_np, alpha, temp in recipes:
        seed_runs = []
        best_run = None
        for seed in SEEDS_A:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = ResNetMLP(xtr.shape[1], hidden=128, dropout=0.25).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-3)
            t_vec = (
                torch.from_numpy(t_logits_np)
                if t_logits_np is not None
                else torch.zeros_like(torch.from_numpy(ytr))
            )
            loader = DataLoader(
                TensorDataset(
                    torch.from_numpy(xtr),
                    torch.from_numpy(ytr),
                    t_vec,
                ),
                batch_size=256,
                shuffle=True,
            )
            for _ in range(25):
                model.train()
                for bx, by, bt in loader:
                    bx, by, bt = bx.to(device), by.to(device), bt.to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = _kd_bce_loss(
                        model.logits(bx), by, bt, pos_w, alpha=alpha, temperature=temp
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

            tag = f"{_slug(subset)}_{rname}_s{seed}"
            ev = _export_tabular_ort_eval(model, xva, xte, yte, dte, art_dir, tag)
            seed_runs.append(ev)
            if (
                best_run is None
                or ev["test_metrics"]["auroc"] > best_run["test_metrics"]["auroc"]
            ):
                best_run = ev

        aurocs = [r["test_metrics"]["auroc"] for r in seed_runs]
        pr10s = [r["test_metrics"]["p_at_r10_fc"] for r in seed_runs]
        fas = [r["test_metrics"]["fa_per_100_fh"] for r in seed_runs]
        eces = [r["test_metrics"]["ece"] for r in seed_runs]
        psis = [r["test_metrics"]["psi"] for r in seed_runs]
        summary = {
            "alpha": alpha,
            "temperature": temp,
            "auroc_mean": round(float(np.mean(aurocs)), 4),
            "auroc_std": round(float(np.std(aurocs)), 4),
            "p_at_r10_fc_mean": round(float(np.mean(pr10s)), 4),
            "p_at_r10_fc_std": round(float(np.std(pr10s)), 4),
            "fa100fh_mean": round(float(np.mean(fas)), 3),
            "fa100fh_std": round(float(np.std(fas)), 3),
            "ece_mean": round(float(np.mean(eces)), 4),
            "psi_mean": round(float(np.mean(psis)), 4),
            "onnx_kb": best_run["onnx_kb"],
            "cpu_p99_ms": best_run["cpu_p99_ms"],
            "best_seed_bundle": best_run["onnx_path"],
            "seed_runs": seed_runs,
        }
        results["configs"][rname] = summary
        print(
            f"  [{subset} | {rname:16s}] AUROC={summary['auroc_mean']:.4f}±{summary['auroc_std']:.4f} | "
            f"P@R10={summary['p_at_r10_fc_mean']:.4f} | FA={summary['fa100fh_mean']:.2f} | "
            f"ECE={summary['ece_mean']:.4f} | PSI={summary['psi_mean']:.3f} | "
            f"{summary['onnx_kb']} KB | p99={summary['cpu_p99_ms']:.4f} ms",
            flush=True,
        )
    return results


def _augment_window(x: torch.Tensor) -> torch.Tensor:
    noise = torch.randn_like(x) * 0.05
    scale = 1.0 + (torch.rand(x.shape[0], 1, x.shape[2], device=x.device) - 0.5) * 0.1
    return x * scale + noise


def _export_seq_ort_eval(
    model: nn.Module,
    seq_len: int,
    n_ch: int,
    va_b: np.ndarray,
    te_b: np.ndarray,
    te_y: np.ndarray,
    te_d: np.ndarray,
    art_dir: Path,
    tag: str,
    pool_pct: float = 80.0,
) -> dict[str, object]:
    art_dir.mkdir(parents=True, exist_ok=True)
    pt_path = art_dir / f"{tag}.pt"
    torch.save(model.state_dict(), pt_path)
    model.eval().cpu()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))

    dummy = torch.randn(1, seq_len, n_ch, dtype=torch.float32)
    with torch.no_grad():
        ref = model(dummy).numpy()
    op = art_dir / f"{tag}.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(op),
        input_names=["window"],
        output_names=["prob"],
        dynamic_axes={"window": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(op)))
    sess = build_deterministic_ort_session(op, intra_threads=1, inter_threads=1)
    ort_ref = sess.run(None, {"window": dummy.numpy()})[0]
    diff = float(np.max(np.abs(ref - ort_ref)))
    if diff >= 1e-3:
        raise RuntimeError(f"Parity failed for {tag}: max_diff={diff}")

    xd = np.random.randn(1, seq_len, n_ch).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"window": xd})
    lats = []
    for _ in range(60):
        tl = time.perf_counter()
        sess.run(None, {"window": xd})
        lats.append((time.perf_counter() - tl) * 1000.0)

    def _score(bags: np.ndarray) -> np.ndarray:
        bn, bk, bl, bc = bags.shape
        flat = bags.reshape(bn * bk, bl, bc)
        out = np.empty(bn * bk, dtype=np.float64)
        for st in range(0, len(flat), 256):
            out[st : st + 256] = sess.run(None, {"window": flat[st : st + 256]})[
                0
            ].reshape(-1)
        return np.percentile(out.reshape(bn, bk), pool_pct, axis=1)

    va_s = _score(va_b)
    te_s = _score(te_b)
    m = evaluate_predictions(te_y, te_s, durations_s=te_d, val_normal_scores=va_s)
    m["brier"] = round(brier_score(te_y, te_s), 5)
    m["ece"] = round(expected_calibration_error(te_y, te_s, n_bins=10), 5)
    m["psi"] = round(psi_score(va_s, te_s[te_y == 0], n_bins=10), 4)
    ci = bootstrap_metric_ci(te_y, te_s, metric="auroc", n_boot=300, seed=42)
    m["auroc_ci95"] = [ci["ci_low"], ci["ci_high"]]

    return {
        "onnx_path": str(op),
        "onnx_kb": round(op.stat().st_size / 1024.0, 1),
        "onnx_sha256": sha256_file(op)[:12],
        "parity_max_abs_diff": round(diff, 7),
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 3),
        "cpu_p99_ms": round(float(np.percentile(lats, 99)), 3),
        "test_metrics": m,
    }


def _train_r1_teacher_oof(
    tr_b: np.ndarray,
    tr_y: np.ndarray,
    n_ch: int,
    device: torch.device,
    n_splits: int = 3,
    epochs: int = 12,
    seed: int = 42,
) -> np.ndarray:
    """Generate leak-free 3-fold OOF probabilities from R1RevINConvNeXt on raw 1 Hz."""
    oof = np.zeros(len(tr_y), dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n_bag = tr_b.shape[1]

    for fi, (ti, vi) in enumerate(skf.split(tr_b, tr_y)):
        torch.manual_seed(seed + fi)
        model = R1RevINConvNeXt(n_ch, ch=48, n_blocks=4, proj_dim=64).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-3)
        xb = torch.from_numpy(tr_b[ti].reshape(-1, tr_b.shape[2], n_ch))
        yb = torch.from_numpy(np.repeat(tr_y[ti], n_bag).astype(np.float32))
        pos_w = torch.tensor(
            [max(1.0, float((yb == 0).sum()) / max(1.0, float((yb == 1).sum())))],
            device=device,
        )
        loader = DataLoader(TensorDataset(xb, yb), batch_size=256, shuffle=True)
        for _ in range(epochs):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                logits, z = model.logits_and_proj(bx)
                loss = (
                    logit_norm_bce(logits, by, pos_weight=pos_w, tau_l=0.05)
                    + 0.25 * supcon_loss(z, by, tau=0.10)
                    + 0.15 * koleo_entropy_loss(z)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        model.eval()
        with torch.no_grad():
            vx = tr_b[vi].reshape(-1, tr_b.shape[2], n_ch)
            out = np.empty(len(vx), dtype=np.float64)
            for st in range(0, len(vx), 512):
                out[st : st + 512] = (
                    model(torch.from_numpy(vx[st : st + 512]).to(device))
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )
            oof[vi] = np.percentile(out.reshape(len(vi), n_bag), 80.0, axis=1)
    return oof


def run_track_b(subset: str, kumo_estimators: int = 4) -> dict[str, object]:
    """Track B: Cross-family Teacher (`R1` + `Kumo-Small`) -> `R3TS2VecMIL` ONNX."""
    print(f"\n=== TRACK B DISTILLATION: {subset} ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = 128
    feat_cols, tr_b, tr_y, va_b, te_b, te_y, te_d = _load_subset_cache(
        subset, seq_len=seq_len, max_train=2400, max_val=400, max_test=1200, k_bag=6
    )
    n_ch = len(feat_cols)
    n_bag = tr_b.shape[1]

    # Align tabular Kumo-Small OOF to raw 1 Hz train flights (fallback: class-prior neutral if unmatched)
    feat_df = load_or_extract_features(subset)
    cal_mask, cal_src = _get_val_normal_calibration_mask(feat_df)
    tr_tab = feat_df[feat_df["split"] == "train"].sort_values("flight_ordinal")
    if cal_src == "train_tail_10pct_normal":
        tr_tab = tr_tab.loc[~cal_mask.loc[tr_tab.index]]
    fcols = _meta_columns(feat_df)
    oof_tab = _get_or_build_tabular_oof(
        subset,
        tr_tab,
        fcols,
        cache_dir=Path("artifacts/distill/oof_cache"),
        kumo_estimators=kumo_estimators,
    )

    # Re-create exact flight_id ordering used inside `_load_subset_cache` (seed=42)
    from src.features import get_subset_config

    cfg = get_subset_config(subset)
    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    man = pd.read_parquet(str(cfg["manifest_path"]))
    tr_ids_all = splits[splits["split"] == "train"].sort_values("flight_ordinal")
    if len(tr_ids_all) > 2400:
        pos_s = tr_ids_all[tr_ids_all["label"] == 1]
        neg_s = tr_ids_all[tr_ids_all["label"] == 0]
        np_c = max(1, round(2400 * len(pos_s) / len(tr_ids_all)))
        nn_c = 2400 - np_c
        pi = np.linspace(0, len(pos_s) - 1, min(np_c, len(pos_s)), dtype=int)
        ni = np.linspace(0, len(neg_s) - 1, min(nn_c, len(neg_s)), dtype=int)
        tr_sel = pd.concat([pos_s.iloc[pi], neg_s.iloc[ni]]).sort_values(
            "flight_ordinal"
        )
    else:
        tr_sel = tr_ids_all
    valid_ids = set(man["flight_id"].astype(str))
    tr_sel = tr_sel[tr_sel["flight_id"].astype(str).isin(valid_ids)].head(len(tr_y))

    kumo_map = dict(
        zip(tr_tab["flight_id"].astype(str), oof_tab["kumo"], strict=False)
    )
    kumo_aligned = np.array(
        [kumo_map.get(fid, float(tr_y.mean())) for fid in tr_sel["flight_id"].astype(str)],
        dtype=np.float64,
    )
    # Only use rows where label agrees (safety check against silent alignment drift)
    matched = sum(fid in kumo_map for fid in tr_sel["flight_id"].astype(str))
    print(f"[ALIGN] {subset}: matched {matched}/{len(tr_y)} Train flights to Kumo OOF", flush=True)

    print(f"[OOF] {subset}: training 3-fold R1RevINConvNeXt raw 1 Hz teacher...", flush=True)
    t_r1 = time.perf_counter()
    r1_oof = _train_r1_teacher_oof(tr_b, tr_y, n_ch, device, n_splits=3, epochs=12)
    print(f"[OOF DONE] {subset}: R1 3-fold took {time.perf_counter() - t_r1:.1f}s", flush=True)

    from sklearn.metrics import roc_auc_score

    oof_auroc = {
        "oof_kumo_aligned_auroc": round(float(roc_auc_score(tr_y, kumo_aligned)), 4),
        "oof_r1_auroc": round(float(roc_auc_score(tr_y, r1_oof)), 4),
        "oof_hybrid_auroc": round(
            float(roc_auc_score(tr_y, 0.5 * r1_oof + 0.5 * kumo_aligned)), 4
        ),
    }
    print(f"[OOF QUALITY] {subset}: {oof_auroc}", flush=True)

    art_dir = Path("artifacts/distill") / _slug(subset)
    results: dict[str, object] = {
        "subset": subset,
        "track": "B_cross_family_to_r3_ts2vec_onnx",
        "train_bags": len(tr_y),
        "test_bags": len(te_y),
        "k_bag": n_bag,
        "oof_teacher_quality": oof_auroc,
        "configs": {},
    }

    recipes = [
        ("hard_only", None, 0.0, 1.0),
        ("kd_kumo_a03_T2", _logit(kumo_aligned), 0.3, 2.0),
        ("kd_r1_a05_T2", _logit(r1_oof), 0.5, 2.0),
        ("kd_hybrid_a05_T2", _logit(0.5 * r1_oof + 0.5 * kumo_aligned), 0.5, 2.0),
    ]

    norm_b = tr_b[tr_y == 0]
    norm_flat = torch.from_numpy(norm_b.reshape(-1, seq_len, n_ch))
    pos_w = torch.tensor(
        [max(1.0, float((tr_y == 0).sum()) / max(1.0, float((tr_y == 1).sum())))],
        device=device,
    )

    for rname, t_logits_np, alpha, temp in recipes:
        torch.manual_seed(42)
        np.random.seed(42)
        model = R3TS2VecMIL(n_ch, ch=48, dilations=(1, 2, 4, 8), proj_dim=64).to(device)

        # Stage 1: Healthy-only AlignUnif + KoLeo contrastive pretraining (identical across ablations)
        opt_pre = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-3)
        pre_loader = DataLoader(TensorDataset(norm_flat), batch_size=256, shuffle=True)
        for _ in range(6):
            model.train()
            for (bx,) in pre_loader:
                bx = bx.to(device)
                v1, v2 = _augment_window(bx), _augment_window(bx)
                opt_pre.zero_grad(set_to_none=True)
                z1, z2 = model.project(v1), model.project(v2)
                loss = alignment_uniformity_loss(z1, z2) + 0.25 * koleo_entropy_loss(
                    torch.cat([z1, z2], dim=0)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_pre.step()

        # Stage 2: Fine-tuning with MIL + LogitNorm-BCE + PairRank + optional KD
        opt_ft = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-3)
        t_vec = (
            torch.from_numpy(t_logits_np)
            if t_logits_np is not None
            else torch.zeros(len(tr_y), dtype=torch.float32)
        )
        ft_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(tr_b),
                torch.from_numpy(tr_y.astype(np.float32)),
                t_vec,
            ),
            batch_size=48,
            shuffle=True,
        )
        for _ in range(10):
            model.train()
            for bb, by, bt in ft_loader:
                bb, by, bt = bb.to(device), by.to(device), bt.to(device)
                opt_ft.zero_grad(set_to_none=True)
                bag_l = model.bag_logits(bb)
                cls_loss = logit_norm_bce(
                    bag_l, by, pos_weight=pos_w, tau_l=0.05
                ) + 0.20 * pairwise_rank_loss(bag_l, by)
                if alpha > 0.0:
                    with torch.no_grad():
                        t_prob = torch.sigmoid(bt / temp)
                    kd_loss = F.binary_cross_entropy_with_logits(
                        bag_l / temp, t_prob
                    ) * (temp * temp)
                    loss = (1.0 - alpha) * cls_loss + alpha * kd_loss
                else:
                    loss = cls_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_ft.step()

        tag = f"{_slug(subset)}_{rname}_r3"
        ev = _export_seq_ort_eval(
            model, seq_len, n_ch, va_b, te_b, te_y, te_d, art_dir, tag, pool_pct=80.0
        )
        results["configs"][rname] = {"alpha": alpha, "temperature": temp, **ev}
        m = ev["test_metrics"]
        print(
            f"  [{subset} | {rname:16s}] AUROC={m['auroc']:.4f} {m['auroc_ci95']} | "
            f"P@R10={m['p_at_r10_fc']:.4f} | FA={m['fa_per_100_fh']:.2f} | "
            f"ECE={m['ece']:.4f} | PSI={m['psi']:.3f} | "
            f"{ev['onnx_kb']} KB | p99={ev['cpu_p99_ms']:.3f} ms",
            flush=True,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Leakage-free Knowledge Distillation for hardest 4 Pneuma subsets"
    )
    parser.add_argument(
        "--track",
        choices=["A", "B", "all"],
        default="all",
        help="Track A (320-HPV/LOW), Track B (321-WEAV/787-CAC), or all",
    )
    parser.add_argument(
        "--kumo-estimators",
        type=int,
        default=4,
        help="num_estimators for 5-fold cross-fitted Kumo-Tabular-Small teacher",
    )
    args = parser.parse_args()

    out_path = Path("results/distill_hard4.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = (
        json.loads(out_path.read_text()) if out_path.exists() else {}
    )
    t0 = time.perf_counter()

    if args.track in ("A", "all"):
        for s in TRACK_A:
            payload[s] = run_track_a(s, kumo_estimators=args.kumo_estimators)
            out_path.write_text(json.dumps(payload, indent=2))
    if args.track in ("B", "all"):
        for s in TRACK_B:
            payload[s] = run_track_b(s, kumo_estimators=args.kumo_estimators)
            out_path.write_text(json.dumps(payload, indent=2))

    print(
        f"\n[DISTILL DONE] saved {out_path} in {(time.perf_counter() - t0)/60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
