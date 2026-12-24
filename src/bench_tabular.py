"""Generalized tabular benchmark (LightGBM + NVIDIA Kumo-Tabular) for ALL 9 Pneuma subsets.

Supports FULL deduplicated datasets (zero sampling for LightGBM and full blind Test
evaluation for both models), per-subset feature caching (`data/features/`), walk-forward
3-fold evaluation (`320-HPV`, `321-DIFF`), `audit_contemp_normal`, `audit_duration_matched`
(`777-PRSOV`), and `late_normal_holdout` FA/100FH reporting.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features import extract_flight_features, get_subset_config
from src.metrics import evaluate_predictions, false_alarms_per_100_fh


def _slug(subset: str) -> str:
    return subset.lower().replace("-", "_")


def load_or_extract_features(
    subset: str,
    cache_path: Path | None = None,
    max_flights_debug: int = 0,
    force_extract: bool = False,
) -> pd.DataFrame:
    """Load cached per-subset feature table or extract strictly from dedup Parquet (1 RG at a time)."""
    cfg = get_subset_config(subset)
    if cache_path is None:
        cache_path = Path("data/features") / f"{subset}_features.parquet"

    if cache_path.exists() and not force_extract and max_flights_debug == 0:
        df = pd.read_parquet(cache_path)
        print(f"  [CACHE HIT] {subset}: {len(df):,} flights x {df.shape[1]} cols from {cache_path}", flush=True)
        return df

    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    manifest = pd.read_parquet(str(cfg["manifest_path"]))
    manifest = manifest.loc[manifest["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    meta = splits.merge(manifest, on="flight_id", how="inner").sort_values("flight_ordinal").reset_index(drop=True)

    if max_flights_debug > 0 and len(meta) > max_flights_debug:
        idx = np.linspace(0, len(meta) - 1, max_flights_debug, dtype=int)
        meta = meta.iloc[idx].reset_index(drop=True)

    pf = pq.ParquetFile(str(cfg["parquet_path"]))
    t0 = time.perf_counter()
    rows: list[dict[str, object]] = []
    meta_cols = [c for c in meta.columns if c != "dedup_rg_idx"]

    for i, r in enumerate(meta.itertuples(index=False), start=1):
        raw = pf.read_row_group(int(r.dedup_rg_idx)).to_pandas()
        f: dict[str, object] = extract_flight_features(raw, subset)
        for mc in meta_cols:
            f[mc] = getattr(r, mc)
        rows.append(f)
        if i % 500 == 0 or i == len(meta):
            dt = time.perf_counter() - t0
            rate = i / max(dt, 1e-6)
            eta = (len(meta) - i) / max(rate, 1e-6)
            print(f"  [EXTRACT] {subset}: {i}/{len(meta)} ({rate:.1f} fl/s, ETA {eta:.0f}s)", flush=True)

    out = pd.DataFrame(rows)
    if max_flights_debug == 0:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path, index=False, compression="zstd")
        print(f"  [CACHED] Saved {len(out):,} flights to {cache_path} ({cache_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return out


def _meta_columns(df: pd.DataFrame) -> list[str]:
    known = {
        "subset",
        "aircraft",
        "flight_id",
        "flight_ordinal",
        "label",
        "num_rows",
        "duration_s",
        "content_fingerprint",
        "split",
        "wf_fold_0",
        "wf_fold_1",
        "wf_fold_2",
        "audit_contemp_normal",
        "audit_duration_matched",
        "dedup_rg_idx",
    }
    return [c for c in df.columns if c not in known]


def _get_val_normal_calibration_mask(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Return boolean mask for Normal-Val threshold calibration without Test peeking."""
    has_val = ((df["split"] == "val") & (df["label"] == 0)).sum()
    if has_val > 0:
        return (df["split"] == "val") & (df["label"] == 0), "val_normal"

    # For walk-forward subsets (320-HPV, 321-DIFF): use chronological last 10% of train Normal
    tr_norm = df[(df["split"] == "train") & (df["label"] == 0)].sort_values("flight_ordinal")
    k = max(20, int(0.10 * len(tr_norm)))
    cal_ids = set(tr_norm.iloc[-k:]["flight_id"].tolist())
    return df["flight_id"].isin(cal_ids), "train_tail_10pct_normal"


def _evaluate_all_slices(
    df_all: pd.DataFrame,
    scores_all: np.ndarray,
    va_norm_scores: np.ndarray,
) -> dict[str, object]:
    """Evaluate test, audit_contemp_normal, audit_duration_matched, and late_normal_holdout."""
    out: dict[str, object] = {}

    te_mask = (df_all["split"] == "test").to_numpy()
    te_df = df_all.loc[te_mask]
    te_scores = scores_all[te_mask]
    test_m = evaluate_predictions(
        te_df["label"], te_scores, durations_s=te_df["duration_s"], val_normal_scores=va_norm_scores
    )
    out["test_metrics"] = test_m

    tau = float(np.percentile(va_norm_scores, 95.0)) if len(va_norm_scores) else None

    # audit_contemp_normal: all test faults + test contemporaneous normals
    if "audit_contemp_normal" in df_all.columns:
        cn_mask = te_mask & (
            (df_all["label"].to_numpy() == 1) | df_all["audit_contemp_normal"].fillna(False).to_numpy(dtype=bool)
        )
        if cn_mask.sum() > 0 and df_all.loc[cn_mask, "label"].nunique() == 2:
            cn_df = df_all.loc[cn_mask]
            out["audit_contemp_normal"] = evaluate_predictions(
                cn_df["label"], scores_all[cn_mask], durations_s=cn_df["duration_s"], val_normal_scores=va_norm_scores
            )

    # audit_duration_matched (777-PRSOV)
    if "audit_duration_matched" in df_all.columns:
        dm_mask = te_mask & df_all["audit_duration_matched"].fillna(False).to_numpy(dtype=bool)
        if dm_mask.sum() > 0 and df_all.loc[dm_mask, "label"].nunique() == 2:
            dm_df = df_all.loc[dm_mask]
            out["audit_duration_matched"] = evaluate_predictions(
                dm_df["label"], scores_all[dm_mask], durations_s=dm_df["duration_s"], val_normal_scores=va_norm_scores
            )

    # late_normal_holdout (320-HPV, 321-DIFF)
    ln_mask = (df_all["split"] == "late_normal_holdout").to_numpy()
    if ln_mask.sum() > 0 and tau is not None:
        ln_df = df_all.loc[ln_mask]
        ln_scores = scores_all[ln_mask]
        out["late_normal_holdout"] = {
            "n_samples": int(ln_mask.sum()),
            "total_fh": round(float(ln_df["duration_s"].sum()) / 3600.0, 2),
            "threshold_p95_val": round(tau, 6),
            "fa_per_100_fh": round(
                false_alarms_per_100_fh(ln_df["label"], ln_scores, ln_df["duration_s"], tau), 4
            ),
            "mean_score": round(float(np.mean(ln_scores)), 5),
            "p95_score": round(float(np.percentile(ln_scores, 95)), 5),
        }

    return out


def _make_lgbm(
    n_estimators: int = 400,
    learning_rate: float = 0.03,
    num_leaves: int = 31,
    min_child_samples: int = 20,
    seed: int = 42,
):
    import lightgbm as lgb

    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def run_lgbm_full(
    df: pd.DataFrame,
    fcols: list[str],
    subset: str,
    save_model: bool = True,
    seed: int = 42,
) -> dict[str, object]:
    """Train LightGBM on 100% of Train, calibrate on Normal-Val, evaluate all slices."""
    t0 = time.perf_counter()
    tr_mask = df["split"] == "train"
    tr = df.loc[tr_mask]
    cal_mask, cal_source = _get_val_normal_calibration_mask(df)

    model = _make_lgbm(seed=seed)
    model.fit(tr[fcols], tr["label"])

    all_scores = model.predict_proba(df[fcols])[:, 1]
    va_norm = all_scores[cal_mask.to_numpy()]

    eval_out = _evaluate_all_slices(df, all_scores, va_norm)

    # Top-25 feature importances for drift/shortcut audit
    imp = model.feature_importances_
    order = np.argsort(-imp)[:25]
    top_features = [{"feature": fcols[i], "gain_split_count": int(imp[i])} for i in order]

    # Save model artifact for cross-aircraft transfer (e.g. 320-DIFF -> 321-DIFF)
    model_path_str = None
    if save_model:
        art_dir = Path("artifacts")
        art_dir.mkdir(exist_ok=True)
        mp = art_dir / f"lgbm_{_slug(subset)}.txt"
        model.booster_.save_model(str(mp))
        model_path_str = str(mp)

    # Walk-forward 3-fold evaluation for early-fault subsets (320-HPV, 321-DIFF)
    wf_results: dict[str, object] = {}
    for fc in ("wf_fold_0", "wf_fold_1", "wf_fold_2"):
        if fc in df.columns:
            ftr = df[df[fc] == "train"]
            fva = df[df[fc] == "val"]
            if len(ftr) > 0 and len(fva) > 0 and ftr["label"].nunique() == 2 and fva["label"].nunique() == 2:
                fm = _make_lgbm(seed=seed)
                fm.fit(ftr[fcols], ftr["label"])
                # Calibrate strictly on tail 10% of fold train normal
                ftn = ftr[ftr["label"] == 0].sort_values("flight_ordinal")
                k = max(20, int(0.10 * len(ftn)))
                cal_s = fm.predict_proba(ftn.iloc[-k:][fcols])[:, 1]
                f_scores = fm.predict_proba(fva[fcols])[:, 1]
                wf_results[fc] = evaluate_predictions(
                    fva["label"], f_scores, durations_s=fva["duration_s"], val_normal_scores=cal_s
                )

    res: dict[str, object] = {
        "model": "LightGBM",
        "train_n": len(tr),
        "train_fault_pct": round(100.0 * float(tr["label"].mean()), 2),
        "calibration_source": cal_source,
        "calibration_n": int(cal_mask.sum()),
        "runtime_s": round(time.perf_counter() - t0, 2),
        "model_path": model_path_str,
        **eval_out,
        "top_features": top_features,
    }
    if wf_results:
        res["walk_forward_folds"] = wf_results
    return res


def _extract_pos_probs(preds, pos_col: str = "fault_warning") -> np.ndarray:
    """Safely extract positive-class probability strictly by column name (never by position).

    NVIDIA `sdm.models.KumoTabular` can return class columns in non-deterministic order
    (e.g. `['fault_warning', 'normal']` vs `['normal', 'fault_warning']`), so indexing
    `iloc[:, 1]` silently inverts AUROC on some runs.
    """
    if hasattr(preds, "to_pandas"):
        pdf = preds.to_pandas()
        if pos_col in pdf.columns:
            return pdf[pos_col].to_numpy(dtype=np.float64)
        if "1" in pdf.columns:
            return pdf["1"].to_numpy(dtype=np.float64)
        raise KeyError(f"Expected positive class column {pos_col!r} in Kumo output columns {list(pdf.columns)}")
    arr = preds.detach().float().cpu().numpy() if hasattr(preds, "detach") else np.asarray(preds, dtype=np.float64)
    return arr[:, 1] if arr.ndim == 2 and arr.shape[1] >= 2 else arr.reshape(-1)


def _select_stratified_chronological(df_sub: pd.DataFrame, cap: int, seed: int = 42) -> pd.DataFrame:
    """Subsample preserving chronological coverage & exact class ratio when VRAM-bounded."""
    if cap <= 0 or len(df_sub) <= cap:
        return df_sub.sort_values("flight_ordinal")
    df_s = df_sub.sort_values("flight_ordinal")
    pos = df_s[df_s["label"] == 1]
    neg = df_s[df_s["label"] == 0]
    n_pos = max(1, round(cap * len(pos) / len(df_s)))
    n_neg = max(1, cap - n_pos)
    p_idx = np.linspace(0, len(pos) - 1, min(n_pos, len(pos)), dtype=int)
    n_idx = np.linspace(0, len(neg) - 1, min(n_neg, len(neg)), dtype=int)
    return pd.concat([pos.iloc[p_idx], neg.iloc[n_idx]]).sort_values("flight_ordinal")


def run_kumo_tabular_full(
    df: pd.DataFrame,
    fcols: list[str],
    ctx_cap: int = 1200,
    query_chunk: int = 512,
    num_estimators: int = 8,
    seed: int = 42,
) -> dict[str, object]:
    """Run NVIDIA Kumo-Tabular (ICL zero-shot) with chunked inference across ALL Test/Audit rows."""
    try:
        import sdm
        import torch
    except ImportError as exc:
        return {"model": "nvidia/Kumo-Tabular (ICL)", "status": "skipped", "reason": f"sdm not installed: {exc}"}

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_full = df[df["split"] == "train"]
    cal_mask, cal_source = _get_val_normal_calibration_mask(df)

    # Exclude calibration tail rows from ICL context so threshold calibration stays unbiased
    ctx_pool = tr_full.loc[~cal_mask.loc[tr_full.index]] if cal_source == "train_tail_10pct_normal" else tr_full
    ctx_df_raw = _select_stratified_chronological(ctx_pool, cap=ctx_cap, seed=seed)

    ctx_df = ctx_df_raw[fcols + ["label"]].copy()
    ctx_df["label"] = ctx_df["label"].map({0: "normal", 1: "fault_warning"})
    stypes = sdm.infer_stypes(ctx_df, overrides={"label": "categorical"})
    x_stypes = {k: v for k, v in stypes.items() if k != "label"}
    ctx_t = sdm.TableTensor.from_pandas(df=ctx_df, stypes=stypes, device=device)

    model = sdm.models.KumoTabular(task="classification", device=device)

    # Only score rows we need: calibration + test + late_normal_holdout
    eval_mask = (
        cal_mask
        | (df["split"] == "test")
        | (df["split"] == "late_normal_holdout")
    ).to_numpy()
    eval_indices = np.flatnonzero(eval_mask)

    all_scores = np.full(len(df), np.nan, dtype=np.float64)
    with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for start in range(0, len(eval_indices), query_chunk):
            batch_idx = eval_indices[start : start + query_chunk]
            q_df = df.iloc[batch_idx][fcols].copy()
            q_t = sdm.TableTensor.from_pandas(df=q_df, stypes=x_stypes, device=device)
            preds = model(
                x_context=ctx_t.drop_columns("label"),
                y_context=ctx_t["label"],
                x_query=q_t,
                num_estimators=num_estimators,
            )
            all_scores[batch_idx] = _extract_pos_probs(preds, pos_col="fault_warning")

    va_norm = all_scores[cal_mask.to_numpy()]
    eval_out = _evaluate_all_slices(df, all_scores, va_norm)

    return {
        "model": "nvidia/Kumo-Tabular (ICL)",
        "device": str(device),
        "context_n": len(ctx_df),
        "context_cap_requested": int(ctx_cap),
        "context_full_train_n": len(ctx_pool),
        "context_fault_pct": round(100.0 * float((ctx_df["label"] == "fault_warning").mean()), 2),
        "num_estimators": int(num_estimators),
        "query_chunk": int(query_chunk),
        "calibration_source": cal_source,
        "calibration_n": int(cal_mask.sum()),
        "runtime_s": round(time.perf_counter() - t0, 2),
        **eval_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generalized Pneuma tabular benchmark")
    parser.add_argument("--subset", required=True, help="One of the 9 Pneuma subsets (e.g. 320-DIFF, 777-PRSOV)")
    parser.add_argument("--extract-only", action="store_true", help="Only extract and cache features parquet")
    parser.add_argument("--force-extract", action="store_true", help="Re-extract even if cache exists")
    parser.add_argument("--skip-kumo", action="store_true", help="Skip NVIDIA Kumo-Tabular run")
    parser.add_argument("--kumo-ctx-cap", type=int, default=1200, help="Stratified ICL context cap (0=unlimited)")
    parser.add_argument("--kumo-query-chunk", type=int, default=512, help="Query batch size for Kumo-Tabular")
    parser.add_argument("--kumo-estimators", type=int, default=8, help="num_estimators for Kumo-Tabular")
    parser.add_argument("--max-flights-debug", type=int, default=0, help="Debug cap (0 = FULL dataset)")
    parser.add_argument("--no-save-model", action="store_true", help="Do not save LightGBM booster file")
    parser.add_argument("--out-suffix", default="", help="Optional suffix for output JSON filename")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[TABULAR BENCH] subset={args.subset} | debug_cap={args.max_flights_debug}", flush=True)
    df = load_or_extract_features(
        args.subset,
        max_flights_debug=args.max_flights_debug,
        force_extract=args.force_extract,
    )
    if args.extract_only:
        print(f"[EXTRACT ONLY DONE] {args.subset} in {time.perf_counter() - t0:.1f}s", flush=True)
        return

    fcols = _meta_columns(df)
    print(f"[INFO] {args.subset}: {len(df):,} flights, {len(fcols)} features", flush=True)

    models_out = [
        run_lgbm_full(df, fcols, subset=args.subset, save_model=not args.no_save_model, seed=args.seed),
    ]
    if not args.skip_kumo:
        models_out.append(
            run_kumo_tabular_full(
                df,
                fcols,
                ctx_cap=args.kumo_ctx_cap,
                query_chunk=args.kumo_query_chunk,
                num_estimators=args.kumo_estimators,
                seed=args.seed,
            )
        )

    results = {
        "subset": args.subset,
        "full_dataset": args.max_flights_debug == 0,
        "n_flights_total": len(df),
        "n_features": len(fcols),
        "models": models_out,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }

    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)
    out_json = res_dir / f"tabular_bench_{_slug(args.subset)}{args.out_suffix}.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[TABULAR DONE] {out_json}", flush=True)
    for m in models_out:
        tm = m.get("test_metrics", {})
        print(
            f"  {m.get('model')}: AUROC={tm.get('auroc')} AUPRC={tm.get('auprc')} "
            f"P@R10_fc={tm.get('p_at_r10_fc')} FA/100FH={tm.get('fa_per_100_fh')} ({m.get('runtime_s')}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
