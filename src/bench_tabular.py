"""Benchmark tabular baselines (LightGBM + NVIDIA Kumo-Tabular) on 320-DIFF physics features.

Uses strict `src/splits.py` chronological splits (Train -> Normal-Val threshold -> Test blind)
and unified `src/metrics.py` metrics (natural-prevalence P@R10, AUROC, AUPRC, Lift, FA/100FH).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features import extract_airbus_flight_features
from src.metrics import evaluate_predictions


def build_feature_table(
    subset: str = "320-DIFF",
    max_train: int = 800,
    max_val: int = 300,
    max_test: int = 600,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    manifest = pd.read_parquet("data/dedup/airbus_dedup_manifest.parquet")
    manifest = manifest.loc[manifest["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    meta = splits.merge(manifest, on="flight_id", how="inner").sort_values("flight_ordinal")
    pf = pq.ParquetFile("data/dedup/airbus_a320_dedup.parquet")

    rng = np.random.default_rng(seed)

    def _cap(df_s: pd.DataFrame, k: int) -> pd.DataFrame:
        if len(df_s) <= k:
            return df_s
        # Preserve chronological coverage & natural class ratio
        idx = np.sort(rng.choice(len(df_s), size=k, replace=False))
        return df_s.iloc[idx]

    tr_m = _cap(meta[meta["split"] == "train"], max_train)
    va_m = _cap(meta[meta["split"] == "val"], max_val)
    te_m = _cap(meta[meta["split"] == "test"], max_test)

    def _extract(df_s: pd.DataFrame, name: str) -> pd.DataFrame:
        rows = []
        for r in df_s.itertuples(index=False):
            raw = pf.read_row_group(int(r.dedup_rg_idx)).to_pandas()
            f = extract_airbus_flight_features(raw, subset)
            f["flight_id"] = r.flight_id
            f["label"] = int(r.label)
            f["duration_s"] = float(r.duration_s)
            rows.append(f)
        out = pd.DataFrame(rows)
        print(f"  [FEAT] {name}: {len(out)} flights, {out.shape[1]-3} features, fault%={100*out['label'].mean():.2f}%", flush=True)
        return out

    return _extract(tr_m, "train"), _extract(va_m, "val"), _extract(te_m, "test")


def run_lgbm(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, fcols: list[str]) -> dict:
    try:
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            verbosity=-1,
        )
        name = "LightGBM"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            class_weight="balanced",
            random_state=42,
        )
        name = "HistGradientBoosting (sklearn fallback)"

    t0 = time.perf_counter()
    model.fit(tr[fcols], tr["label"])
    va_scores = model.predict_proba(va[fcols])[:, 1]
    te_scores = model.predict_proba(te[fcols])[:, 1]
    va_norm = va_scores[va["label"].to_numpy() == 0]
    metrics = evaluate_predictions(
        te["label"], te_scores, durations_s=te["duration_s"], val_normal_scores=va_norm
    )
    return {"model": name, "runtime_s": round(time.perf_counter() - t0, 2), "test_metrics": metrics}


def _extract_pos_probs(preds) -> np.ndarray:
    """Safely convert NVIDIA sdm TableTensor/Tensor predictions to positive-class probs."""
    if hasattr(preds, "to_pandas"):
        pdf = preds.to_pandas()
        if pdf.shape[1] >= 2:
            return pdf.iloc[:, 1].to_numpy(dtype=np.float64)
        return pdf.iloc[:, 0].to_numpy(dtype=np.float64)
    arr = preds.detach().float().cpu().numpy() if hasattr(preds, "detach") else np.asarray(preds, dtype=np.float64)
    return arr[:, 1] if arr.ndim == 2 and arr.shape[1] >= 2 else arr.reshape(-1)


def run_kumo_tabular(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, fcols: list[str]) -> dict:
    try:
        import sdm
        import torch
    except ImportError as exc:
        return {"model": "nvidia/Kumo-Tabular", "status": "skipped", "reason": f"sdm not installed: {exc}"}

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx_df = tr[fcols + ["label"]].copy()
    va_df = va[fcols].copy()
    te_df = te[fcols].copy()

    stypes = sdm.infer_stypes(ctx_df, overrides={"label": "categorical"})
    ctx_t = sdm.TableTensor.from_pandas(df=ctx_df, stypes=stypes, device=device)
    x_stypes = {k: v for k, v in stypes.items() if k != "label"}
    va_t = sdm.TableTensor.from_pandas(df=va_df, stypes=x_stypes, device=device)
    te_t = sdm.TableTensor.from_pandas(df=te_df, stypes=x_stypes, device=device)

    model = sdm.models.KumoTabular(task="classification", device=device)
    with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        va_preds = model(
            x_context=ctx_t.drop_columns("label"),
            y_context=ctx_t["label"],
            x_query=va_t,
            num_estimators=8,
        )
        te_preds = model(
            x_context=ctx_t.drop_columns("label"),
            y_context=ctx_t["label"],
            x_query=te_t,
            num_estimators=8,
        )

    va_scores = _extract_pos_probs(va_preds)
    te_scores = _extract_pos_probs(te_preds)
    va_norm = va_scores[va["label"].to_numpy() == 0]
    metrics = evaluate_predictions(
        te["label"], te_scores, durations_s=te["duration_s"], val_normal_scores=va_norm
    )
    return {
        "model": "nvidia/Kumo-Tabular (ICL)",
        "device": str(device),
        "runtime_s": round(time.perf_counter() - t0, 2),
        "test_metrics": metrics,
    }


def main(subset: str = "320-DIFF") -> None:
    t0 = time.perf_counter()
    print(f"[TABULAR BENCH] Extracting causal physics/symmetry features for {subset}...", flush=True)
    tr, va, te = build_feature_table(subset=subset)
    fcols = [c for c in tr.columns if c not in ("flight_id", "label", "duration_s")]

    results = {
        "subset": subset,
        "n_features": len(fcols),
        "models": [
            run_lgbm(tr, va, te, fcols),
            run_kumo_tabular(tr, va, te, fcols),
        ],
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)
    out_json = res_dir / f"tabular_bench_{subset.lower().replace('-', '_')}.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[TABULAR DONE]\n{json.dumps(results, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
