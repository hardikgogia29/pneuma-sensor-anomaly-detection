"""Validation-only LightGBM hyperparameter sweep & cross-aircraft zero-shot transfer.

Strictly adheres to zero Test peeking:
  - Hyperparameter selection optimizes Validation AUPRC (or tail-normal FA stability on
    walk-forward subsets `320-HPV`, `321-DIFF` via chronological internal 80/20 val inside train).
  - Blind Test metrics are reported ONCE for the Val-selected winner.
  - Zero-shot cross-aircraft transfer evaluates `320-DIFF -> 321-DIFF` and `320-WEAV -> 321-WEAV`
    using both LightGBM and NVIDIA Kumo-Tabular (`0` shared physical fingerprints).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from src.bench_tabular import (
    _evaluate_all_slices,
    _get_val_normal_calibration_mask,
    _meta_columns,
    _slug,
    load_or_extract_features,
    run_kumo_tabular_full,
)
from src.metrics import evaluate_predictions

LGBM_GRID = [
    {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 30, "colsample_bytree": 0.7},
    {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20, "colsample_bytree": 0.8},
    {"n_estimators": 600, "learning_rate": 0.02, "num_leaves": 31, "min_child_samples": 40, "colsample_bytree": 0.6},
    {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 30, "colsample_bytree": 0.7},
    {"n_estimators": 800, "learning_rate": 0.01, "num_leaves": 15, "min_child_samples": 50, "colsample_bytree": 0.6},
    {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 50, "reg_alpha": 1.0, "reg_lambda": 5.0, "colsample_bytree": 0.7},
]

SUBSETS = [
    "320-DIFF",
    "320-HPV",
    "320-PRV",
    "320-WEAV",
    "320-LOW",
    "321-DIFF",
    "321-WEAV",
    "777-PRSOV",
    "787-CAC",
]


def _get_sweep_val_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (fit_df, sel_val_df, source_tag) strictly inside non-Test rows."""
    va = df[df["split"] == "val"]
    if len(va) > 0 and va["label"].nunique() == 2:
        return df[df["split"] == "train"], va, "val_split"
    # Walk-forward subsets (no explicit val): chronological last 20% of train
    tr = df[df["split"] == "train"].sort_values("flight_ordinal")
    cut = int(0.80 * len(tr))
    return tr.iloc[:cut], tr.iloc[cut:], "train_internal_80_20"


def run_lgbm_sweep_all(seed: int = 42) -> dict[str, object]:
    out: dict[str, object] = {}
    for sub in SUBSETS:
        t0 = time.perf_counter()
        df = load_or_extract_features(sub)
        fcols = _meta_columns(df)
        fit_df, sel_val_df, sel_src = _get_sweep_val_split(df)

        best_cfg = None
        best_val_auprc = -1.0
        trials = []

        for idx, cfg in enumerate(LGBM_GRID):
            params = {
                "subsample": 0.8,
                "class_weight": "balanced",
                "random_state": seed,
                "n_jobs": -1,
                "verbosity": -1,
                **cfg,
            }
            m = lgb.LGBMClassifier(**params)
            m.fit(fit_df[fcols], fit_df["label"])
            vs = m.predict_proba(sel_val_df[fcols])[:, 1]
            vm = evaluate_predictions(sel_val_df["label"], vs)
            va_auprc = float(vm["auprc"] or 0.0)
            trials.append({"trial": idx, "cfg": cfg, "val_auroc": vm["auroc"], "val_auprc": vm["auprc"], "val_p_at_r10_fc": vm["p_at_r10_fc"]})
            if va_auprc > best_val_auprc:
                best_val_auprc = va_auprc
                best_cfg = cfg

        # Refit winner on FULL Train split and evaluate blind on Test + audit slices
        assert best_cfg is not None
        tr_full = df[df["split"] == "train"]
        cal_mask, cal_src = _get_val_normal_calibration_mask(df)
        winner = lgb.LGBMClassifier(
            subsample=0.8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
            **best_cfg,
        )
        winner.fit(tr_full[fcols], tr_full["label"])
        all_scores = winner.predict_proba(df[fcols])[:, 1]
        va_norm = all_scores[cal_mask.to_numpy()]
        eval_out = _evaluate_all_slices(df, all_scores, va_norm)

        out[sub] = {
            "subset": sub,
            "selection_source": sel_src,
            "best_cfg": best_cfg,
            "best_val_auprc": round(best_val_auprc, 5),
            "calibration_source": cal_src,
            "runtime_s": round(time.perf_counter() - t0, 2),
            "trials": trials,
            **eval_out,
        }
        tm = eval_out["test_metrics"]
        print(
            f"[SWEEP] {sub}: best_val_AUPRC={best_val_auprc:.4f} -> TEST AUROC={tm['auroc']} "
            f"AUPRC={tm['auprc']} P@R10_fc={tm['p_at_r10_fc']} FA/100FH={tm.get('fa_per_100_fh')} ({out[sub]['runtime_s']}s)",
            flush=True,
        )

    out_path = Path("results/lgbm_sweep_all_subsets.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_cross_aircraft_transfer(include_kumo: bool = True) -> dict[str, object]:
    pairs = [("320-DIFF", "321-DIFF"), ("320-WEAV", "321-WEAV")]
    out: dict[str, object] = {}
    for src_sub, tgt_sub in pairs:
        src_df = load_or_extract_features(src_sub)
        tgt_df = load_or_extract_features(tgt_sub)
        fcols = [c for c in _meta_columns(src_df) if c in set(_meta_columns(tgt_df))]

        # Verify ZERO physical fingerprint overlap between source and target
        src_fps = set(src_df["content_fingerprint"].dropna().astype(str))
        tgt_fps = set(tgt_df["content_fingerprint"].dropna().astype(str))
        overlap = len(src_fps & tgt_fps)

        src_tr = src_df[src_df["split"] == "train"]
        src_va_norm = src_df[(src_df["split"] == "val") & (src_df["label"] == 0)]
        tgt_eval = tgt_df[tgt_df["split"] == "test"] if tgt_sub != "321-DIFF" else tgt_df[tgt_df["split"].isin(["train", "test"])]

        # 1. LightGBM zero-shot transfer
        t0 = time.perf_counter()
        m = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        m.fit(src_tr[fcols], src_tr["label"])
        vn_s = m.predict_proba(src_va_norm[fcols])[:, 1] if len(src_va_norm) else None
        te_s = m.predict_proba(tgt_eval[fcols])[:, 1]
        lgbm_m = evaluate_predictions(
            tgt_eval["label"], te_s, durations_s=tgt_eval["duration_s"], val_normal_scores=vn_s
        )
        pair_out: dict[str, object] = {
            "source": src_sub,
            "target": tgt_sub,
            "fp_overlap": overlap,
            "target_eval_n": len(tgt_eval),
            "n_features": len(fcols),
            "LightGBM": {"test_metrics": lgbm_m, "runtime_s": round(time.perf_counter() - t0, 2)},
        }
        print(
            f"[TRANSFER] {src_sub} -> {tgt_sub} (overlap={overlap}) LightGBM: "
            f"AUROC={lgbm_m['auroc']} AUPRC={lgbm_m['auprc']} P@R10_fc={lgbm_m['p_at_r10_fc']}",
            flush=True,
        )

        # 2. NVIDIA Kumo-Tabular zero-shot cross-aircraft transfer
        if include_kumo:
            combo_src = src_tr.assign(split="train")
            combo_va = src_va_norm.assign(split="val")
            combo_tgt = tgt_eval.assign(split="test")
            combo = pd.concat([combo_src, combo_va, combo_tgt], ignore_index=True)
            kres = run_kumo_tabular_full(combo, fcols, ctx_cap=1200, query_chunk=512, num_estimators=8, seed=42)
            pair_out["Kumo-Tabular"] = kres
            km = kres.get("test_metrics", {})
            print(
                f"[TRANSFER] {src_sub} -> {tgt_sub} Kumo-Tabular: "
                f"AUROC={km.get('auroc')} AUPRC={km.get('auprc')} P@R10_fc={km.get('p_at_r10_fc')}",
                flush=True,
            )

        out[f"{_slug(src_sub)}_to_{_slug(tgt_sub)}"] = pair_out

    out_path = Path("results/cross_aircraft_transfer.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sweep", "transfer", "both"], default="both")
    parser.add_argument("--skip-kumo-transfer", action="store_true")
    args = parser.parse_args()
    if args.mode in ("sweep", "both"):
        run_lgbm_sweep_all()
    if args.mode in ("transfer", "both"):
        run_cross_aircraft_transfer(include_kumo=not args.skip_kumo_transfer)


if __name__ == "__main__":
    main()
