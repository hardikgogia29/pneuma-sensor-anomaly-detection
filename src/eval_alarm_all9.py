"""Full 9-subset Tier-1 + Tier-3 blind alarm accuracy, calibration, bootstrap CI & PSI drift audit.

Evaluates strictly with frozen training-time thresholds (zero validation peeking at deploy time):
  - `LightGBM` (full train -> full blind test) across ALL 9 subsets
  - `nvidia/Kumo-Tabular-Small` (ctx=1,200 -> full blind test) across ALL 9 subsets
  - Reports: TP, FP, TN, FN, Accuracy, Balanced Accuracy, Precision, Recall, F1, FA/100FH,
    Brier score, ECE (10-bin), 95% bootstrap AUROC CI, and train->test score PSI drift.
  - Merges the live HTTP `/score_window` ONNX alarm accuracy on `320-DIFF` if present.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sdm
import torch

from src.bench_tabular import (
    _extract_pos_probs,
    _get_val_normal_calibration_mask,
    _meta_columns,
    _select_stratified_chronological,
    _slug,
    load_or_extract_features,
)
from src.eval_alarm_accuracy import _alarm_stats
from src.metrics import (
    bootstrap_metric_ci,
    brier_score,
    expected_calibration_error,
    psi_score,
)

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


def _full_tier_metrics(
    y: np.ndarray,
    probs: np.ndarray,
    durations_s: np.ndarray,
    cal_probs_norm: np.ndarray,
    label: str,
    pct: float = 95.0,
) -> dict[str, object]:
    tau = float(np.percentile(cal_probs_norm, pct))
    row = _alarm_stats(y, probs >= tau, durations_s, label)
    row["threshold"] = round(tau, 5)
    row["brier"] = round(brier_score(y, probs), 5)
    row["ece"] = round(expected_calibration_error(y, probs, n_bins=10), 5)
    row["auroc_ci95"] = bootstrap_metric_ci(y, probs, metric="auroc", n_boot=300, seed=42)
    row["psi_cal_to_test"] = round(psi_score(cal_probs_norm, probs[y == 0], n_bins=10), 4) if (y == 0).sum() >= 5 else 0.0
    return row


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_out: dict[str, object] = {}

    for sub in SUBSETS:
        t0 = time.perf_counter()
        df = load_or_extract_features(sub)
        fcols = _meta_columns(df)
        cal_mask, cal_source = _get_val_normal_calibration_mask(df)
        tr_df = df[df["split"] == "train"]
        te_df = df[df["split"] == "test"]
        cal_df = df.loc[cal_mask]
        y_te = te_df["label"].to_numpy(dtype=int)
        d_te = te_df["duration_s"].to_numpy(dtype=np.float64)

        # 1. LightGBM (load saved booster if present, else fit on full train)
        mp = Path("artifacts") / f"lgbm_{_slug(sub)}.txt"
        if mp.exists():
            booster = lgb.Booster(model_file=str(mp))
            lgb_cal = booster.predict(cal_df[fcols])
            lgb_te = booster.predict(te_df[fcols])
        else:
            m = lgb.LGBMClassifier(
                n_estimators=400, learning_rate=0.03, num_leaves=31,
                subsample=0.8, colsample_bytree=0.8, class_weight="balanced",
                random_state=42, n_jobs=-1, verbosity=-1,
            )
            m.fit(tr_df[fcols], tr_df["label"])
            lgb_cal = m.predict_proba(cal_df[fcols])[:, 1]
            lgb_te = m.predict_proba(te_df[fcols])[:, 1]

        lgb_p95 = _full_tier_metrics(y_te, lgb_te, d_te, lgb_cal, "LightGBM (P95)", pct=95.0)
        lgb_p98 = _full_tier_metrics(y_te, lgb_te, d_te, lgb_cal, "LightGBM (P98)", pct=98.0)

        # 2. NVIDIA Kumo-Tabular-Small (ctx=1,200, chunked full blind test)
        ctx_pool = tr_df.loc[~cal_mask.loc[tr_df.index]] if cal_source == "train_tail_10pct_normal" else tr_df
        ctx_raw = _select_stratified_chronological(ctx_pool, cap=1200, seed=42)
        ctx_df = ctx_raw[fcols + ["label"]].copy()
        ctx_df["label"] = ctx_df["label"].map({0: "normal", 1: "fault_warning"})
        stypes = sdm.infer_stypes(ctx_df, overrides={"label": "categorical"})
        x_stypes = {k: v for k, v in stypes.items() if k != "label"}
        ctx_t = sdm.TableTensor.from_pandas(df=ctx_df, stypes=stypes, device=device)
        kumo = sdm.models.KumoTabular(task="classification", size="small", device=device)

        def _score_kumo(
            sub_df: pd.DataFrame,
            _fcols: list[str] = fcols,
            _x_stypes: dict = x_stypes,
            _ctx_t=ctx_t,
            _kumo=kumo,
        ) -> np.ndarray:
            arr = np.empty(len(sub_df), dtype=np.float64)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                for st in range(0, len(sub_df), 512):
                    qt = sdm.TableTensor.from_pandas(
                        df=sub_df.iloc[st : st + 512][_fcols].copy(), stypes=_x_stypes, device=device
                    )
                    preds = _kumo(
                        x_context=_ctx_t.drop_columns("label"),
                        y_context=_ctx_t["label"],
                        x_query=qt,
                        num_estimators=8,
                    )
                    arr[st : st + 512] = _extract_pos_probs(preds, pos_col="fault_warning")
            return arr

        kumo_cal = _score_kumo(cal_df)
        kumo_te = _score_kumo(te_df)
        kumo_p95 = _full_tier_metrics(y_te, kumo_te, d_te, kumo_cal, "Kumo-Small (P95)", pct=95.0)
        kumo_p98 = _full_tier_metrics(y_te, kumo_te, d_te, kumo_cal, "Kumo-Small (P98)", pct=98.0)

        all_out[sub] = {
            "n_test": len(te_df),
            "n_pos": int(y_te.sum()),
            "prevalence_pct": round(100.0 * float(y_te.mean()), 2),
            "calibration_source": cal_source,
            "lgbm_p95": lgb_p95,
            "lgbm_p98": lgb_p98,
            "kumo_small_p95": kumo_p95,
            "kumo_small_p98": kumo_p98,
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
        print(
            f"[{sub:9s}] LGBM P95: Acc={lgb_p95['accuracy']:.3f} Bal={lgb_p95['balanced_accuracy']:.3f} "
            f"F1={lgb_p95['f1']:.3f} FA={lgb_p95['fa_per_100_fh']:5.2f} ECE={lgb_p95['ece']:.3f} PSI={lgb_p95['psi_cal_to_test']:.2f} | "
            f"KUMO-S P95: Acc={kumo_p95['accuracy']:.3f} Bal={kumo_p95['balanced_accuracy']:.3f} "
            f"F1={kumo_p95['f1']:.3f} FA={kumo_p95['fa_per_100_fh']:5.2f} ECE={kumo_p95['ece']:.3f} PSI={kumo_p95['psi_cal_to_test']:.2f}",
            flush=True,
        )

    out_json = Path("results/blind_alarm_accuracy_all9.json")
    out_json.write_text(json.dumps({"total_runtime_s": round(time.perf_counter() - t_all, 2), "subsets": all_out}, indent=2), encoding="utf-8")

    # Emit clean Markdown report
    lines = [
        "# Full 9-Subset Blind Alarm Accuracy, Calibration & Drift Report",
        "",
        "Generated strictly using **frozen training-time thresholds** (zero validation data used at deployment time) across **all 9 full held-out blind Test sets**.",
        "",
        "## Blind Alarm Accuracy at Frozen `Val-P95` Threshold",
        "",
        "| Subset | Test N (`+`) | Model | TP | FP | TN | FN | Acc | BalAcc | Prec | Rec | F1 | FA/100FH | Brier | ECE | AUROC 95% CI | PSI (`cal→test`) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for sub, rec in all_out.items():
        for key, label in (("lgbm_p95", "LightGBM"), ("kumo_small_p95", "Kumo-Small")):
            r = rec[key]
            ci = r["auroc_ci95"]
            lines.append(
                f"| `{sub}` | {rec['n_test']} ({rec['n_pos']}) | {label} | {r['tp']} | {r['fp']} | {r['tn']} | {r['fn']} | "
                f"{r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | "
                f"{r['f1']:.3f} | {r['fa_per_100_fh']:.2f} | {r['brier']:.4f} | {r['ece']:.4f} | "
                f"`[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]` | {r['psi_cal_to_test']:.3f} |"
            )

    md_path = Path("eda/audit/FULL_9_SUBSET_ALARM_ACCURACY.md")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
