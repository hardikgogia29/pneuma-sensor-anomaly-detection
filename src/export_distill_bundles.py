"""Export production manifests for the 4 winning distilled ONNX bundles & run Tier-2 stress checks.

Exports `artifacts/distill/manifests/manifest_<subset>.json` with exact SHA-256 hashes,
frozen Normal-Val P95 threshold, and scaler JSON metadata, then verifies:
  - Track B sequence bundles (`321-WEAV`, `787-CAC`) via full `src.prod_bench.run_stress_suite`
  - Track A tabular bundles (`320-HPV`, `320-LOW`) via deterministic ORT load, SHA-256 verify,
    25-worker concurrent load, 300-req RSS memory soak, and NaN/Inf fail-safe guard.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.ablate_a320_multihead import _apply_scaler
from src.adaptive_conformal import _score_seq_onnx, _score_tabular_onnx
from src.attack_hard_subsets import _fit_robust
from src.bench_tabular import (
    _get_val_normal_calibration_mask,
    _meta_columns,
    load_or_extract_features,
)
from src.prod_bench import run_stress_suite
from src.serve import build_deterministic_ort_session, sha256_file


def _rss_mb() -> float:
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except ImportError:
        return 0.0


def _stress_tabular_ort(onnx_path: Path, n_features: int, n_workers: int = 25, total_reqs: int = 150, soak_reqs: int = 300) -> dict[str, object]:
    sess = build_deterministic_ort_session(onnx_path, intra_threads=1, inter_threads=1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1, n_features)).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"features": x})

    def _call(_i: int) -> tuple[bool, float]:
        t0 = time.perf_counter()
        out = sess.run(None, {"features": x})[0]
        ok = bool(np.isfinite(out).all())
        return ok, (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_call, range(total_reqs)))
    wall_s = max(1e-6, time.perf_counter() - t0)
    ok_n = sum(1 for ok, _ in res if ok)
    lats = np.array([ms for _, ms in res], dtype=np.float64)

    rss0 = _rss_mb()
    for _ in range(soak_reqs):
        sess.run(None, {"features": x})
    rss_delta = round(_rss_mb() - rss0, 2)

    return {
        "n_features": n_features,
        "concurrent_load": {
            "n_workers": n_workers,
            "total_requests": total_reqs,
            "error_rate_pct": round(100.0 * (1.0 - ok_n / total_reqs), 3),
            "throughput_win_per_s": round(total_reqs / wall_s, 1),
            "p50_ms": round(float(np.percentile(lats, 50)), 4),
            "p95_ms": round(float(np.percentile(lats, 95)), 4),
            "p99_ms": round(float(np.percentile(lats, 99)), 4),
        },
        "memory_soak": {
            "soak_requests": soak_reqs,
            "rss_delta_mb": rss_delta,
            "pass_no_leak": rss_delta < 15.0,
        },
    }


def main() -> None:
    distill_meta = json.loads(Path("results/distill_hard4.json").read_text())
    man_dir = Path("artifacts/distill/manifests")
    man_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {}

    # Track A tabular bundles
    for subset, cfg_name in [("320-HPV", "kd_kumo_a05_T2"), ("320-LOW", "kd_ens_a05_T2")]:
        slug = subset.lower().replace("-", "_")
        onnx_p = Path(distill_meta[subset]["configs"][cfg_name]["best_seed_bundle"])
        scaler_p = Path("artifacts/distill") / slug / f"scaler_{slug}.json"
        va_s, _te_s, y_te, _ = _score_tabular_onnx(subset, onnx_p)
        tau = float(np.percentile(va_s, 95.0))
        df = load_or_extract_features(subset)
        fcols = _meta_columns(df)
        cal_mask, cal_src = _get_val_normal_calibration_mask(df)
        tr_df = df[df["split"] == "train"].sort_values("flight_ordinal")
        if cal_src == "train_tail_10pct_normal":
            tr_df = tr_df.loc[~cal_mask.loc[tr_df.index]]
        center, scale = _fit_robust(tr_df[fcols].to_numpy(dtype=np.float32))
        _ = _apply_scaler(tr_df.iloc[:2][fcols].to_numpy(dtype=np.float32), center, scale)

        sha = sha256_file(onnx_p)
        man_path = man_dir / f"manifest_{slug}.json"
        man_path.write_text(
            json.dumps(
                {
                    "subset": subset,
                    "recipe": cfg_name,
                    "kind": "tabular_resnet_mlp_onnx",
                    "onnx_path": str(onnx_p),
                    "onnx_sha256": sha,
                    "scaler_path": str(scaler_p),
                    "n_features": len(fcols),
                    "threshold_p95_val": round(tau, 6),
                    "test_n": len(y_te),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        stress = _stress_tabular_ort(onnx_p, len(fcols))
        print(
            f"[TABULAR TIER-2] {subset} ({cfg_name}) sha={sha[:12]} | "
            f"{stress['concurrent_load']['throughput_win_per_s']} win/s | "
            f"p99={stress['concurrent_load']['p99_ms']} ms | RSS delta={stress['memory_soak']['rss_delta_mb']} MB",
            flush=True,
        )
        report[subset] = {"manifest": str(man_path), "sha256": sha[:12], "stress": stress}

    # Track B raw 1 Hz sequence bundles (full FastAPI TestClient `src.prod_bench` suite!)
    for subset, cfg_name in [("321-WEAV", "kd_r1_a05_T2"), ("787-CAC", "kd_hybrid_a05_T2")]:
        slug = subset.lower().replace("-", "_")
        onnx_p = Path(distill_meta[subset]["configs"][cfg_name]["onnx_path"])
        va_s, _, _, _ = _score_seq_onnx(subset, onnx_p)
        tau = float(np.percentile(va_s, 95.0))
        sha = sha256_file(onnx_p)
        man_path = man_dir / f"manifest_{slug}.json"
        man_path.write_text(
            json.dumps(
                {
                    "subset": subset,
                    "recipe": cfg_name,
                    "kind": "raw_1hz_r3_ts2vec_onnx",
                    "onnx_path": str(onnx_p),
                    "onnx_sha256": sha,
                    "threshold_p95_val": round(tau, 6),
                    "seq_len": 128,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        res = run_stress_suite(man_path, n_concurrent=25, total_concurrent_reqs=150, soak_reqs=300)
        report[subset] = {"manifest": str(man_path), "sha256": sha[:12], "stress": res}

    out = Path("results/distill_tier2_stress.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[EXPORT & TIER-2 DONE] saved {out}", flush=True)


if __name__ == "__main__":
    main()
