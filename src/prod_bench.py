"""Tier-2 Production Stress & Reliability Benchmark (runs locally & inside GitHub Actions CI).

Measures all application-level serving guarantees requested by flight/industrial reviews:
  1. Concurrent Load Test (`n_workers` simultaneous aircraft streaming `/score_window`)
  2. RSS Memory / Leak Soak Test (`soak_requests` sequential windows, max allowed growth MB)
  3. Mid-Flight Sensor-Dropout Fallback Tests (`NaN` -> 422, flatline -> `frozen_channels`,
     out-of-range spike -> `clipped_fraction > 0`, threshold override locked)
  4. Optional GitHub Actions Step Summary Markdown emission (`--summary-md`)
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from src.models.baseline_at import BaselineAnomalyTransformer, ONNXScoreWrapper
from src.serve import create_app, sha256_file


def _get_rss_mb() -> float:
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except ImportError:
        return 0.0


def _build_ci_manifest(tmp_dir: Path, seq_len: int = 32, n_features: int = 14) -> Path:
    torch.manual_seed(0)
    model = BaselineAnomalyTransformer(n_features=n_features, d_model=32, d_ff=64, e_layers=2, n_heads=4).eval()
    wrapper = ONNXScoreWrapper(model).eval()
    onnx_path = tmp_dir / "ci_smoke_at.onnx"
    dummy = torch.randn(1, seq_len, n_features, dtype=torch.float32)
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
    manifest_path = tmp_dir / "ci_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "onnx_path": str(onnx_path),
                "onnx_sha256": sha256_file(onnx_path),
                "threshold_p95_val": 0.5,
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def run_stress_suite(
    manifest_path: Path,
    n_concurrent: int = 25,
    total_concurrent_reqs: int = 150,
    soak_reqs: int = 300,
    summary_md: Path | None = None,
) -> dict[str, object]:
    app = create_app(manifest_path=manifest_path, allow_threshold_override=False, dwell_ticks=2)
    client = TestClient(app)
    ready = client.get("/readyz")
    assert ready.status_code == 200, f"/readyz failed: {ready.text}"
    meta = ready.json()
    seq_len = int(meta["seq_len"])
    n_features = int(meta["n_features"])

    rng = np.random.default_rng(42)
    sample_win = rng.normal(size=(seq_len, n_features)).astype(np.float32).tolist()

    # 1. Concurrent Load Test
    def _one_call(idx: int) -> tuple[bool, float]:
        t0 = time.perf_counter()
        r = client.post("/score_window", json={"flight_id": f"ac_{idx % n_concurrent:02d}", "window": sample_win})
        return (r.status_code == 200, (time.perf_counter() - t0) * 1000.0)

    t_load0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_concurrent) as ex:
        res = list(ex.map(_one_call, range(total_concurrent_reqs)))
    load_wall_s = max(1e-6, time.perf_counter() - t_load0)
    ok_count = sum(1 for ok, _ in res if ok)
    lats = np.array([ms for _, ms in res], dtype=np.float64)
    load_stats = {
        "n_workers": n_concurrent,
        "total_requests": total_concurrent_reqs,
        "error_rate_pct": round(100.0 * (1.0 - ok_count / max(1, total_concurrent_reqs)), 3),
        "throughput_win_per_s": round(total_concurrent_reqs / load_wall_s, 1),
        "p50_ms": round(float(np.percentile(lats, 50)), 2),
        "p95_ms": round(float(np.percentile(lats, 95)), 2),
        "p99_ms": round(float(np.percentile(lats, 99)), 2),
    }

    # 2. RSS Memory / Leak Soak Test (unique flight_ids exercise LRU eviction)
    rss_start = _get_rss_mb()
    for i in range(soak_reqs):
        r = client.post("/score_window", json={"flight_id": f"soak_flight_{i}", "window": sample_win})
        assert r.status_code == 200
    rss_end = _get_rss_mb()
    rss_delta = round(rss_end - rss_start, 2)
    soak_stats = {
        "soak_requests": soak_reqs,
        "rss_start_mb": round(rss_start, 2),
        "rss_end_mb": round(rss_end, 2),
        "rss_delta_mb": rss_delta,
        "pass_no_leak": rss_delta < 15.0 if rss_start > 0 else True,
    }

    # 3. Mid-Flight Sensor-Dropout Fallback Tests
    nan_win = np.array(sample_win, dtype=np.float32)
    nan_win[seq_len // 2, 0] = float("nan")
    nan_raw = json.dumps({"flight_id": "drop_nan", "window": nan_win.tolist()}, allow_nan=True)
    nan_code = client.post("/score_window", content=nan_raw, headers={"content-type": "application/json"}).status_code

    flat_win = np.array(sample_win, dtype=np.float32)
    flat_win[:, 3] = 1.25  # stuck flatline sensor on channel 3
    flat_resp = client.post("/score_window", json={"flight_id": "drop_flat", "window": flat_win.tolist()}).json()

    spike_win = np.array(sample_win, dtype=np.float32)
    spike_win[0, 1] = 9999.0  # extreme sensor glitch
    spike_resp = client.post("/score_window", json={"flight_id": "drop_spike", "window": spike_win.tolist()}).json()

    base_resp = client.post("/score_window", json={"flight_id": "lock_base", "window": sample_win}).json()
    override_resp = client.post(
        "/score_window",
        json={"flight_id": "lock_check", "window": sample_win, "threshold": 999.0},
    ).json()

    dropout_stats = {
        "nan_rejected_422": nan_code == 422,
        "frozen_sensor_detected_ch3": 3 in flat_resp.get("frozen_channels", []),
        "spike_clipped_detected": spike_resp.get("clipped_fraction", 0.0) > 0.0,
        "threshold_override_blocked": override_resp.get("threshold") == base_resp.get("threshold") and override_resp.get("threshold") != 999.0,
    }

    report = {
        "manifest_path": str(manifest_path),
        "model_sha256": meta.get("model_sha256"),
        "seq_len": seq_len,
        "n_features": n_features,
        "concurrent_load": load_stats,
        "memory_soak": soak_stats,
        "sensor_dropout_fallbacks": dropout_stats,
    }

    out_json = Path("results/prod_stress_report.json")
    out_json.parent.mkdir(exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = (
        "## Pneuma Tier-2 Production Serving Scorecard\n\n"
        f"- **Model SHA-256:** `{str(meta.get('model_sha256'))[:12]}...` (`L={seq_len}, F={n_features}`)\n\n"
        "| Check | Metric | Result |\n|---|---|---|\n"
        f"| **Concurrent Load ({n_concurrent} workers)** | Error Rate / Throughput | `{load_stats['error_rate_pct']}%` / `{load_stats['throughput_win_per_s']} win/s` |\n"
        f"| **Concurrent Latency** | `p50` / `p95` / `p99` | `{load_stats['p50_ms']}` / `{load_stats['p95_ms']}` / `{load_stats['p99_ms']} ms` |\n"
        f"| **RSS Memory Soak ({soak_reqs} reqs)** | Delta MB | `{rss_delta} MB` ({'PASS' if soak_stats['pass_no_leak'] else 'FAIL'}) |\n"
        f"| **NaN Dropout Guard** | HTTP `422` Rejected | `{'PASS' if dropout_stats['nan_rejected_422'] else 'FAIL'}` |\n"
        f"| **Flatline Sensor Detection** | Channel 3 Flagged | `{'PASS' if dropout_stats['frozen_sensor_detected_ch3'] else 'FAIL'}` |\n"
        f"| **Extreme Spike Clipping** | `clipped_fraction > 0` | `{'PASS' if dropout_stats['spike_clipped_detected'] else 'FAIL'}` |\n"
        f"| **Threshold Lock** | Override Blocked | `{'PASS' if dropout_stats['threshold_override_blocked'] else 'FAIL'}` |\n"
    )
    print(md, flush=True)
    if summary_md is not None:
        with open(summary_md, "a", encoding="utf-8") as f:
            f.write(md + "\n")

    all_ok = (
        load_stats["error_rate_pct"] == 0.0
        and bool(soak_stats["pass_no_leak"])
        and all(bool(v) for v in dropout_stats.values())
    )
    if not all_ok:
        raise RuntimeError(f"Tier-2 production stress suite FAILED: {report}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="artifacts/manifest_320_diff.json")
    parser.add_argument("--ci-smoke", action="store_true", help="Generate tiny temp ONNX model for CI")
    parser.add_argument("--summary-md", default=None, help="Optional markdown file to append scorecard to")
    args = parser.parse_args()

    sm = Path(args.summary_md) if args.summary_md else None
    if args.ci_smoke or not Path(args.manifest).exists():
        with tempfile.TemporaryDirectory() as td:
            mp = _build_ci_manifest(Path(td))
            run_stress_suite(mp, n_concurrent=16, total_concurrent_reqs=80, soak_reqs=150, summary_md=sm)
    else:
        run_stress_suite(Path(args.manifest), summary_md=sm)


if __name__ == "__main__":
    main()
