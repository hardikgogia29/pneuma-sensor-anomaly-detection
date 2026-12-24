"""Benchmark ONNX sliding-window latency & throughput across window sizes L in {32,64,128,256,512}."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.models.baseline_at import BaselineAnomalyTransformer, ONNXScoreWrapper


def benchmark_window_sizes(
    n_features: int = 14,
    window_sizes: tuple[int, ...] = (32, 64, 128, 256, 512),
    n_runs: int = 100,
) -> list[dict[str, float | int]]:
    art_dir = Path("artifacts/window_sweep")
    art_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float | int]] = []

    for L in window_sizes:
        model = BaselineAnomalyTransformer(
            n_features=n_features, d_model=64, d_ff=128, e_layers=2, n_heads=4, dropout=0.1
        ).eval()
        wrapper = ONNXScoreWrapper(model).eval()
        onnx_path = art_dir / f"baseline_at_L{L}.onnx"
        dummy_t = torch.randn(1, L, n_features, dtype=torch.float32)
        torch.onnx.export(
            wrapper,
            dummy_t,
            str(onnx_path),
            input_names=["window"],
            output_names=["score"],
            dynamic_axes={"window": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        x = np.random.randn(1, L, n_features).astype(np.float32)
        for _ in range(10):
            sess.run(None, {"window": x})

        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            sess.run(None, {"window": x})
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        p50 = float(np.percentile(times_ms, 50))
        p95 = float(np.percentile(times_ms, 95))
        p99 = float(np.percentile(times_ms, 99))
        throughput = 1000.0 / float(np.mean(times_ms))
        row = {
            "seq_len": L,
            "buffer_seconds_1hz": L,
            "onnx_kb": round(onnx_path.stat().st_size / 1024, 1),
            "cpu_p50_ms": round(p50, 3),
            "cpu_p95_ms": round(p95, 3),
            "cpu_p99_ms": round(p99, 3),
            "throughput_win_per_s": round(throughput, 1),
            "pct_of_1hz_budget_p99": round(100.0 * p99 / 1000.0, 3),
        }
        rows.append(row)
        print(
            f"  L={L:3d}s | {row['onnx_kb']:6.1f} KB | p50={p50:.3f}ms | p95={p95:.3f}ms | "
            f"p99={p99:.3f}ms | {throughput:.0f} win/s ({row['pct_of_1hz_budget_p99']:.2f}% of 1Hz budget)",
            flush=True,
        )

    out_path = Path("results/window_latency_sweep.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    benchmark_window_sizes()
