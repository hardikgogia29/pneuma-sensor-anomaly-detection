"""End-to-end deployment test: PyTorch -> ONNX export -> ORT parity -> FastAPI /score_window."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from fastapi.testclient import TestClient

from src.metrics import evaluate_predictions, false_alarms_per_100_fh
from src.models.baseline_at import BaselineAnomalyTransformer, ONNXScoreWrapper
from src.serve import create_app


def test_metrics_suite_natural_prevalence():
    labels = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    scores = np.array([0.95, 0.80, 0.40, 0.30, 0.70, 0.25, 0.20, 0.15, 0.10, 0.05])
    durations = np.full(10, 3600.0)  # 1 hour each -> 8 normal flight-hours
    val_norm = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    res = evaluate_predictions(labels, scores, durations_s=durations, val_normal_scores=val_norm)
    assert res["prevalence"] == 0.2
    assert res["auroc"] is not None and res["auroc"] > 0.9
    assert res["p_at_r10_fc"] == 1.0
    assert res["fa_per_100_fh"] == false_alarms_per_100_fh(labels, scores, durations, res["threshold_p95_val"])


def test_onnx_export_parity_and_fastapi_serving(tmp_path: Path):
    torch.manual_seed(0)
    seq_len, n_features = 32, 16
    base = BaselineAnomalyTransformer(n_features=n_features, d_model=32, d_ff=64, e_layers=2, n_heads=4)
    base.eval()
    wrapper = ONNXScoreWrapper(base).eval()

    x = torch.randn(1, seq_len, n_features, dtype=torch.float32)
    with torch.no_grad():
        torch_score = wrapper(x).numpy()

    onnx_path = tmp_path / "baseline_at.onnx"
    torch.onnx.export(
        wrapper,
        x,
        str(onnx_path),
        input_names=["window"],
        output_names=["score"],
        dynamic_axes={"window": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    assert onnx_path.exists()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_score = sess.run(None, {"window": x.numpy()})[0]
    np.testing.assert_allclose(torch_score, ort_score, rtol=1e-4, atol=1e-4)

    client = TestClient(create_app(onnx_path))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    resp = client.post(
        "/score_window",
        json={"flight_id": "sample_000001", "window": x[0].numpy().tolist(), "threshold": 0.5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["flight_id"] == "sample_000001"
    assert abs(body["score"] - float(ort_score.reshape(-1)[0])) < 1e-5
    assert body["latency_ms"] >= 0.0
