"""End-to-end hardened deployment tests covering all ONNX flight-pipeline audit fixes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

from src.metrics import evaluate_predictions, false_alarms_per_100_fh
from src.models.baseline_at import BaselineAnomalyTransformer, ONNXScoreWrapper
from src.preprocess import PhaseRobustScaler
from src.serve import (
    AlarmStateMachine,
    build_deterministic_ort_session,
    create_app,
    sha256_file,
)


def test_metrics_suite_natural_prevalence():
    labels = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    scores = np.array([0.95, 0.80, 0.40, 0.30, 0.70, 0.25, 0.20, 0.15, 0.10, 0.05])
    durations = np.full(10, 3600.0)
    val_norm = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    res = evaluate_predictions(labels, scores, durations_s=durations, val_normal_scores=val_norm)
    assert res["prevalence"] == 0.2
    assert res["auroc"] is not None and res["auroc"] > 0.9
    assert res["p_at_r10_fc"] == 1.0
    assert res["fa_per_100_fh"] == false_alarms_per_100_fh(labels, scores, durations, res["threshold_p95_val"])


def test_scaler_json_roundtrip(tmp_path: Path):
    df = pd.DataFrame({"flight_phase": [5, 5, 5, 6, 6, 6] * 5, "s1": np.linspace(1.0, 30.0, 30)})
    scaler = PhaseRobustScaler(["s1"]).fit(df)
    path = tmp_path / "scaler.json"
    scaler.save(path)
    loaded = PhaseRobustScaler.load(path)
    np.testing.assert_allclose(
        scaler.transform(df)["s1"].to_numpy(),
        loaded.transform(df)["s1"].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_alarm_state_machine_hysteresis_dwell_cooldown():
    sm = AlarmStateMachine(tau_high=0.8, tau_low=0.4, dwell_ticks=2, cooldown_ticks=2)
    assert sm.update("f1", 0.9) is False  # tick 1 above (dwell=2)
    assert sm.update("f1", 0.95) is True  # tick 2 above -> ALARM
    assert sm.update("f1", 0.5) is True  # between tau_low and tau_high -> hold ALARM
    assert sm.update("f1", 0.3) is False  # drops below tau_low -> clear + cooldown=2
    assert sm.update("f1", 0.99) is False  # cooldown 1
    assert sm.update("f1", 0.99) is False  # cooldown 2
    assert sm.update("f1", 0.99) is False  # dwell 1 post-cooldown
    assert sm.update("f1", 0.99) is True  # dwell 2 -> re-trigger


def test_onnx_export_parity_and_hardened_serving(tmp_path: Path):
    torch.manual_seed(0)
    seq_len, n_features = 32, 16
    base = BaselineAnomalyTransformer(n_features=n_features, d_model=32, d_ff=64, e_layers=2, n_heads=4).eval()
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
    sess = build_deterministic_ort_session(onnx_path, intra_threads=1, inter_threads=1)
    ort_score = sess.run(None, {"window": x.numpy()})[0]
    np.testing.assert_allclose(torch_score, ort_score, rtol=1e-4, atol=1e-4)

    # Unloaded service: /livez=200, /readyz=503
    empty_client = TestClient(create_app())
    assert empty_client.get("/livez").status_code == 200
    assert empty_client.get("/readyz").status_code == 503

    # SHA-256 mismatch fails closed -> /readyz=503
    bad_client = TestClient(create_app(onnx_path, expected_sha256="deadbeef"))
    assert bad_client.get("/readyz").status_code == 503

    # Valid manifest + SHA-256
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"onnx_path": str(onnx_path), "onnx_sha256": sha256_file(onnx_path), "threshold_p95_val": 0.5}),
        encoding="utf-8",
    )
    client = TestClient(create_app(manifest_path=manifest_path, allow_threshold_override=False))
    assert client.get("/livez").status_code == 200
    assert client.get("/readyz").status_code == 200
    assert client.get("/health").json()["warmed_up"] is True

    # Valid request: server ignores caller threshold override
    resp = client.post(
        "/score_window",
        json={"flight_id": "sample_000001", "window": x[0].numpy().tolist(), "threshold": 999.0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["threshold"] == 0.5
    assert abs(body["score"] - float(ort_score.reshape(-1)[0])) < 1e-4

    # Ragged array -> 400
    assert client.post("/score_window", json={"flight_id": "f1", "window": [[1.0, 2.0], [1.0]]}).status_code == 400
    # Wrong shape -> 400
    assert client.post("/score_window", json={"flight_id": "f1", "window": [[0.0] * n_features]}).status_code == 400
    # NaN rejection -> 422 (send raw JSON so httpx doesn't reject before reaching FastAPI)
    bad_win = x[0].numpy().copy()
    bad_win[0, 0] = float("nan")
    raw_payload = json.dumps({"flight_id": "f1", "window": bad_win.tolist()}, allow_nan=True)
    nan_resp = client.post("/score_window", content=raw_payload, headers={"content-type": "application/json"})
    assert nan_resp.status_code == 422
