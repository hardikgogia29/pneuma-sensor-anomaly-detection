"""Tests covering production-readiness audit fixes, causality, and online conformal calibration."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from src.adaptive_conformal import run_aci, run_weighted_conformal, weighted_quantile
from src.models.contrastive_recipes import CausalRevIN, R3TS2VecMIL
from src.serve import AlarmStateMachine, create_app, sha256_file


def test_alarm_state_machine_thread_safe_and_bounded_lru() -> None:
    sm = AlarmStateMachine(tau_high=0.8, tau_low=0.5, dwell_ticks=2, cooldown_ticks=1, max_flights=5)
    for i in range(25):
        sm.update(f"fl_{i}", 0.1)
    assert sm.active_flight_count == 5

    def _hit(_k: int) -> bool:
        return sm.update("concurrent_fl", 0.9)

    with ThreadPoolExecutor(max_workers=8) as ex:
        outs = list(ex.map(_hit, range(16)))
    assert any(outs)


def test_serve_fail_closed_invalid_manifest_and_inf_rejected(tmp_path: Path) -> None:
    bad_man = tmp_path / "bad.json"
    bad_man.write_text("{not valid json", encoding="utf-8")
    client = TestClient(create_app(manifest_path=bad_man))
    r = client.get("/readyz")
    assert r.status_code == 503
    assert "Invalid manifest" in r.json()["detail"]["error"]

    # Build a rank-2 tabular ONNX model & verify serving + Inf rejection
    class TinyTab(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(6, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.lin(x))

    m = TinyTab().eval()
    op = tmp_path / "tiny_tab.onnx"
    torch.onnx.export(
        m,
        torch.randn(1, 6),
        str(op),
        input_names=["features"],
        output_names=["prob"],
        dynamic_axes={"features": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    mp = tmp_path / "tab_man.json"
    mp.write_text(
        json.dumps(
            {
                "onnx_path": str(op),
                "onnx_sha256": sha256_file(op),
                "threshold_p95_val": 0.5,
            }
        ),
        encoding="utf-8",
    )
    c2 = TestClient(create_app(manifest_path=mp, allow_threshold_override=False))
    ready = c2.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["seq_len"] == 1
    assert ready.json()["n_features"] == 6

    ok_resp = c2.post("/score_window", json={"flight_id": "t1", "window": [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]})
    assert ok_resp.status_code == 200
    assert 0.0 <= ok_resp.json()["score"] <= 1.0

    inf_raw = json.dumps({"flight_id": "t2", "window": [[float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0]]}, allow_nan=True)
    inf_resp = c2.post("/score_window", content=inf_raw, headers={"content-type": "application/json"})
    assert inf_resp.status_code == 422


def test_causal_revin_flatline_and_r3_numerical_bounds() -> None:
    revin = CausalRevIN()
    flat = torch.full((2, 64, 8), 3.14, dtype=torch.float32)
    out = revin(flat)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-3)

    model = R3TS2VecMIL(n_features=8, ch=16, dilations=(1, 2, 4), proj_dim=16).eval()
    x1 = torch.randn(1, 32, 8)
    x2 = x1.clone()
    x2[:, 16:, :] += 5.0  # perturb strictly future timesteps
    # Verify dilated causal conv backbone is strictly step-by-step causal.
    # Note: CausalRevIN normalizes over the already-observed sliding window [t-L+1, t],
    # which is causal at sliding-window inference time.
    with torch.no_grad():
        h1 = model.blocks(model.stem(x1.transpose(1, 2)))
        h2 = model.blocks(model.stem(x2.transpose(1, 2)))
    assert torch.allclose(h1[:, :, :16], h2[:, :, :16], atol=1e-5)


def test_adaptive_conformal_zero_label_adaptation() -> None:
    rng = np.random.default_rng(0)
    val_norm = rng.normal(0.2, 0.05, size=200)
    # Strong downward covariate shift in test normal scores
    te_scores = np.concatenate([rng.normal(0.05, 0.02, size=150), rng.normal(0.35, 0.05, size=50)])
    q = weighted_quantile(np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.1, 0.8]), 0.5)
    assert 2.0 < q <= 3.0

    _, t_wc = run_weighted_conformal(val_norm, te_scores, q=0.95, window=100, decay=0.97)
    _, t_aci = run_aci(val_norm, te_scores, alpha=0.05, gamma=0.03, window=100)
    assert t_wc[140] < t_wc[0]  # adapted downward during low-score normal era
    assert np.isfinite(t_aci).all()
