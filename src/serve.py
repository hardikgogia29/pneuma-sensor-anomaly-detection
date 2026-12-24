"""FastAPI + ONNX Runtime sliding-window inference service for Pneuma models.

Endpoints:
  - GET  /health        -> service & model readiness check
  - POST /score_window  -> score one (seq_len, n_features) 1 Hz window with latency ms
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None  # type: ignore[assignment]


class WindowRequest(BaseModel):
    flight_id: str = Field(..., description="Unique flight identifier")
    window: list[list[float]] = Field(..., description="2D array [seq_len, n_features]")
    threshold: float = Field(default=1.0, description="Frozen Normal-Val deployment threshold")


class WindowResponse(BaseModel):
    flight_id: str
    score: float
    is_anomaly: bool
    threshold: float
    latency_ms: float


def create_app(model_path: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="Pneuma Sensor Anomaly Serving API", version="0.1.0")
    state: dict[str, Any] = {"session": None, "input_name": None, "model_path": None}

    resolved = model_path or os.environ.get("PNEUMA_ONNX_PATH")
    if resolved and Path(resolved).exists() and ort is not None:
        sess = ort.InferenceSession(str(resolved), providers=["CPUExecutionProvider"])
        state["session"] = sess
        state["input_name"] = sess.get_inputs()[0].name
        state["model_path"] = str(resolved)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": state["session"] is not None,
            "model_path": state["model_path"],
        }

    @app.post("/score_window", response_model=WindowResponse)
    def score_window(req: WindowRequest) -> WindowResponse:
        if state["session"] is None:
            raise HTTPException(status_code=503, detail="No ONNX model loaded.")
        arr = np.asarray(req.window, dtype=np.float32)
        if arr.ndim != 2:
            raise HTTPException(status_code=400, detail="window must be a 2D [seq_len, n_features] array.")
        x = np.expand_dims(arr, axis=0)  # (1, L, F)
        t0 = time.perf_counter()
        out = state["session"].run(None, {state["input_name"]: x})
        latency_ms = (time.perf_counter() - t0) * 1000.0
        score = float(np.asarray(out[0]).reshape(-1)[0])
        return WindowResponse(
            flight_id=req.flight_id,
            score=score,
            is_anomaly=score >= req.threshold,
            threshold=req.threshold,
            latency_ms=round(latency_ms, 3),
        )

    return app


app = create_app()
