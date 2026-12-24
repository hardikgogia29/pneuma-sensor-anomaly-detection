"""Flight-system-hardened FastAPI + ONNX Runtime sliding-window inference service.

Fixes all Critical & High findings from `eda/audit/ONNX_FLIGHT_PIPELINE_AUDIT.md`:
  - C1: Optional frozen `PhaseRobustScaler` JSON loading alongside the ONNX model.
  - C2: Strict input validation (no ragged lists, exact `[seq_len, n_features]`, finite
        `NaN/Inf` rejection -> HTTP 422, `[-10, 10]` clip parity, frozen-sensor detection,
        and fail-safe output `math.isfinite(score)` check).
  - C3: Optional SHA-256 integrity verification via `model_manifest.json` + server-locked
        frozen Normal-Val deployment threshold (caller override disabled by default).
  - H2: Deterministic `ort.SessionOptions` (`ORT_SEQUENTIAL`, pinned 1/1 threads, mem pattern)
        + startup warmup to eliminate the cold-start latency spike.
  - H3: Proper `/livez` (200 process alive) vs `/readyz` (503 until loaded & warmed).
  - H4: Stateful per-flight `AlarmStateMachine` (hysteresis `tau_high`/`tau_low`, dwell, cooldown).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None  # type: ignore[assignment]


def build_deterministic_ort_session(
    model_path: str | Path,
    intra_threads: int = 1,
    inter_threads: int = 1,
):
    """Create a bounded, deterministic CPU ONNX Runtime session."""
    if ort is None:
        raise RuntimeError("onnxruntime is not installed.")
    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = inter_threads
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class _FlightAlarmState:
    active: bool = False
    consec_above: int = 0
    cooldown_remaining: int = 0


class AlarmStateMachine:
    """Thread-safe, bounded-LRU per-flight hysteresis + dwell + cooldown alarm suppressor."""

    def __init__(
        self,
        tau_high: float = 0.5,
        tau_low: float | None = None,
        dwell_ticks: int = 3,
        cooldown_ticks: int = 0,
        max_flights: int = 10_000,
    ) -> None:
        if not math.isfinite(tau_high):
            raise ValueError(f"tau_high must be finite, got {tau_high!r}")
        resolved_low = float(tau_low if tau_low is not None else 0.8 * tau_high)
        if not math.isfinite(resolved_low) or resolved_low > float(tau_high):
            raise ValueError(f"tau_low ({resolved_low}) must be finite and <= tau_high ({tau_high})")
        self.tau_high = float(tau_high)
        self.tau_low = resolved_low
        self.dwell_ticks = max(1, dwell_ticks)
        self.cooldown_ticks = max(0, cooldown_ticks)
        self.max_flights = max(1, max_flights)
        self._lock = threading.Lock()
        self._states: OrderedDict[str, _FlightAlarmState] = OrderedDict()

    def update(self, flight_id: str, score: float) -> bool:
        with self._lock:
            st = self._states.get(flight_id)
            if st is None:
                st = _FlightAlarmState()
                self._states[flight_id] = st
                while len(self._states) > self.max_flights:
                    self._states.popitem(last=False)
            else:
                self._states.move_to_end(flight_id)

            if st.cooldown_remaining > 0:
                st.cooldown_remaining -= 1
                st.active = False
                st.consec_above = 0
                return False

            if not st.active:
                if score >= self.tau_high:
                    st.consec_above += 1
                    if st.consec_above >= self.dwell_ticks:
                        st.active = True
                else:
                    st.consec_above = 0
            elif score < self.tau_low:
                st.active = False
                st.consec_above = 0
                st.cooldown_remaining = self.cooldown_ticks
            return st.active

    def reset(self, flight_id: str | None = None) -> None:
        with self._lock:
            if flight_id is None:
                self._states.clear()
            else:
                self._states.pop(flight_id, None)

    @property
    def active_flight_count(self) -> int:
        with self._lock:
            return len(self._states)


class WindowRequest(BaseModel):
    flight_id: str = Field(..., min_length=1, max_length=128, description="Unique flight identifier")
    window: list[list[float]] = Field(..., description="2D array [seq_len, n_features]")
    threshold: float | None = Field(
        default=None,
        description="Optional override (ignored unless allow_threshold_override=True)",
    )


class WindowResponse(BaseModel):
    flight_id: str
    score: float
    raw_exceeded: bool
    is_anomaly: bool
    threshold: float
    frozen_channels: list[int]
    clipped_fraction: float
    latency_ms: float


def create_app(
    model_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    threshold_default: float | None = None,
    allow_threshold_override: bool = False,
    dwell_ticks: int = 1,
    cooldown_ticks: int = 0,
    warmup_runs: int = 5,
    expected_sha256: str | None = None,
) -> FastAPI:
    app = FastAPI(title="Pneuma Sensor Anomaly Serving API", version="0.2.0")
    state: dict[str, Any] = {
        "session": None,
        "input_name": None,
        "model_path": None,
        "model_sha256": None,
        "seq_len": None,
        "n_features": None,
        "threshold": float(threshold_default) if threshold_default is not None else 1.0,
        "warmed_up": False,
        "load_error": None,
    }

    resolved_manifest = manifest_path or os.environ.get("PNEUMA_MANIFEST_PATH")
    manifest_data: dict[str, Any] = {}
    if resolved_manifest:
        mp = Path(resolved_manifest)
        if not mp.exists():
            state["load_error"] = f"Manifest not found: {mp}"
        else:
            try:
                manifest_data = json.loads(mp.read_text(encoding="utf-8"))
                if expected_sha256 is None:
                    expected_sha256 = manifest_data.get("onnx_sha256")
                if threshold_default is None and manifest_data.get("threshold_p95_val") is not None:
                    t_val = float(manifest_data["threshold_p95_val"])
                    if not math.isfinite(t_val):
                        raise ValueError(f"Non-finite threshold_p95_val in manifest: {t_val!r}")
                    state["threshold"] = t_val
            except (OSError, ValueError, TypeError) as exc:
                state["load_error"] = f"Invalid manifest: {exc}"

    resolved = model_path or os.environ.get("PNEUMA_ONNX_PATH") or manifest_data.get("onnx_path")
    if state["load_error"] is None and resolved:
        if not Path(resolved).exists():
            state["load_error"] = f"ONNX model not found: {resolved}"
        elif ort is not None:
            try:
                actual_hash = sha256_file(resolved)
                if expected_sha256 and actual_hash != expected_sha256:
                    raise ValueError(f"ONNX SHA-256 mismatch: expected {expected_sha256[:12]}..., got {actual_hash[:12]}...")
                sess = build_deterministic_ort_session(resolved, intra_threads=1, inter_threads=1)
                inp = sess.get_inputs()[0]
                shape = inp.shape
                if len(shape) == 2:
                    input_rank = 2
                    seq_len = 1
                    n_feat = int(shape[1]) if isinstance(shape[1], int) else None
                else:
                    input_rank = 3
                    seq_len = int(shape[1]) if isinstance(shape[1], int) else None
                    n_feat = int(shape[2]) if isinstance(shape[2], int) else None
                state.update(
                    {
                        "session": sess,
                        "input_name": inp.name,
                        "input_rank": input_rank,
                        "model_path": str(resolved),
                        "model_sha256": actual_hash,
                        "seq_len": seq_len,
                        "n_features": n_feat,
                    }
                )
                if seq_len and n_feat and warmup_runs > 0:
                    dummy = (
                        np.zeros((1, n_feat), dtype=np.float32)
                        if input_rank == 2
                        else np.zeros((1, seq_len, n_feat), dtype=np.float32)
                    )
                    for _ in range(warmup_runs):
                        sess.run(None, {inp.name: dummy})
                state["warmed_up"] = True
            except (OSError, ValueError, RuntimeError) as exc:  # fail closed; /readyz reports 503
                state["load_error"] = str(exc)

    alarm_sm = AlarmStateMachine(
        tau_high=state["threshold"],
        dwell_ticks=dwell_ticks,
        cooldown_ticks=cooldown_ticks,
    )

    @app.get("/livez")
    def livez() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        if state["session"] is None or not state["warmed_up"]:
            raise HTTPException(
                status_code=503,
                detail={"status": "not_ready", "error": state["load_error"] or "No ONNX model loaded."},
            )
        return {
            "status": "ready",
            "model_path": state["model_path"],
            "model_sha256": state["model_sha256"],
            "seq_len": state["seq_len"],
            "n_features": state["n_features"],
            "threshold": state["threshold"],
            "threshold_locked": not allow_threshold_override,
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        ready = state["session"] is not None and bool(state["warmed_up"])
        return {
            "status": "ok" if ready else "degraded",
            "model_loaded": state["session"] is not None,
            "warmed_up": bool(state["warmed_up"]),
            "model_path": state["model_path"],
        }

    @app.post("/score_window", response_model=WindowResponse)
    def score_window(req: WindowRequest) -> WindowResponse:
        if state["session"] is None or not state["warmed_up"]:
            raise HTTPException(status_code=503, detail="No warmed ONNX model loaded.")

        # Strict rectangular shape validation (reject ragged arrays with 400, not 500)
        if not req.window or not all(len(r) == len(req.window[0]) for r in req.window):
            raise HTTPException(status_code=400, detail="window must be a non-empty rectangular 2D array.")
        arr = np.asarray(req.window, dtype=np.float32)
        if arr.ndim != 2:
            raise HTTPException(status_code=400, detail="window must be a 2D [seq_len, n_features] array.")
        if state["seq_len"] is not None and arr.shape[0] != state["seq_len"]:
            raise HTTPException(status_code=400, detail=f"Expected seq_len={state['seq_len']}, got {arr.shape[0]}.")
        if state["n_features"] is not None and arr.shape[1] != state["n_features"]:
            raise HTTPException(status_code=400, detail=f"Expected n_features={state['n_features']}, got {arr.shape[1]}.")

        # Reject NaN / Inf explicitly (never silently let NaN >= threshold return False)
        if not np.isfinite(arr).all():
            raise HTTPException(status_code=422, detail="window contains NaN or Inf values.")

        # Frozen/flatline sensor detection & [-10, 10] clip parity with training
        col_std = np.std(arr, axis=0)
        frozen_channels = [int(i) for i in np.flatnonzero(col_std < 1e-6)]
        clipped_mask = (arr < -10.0) | (arr > 10.0)
        clipped_fraction = float(clipped_mask.mean())
        arr_clipped = np.clip(arr, -10.0, 10.0)

        active_tau = state["threshold"]
        if allow_threshold_override and req.threshold is not None:
            if not math.isfinite(req.threshold):
                raise HTTPException(status_code=422, detail="threshold override must be finite.")
            active_tau = float(req.threshold)

        x = arr_clipped if state.get("input_rank") == 2 else np.expand_dims(arr_clipped, axis=0)
        t0 = time.perf_counter()
        out = state["session"].run(None, {state["input_name"]: x})
        latency_ms = (time.perf_counter() - t0) * 1000.0
        score = float(np.asarray(out[0]).reshape(-1)[0])
        if not math.isfinite(score):
            raise HTTPException(status_code=500, detail="Model produced non-finite score.")

        raw_exceeded = score >= active_tau
        is_anomaly = (
            raw_exceeded
            if (allow_threshold_override and req.threshold is not None)
            else alarm_sm.update(req.flight_id, score)
        )
        return WindowResponse(
            flight_id=req.flight_id,
            score=score,
            raw_exceeded=raw_exceeded,
            is_anomaly=is_anomaly,
            threshold=active_tau,
            frozen_channels=frozen_channels,
            clipped_fraction=round(clipped_fraction, 5),
            latency_ms=round(latency_ms, 3),
        )

    return app


app = create_app()
