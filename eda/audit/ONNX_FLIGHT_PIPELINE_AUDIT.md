# ONNX & Real-Time Flight-System Pipeline Audit — Pneuma Sensor Anomalies

**Date:** 2026-12-24  
**Auditor Role:** ONNX & Real-Time Flight-System Pipeline Auditor  
**Scope:** Read-only audit of the ONNX export, preprocessing, serving, and real-time replay pipeline (`src/serve.py`, `src/models/baseline_at.py`, `src/train_baseline.py`, `src/realtime_replay.py`, `src/window_sweep.py`, `src/preprocess.py`) against aviation/industrial production standards (**EASA AI Roadmap 2.0**, **ED-324 / ARP6983**, **DO-178C / ED-12C RTA**, **ONNX Runtime CPU determinism**, and **1 Hz streaming telemetry operations**).  
**Status:** Read-only audit (no `src/` files modified, nothing pushed to git).

---

## 1. Executive Summary & Flight-Readiness Verdict

**Honest Verdict: `4.5 / 10` — Strong Causal Research Prototype, Not Ready for Flight-System or Industrial Production Review.**

### What Already Matches Production Standards
- **Strictly causal preprocessing ([src/preprocess.py](file:///c:/Sensor%20Anomalies/src/preprocess.py)):** Vectorized `ffill` initialized to `NaN` (never `0.0`), monotonic timestamp guard (`dt < 0` raises `ValueError`), `dt > 5 s` gap buffer reset, `*_valid` and `*_age_s` staleness tracking for staggered Airbus 0.5 Hz ram-air doors, B777 `4095.0` sentinel flagging & clipping `[0, 250] psi`, and B787 active-CAC auto-masking (`rpm > 5,000`). Verified by unit tests.
- **Zero future lookahead & leak-free splits:** `PhaseRobustScaler` fits strictly on `Normal Train` rows only; thresholds are frozen on `Normal Val` P95; no whole-flight z-normalization.
- **Sub-2 ms FP32 edge latency & tiny footprint:** All 9 exported `BaselineAnomalyTransformer` ONNX models are `303.9–309.9 KB` (L2-cache resident) with CPU `p50 = 1.19–1.44 ms`, `p95 = 1.38–1.87 ms` (`< 0.3%` of the `1,000 ms` 1 Hz tick budget at `L=128`).
- **FP32 retained (no destructive INT8 PTQ):** Avoids the well-documented residual noise-floor collapse of INT8 post-training quantization on reconstruction-based anomaly detectors.

### What Would Fail a Flight-System / Industrial Production Review Today
1. **Severe Training–Serving Skew (Scaler Never Persisted):** `PhaseRobustScaler` is fit in `train_baseline.py` and **discarded**. `serve.py` accepts raw unscaled/pre-scaled arrays with zero scaler state, and `realtime_replay.py` silently *refits a different scaler* on ~200 flights instead of ~800.
2. **Zero Runtime Assurance / Input Guarding (`serve.py`):** No exact shape `(seq_len, n_features)` validation, no `NaN`/`Inf` rejection, no frozen-sensor/flatline detection, no physical bounds check, no `np.clip(-10, 10)` parity, no output finiteness check, and caller-supplied `threshold` override on every request.
3. **Unverified, Deprecated ONNX Export Pipeline:** Uses deprecated legacy TorchScript exporter (`dynamo=False`) with no `onnx.checker.check_model`, no PyTorch-vs-ONNX numerical parity test, no SHA-256 integrity hash, and no `custom_metadata_map` bundling (features, scaler, threshold, `seq_len`).
4. **Non-Deterministic ORT Session & Broken Health Semantics:** `ort.InferenceSession` runs with default unspecified threading/execution options and zero startup warmup. `/health` returns HTTP `200 OK` even when `model_loaded == False`.
5. **Stateless Single-Threshold Alerting:** No stateful ring buffer for 1 Hz streaming, no hysteresis/dwell/cooldown alarm state machine (`FA/100FH` flapping risk), no Prometheus latency histograms, and no structured audit trail.

---

## 2. Prioritized Findings (Critical / High / Medium / Low)

### CRITICAL

#### C1. `PhaseRobustScaler` Is Never Serialized or Bundled — Causing Silent Training–Serving Skew
- **Files & Lines:**
  - [src/train_baseline.py](file:///c:/Sensor%20Anomalies/src/train_baseline.py#L158-L172) (fits `scaler`, never saves it)
  - [src/train_baseline.py](file:///c:/Sensor%20Anomalies/src/train_baseline.py#L316-L335) (exports bare `.onnx` with no `metadata_props`)
  - [src/realtime_replay.py](file:///c:/Sensor%20Anomalies/src/realtime_replay.py#L94-L105) (refits a *different* scaler on `len(tr_norm) // 200` flights)
  - [src/serve.py](file:///c:/Sensor%20Anomalies/src/serve.py#L39-L76) (no scaler loaded or applied)
- **Why It Fails Flight-System Standards:** Under **ED-324 / ARP6983**, the *Machine Learning Constituent (MLC)* includes the preprocessing pipeline as a single controlled configuration item. Splitting model weights from scaler parameters guarantees silent training–serving skew: `realtime_replay.py` scores a model trained on an ~800-flight scaler using a ~200-flight scaler, and `serve.py` cannot scale raw 1 Hz engineering units at all.
- **Concrete Code Fix:**
  - Add `to_dict()` / `from_dict()` to `PhaseRobustScaler` in `src/preprocess.py`.
  - In `src/train_baseline.py`, bundle `scaler_json`, `feature_cols`, `seq_len`, `subset`, `threshold_p95_val`, `opset`, and raw-weight SHA-256 into `onnx_model.metadata_props` (readable via `sess.get_modelmeta().custom_metadata_map`), and also write a sidecar `.meta.json` with the full artifact SHA-256.
  - In `src/serve.py` and `src/realtime_replay.py`, load the exact frozen scaler & threshold from that metadata bundle (fail closed if missing or hash mismatch).

#### C2. Missing Input Validation, `NaN`/`Inf` Guard & Resource-Exhaustion Defense in `/score_window`
- **File & Lines:** [src/serve.py](file:///c:/Sensor%20Anomalies/src/serve.py#L25-L29), [src/serve.py](file:///c:/Sensor%20Anomalies/src/serve.py#L58-L76)
- **Why It Fails Flight-System Standards:** Under **DO-178C / ED-12C Runtime Assurance (RTA)**, an unverified ML model must sit behind a deterministic **Input Range Guard / ODD Monitor**. Currently:
  1. `arr = np.asarray(req.window, dtype=np.float32)` (line 62) throws an unhandled `ValueError` (HTTP 500) on ragged lists.
  2. Line 63 checks only `arr.ndim != 2` — arbitrary `(100000, 100000)` shapes pass validation and trigger OOM / memory-arena bloat DoS (and wrong `seq_len` or `n_features` crash ORT with 500).
  3. No `np.all(np.isfinite(arr))` check — `NaN`/`Inf` poison softmax/LayerNorm/KL ops and propagate silent `NaN` scores (`NaN >= threshold` evaluates to `False`, **silently suppressing real alarms!**).
  4. `train_baseline.py` clips inputs to `[-10.0, 10.0]` (lines 181, 232), while `serve.py` does not.
  5. No output check (`math.isfinite(score)`), and no frozen-sensor/flatline variance check.
- **Concrete Code Fix:**
  ```python
  MAX_WINDOW_ELEMS = 512 * 64
  # In create_app: extract expected_seq_len, expected_n_features from sess.get_inputs()[0].shape
  # In score_window:
  try:
      arr = np.asarray(req.window, dtype=np.float32)
  except (TypeError, ValueError) as exc:
      raise HTTPException(status_code=400, detail=f"Malformed window array: {exc}") from exc
  if arr.ndim != 2 or arr.size > MAX_WINDOW_ELEMS:
      raise HTTPException(status_code=400, detail="window must be bounded 2D [seq_len, n_features].")
  if (exp_l and arr.shape[0] != exp_l) or (exp_f and arr.shape[1] != exp_f):
      raise HTTPException(status_code=400, detail=f"Expected shape ({exp_l}, {exp_f}), got {arr.shape}.")
  if not np.all(np.isfinite(arr)):
      raise HTTPException(status_code=422, detail="Input window contains NaN or Inf values.")
  # Check frozen channels (zero variance across full window -> sensor_health warning / flag)
  frozen_channels = np.where(np.std(arr, axis=0) == 0.0)[0].tolist()
  arr = np.clip(arr, -10.0, 10.0)
  # After sess.run:
  if not math.isfinite(score):
      raise HTTPException(status_code=500, detail="Model produced non-finite anomaly score.")
  ```

#### C3. Zero Artifact Integrity Verification (SHA-256) & Caller-Supplied Deployment Threshold Override
- **File & Lines:**
  - [src/serve.py](file:///c:/Sensor%20Anomalies/src/serve.py#L28) (`threshold: float = Field(default=1.0, ...)`)
  - [src/serve.py](file:///c:/Sensor%20Anomalies/src/serve.py#L43-L48) (loads any `.onnx` path blindly with no SHA-256 check or exception guard)
- **Why It Fails Flight-System Standards:** Aviation ML supply-chain assurance requires cryptographic artifact verification (SHA-256) before execution so corrupted/swapped models never serve. Allowing arbitrary HTTP callers to override `threshold` breaks the frozen `Normal-Val` calibration contract and lets a misconfigured client silence all alarms (`threshold=1e9`) or flood operators (`threshold=0.0`).
- **Concrete Code Fix:** Verify `.onnx` SHA-256 against `PNEUMA_ONNX_SHA256` (or sidecar `.meta.json`) at startup; load frozen `threshold_p95_val` from model metadata as the authoritative default (disallow override unless explicit debug flag is enabled); wrap session creation in `try/except` to record a load error instead of crashing import.

---

### HIGH

#### H1. Deprecated Legacy TorchScript Exporter (`dynamo=False`) & Zero Post-Export Parity Gate
- **File & Lines:**
  - [src/train_baseline.py](file:///c:/Sensor%20Anomalies/src/train_baseline.py#L322-L331)
  - [src/window_sweep.py](file:///c:/Sensor%20Anomalies/src/window_sweep.py#L32-L41)
- **Why It Fails Standards:** Both scripts hardcode `dynamo=False` with legacy `dynamic_axes` (TorchScript-based `torch.jit.trace` path, deprecated in modern PyTorch in favor of `torch.export` / `dynamo=True` + `dynamic_shapes`). Neither runs `onnx.checker.check_model()` nor verifies numerical equivalence between PyTorch `model(x)` and ORT `sess.run(None, ...)` on real validation windows.
- **Concrete Code Fix:**
  - Migrate to `dynamo=True` (with explicit `onnxscript` dependency check or documented fallback only if a PyTorch version lacks it).
  - Run `onnx.checker.check_model(onnx_model)` immediately after export.
  - Add a mandatory parity assertion on 8 real validation windows: `max_abs_diff = np.max(np.abs(pt_scores - ort_scores)) < 1e-4`, and log `max_abs_diff` into `results/baseline_at_*.json`.
  - Keep `batch=1` static shape for dedicated edge-latency builds (eliminates dynamic-shape allocator overhead).

#### H2. Non-Deterministic ORT `SessionOptions` & Missing Startup Warmup
- **File & Lines:**
  - [src/serve.py](file:///c:/Sensor%20Anomalies/src/serve.py#L45)
  - [src/train_baseline.py](file:///c:/Sensor%20Anomalies/src/train_baseline.py#L57)
  - [src/realtime_replay.py](file:///c:/Sensor%20Anomalies/src/realtime_replay.py#L84)
  - [src/window_sweep.py](file:///c:/Sensor%20Anomalies/src/window_sweep.py#L42)
- **Why It Fails Flight-System Standards:** Bounded worst-case execution time (**WCRT**) under **EASA AI Roadmap 2.0** requires deterministic single-queue execution (`ORT_SEQUENTIAL`), explicit thread capping (`intra_op_num_threads` to physical cores or `1` per worker to avoid oversubscription), `inter_op_num_threads = 1`, `graph_optimization_level = ORT_ENABLE_ALL`, `enable_mem_pattern = True` (for fixed shapes), and startup warmup passes so page faults and memory-arena growth do not spike the first live flight tick (see `realtime_replay_320_diff.json` line 21: first tick `at_ms = 11.63 ms` vs steady-state `1.35–2.35 ms` — an **8.6× cold-start spike!**).
- **Concrete Code Fix:** Create a shared helper `create_ort_session(onnx_path, intra_threads=1)` used across `serve.py`, `train_baseline.py`, `realtime_replay.py`, and `window_sweep.py`, with `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, `enable_mem_pattern=True`, `enable_cpu_mem_arena=True`, and 10 dummy warmup runs of shape `(1, seq_len, n_features)`.

#### H3. Broken Health Endpoint Semantics (`/health` Returns `200 OK` When Unloaded)
- **File & Lines:** [src/serve.py](file:///c:/Sensor%20Anomalies/src/serve.py#L50-L56)
- **Why It Fails Standards:** Kubernetes / container orchestrators route live traffic whenever the readiness probe returns HTTP `200`. Currently `/health` returns `{"status": "ok", "model_loaded": false}` with HTTP `200`, causing silent black-holing of 100% of `/score_window` requests (`503`).
- **Concrete Code Fix:** Split into standard probes:
  - `GET /livez` → always `200 OK` if the event loop is responsive (never checks model weights).
  - `GET /readyz` → returns `200 OK` *only* if `session is not None` and warmup passed; otherwise HTTP `503`.
  - Keep `GET /health` as a backward-compatible alias returning `200` when ready / `503` when not ready (or document status field clearly if existing tests expect `200` when unloaded — update tests in lockstep).

#### H4. Stateless Single-Threshold Alarming (No Hysteresis / Dwell / Cooldown State Machine)
- **File & Lines:**
  - [src/serve.py](file:///c:/Sensor%20Anomalies/src/serve.py#L73) (`is_anomaly=score >= req.threshold`)
  - [src/realtime_replay.py](file:///c:/Sensor%20Anomalies/src/realtime_replay.py#L157), [L166](file:///c:/Sensor%20Anomalies/src/realtime_replay.py#L166), [L180](file:///c:/Sensor%20Anomalies/src/realtime_replay.py#L180)
- **Why It Fails Standards:** In aviation FOQA/QAR alerting, raw single-tick threshold crossings cause **alert flapping** and **alert fatigue** (`LightGBM` on `320-DIFF` already runs at `8.19 FA/100FH` vs. the `< 1–3 FA/100FH` aviation target). Look at `realtime_replay_320_diff.json` flight `sample_007259` (TRUE=NORMAL): LightGBM flips from `0.00056` → `0.30663!` → `0.65242!` → `0.76894!` → `0.38021!`, and Kumo flips `false → false → true → true → false` mid-flight!
- **Concrete Code Fix:** Add a small deterministic `AlarmStateMachine` class (`NORMAL → PENDING → ACTIVE → COOLDOWN`) supporting:
  - Dual hysteresis thresholds (`tau_high` to trigger, `tau_low < tau_high` to clear)
  - Dwell count (`k` consecutive ticks or `k`-of-`m` sliding ticks)
  - Cooldown suppression timer (`cooldown_ticks`)

#### H5. Silently Zero-Imputing `NaN`/`Inf` Before Neural Inference
- **File & Lines:** [src/train_baseline.py](file:///c:/Sensor%20Anomalies/src/train_baseline.py#L180-L181), [L231-L232](file:///c:/Sensor%20Anomalies/src/train_baseline.py#L231-L232), [src/realtime_replay.py](file:///c:/Sensor%20Anomalies/src/realtime_replay.py#L143-L144)
- **Why It Fails Flight-System Standards:** After `PhaseRobustScaler`, `0.0` means *"exactly at the Normal-Train phase median"*. Converting `NaN`/`Inf` sensor dropouts silently to `0.0` disguises a **dead or offline sensor** as a **perfectly healthy reading**! (Particularly dangerous on `787-CAC` when a pack is offline or on Airbus startup before the first 0.5 Hz ram-door tick.)
- **Concrete Code Fix:** Retain/log a per-window `missing_frac` quality flag before masking `NaN` → `0.0` inside the tensor, and in `serve.py` return `data_quality: "ok" | "degraded" | "rejected"` so downstream consumers never mistake a dead sensor for nominal health.

---

### MEDIUM

#### M1. No Structured Audit Logging or Prometheus Metrics
- **File & Lines:** [src/serve.py](file:///c:/Sensor%20Anomalies/src/serve.py#L1-L81)
- **Why It Fails Standards:** Production ML services require JSON structured audit logs (timestamp, `flight_id`, `model_version`, `score`, `is_anomaly`, `frozen_channels`, `latency_ms`) and Prometheus counters/histograms with ML-appropriate sub-10 ms buckets (`[0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0]`).
- **Concrete Code Fix:** Add Python `logging` JSON formatter (zero new heavy deps) and lightweight request counters + in-memory latency percentile snapshot on `GET /metrics` (or optional `prometheus_client` integration).

#### M2. `ONNXScoreWrapper` Discards Per-Channel Reconstruction Residuals
- **File & Lines:** [src/models/baseline_at.py](file:///c:/Sensor%20Anomalies/src/models/baseline_at.py#L120-L129)
- **Why It Fails Standards:** In aviation MRO diagnostics, an unexplainable scalar anomaly score is hard for engineers to action. Dropping `recon` eliminates per-sensor attribution (`(recon - x)**2` mean over time).
- **Concrete Code Fix:** Optionally export a dual-output variant `output_names=["score", "channel_err"]` (computing per-channel MSE inside the graph) for explainability dashboards without changing the lightweight scalar default.

#### M3. `BaselineAnomalyTransformer` Numerical Stability Under Low Precision & Misleading Comment
- **File & Lines:** [src/models/baseline_at.py](file:///c:/Sensor%20Anomalies/src/models/baseline_at.py#L41-L49), [L109-L112](file:///c:/Sensor%20Anomalies/src/models/baseline_at.py#L109-L112)
- **Details:**
  - `torch.log(series + 1e-5)` and `torch.log(prior + 1e-5)` are below IEEE FP16 normal minimum (`6.1e-5`), risking underflow if anyone converts the model to FP16. Document **FP32-only** (already `307 KB`, L2-cache resident!) or clamp to `>= 1e-4` before `log` if FP16 is ever needed.
  - Line 44 comment says `"causal-safe absolute distance kernel"`, while lines 41–42 compute full bidirectional self-attention inside the sliding window (no future leakage *across* the window boundary `t`, so streaming-causal, but bidirectional *within* `[t-L+1, t]`). Clarify the comment.
  - `torch.arange(seq_len)` on line 46 creates a tensor on each forward pass; register a buffer for static `seq_len` builds to simplify the ONNX graph.

#### M4. Stateless HTTP API Pattern vs. Stateful 1 Hz Ring Buffer
- **File & Lines:** [src/serve.py](file:///c:/Sensor%20Anomalies/src/serve.py#L58-L76)
- **Why It Matters:** Sending the full `[128, F]` JSON matrix over HTTP every second for a fleet of aircraft wastes bandwidth and forces clients to manage window state. It is fine for batch/audit demos and unit testing, but production 1 Hz ingestion needs an in-memory per-`flight_id` circular ring buffer (`collections.deque(maxlen=seq_len)` or preallocated NumPy ring buffer) accepting single-tick payloads.
- **Concrete Code Fix:** Keep `/score_window` for stateless scoring and add a minimal reference `RingBufferScorer` (or `/ingest_tick` endpoint with bounded LRU flight eviction and `dt > 5 s` gap reset).

#### M5. `realtime_replay.py` Kumo-ICL Latency Violates 1 Hz Budget by 7.4×
- **Evidence:** [results/realtime_replay_320_diff.json](file:///c:/Sensor%20Anomalies/results/realtime_replay_320_diff.json#L27) (`kumo_ms = 7,336–8,823 ms` per tick vs `1,000 ms` 1 Hz budget, while `at_ms = 1.32–2.51 ms` and `lgbm_ms = 0.99–4.72 ms`).
- **Implication:** In a tiered flight-system architecture, **LightGBM / ONNX AT** must run on the synchronous 1 Hz hot path (`< 5 ms`), with **Kumo-Tabular ICL** strictly relegated to an asynchronous escalation / secondary review tier (e.g., triggered only when the hot path enters `PENDING`/`ACTIVE` state).

---

### LOW

#### L1. `window_sweep.py` Benchmarks Untrained Random Weights Without Tagging JSON
- **File & Lines:** [src/window_sweep.py](file:///c:/Sensor%20Anomalies/src/window_sweep.py#L26-L30), [L57-L66](file:///c:/Sensor%20Anomalies/src/window_sweep.py#L57-L66)
- **Fix:** Add `"weights": "untrained_synthetic_benchmark"` and `"jitter_p99_over_p50"` + `"cold_start_ms"` to the output JSON rows so numbers are never confused with trained artifacts.

#### L2. `train_baseline.py` Uses Mutable `rng` State During Evaluation Window Sampling
- **File & Lines:** [src/train_baseline.py](file:///c:/Sensor%20Anomalies/src/train_baseline.py#L233)
- **Fix:** Use a deterministic per-flight seed or evenly spaced deterministic starts inside `score_flight_df` so evaluation scores are reproducible independent of subset order.

#### L3. Unused Variable / Minor Dead Code in `realtime_replay.py`
- **File & Lines:** [src/realtime_replay.py](file:///c:/Sensor%20Anomalies/src/realtime_replay.py#L59), [L69](file:///c:/Sensor%20Anomalies/src/realtime_replay.py#L69) (`rng = np.random.default_rng(seed)` followed by `_ = rng`).

---

## 3. Architecture Comparison Table

| Dimension | Current Pneuma ONNX Pipeline | Production Flight-System / Industrial Reference |
|---|---|---|
| **Exporter & Graph Verification** | Legacy TorchScript `dynamo=False`, `dynamic_axes`, no `onnx.checker`, no parity test | `torch.onnx.export(..., dynamo=True)`, static `batch=1` for edge, `onnx.checker.check_model()`, mandatory `PT vs ORT max_abs_diff < 1e-4` |
| **Artifact & Scaler Integrity** | Bare `.onnx` file; `PhaseRobustScaler` discarded after training; `realtime_replay.py` refits on 200 flights | Self-contained bundle: `.onnx` with `custom_metadata_map` (scaler median/IQR, feature schema, frozen `threshold_p95`, `seq_len`) + sidecar SHA-256 verified at load |
| **ORT Session & Determinism** | Default `InferenceSession` (no `SessionOptions`, no thread pinning, no warmup) | `ORT_SEQUENTIAL`, `intra_op_num_threads=1` (or physical cores), `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, `enable_mem_pattern=True`, 10–50 warmup passes |
| **Runtime Assurance / Input Guards** | `arr.ndim != 2` only; no shape/size cap, no `NaN`/`Inf` check, no flatline check, caller overrides `threshold` | Bounded shape `(seq_len, n_features)`, `np.isfinite()` reject (`422`), frozen-sensor variance check, `[-10, 10]` parity clip, output finiteness guard, immutable metadata threshold |
| **Streaming State & Cadence** | Stateless HTTP `POST /score_window` sending full `[128, F]` JSON each tick | Stateful per-`flight_id` ring buffer (`O(L × F)` RAM) with `dt > 5 s` gap reset & staleness watchdog; tiered escalation (hot `LightGBM`/`ONNX` `< 5 ms` → async `Kumo-ICL`) |
| **Alarming Logic** | Single-tick `score >= threshold` (prone to flapping) | `AlarmStateMachine`: `NORMAL → PENDING → ACTIVE → COOLDOWN` with dual hysteresis `(tau_high, tau_low)`, dwell ticks, and cooldown suppression |
| **Health Probes & Observability** | `/health` returns `200` even if model failed to load; no logs or histograms | `/livez` (event loop only) vs `/readyz` (`503` until loaded & warmed); structured JSON audit log; Prometheus histogram with sub-10 ms buckets |
| **Quantization / Precision** | FP32 (`307 KB`, `p95 < 1.9 ms`) | FP32 (recommended for `307 KB` residual AD — L2-cache resident); avoid INT8 PTQ due to residual noise-floor collapse; clamp `log(x + 1e-4)` if FP16 ever tested |

---

## 4. Recommended Fix Checklist (Fast, Safe, CI-Friendly)

Small, focused changes we can apply next without slowing down CI or breaking existing tests:

- [ ] **1. `src/preprocess.py`:** Add `PhaseRobustScaler.to_dict()` / `from_dict()` (JSON-serializable, pure dict/float).
- [ ] **2. `src/train_baseline.py`:**
  - Add `_create_ort_session()` helper (or put in a tiny `src/onnx_utils.py`).
  - Add `onnx.checker.check_model()` + PyTorch-vs-ORT parity check (`max_abs_diff`).
  - Bundle `scaler`, `feature_cols`, `seq_len`, `subset`, `threshold_p95_val`, and raw SHA-256 into `onnx_model.metadata_props` + sidecar `.meta.json`.
  - Migrate `torch.onnx.export` to `dynamo=True` (with clean test verification on the current PyTorch version).
- [ ] **3. `src/serve.py`:**
  - Use deterministic `SessionOptions` + startup warmup (`10` passes).
  - Verify SHA-256 when metadata/env provides it; load frozen `threshold` from metadata.
  - Strict input validation: safe `np.asarray` (`400`), exact `(seq_len, n_features)` & size cap (`400`), `np.all(np.isfinite(arr))` (`422`), `[-10, 10]` clip parity, `frozen_channels` detection, output `math.isfinite(score)` guard (`500`).
  - Add `/livez` and `/readyz` endpoints; add structured JSON logging for each prediction.
  - Add small `AlarmStateMachine` helper (hysteresis + dwell + cooldown) for stateful replay/demo.
- [ ] **4. `src/models/baseline_at.py`:**
  - Clarify line 44 comment (`window-causal / bidirectional within window`).
  - Optional: guard `torch.log(series + 1e-4)` note/option for FP16 safety.
- [ ] **5. `src/realtime_replay.py`:** Load frozen scaler from `.meta.json` / ONNX `custom_metadata_map` instead of refitting on 200 flights; remove unused `rng`.
- [ ] **6. Tests (`tests/test_serve.py`):** Test malformed/ragged input (`400`), wrong shape (`400`), `NaN`/`Inf` (`422`), frozen channel flag, `/livez` vs `/readyz` (`503` when unloaded, `200` when loaded), scaler round-trip `to_dict()`/`from_dict()`, and `AlarmStateMachine` hysteresis/dwell/cooldown transitions.

---

## 5. Reference: The 4 Hardest Subsets (for Next Phase)

From [BASELINE_BENCHMARK_AUDIT.md](file:///c:/Sensor%20Anomalies/eda/audit/BASELINE_BENCHMARK_AUDIT.md):

| Subset | `AT P@R10_fc` (AUROC) | `LGBM P@R10_fc` (AUROC) | `Kumo P@R10_fc` (AUROC) | Paper Best Sup (`P@R10`) | Key Diagnosis |
|---|---:|---:|---:|---:|---|
| **`787-CAC`** | **0.431** (0.492) | 0.202 (0.389) | 0.155 (0.365) | `PatchTST` (**0.587**) | Highest dim (20 raw, 189 tab); unsupervised sequence AD beats both tabular models (`+0.229`). Summary stats lose surge/CAC dynamics. |
| **`321-WEAV`** | **0.158** (0.444) | 0.152 (0.483) | 0.122 (0.278) | `VSFormer` (**0.593**) | All 3 in-domain models near/below chance; zero-shot `320-WEAV → 321-WEAV` Kumo beats in-domain (`0.566` AUROC). Regime shift / short-horizon dynamics. |
| **`320-HPV`** | 0.051 (0.438) | 0.024 (0.306) | 0.042 (**0.744**) | `VSFormer` (**0.649**) | Severe walk-forward collapse (`LGBM wf_fold_1 → 2`: `0.690 → 0.306` AUROC, `25.55 FA/100FH`). `Kumo` stays robust (`0.744` AUROC, `3.05 FA/100FH`). |
| **`320-LOW`** | 0.440 (0.467) | **0.476** (0.608) | 0.381 (0.571) | `LITE` (**0.577**) | Moderate gap; `audit_contemp_normal` drops `LGBM` AUROC by `-0.123` (`0.608 → 0.485`), indicating temporal-normal confounding. |

---

## 6. Standards & References Consulted
- **EASA AI Roadmap 2.0** & **EUROCAE ED-324 / SAE ARP6983** (*Process Standard for Development and Certification of Aeronautical Safety-Related Products Implementing AI*, MLC & W-shaped lifecycle, bounded WCRT).
- **DO-178C / ED-12C** Runtime Assurance (RTA) Monitor-Actuator architecture, Input Range Guard / ODD monitor, deterministic fallback.
- **PyTorch `torch.onnx.export`:** Modern `dynamo=True` (`torch.export` + `onnxscript` + `dynamic_shapes`) vs deprecated TorchScript (`dynamo=False` + `dynamic_axes`).
- **ONNX Runtime CPU Production Best Practices:** `ORT_SEQUENTIAL`, `intra_op_num_threads` / `inter_op_num_threads`, thread pinning, `enable_mem_pattern`, CPU memory arena high-watermark behavior, warmup passes, static vs dynamic shape overhead.
- **Artifact Integrity & Skew Prevention:** ONNX `metadata_props` / `custom_metadata_map` bundling + SHA-256 verification.
- **Streaming Telemetry & Alerting:** Ring buffer vs stateless HTTP, staleness/dropout age & flatline variance checks, alarm state machine (hysteresis, deadband, dwell time, cooldown), Kubernetes `/livez` vs `/readyz`, Prometheus ML histograms, structured JSON audit logging.
- **Quantization for Residual AD:** FP32 vs FP16 subnormal risk (`6.1e-5`) vs INT8 PTQ noise-floor collapse & normal-only calibration requirement.
