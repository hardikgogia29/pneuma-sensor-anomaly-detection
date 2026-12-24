# Real-Time Streaming Sensor Anomaly Detection — Production Deployment Metrics & Readiness Audit

**Scope:** Industry benchmark synthesis across industrial & cloud production stacks (Amazon/AWS Lookout & Monitron, Datadog, Google Cloud, GE Aviation, Boeing/Airbus FOQA/QAR, SLB) mapped directly against our **Pneuma Sensor Anomalies** codebase (`320-DIFF` through `787-CAC`: `LightGBM`, `nvidia/Kumo-Tabular`, `BaselineAnomalyTransformer` ONNX).  
**Status:** Read-only research & readiness checklist (no `src/` files modified).

---

## 1. Inference Latency & Throughput SLAs (`1 Hz` Streaming Telemetry)

Production streaming pipelines separate **ingestion latency** ($T_{\text{ingest}}$), **scoring/inference latency** ($T_{\text{proc}}$), and **end-to-end alerting latency** ($T_{\text{e2e}}$). Senior ML hiring panels evaluate tail latency (p95/p99), not means, because GC pauses, cold starts, and data skew break SLAs at the tail.

| Metric | Production Benchmark / Target SLA | Why It Matters |
|---|---|---|
| **Scoring Latency (`p50` / `p95` / `p99`)** | `p95 < 250 ms`, `p99 < 800 ms` (streaming Flink/edge target); LightGBM CPU single-item: `10–50 µs`; small Transformer ONNX CPU: `2–10 ms` (batch=1) | Must consume a small fraction of the sensor cadence (`1,000 ms` at `1 Hz`) so queues never build during burst traffic or multi-aircraft fan-in |
| **End-to-End Alert Latency ($T_{\text{e2e}}$)** | `p99 < 2 s` from event generation to alert sink (excluding algorithmic dwell time) | Bounds total lag across Kafka/Kinesis, stream processor, model, and pager/routing layer |
| **Jitter (`p99 - p50` or `p99 / p50`)** | Tight ratio (`< 2×–3×`); track JVM GC pauses & watermark lag | High tail jitter causes out-of-order window evaluation and missed SLAs even when `p50` looks fast |
| **Cold-Start Latency** | Pre-warmed / provisioned concurrency; ONNX/TensorRT engine cache enabled | Eliminates multi-second/multi-minute compilation or container spin-up spikes on autoscaling or edge reboot |
| **Memory / VRAM Footprint** | Edge/CPU: `< 100 MB` model + `O(L × F)` ring buffer; GPU: bounded context/KV cache | Prevents OOM kills on avionics/gateway hardware and controls instance-tier sizing |
| **Batch vs. Single-Window Streaming** | Batch (`32–64`) boosts GEMM throughput for Transformers (`15–50 ms/batch`); trees scale poorly on large batches due to irregular branch memory access | Dictates whether you serve synchronously per tick or micro-batch across aircraft |
| **Cost per 1M Windows (Compute Only)** | **LightGBM CPU:** `$0.01–$0.05 / 1M`; **Transformer ONNX CPU (FP32/INT8):** `$0.50–$5.00+ / 1M` (assuming `~$0.34/hr` `c6i.2xlarge`-class CPU) | ~**100×** cost advantage for tabular trees when domain physics features capture the fault signature |

> [!TIP]
> **Why SaaS batch detectors fail sub-second SLAs:** Managed KPI tools like **Amazon Lookout for Metrics** operate on 5-minute to hourly micro-batches (S3/scheduled triggers). Real-time sensor monitoring requires in-memory scoring inside the stream processor (e.g., Apache Flink) or a co-located ONNX Runtime sidecar.

---

## 2. Operational Detection Quality (Replacing Flawed Offline Metrics)

| Metric | Production Standard / Target | Operational Purpose |
|---|---|---|
| **False Alarms per 100 Flight-Hours (`FA/100FH`)** | **Aviation FOQA/QAR target: `< 1–3` unconfirmed alerts per `100 FH`** per critical subsystem (legacy BITE/static rules suffered `20–50%` NFF) | Directly quantifies technician workload and the False-Alarm Cost Pyramid (line inspection, MEL deferral, premature LRU removal, AOG) |
| **Time-to-Detect (TTD / Detection Delay / Earliness)** | Elapsed time from physical fault onset to emitted alert (lower is better; must be paired with `FA/100FH`) | Captures whether a model warns early enough for crew/maintenance intervention vs. only flagging post-failure |
| **Alert Fatigue, Cooldown & Hysteresis** | **Hysteresis:** dual threshold (`score > τ_high` to fire, `< τ_low` to clear); **Cooldown:** `30–120 min` suppression/grouping window; **Dwell filter:** $N$ consecutive ticks | Eliminates alert flapping near threshold boundaries and converts prolonged faults into *one incident, one ticket* |
| **Precision@Recall (`P@R10`, `P@R95`)** | Asymmetric cost tuning: maximize precision at a mission-mandated recall floor (e.g., `P@R10` on Pneuma; `P@R90–95` for safety-critical aero/subsea) | Answers: *"At our required fault-catch rate, how many alerts are real vs. false?"* |
| **Event-Level F1 / `VUS-PR`** | Threshold-free, range-aware scoring (**TSB-UAD**, Paparrizos et al. 2022) integrating across thresholds *and* temporal shift tolerances | Handles sparse anomalies and slight onset timing offsets without requiring brittle point-wise matching |
| **Cross-Signal Context Gating** | Require correlated deviation across redundant/coupled sensors (e.g., EGT + fuel flow + N1/N2) before escalating | Standard airline/MRO suppression layer (e.g., Delta TechOps / Lufthansa Technik) before creating work orders |

> [!WARNING]
> **Why Point-Adjusted F1 (`PA-F1`) is banned in serious evaluations:** Kim et al. (2022, *"Towards a Rigorous Evaluation of Time-series Anomaly Detection"*) proved that marking an entire ground-truth anomaly segment as detected if *even a single timestamp* fires lets **random/untrained scores achieve state-of-the-art F1**. Modern benchmarks replace `PA-F1` with **`VUS-PR`**, **`P@R`**, **`FA/100FH`**, and delay-aware event metrics.

---

## 3. Production Reliability & Drift Monitoring

Because ground-truth fault labels arrive days/weeks after maintenance teardown, production sensor ML models fail **silently** (returning `200 OK` with garbage scores). Reliability requires three layered monitoring loops:

| Layer | Key Metrics & Action Thresholds | Purpose |
|---|---|---|
| **Ingestion & Sensor Health SLA** | Heartbeat staleness (`Δt = t_now - t_event`), missingness/null ratio, frozen-sensor variance check, physical range bounds | Catches dead sensors, broker lag, or packet drops *before* corrupting model inputs |
| **Covariate / Feature Drift** | **PSI:** `< 0.1` stable, `0.1–0.25` moderate, `> 0.25` significant; **KS test** (`D`-stat, adjusted `p`-value); **Wasserstein / EMD** (smooth geometric shift via t-Digest sketches) | Unsupervised early warning for regime shifts (seasonal temperature, fleet aging, route changes) |
| **Prediction Score & Uncertainty Drift** | Rolling output score distribution shift (e.g., alert rate spiking from `2%` to `15%`), **ADWIN / Page-Hinkley** change detectors, **Conformal prediction interval width** | Detects silent degradation even without labels; ballooning conformal sets signal OOD inputs |
| **Adaptive Threshold Control (`EVT` / Conformal)** | **Extreme Value Theory (Peaks-Over-Threshold / GPD)** at tail quantiles (e.g., `99.9th` pct); **Inductive / Adaptive Conformal Prediction** for coverage guarantees | Replaces brittle static cutoffs with statistically grounded tail-risk thresholds under heavy-tailed sensor noise |
| **Shadow & Canary Deployment** | **Shadow:** 100% mirrored live traffic, zero user impact (compare latency, OOMs, score agreement); **Canary:** progressive `1% → 5% → 25% → 50%` stratified rollout with auto-rollback on latency/FA-rate guardrail breaches | Bounds blast radius during model updates and prevents silent production regressions |

---

## 4. Edge / On-Device vs. Cloud Serving Tradeoffs

| Dimension | Edge / Avionics Gateway | Cloud / Stream Processor |
|---|---|---|
| **Sliding Window Size ($L$)** | Tight RAM ring buffer (`O(L × F)`); prefer **incremental `O(1)` stats** (Welford / EWMA) where possible | Large macro-windows feasible for deep sequence models and seasonality baselines |
| **Detection Delay** | Algorithmic lower bound scales with window (`~L/2` to `L` ticks to saturate rolling context) — e.g., `L=128` at `1 Hz` requires `128 s` warm-up buffer | Higher ingestion latency but richer cross-flight / fleet context |
| **Quantization (`FP16` vs. `INT8`)** | **`FP16`:** ~`50%` smaller, `1.5–2.5×` faster, `< 0.1%` accuracy drop (**safe default**). **`INT8`:** ~`75%` smaller, `2–4×` theoretical speedup, **high risk** for residual-based AD (clips subtle anomalies into 256 bins); requires normal-only calibration or QAT | Use **mixed precision** (keep final reconstruction/residual layers in `FP16`/`FP32`) + TensorRT engine caching |
| **Graceful Fallback** | Hierarchical cascade: micro-window Z-score/MAD or **LightGBM** (`< 1 ms` CPU) on edge → escalate candidate snippets to heavy cloud Transformer/ICL | Circuit-breaker auto-fallback to frozen champion model or physics rule thresholds when OOD/timeout triggers |

---

## 5. Exact Checklist Mapped to Our Pneuma Project

Grounded directly in [`src/metrics.py`](file:///c:/Sensor%20Anomalies/src/metrics.py), [`src/serve.py`](file:///c:/Sensor%20Anomalies/src/serve.py), [`src/realtime_replay.py`](file:///c:/Sensor%20Anomalies/src/realtime_replay.py), [`src/window_sweep.py`](file:///c:/Sensor%20Anomalies/src/window_sweep.py), [`results/window_latency_sweep.json`](file:///c:/Sensor%20Anomalies/results/window_latency_sweep.json), and [`results/master_baseline_summary.json`](file:///c:/Sensor%20Anomalies/results/master_baseline_summary.json).

### Verified Numbers Currently Measured in This Repo
- **Latency & Footprint (`BaselineAnomalyTransformer` ONNX, `CPUExecutionProvider`, `1 Hz`):**
  - All 9 subsets exported: `303.9–309.9 KB`, `p50 = 1.193–1.443 ms`, `p95 = 1.381–1.869 ms`.
  - `320-DIFF` (`L=128`): `306.9 KB`, `p50 = 1.318 ms`, `p95 = 1.394 ms` (`0.14%` of `1,000 ms` 1 Hz budget).
  - Window sweep (`L ∈ {32, 64, 128, 256, 512}`, `14` features): `L=32` (`p99 = 0.989 ms`, `1,810.8 win/s`) → `L=128` (`p99 = 2.585 ms`, `472.8 win/s`) → `L=512` (`p99 = 14.68 ms`, `92.3 win/s`, `1.47%` of 1 Hz budget).
- **Operational Detection Quality (`320-DIFF`, `n_te = 1,379`, `175` fault / `12.69%`):**
  - `LightGBM`: `P@R10_fc = 1.000`, `AUROC = 0.98980`, `AUPRC = 0.97250` (`7.66×` lift), `FA/100FH = 8.1871` (train `1.50 s`).
  - `nvidia/Kumo-Tabular (ICL)`: `P@R10_fc = 1.000`, `AUROC = 0.98991`, `AUPRC = 0.93814` (`7.39×` lift), `FA/100FH = 7.5098` (4 GB VRAM, `ctx_cap=1200`).
  - `BaselineAnomalyTransformer` (ONNX): `P@R10_fc = 0.28125`, `AUROC = 0.54311`, `AUPRC = 0.16871` (`1.33×` lift), `FA/100FH = 2.3266` (meets aviation `< 3 FA/100FH` target, though weak recall).
  - **9-subset headline (`100 × mean P@R10_fc`):** `LightGBM = 62.56` (beats paper `VSFormer 60.22`), `Kumo-Tabular = 47.07`, `BaselineAT = 27.97` (beats paper `AnomalyTransformer 23.11`).
- **Drift / Shift Evidence Already Logged:**
  - `320-HPV` 3-fold walk-forward CV exposes silent regime collapse (`LightGBM` `wf_fold_1 → wf_fold_2`: `AUROC 0.690 → 0.306`, `P@R10_fc 0.781 → 0.024`, `FA/100FH = 25.55`), while `Kumo-Tabular` stays robust (`AUROC = 0.744`, `FA/100FH = 3.05`).
  - Late-normal holdouts logged for `320-HPV` (`3,244.33 FH`) and `321-DIFF` (`13,678.35 FH`).
  - Zero-shot cross-aircraft transfer verified with `fp_overlap=0` (`320-DIFF → 321-DIFF`: `LightGBM P@R10_fc = 1.000`, `FA/100FH = 3.7646`).

### Readiness Checklist (Measured vs. Gaps to Add)

| Pillar | Metric / Control | Status in Pneuma | Exact Code / Artifact Location | Priority Gap & Action Before Interviews |
|---|---|---|---|---|
| **Latency** | ONNX CPU `p50` / `p95` (`L=128`) | ✅ **Measured** | `results/baseline_at_*.json`, `src/serve.py` | — |
| **Latency** | Window-size sweep `p50` / `p95` / `p99` & `win/s` | ✅ **Measured** | `src/window_sweep.py`, `results/window_latency_sweep.json` | Add `jitter (p99/p50)` & cold-start ms |
| **Latency** | `LightGBM` & `Kumo-Tabular` per-request `p50/p95/p99` | ⚠️ **Partial** | `src/realtime_replay.py` logs single-tick `ms` | Run 1,000-iter micro-benchmark comparing `LightGBM` vs `AT (ONNX)` vs `Kumo` + **cost per 1M windows** |
| **Latency** | RSS RAM / peak VRAM footprint & batch-size scaling | ❌ **Gap** | Not logged | Measure peak RSS/VRAM during `serve.py` & `realtime_replay.py` |
| **Quality** | `P@R10` (`first_crossing` & `best_precision`), tied-score safe | ✅ **Measured** | `src/metrics.py` | — |
| **Quality** | `AUROC`, `AUPRC`, `Lift` (no `PA-F1`) | ✅ **Measured** | `src/metrics.py` | Explicitly note `PA-F1` ban in README/CV |
| **Quality** | `FA/100FH` at frozen Normal-Val `P95` threshold | ✅ **Measured** | `src/metrics.py` | **Important gap:** `LightGBM` on `320-DIFF` has `8.19 FA/100FH` (> aviation `< 3` target) — add threshold sweep at `τ = P99` / target `FA ≤ 2` |
| **Quality** | **Time-to-Detect (TTD / earliness)** in minutes & % flight | ⚠️ **Partial** | `src/realtime_replay.py` checks 5 fracs (`0.15–1.00`) | Aggregate median/p90 TTD across held-out fault flights and commit `results/realtime_replay_320_diff.json` |
| **Quality** | **Hysteresis, dwell filter & alert cooldown** | ❌ **Gap** | `src/serve.py` uses stateless single threshold | Add stateful `k`-of-`m` dwell + `(τ_high, τ_low)` hysteresis demo showing `FA/100FH` drop |
| **Quality** | `VUS-PR` / event-level F1 | ❌ **Gap** | Flight-level binary only | Note as N/A for flight-level labels; compute window-level `VUS-PR` only if tick-level fault onsets exist |
| **Reliability** | Chronological walk-forward & late-normal holdout | ✅ **Measured** | `results/master_baseline_summary.json` | — |
| **Reliability** | **PSI / KS / Wasserstein** feature & score drift monitor | ❌ **Gap** | Not computed | Add lightweight drift check (`train` vs `test` on top-10 features, e.g., `sym_cl_mean_n2` on `320-HPV`) to quantitatively explain fold-2 collapse |
| **Reliability** | **Sensor staleness / missingness SLA** in `/score_window` | ❌ **Gap** | `src/serve.py` validates shape only | Reject/flag `NaN`/Inf, all-zero frozen channels, and emit degraded status |
| **Reliability** | **Adaptive Conformal / EVT** tail threshold calibration | ❌ **Gap** | Fixed `np.percentile(..., 95)` in `src/metrics.py` | Prototype EVT-POT / rolling normal quantile vs static `P95` on `320-HPV` & `321-DIFF` |
| **Reliability** | Shadow / canary rollout & rollback spec | ❌ **Gap** | Single ONNX model in `src/serve.py` | Document shadow comparison + auto-rollback guardrail (`p99 > 50 ms` or `FA/100FH > 3.0`) in deployment README |
| **Edge** | Window buffer (`L`) vs latency tradeoff curve | ✅ **Measured** | `results/window_latency_sweep.json` | Pair with accuracy-vs-`L` check if retraining `AT` |
| **Edge** | ONNX `FP16` / `INT8` quantization vs `P@R10` delta | ❌ **Gap** | FP32 ONNX only (`306.9 KB`) | Run `onnxruntime.quantization` benchmark (or document why FP32 `307 KB` is already L2-cache resident) |

---

## 6. Top 5 High-ROI Additions (Interview-Ready Order)

1. **Quantify `LightGBM` vs `AT (ONNX)` vs `Kumo` per-window `p50/p95/p99`, RSS/VRAM & `$/1M windows`** — completes the core serving tradeoff story in ~10 lines of benchmarking code.
2. **Add `FA/100FH ≤ 2.0` operating-point reporting + hysteresis/dwell filter (`k`-of-`m`)** — closes the gap between `320-DIFF` `LightGBM`'s `8.19 FA/100FH` (at raw `Val-P95`) and real aviation FOQA/QAR SLAs (`< 1–3 FA/100FH`).
3. **Commit `results/realtime_replay_320_diff.json` with aggregated TTD (minutes before flight end)** — proves strictly causal early warning with zero lookahead.
4. **Compute PSI / KS drift on `320-HPV` (`wf_fold_1` → `wf_fold_2`)** — turns our empirical regime-collapse diagnosis into a textbook production monitoring finding.
5. **Document `serve.py` input health checks (NaN/frozen sensor guard) + shadow/canary rollback guardrails** — directly addresses senior MLOps/SRE interview questions.

---

## 7. Sources & Industry References
- **Evaluation Flaws & `VUS-PR`:** Kim et al. (2022), *"Towards a Rigorous Evaluation of Time-series Anomaly Detection"* (AAAI, arXiv:2109.05257); Paparrizos et al. (2022), *TSB-UAD* & `VUS-PR` benchmarks.
- **Cloud Streaming & Latency SLAs:** AWS Managed Service for Apache Flink + SageMaker streaming patterns; Amazon Lookout for Metrics batch cadence; Datadog APM/distribution `p95`/`p99` & watermark lag monitoring.
- **Aviation & Industrial PdM KPIs:** FOQA/QAR false-alarm budgets (`< 1–3` unconfirmed alerts per `100 FH`), NFF baselines (`20–50%`), Delta TechOps / Lufthansa Technik context gating & dwell filters; AWS Monitron (ISO 20816 + HITL feedback).
- **Serving, Quantization & Drift:** ONNX Runtime / TensorRT `FP16` vs `INT8` sensitivity for residual AD; LightGBM vs Transformer CPU latency/cost scaling; PSI (`0.1/0.25`), KS, Wasserstein, ADWIN/Page-Hinkley, Inductive Conformal Prediction, and EVT Peaks-Over-Threshold (GPD).
