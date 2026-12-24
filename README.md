# Pneuma Flight Sensor Anomaly Detection

Production-grade **core ML/DL anomaly detection & real-time streaming deployment pipeline** built on the [Pneuma](https://arxiv.org/abs/2610.37563) commercial aviation benchmark (**KDD 2027 Datasets & Benchmarks Track**, **74,633 raw / 71,752 deduplicated clean flights**, **929.3M clean rows**, CC BY 4.0).

> **📊 Start here (Interviewer / Reviewer Guide):** All benchmark tables, blind ONNX alarm accuracy, NVIDIA `Kumo-Tabular` findings, A320 multi-head ablation, 10-model causal suite, depth/epoch/latency Pareto sweep, and CI/CD scorecards are consolidated in **[RESULTS.md](RESULTS.md)**.

> **Note:** Raw `.tsfile` binaries, Parquet shards, model artifacts, and secret tokens live exclusively outside Git tracking via [`.gitignore`](.gitignore).

## Headline Benchmark Results (All 9 Full Subsets, Zero Sampling)

`Score = 100 × mean(P@R10)` across all 9 Pneuma subsets (`320-DIFF`, `320-HPV`, `320-PRV`, `320-WEAV`, `320-LOW`, `321-DIFF`, `321-WEAV`, `777-PRSOV`, `787-CAC`).

| Model | Track | `P@R10_fc` Score | `P@R10_bp` Score | Mean AUROC | Single-Query Latency |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`LightGBM` (default, causal physics features)** | Supervised (`Cls`) | **62.56** | **66.87** | **0.63847** | **`1.0–4.7 ms` CPU** |
| *Pneuma Paper #1 Classifier (`VSFormer`)* | *Supervised (`Cls`)* | *60.22* | — | — | *not reported* |
| **`nvidia/Kumo-Tabular-Small` (ICL, `ctx=1,200`)** | Zero-shot ICL (`Cls`) | **`52.23`** | **`58.10`** | **`0.665`** | **`317 ms` (`ne=1`) / `2.41 s` (`ne=8`)** |
| **`nvidia/Kumo-Tabular-Large` (ICL, `ctx=1,200`)** | Zero-shot ICL (`Cls`) | `47.07` | `56.05` | `0.62106` | `7.34–8.82 s` GPU |
| **`BaselineAnomalyTransformer` (ONNX-exported)** | Unsupervised (`AD`) | **`27.97`** | **`30.78`** | `0.50868` | **`1.38–1.87 ms` CPU p95** |
| *Pneuma Paper #1 Unsupervised AD (`AnomalyTransformer`)* | *Unsupervised (`AD`)* | *23.11* | — | — | *not reported* |

> **Protocol Note:** Pneuma's paper (`arXiv:2610.37563v1`) uses per-class chronological AD splits, whole-flight z-normalization, and resampled 200-step sequences, and reports **zero latency/ONNX/real-time deployment metrics**. Our pipeline enforces **deduplicated clean flights (`71,752`)**, **purged global chronological + 3-fold walk-forward splits**, **strictly causal 1 Hz sanitization**, and **natural-prevalence `first_crossing` `P@R10`**. Full tables: [BASELINE_BENCHMARK_AUDIT.md](eda/audit/BASELINE_BENCHMARK_AUDIT.md) | [PNEUMA_PAPER_BASELINES.md](eda/audit/PNEUMA_PAPER_BASELINES.md).

## Key Engineering Highlights
- **Bug Caught in NVIDIA `Kumo-Tabular` (`sdm 0.4.0`):** `KumoTabular` returned output probability columns in **non-deterministic order** (`['fault_warning', 'normal']` vs `['normal', 'fault_warning']`), which silently inverted AUROC (`0.0127` vs `0.9899`). Fixed in [`src/bench_tabular.py`](src/bench_tabular.py) via explicit string labels and column-name lookup.
- **Small > Large on Industrial Drift:** `Kumo-Tabular-Small` beat `Large` by **`+5.16` pts** (`P@R10_fc`), ran **`3×` faster**, hit **`AUROC = 0.9109`** on `321-DIFF` and **`0.9217`** on `777-PRSOV`, and cut `320-HPV` false alarms to **`1.05 FA/100FH`** (vs. `25.55` for `LightGBM`).
- **Hardened Flight-System ONNX Serving ([`src/serve.py`](src/serve.py)):** Fixed all Critical & High findings from [ONNX_FLIGHT_PIPELINE_AUDIT.md](eda/audit/ONNX_FLIGHT_PIPELINE_AUDIT.md): pure-JSON `PhaseRobustScaler` persistence, SHA-256 manifest verification, server-locked threshold, deterministic `SessionOptions` + startup warmup, `/livez` + `/readyz` (`503` until warmed), strict shape/ragged/`NaN`/`Inf` rejection (`400`/`422`), frozen-sensor detection, and stateful `AlarmStateMachine` (hysteresis + dwell + cooldown).
- **Real-Time 1 Hz Latency Sweep (`L=32..512 s`, CPU ONNX):** `p99 = 0.989 ms @ 32 s` (`1,811 win/s`) → `2.585 ms @ 128 s` (`473 win/s`) → `14.680 ms @ 512 s` (`1.47%` of 1 Hz budget).

## Hardest Subsets (Next Custom Modeling Phase)
1. **`787-CAC`** — Right-Pack offline/frozen regime drift (`8% → 48%`).
2. **`321-WEAV`** — Resampled/smoothed `1 Hz` + severe train-to-test shift.
3. **`320-HPV`** — Early-fault era shift (huge `Kumo` vs `LightGBM` gap).
4. **`320-LOW`** — Subtle low-transfer-pressure fault + late-era fault surge.

## Project Structure
```text
.
├── .github/workflows/ci.yml        # GitHub Actions CI (ruff + pytest)
├── docs/                           # Splitting, preprocessing & strategy task logs
├── eda/
│   ├── a320/, a321/, b777/, b787/  # 4 aircraft-family EDA reports + JSON + figures
│   └── audit/                      # Re-audit, dedup, paper baselines, ONNX & RT audits
├── scripts/colab_fast_parquet.py   # Zero-IPC TsFile -> Zstd Parquet converter (Linux/Colab)
├── src/
│   ├── consolidate_*.py, dedup_*.py# Flight-ID sorting & exact fingerprint dedup
│   ├── splits.py                   # Leakage-free purged global & 3-fold walk-forward splits
│   ├── preprocess.py               # Causal 1 Hz sanitization + JSON-serializable scaler
│   ├── features.py                 # Causal bilateral/4-way physics features (all 9 subsets)
│   ├── metrics.py                  # Tied-score P@R10, AUROC, AUPRC, Lift, FA/100FH
│   ├── models/baseline_at.py       # Compact ONNX-exportable AnomalyTransformer
│   ├── train_baseline.py           # Full-dataset trainer + ONNX parity gate + manifest
│   ├── bench_tabular.py            # LightGBM + NVIDIA Kumo-Tabular (column-safe)
│   ├── sweep_baselines.py          # Val-only hyperparameter sweep & cross-aircraft transfer
│   ├── window_sweep.py             # ONNX sliding-window latency sweep (L=32..512 s)
│   ├── realtime_replay.py          # Live causal flight-by-flight 3-model streaming replay
│   └── serve.py                    # Hardened FastAPI + ONNX Runtime serving API
└── tests/                          # Unit & deployment tests (metrics, splits, preprocess, API)
```

## Documentation Index
- **Baseline & Paper Comparison Audit:** [BASELINE_BENCHMARK_AUDIT.md](eda/audit/BASELINE_BENCHMARK_AUDIT.md)
- **Pneuma Paper Tables 3 & 4:** [PNEUMA_PAPER_BASELINES.md](eda/audit/PNEUMA_PAPER_BASELINES.md)
- **ONNX Flight-System Pipeline Audit:** [ONNX_FLIGHT_PIPELINE_AUDIT.md](eda/audit/ONNX_FLIGHT_PIPELINE_AUDIT.md)
- **Real-Time Deployment Metrics Guide:** [REALTIME_DEPLOYMENT_METRICS.md](eda/audit/REALTIME_DEPLOYMENT_METRICS.md)
- **Pipeline Specs:** [SPLITTING_PIPELINE.md](docs/SPLITTING_PIPELINE.md) | [PREPROCESSING_PIPELINE.md](docs/PREPROCESSING_PIPELINE.md) | [STRATEGY_TASK_LOG.md](docs/STRATEGY_TASK_LOG.md)

## Quickstart
```bash
conda env create -f environment.yml
conda activate pneuma-ad
ruff check src tests
pytest tests -v
```
