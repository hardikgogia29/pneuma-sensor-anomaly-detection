# Pneuma Flight Sensor Anomaly Detection

[![CI](https://github.com/hardikgogia29/pneuma-sensor-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/hardikgogia29/pneuma-sensor-anomaly-detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Dataset: CC BY 4.0](https://img.shields.io/badge/dataset-CC%20BY%204.0-green.svg)](https://arxiv.org/abs/2610.37563)

A **research-grade benchmarking & production-grade ONNX streaming deployment pipeline** for real-time aircraft bleed-air fault detection on the **[Pneuma](https://arxiv.org/abs/2610.37563)** benchmark (accepted **KDD 2027 Datasets & Benchmarks Track**).

The project evaluates **all 9 fault scenarios** under strictly **leakage-free, causal `1 Hz`** conditions — beating the paper's #1 supervised classifier (`VSFormer`: **`62.56` vs `60.22`**), beating **all 5** unsupervised AD baselines (`BaselineAT` ONNX: **`27.97` vs `23.11`**), distilling a GPU foundation model (`nvidia/Kumo-Tabular-Small`) into **`< 260 KB`, `< 0.1 ms` CPU ONNX students (`~38,500×` speedup)**, recovering blind drift failures via **zero-label adaptive conformal thresholding**, and serving live **`0.5 Hz`** flight telemetry within **`1.1–2.4%`** of the SLA budget.

> **Reviewer Shortcut:** Every experiment, ablation, confusion matrix, and failure analysis is consolidated in **[RESULTS.md](RESULTS.md)**. Raw `.tsfile` binaries, Parquet shards, model weights, local logs, and secrets are strictly excluded via [`.gitignore`](.gitignore).

---

## 1. Project Idea & Dataset Summary

Commercial aircraft Bleed Air Systems regulate engine-extracted high-pressure air for cabin pressurization, air conditioning, and wing anti-icing. Undetected valve drift, leaks, or pack failures cause costly delays and in-flight turn-backs.

- **Dataset:** China Southern Airlines QAR flight telemetry (`arXiv:2610.37563v1`), covering **4 aircraft families** (`A320`, `A321`, `B777`, `B787`) and **9 fault scenarios** (`320-DIFF`, `320-HPV`, `320-PRV`, `320-WEAV`, `320-LOW`, `321-DIFF`, `321-WEAV`, `777-PRSOV`, `787-CAC`).
- **Scale & EDA Findings (Before Modeling):**
  - **74,633 raw → 71,752 deduplicated clean flights**, **929.3M clean `1 Hz` rows** (`13.71 GiB` Zstd Parquet).
  - Exact content-fingerprint deduplication removed contradictory-label physical traces (`34` traces / `68` flights in `321-WEAV`, `304` traces / `689` flights in `787-CAC`) plus within-class duplicates to eliminate entity leakage.
  - **Severe Real-World Non-Stationarity:** Calendar-era shifts between early Train and late Test (`787-CAC` Right-Pack offline drift `8% → 48%`; `320-HPV` early-fault era shift causing `LightGBM` `PSI = 2.69` and `Kumo-Small` `PSI = 4.53`; `321-WEAV` smoothed `1 Hz` distribution shift).
- **What the Paper Does *Not* Cover:** Pneuma reports **zero latency, ONNX, calibration (`ECE`/`Brier`), drift (`PSI`), or real-time serving metrics**. Every real-time inference, stress, and `0.5 Hz` flight simulation result here is an original production-engineering addition.

```mermaid
flowchart LR
    A["Raw 1 Hz Telemetry<br/>74,633 flights"] --> B["Fingerprint Dedup<br/>71,752 clean flights"]
    B --> C["Purged Chrono /<br/>3-Fold Walk-Forward"]
    C --> D["Causal Sanitizer +<br/>Physics Features"]
    D --> E["Multi-Track Models<br/>LGBM / Kumo / R1-R3"]
    E --> F["OOF Knowledge<br/>Distillation (Train Only)"]
    F --> G["Adaptive Conformal<br/>(WC / ACI Online)"]
    G --> H["Hardened ONNX API<br/>0.5 Hz Live Flight Sim"]
```

---

## 2. Full 9-Subset Comparative Benchmark vs. Pneuma Paper (`arXiv:2610.37563v1`)

Metric: **`Precision@R10`** (`Score = 100 × mean(P@R10)` across all 9 subsets; higher is better). Paper Tables 3 & 4 benchmark **29 total entries**: **9 supervised classifiers (`Cls`)**, **5 unsupervised anomaly detectors (`AD`)**, and **15 forecasting models** (outside our fault-detection scope).

### A. Headline Aggregate Scores Across All 9 Subsets

| Model | Track | `P@R10_fc` Score | `P@R10_bp` Score | Mean AUROC | Single-Query Latency | vs. Paper #1 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`LightGBM` (causal physics features)** | Supervised (`Cls`) | **`62.56`** | **`66.87`** | **`0.6385`** | **`1.0–4.7 ms` CPU** | **`+2.34 pts`** vs `VSFormer` (beats **9/9**) |
| *Pneuma Paper #1 Classifier (`VSFormer`)* | *Supervised (`Cls`)* | *60.22* | — | — | *not reported* | — |
| *Pneuma Paper #2 Classifier (`LITE`)* | *Supervised (`Cls`)* | *53.12* | — | — | *not reported* | — |
| **`nvidia/Kumo-Tabular-Small` (ICL, `ctx=1,200`)** | Zero-shot ICL (`Cls`) | **`52.23`** | **`58.10`** | **`0.6650`** | `317 ms` (`ne=1`) / `2.41 s` (`ne=8`) | Beats **7/9** paper `Cls` |
| **`nvidia/Kumo-Tabular-Large` (ICL, `ctx=1,200`)** | Zero-shot ICL (`Cls`) | `47.07` | `56.05` | `0.6211` | `7.34–8.82 s` GPU | Beats **6/9** paper `Cls` |
| **`BaselineAnomalyTransformer` (ONNX)** | Unsupervised (`AD`) | **`27.97`** | **`30.78`** | `0.5087` | **`1.38–1.87 ms` CPU p95** | **`+4.86 pts`** vs `AT` (beats **5/5**) |
| *Pneuma Paper #1 Unsupervised AD (`AnomalyTransformer`)* | *Unsupervised (`AD`)* | *23.11* | — | — | *not reported* | — |
| *Pneuma Paper #3 Unsupervised AD (`USAD`)* | *Unsupervised (`AD`)* | *21.11* | — | — | *not reported* | — |

### B. Complete Comparison Against All 14 Published Paper Detection Baselines (`Precision@R10`)

*(Protocol Note: The paper uses per-class chronological splits, whole-flight z-normalization, and resampled 200-step sequences — `321-WEAV` overrides to `anchor=predict_2_3`, `len=80`, `best_precision`. Our pipeline enforces deduplicated flights, purged global chronological / 3-fold walk-forward splits, strictly causal `1 Hz` sanitization, and natural-prevalence `first_crossing` `P@R10`.)*

#### Track 1 — Supervised Fault Classification (`Cls`, 9 Paper Models vs. Ours)

| Model | `320-DIFF` | `320-HPV` ★ | `320-PRV` | `320-WEAV` | `320-LOW` ★ | `321-DIFF` | `321-WEAV` ★ | `787-CAC` ★ | `777-PRSOV` | **Score** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LightGBM` (Ours, causal physics)** | **`1.000`** | `0.024` | **`0.872`** | **`0.904`** | `0.476` | **`1.000`** | `0.152` | `0.202` | **`1.000`** | **`62.56`** |
| *VSFormer* (Paper #1, 2024) | `1.000` | **`0.649`** | `0.364` | `0.655` | `0.366` | `0.564` | **`0.593`** | `0.288` | `0.941` | `60.22` |
| *LITE* (Paper #2, 2025) | `1.000` | `0.143` | `0.128` | `0.333` | `0.577` | `1.000` | `0.270` | `0.330` | `1.000` | `53.12` |
| **`Kumo-Tabular-Small` (Ours, zero-shot ICL)** | **`1.000`** | `0.046` | `0.586` | `0.701` | `0.383` | **`1.000`** | `0.111` | `0.206` | `0.667` | **`52.23`** |
| *MultiROCKET* (Paper #3, 2022) | `0.913` | `0.313` | `0.203` | `0.352` | `0.283` | `1.000` | `0.223` | `0.156` | `0.571` | `44.60` |
| *TimesNet* (Paper #4, 2022) | `0.955` | `0.325` | `0.220` | `0.413` | `0.333` | `1.000` | `0.174` | `0.323` | `0.182` | `43.61` |
| *PatchTST* (Paper #5, 2022) | `0.949` | `0.202` | `0.220` | `0.625` | `0.283` | `0.231` | `0.234` | **`0.587`** | `0.435` | `41.84` |
| *MiniROCKET* (Paper #6, 2021) | `0.913` | `0.237` | `0.232` | `0.322` | `0.319` | `1.000` | `0.226` | `0.190` | `0.258` | `41.08` |
| *MambaSL* (Paper #7, 2026) | `1.000` | `0.303` | `0.275` | `0.576` | `0.163` | `0.113` | `0.233` | `0.287` | `0.444` | `37.71` |
| *DLinear* (Paper #8, 2023) | `0.778` | `0.545` | `0.200` | `0.373` | `0.228` | `0.611` | `0.190` | `0.182` | `0.205` | `36.80` |
| *iTransformer* (Paper #9, 2024) | `0.778` | `0.118` | `0.245` | `0.455` | `0.231` | `0.367` | `0.217` | `0.244` | `0.262` | `32.41` |
| **`Distilled / Custom ONNX` (Ours, hard 4)** | `1.000` | **`0.402`** | — | — | **`0.624`** | — | `0.255` | **`0.462`** | — | — |

#### Track 2 — Unsupervised Anomaly Detection (`AD`, 5 Paper Models vs. Ours)

| Model | `320-DIFF` | `320-HPV` ★ | `320-PRV` | `320-WEAV` | `320-LOW` ★ | `321-DIFF` | `321-WEAV` ★ | `787-CAC` ★ | `777-PRSOV` | **Score** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BaselineAnomalyTransformer` (Ours, ONNX)** | **`0.281`** | `0.051` | `0.260` | **`0.402`** | **`0.440`** | **`0.360`** | `0.158` | **`0.431`** | `0.133` | **`27.97`** |
| *AnomalyTransformer* (Paper #1, 2021) | `0.184` | **`0.431`** | `0.250` | `0.238` | `0.185` | `0.101` | **`0.341`** | `0.284` | `0.066` | `23.11` |
| *KAN-AD* (Paper #2, 2024) | `0.137` | `0.129` | **`0.305`** | `0.292` | `0.263` | `0.077` | `0.330` | `0.230` | `0.165` | `21.42` |
| *USAD* (Paper #3, 2020) | `0.102` | `0.125` | `0.224` | `0.275` | `0.333` | `0.069` | `0.222` | `0.376` | `0.174` | `21.11` |
| *TranAD* (Paper #4, 2022) | `0.093` | `0.093` | `0.288` | `0.132` | `0.095` | `0.044` | `0.286` | `0.302` | **`0.471`** | `20.04` |
| *OmniAnomaly* (Paper #5, 2019) | `0.059` | `0.129` | `0.151` | `0.235` | `0.341` | `0.070` | `0.204` | `0.311` | `0.271` | `19.68` |

*(★ = the 4 hardest subsets targeted by our custom `InfoNCE` + Knowledge Distillation + Adaptive Conformal pipeline.)*

---

## 3. Key Breakthroughs

1. **Beats Paper #1 in Both Tracks:** `LightGBM` (`62.56`) surpasses all **9/9** paper classifiers; `BaselineAnomalyTransformer` ONNX (`27.97`) surpasses all **5/5** paper AD baselines.
2. **Caught & Fixed Silent Inversion Bug in NVIDIA `Kumo-Tabular` (`sdm 0.4.0`):** `KumoTabular` returned probability columns in **non-deterministic order** (`['fault_warning', 'normal']` vs `['normal', 'fault_warning']`), silently inverting AUROC (`0.0127 → 0.9899`). Fixed in [`src/bench_tabular.py`](src/bench_tabular.py) via explicit string labels and column-name lookup; **`Kumo-Small` beat `Kumo-Large` by `+5.16 pts`** at **`3×` faster** GPU latency.
3. **`~38,500×` Serving Speedup via Leakage-Free Knowledge Distillation:** Distilling `Kumo-Tabular-Small` (`2,414 ms` GPU) into a **`204.1 KB` `ResNetMLP` ONNX** student (`0.0626 ms` CPU p99) boosted `320-HPV` AUROC **`+0.179`** above the teacher itself (`0.720 → 0.8989`) and slashed drift **`31×`** (`PSI: 4.534 → 0.144`).
4. **Independent > Multi-Head Architecture (`A320` Ablation):** Sharing a backbone across 5 A320 subsystems caused `-0.12` to `-0.13` AUROC negative transfer on `320-HPV`/`320-PRV`. Five independent `.onnx` models run sequentially in **`0.134 ms` p99** (`529.3 KB`).
5. **Cross-Aircraft Zero-Shot Transfer (`overlap = 0` physical fingerprints):** `320-DIFF → 321-DIFF` hit **`P@R10 = 1.000`** (`LGBM: 0.834`, `Kumo-L: 0.820`); `320-WEAV → 321-WEAV` (`Kumo-L: 0.566`) outperformed *in-domain* `321-WEAV` `LightGBM` (`0.483`).
6. **Zero-Label Drift Recovery:** Strictly causal **Adaptive Conformal Thresholding (`WC`/`ACI`)** recovered `320-HPV` `Kumo-Small` from total frozen blindness (`F1: 0.008 → 0.219`, `Rec: 0.010 → 0.990`) and lifted `787-CAC` distilled `F1` **`4.1×`** (`0.119 → 0.485`) with zero Test labels.

---

## 4. Deep Dive: The Hardest 4 Subsets, Distillation & Adaptive Conformal

### Why Standard Baselines Failed Each Subset
- **`320-HPV` (Severe Calendar-Era Shift):** Both `LightGBM` (`0.9954`) and `Kumo-Small` (`0.9997`) score near-perfect inside Train, then `LightGBM` collapses to **`AUROC = 0.3064` (`PSI = 2.69`)** and `Kumo-Small` freezes at **`F1 = 0.000` (`PSI = 4.53`)** on Test.
- **`320-LOW` (Subtle Low-Pressure Fault + Late Surge):** Weak single-sensor signal causes high false-alarm sensitivity (`LightGBM` `FA = 9.51/100FH`, `P@R10 = 0.476`), requiring multi-teacher probability calibration.
- **`321-WEAV` (Smoothed `1 Hz` + DC-Offset Inversion):** Wide-context `LayerNorm` latched onto Train-era DC offsets, inverting raw models (`M02: AUROC = 0.212`). Solved via `CausalRevIN` + `InfoNCE` / `KoLeo` entropy preservation.
- **`787-CAC` (Right-Pack Offline Regime Drift `8% → 48%`):** Tabular models fail (`LGBM: 0.389`, `Kumo-Small: 0.420`); depth/width/epoch scaling plateaued (`±0.03`), confirming representation invariance — not capacity — was the bottleneck.

### A. Leakage-Free Knowledge Distillation ([`src/distill_hard4.py`](src/distill_hard4.py))

All soft teacher targets are generated via **stratified cross-fitting (out-of-fold) strictly inside the `Train` split** — Val remains a pure calibration set and Test stays 100% blind. Students optimize temperature-scaled logit distillation:

$$\mathcal{L}_{\text{KD}} = (1 - \alpha)\,\text{BCE}_{\text{hard}}(z_s, y) + \alpha\,T^2\,\text{BCE}_{\text{soft}}\!\left(\frac{z_s}{T},\;\sigma\!\left(\frac{z_t}{T}\right)\right)$$

- **Track A (`320-HPV`, `320-LOW`):** `Kumo-Tabular-Small` (5-fold ICL) + `LightGBM` (5-fold) → **`ResNetMLP` ONNX (`204.1 KB`, 3 seeds each)**. On `320-HPV`, pure `Kumo` distillation won because `LightGBM` drifts badly; on `320-LOW`, both teachers are complementary so the **ensemble** won (`P@R10 = 0.6237`).
- **Track B (`321-WEAV`, `787-CAC`):** `R1RevINConvNeXt` (3-fold raw `1 Hz` waveform teacher) + `Kumo-Small` (5-fold physics teacher) → **`R3TS2VecMIL` ONNX (`255–256 KB`)**. On `787-CAC`, the multi-modal hybrid beat `hard_only` on **AUROC, `P@R10`, `FA/100FH`, `ECE`, and latency simultaneously**.

| Subset | Winning Student | Baseline (`hard_only`) `AUROC` | Distilled `AUROC` | `P@R10_fc` | `FA/100FH` | `ECE` | `PSI` | Size | CPU `p99` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`320-HPV`** | `kd_kumo_a05_T2` | `0.8750 ± 0.0157` | **`0.8989 ± 0.0174`** | **`0.4023`** | **`0.78`** | **`0.3442`** | **`0.144`** | `204.1 KB` | **`0.0626 ms`** |
| **`320-LOW`** | `kd_ens_a05_T2` | `0.6112 ± 0.0219` | **`0.6267 ± 0.0152`** | **`0.6237`** | **`3.35`** | **`0.3749`** | `0.419` | `204.1 KB` | **`0.0467 ms`** |
| **`321-WEAV`** | `hard_only` / `kd_r1_a05_T2` | **`0.5997`** | `0.5912` (`R1→R3`) | **`0.2551`** | `3.53` | `0.3312` | **`0.100`** | `255.0 KB` | `2.222 ms` |
| **`787-CAC`** | `kd_hybrid_a05_T2` | `0.5339` | **`0.5369`** | **`0.3707`** | **`1.07`** | **`0.2228`** | **`0.044`** | `256.1 KB` | **`0.873 ms`** |

### B. Causal Adaptive Weighted Conformal Thresholding ([`src/adaptive_conformal.py`](src/adaptive_conformal.py))

Under sensor aging and seasonal drift, a frozen `Val-P95` quantile becomes severely miscalibrated (`F1 → 0.000`). We evaluate two **strictly causal, zero-label** online calibrators on chronological blind Test streams:

1. **Drift-Safe EWMA Weighted Conformal (`WC`):** Maintains a rolling FIFO buffer (`W = 200`, initialized from `Val_Normal`) and computes an exponentially recency-weighted quantile (`decay = 0.985`). Only **non-alarming** flights enter the buffer to prevent fault poisoning.
2. **Adaptive Conformal Inference (`ACI`, Gibbs & Candès NeurIPS 2021):** Adjusts target miscoverage $\alpha_{t+1} = \text{clip}(\alpha_t + \gamma(\alpha - \text{err}_t),\,0.005,\,0.25)$ online to bound long-run false-alarm rates under arbitrary shift.

| Subset / Model | `Frozen Val-P95` (`F1` / `BalAcc` / `Rec` / `FA`) | **`Weighted Conformal`** (`F1` / `BalAcc` / `Rec` / `FA`) | **`ACI Online`** (`F1` / `BalAcc` / `Rec` / `FA`) |
|---|---|---|---|
| **`320-HPV` `Kumo-Small`** | `0.0082` / `0.4510` / `0.0097` / `3.78` | **`0.2186`** / **`0.7149`** / **`0.9903`** / `19.68` | `0.1117` / `0.5033` / `0.2136` / `7.27` |
| **`320-HPV` `kd_kumo_a05_T2`** | `0.3358` / `0.6074` / `0.2233` / **`0.30`** | `0.3230` / **`0.8224`** / **`0.9612`** / `11.11` | **`0.4984`** / **`0.8204`** / `0.7379` / **`3.41`** |
| **`320-LOW` `kd_ens_a05_T2`** | `0.3379` / `0.5639` / `0.2330` / `4.28` | **`0.6022`** / **`0.6116`** / **`0.7415`** / `21.12` | `0.3916` / `0.5506` / `0.3163` / **`8.77`** |
| **`321-WEAV` `kd_r1_a05_T2`** | `0.1676` / `0.5178` / `0.1224` / **`3.53`** | **`0.3460`** / **`0.5756`** / **`0.4653`** / `12.77` | `0.2222` / `0.5316` / `0.1837` / **`4.89`** |
| **`787-CAC` `kd_hybrid_a05_T2`** | `0.1188` / `0.5036` / `0.0704` / **`1.07`** | **`0.4852`** / **`0.5888`** / **`0.5188`** / `5.78` | `0.2554` / `0.5258` / `0.1808` / **`2.19`** |

---

## 5. Production Serving, Tier-2 Stress & `0.5 Hz` Live Flight Simulation

[`src/serve.py`](src/serve.py) hardens FastAPI + CPU ONNX Runtime with full **64-char SHA-256 verification**, fail-closed manifest/model loading, **rank-2 tabular + rank-3 sequence** input support, deterministic `ORT_SEQUENTIAL` (`1/1` threads) + warmup, `/livez` + `/readyz` (`503` until warmed), strict shape/ragged/`NaN`/`Inf` rejection (`400`/`422`), frozen-sensor flagging, `[-10, 10]` spike clipping, and a **thread-safe, bounded-LRU `AlarmStateMachine`** (hysteresis + dwell + cooldown).

| Verification Layer | Result |
|---|---|
| **Tier-2 Stress (`320-HPV` / `320-LOW` Tabular ONNX)** | **`5,426` / `6,683 win/s`**, `p99 = 1.49 / 0.92 ms`, RSS delta **`-0.64 / -0.57 MB`**, `0.0%` error |
| **Tier-2 Stress (`321-WEAV` / `787-CAC` Sequence ONNX)** | **`105.1` / `125.9 win/s`**, `p99 = 358.4 / 284.0 ms`, RSS delta **`-13.3 / -18.7 MB`**, **`4/4` guards PASS** |
| **Paced `0.5 Hz` Live Replay (`2,000 ms` SLA budget)** | `787-CAC`: `p99 = 22.2–34.7 ms` (**`1.11–1.74%`** budget); `321-WEAV`: `p99 = 33.7–48.3 ms` (**`1.69–2.42%`** budget) |
| **Automated CI/CD ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))** | `ruff check src tests` (**`0` errors**), `pytest tests` (**`23/23` passed**), hard-asserting Tier-2 gate |

---

## 6. Repository Structure

```text
.
├── .github/workflows/ci.yml         # CI: ruff + pytest + hard-asserting Tier-2 scorecard
├── docs/                            # Splitting, preprocessing & strategy specs
├── eda/                             # Aircraft-family EDA reports & JSON summaries
├── scripts/colab_fast_parquet.py    # Zero-IPC TsFile -> Zstd Parquet converter (Linux/Colab)
├── src/
│   ├── consolidate_*.py, dedup_*.py # Flight-ID sorting & exact fingerprint deduplication
│   ├── splits.py                    # Leakage-free purged global & 3-fold walk-forward splits
│   ├── preprocess.py                # Causal 1 Hz sanitization + pure-JSON scaler
│   ├── features.py                  # Causal bilateral/4-way physics features (all 9 subsets)
│   ├── metrics.py                   # Tied-score P@R10, AUROC, AUPRC, Lift, FA/100FH, Brier, ECE, PSI
│   ├── models/                      # BaselineAT, suite10, contrastive_recipes (R1/R2/R3)
│   ├── bench_tabular.py             # LightGBM + NVIDIA Kumo-Tabular (column-order safe)
│   ├── distill_hard4.py             # Leakage-free OOF distillation (Tracks A & B)
│   ├── adaptive_conformal.py        # Causal Weighted Conformal & ACI online thresholding
│   ├── export_distill_bundles.py    # SHA-256 manifest export + Tier-2 verification
│   ├── flight_sim_05hz.py           # Airbus/Boeing-ready paced 0.5 Hz flight telemetry simulator
│   ├── prod_bench.py                # Hard-asserting Tier-2 load/soak/dropout benchmark
│   └── serve.py                     # Thread-safe hardened FastAPI + ONNX Runtime API
└── tests/                           # 23 unit, math-audit, causality & serving-hardening tests
```

---

## 7. Quickstart & Documentation

```bash
conda env create -f environment.yml
conda activate pneuma-ad
ruff check src tests
pytest tests -v

# Paced 0.5 Hz live flight telemetry demo (requires local Parquet + exported manifest):
python -m src.flight_sim_05hz --subset 787-CAC --manifest artifacts/distill/manifests/manifest_787_cac.json --pace-s 0.25
```

- **Full Consolidated Results:** [RESULTS.md](RESULTS.md)
- **Pipeline Specs:** [SPLITTING_PIPELINE.md](docs/SPLITTING_PIPELINE.md) | [PREPROCESSING_PIPELINE.md](docs/PREPROCESSING_PIPELINE.md) | [STRATEGY_TASK_LOG.md](docs/STRATEGY_TASK_LOG.md)
