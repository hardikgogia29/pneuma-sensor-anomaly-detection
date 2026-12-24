# Pneuma Flight Sensor Anomaly Detection

Production-grade **core ML/DL anomaly detection, leakage-free Knowledge Distillation, adaptive conformal thresholding, and real-time ONNX streaming deployment** built on the [Pneuma](https://arxiv.org/abs/2610.37563) commercial aviation benchmark (**KDD 2027 Datasets & Benchmarks Track**, **74,633 raw / 71,752 deduplicated clean flights**, **929.3M clean `1 Hz` rows**, CC BY 4.0).

> **📊 Full Results & Engineering Report:** Start at **[RESULTS.md](RESULTS.md)** for complete 9-subset tables, blind ONNX alarm accuracy, `Kumo-Tabular` findings, A320 multi-head ablation, 10-model causal suite, depth/epoch Pareto sweep, Recipes 1–3, full-dataset runs, Knowledge Distillation, adaptive conformal thresholding, and Tier-2 stress scorecards.

> **Note:** Raw `.tsfile` binaries, Parquet shards, model weights/ONNX artifacts, local logs, and secrets live exclusively outside Git tracking via [`.gitignore`](.gitignore).

## Headline Results Across All 9 Full Subsets

`Score = 100 × mean(P@R10)` across all 9 Pneuma subsets (`320-DIFF`, `320-HPV`, `320-PRV`, `320-WEAV`, `320-LOW`, `321-DIFF`, `321-WEAV`, `777-PRSOV`, `787-CAC`).

| Model | Track | `P@R10_fc` Score | `P@R10_bp` Score | Mean AUROC | Single-Query Latency |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`LightGBM` (causal physics features)** | Supervised (`Cls`) | **62.56** | **66.87** | **0.6385** | **`1.0–4.7 ms` CPU** |
| *Pneuma Paper #1 Classifier (`VSFormer`)* | *Supervised (`Cls`)* | *60.22* | — | — | *not reported* |
| **`nvidia/Kumo-Tabular-Small` (ICL, `ctx=1,200`)** | Zero-shot ICL (`Cls`) | **`52.23`** | **`58.10`** | **`0.6650`** | **`317 ms` (`ne=1`) / `2.41 s` (`ne=8`)** |
| **`nvidia/Kumo-Tabular-Large` (ICL, `ctx=1,200`)** | Zero-shot ICL (`Cls`) | `47.07` | `56.05` | `0.6211` | `7.34–8.82 s` GPU |
| **`BaselineAnomalyTransformer` (ONNX)** | Unsupervised (`AD`) | **`27.97`** | **`30.78`** | `0.5087` | **`1.38–1.87 ms` CPU p95** |
| *Pneuma Paper #1 Unsupervised AD (`AnomalyTransformer`)* | *Unsupervised (`AD`)* | *23.11* | — | — | *not reported* |

## Breakthroughs on the Hardest 4 Subsets (Knowledge Distillation + Adaptive Conformal)

Leakage-free out-of-fold teachers inside `Train` → compact CPU ONNX students (`< 260 KB`, parity `<= 1e-7`, blind chronological Test splits):

| Subset | Winning Student ONNX | `AUROC` | `P@R10_fc` | `FA/100FH` | `PSI` | Size | CPU `p99` | Adaptive Conformal `F1` (`Frozen → Online`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`320-HPV`** | `kd_kumo_a05_T2` (`Kumo-Small → ResNetMLP`) | **`0.8989 ± 0.0174`** | **`0.4023`** | **`0.78`** | **`0.144`** | `204.1 KB` | **`0.0626 ms`** | `0.3358 →` **`0.4984`** (`ACI`, `BalAcc=0.820`) |
| **`320-LOW`** | `kd_ens_a05_T2` (`Kumo+LGBM → ResNetMLP`) | **`0.6267 ± 0.0152`** | **`0.6237`** | **`3.35`** | `0.419` | `204.1 KB` | **`0.0467 ms`** | `0.3379 →` **`0.6022`** (`WC`, `Rec=0.742`) |
| **`321-WEAV`** | `hard_only` (`R3`) / `kd_r1_a05_T2` (`R1→R3`) | **`0.5997`** / `0.5912` | `0.2119` / **`0.2551`** | `3.11` / `3.53` | `0.162` / **`0.100`** | `255.0 KB` | `1.704` / `2.222 ms` | `0.1676 →` **`0.3460`** (`WC`) |
| **`787-CAC`** | `kd_hybrid_a05_T2` (`R1+Kumo → R3`) | **`0.5369`** | **`0.3707`** | **`1.07`** | **`0.044`** | `256.1 KB` | **`0.873 ms`** | `0.1188 →` **`0.4852`** (`WC`, `FA=5.78`) |

- **`~38,500×` Serving Speedup:** Distilling `nvidia/Kumo-Tabular-Small` (`2,414 ms` GPU) into `ResNetMLP` ONNX (`0.0626 ms` CPU) improved `320-HPV` AUROC by **`+0.179`** and cut drift **`31×`** (`PSI 4.534 → 0.144`).
- **Frozen-Threshold Drift Recovery:** On `320-HPV` `Kumo-Small` (`PSI=4.53`), strictly causal **Adaptive Weighted Conformal** lifted blind `F1` from **`0.0082 → 0.2186`** (`BalAcc: 0.451 → 0.715`, `Rec: 0.010 → 0.990`) with **zero Test labels**.
- **Paper Gap Filled:** Pneuma (`arXiv:2610.37563v1`) reports **zero latency, ONNX, or real-time deployment metrics**; every serving, stress, and paced `0.5 Hz` flight simulation benchmark here is an original production-engineering addition.

## Key Engineering Highlights
- **NVIDIA `Kumo-Tabular` (`sdm 0.4.0`) Column-Order Bug Caught & Fixed:** Non-deterministic probability column order (`['fault_warning', 'normal']` vs `['normal', 'fault_warning']`) silently inverted AUROC (`0.0127 → 0.9899`). Fixed in [`src/bench_tabular.py`](src/bench_tabular.py) via explicit string labels and column-name lookup.
- **Independent vs. Multi-Head Ablation (`A320`):** Proven multi-head backbone sharing causes `-0.12` to `-0.13` AUROC negative transfer on `320-HPV`/`320-PRV`; 5 independent `.onnx` models run sequentially in **`0.134 ms` p99** (`529.3 KB`).
- **Hardened Flight-System ONNX API ([`src/serve.py`](src/serve.py)):** SHA-256 manifest verification, fail-closed manifest/model loading, rank-2 tabular + rank-3 sequence ONNX support, deterministic `ORT_SEQUENTIAL` (`1/1` threads) + warmup, `/livez` + `/readyz` (`503` until warmed), strict shape/ragged/`NaN`/`Inf` rejection (`400`/`422`), frozen-sensor detection, spike clipping, and a **thread-safe, bounded-LRU `AlarmStateMachine`** (hysteresis + dwell + cooldown).
- **Hard-Asserting Tier-2 CI/CD ([`src/prod_bench.py`](src/prod_bench.py), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Fails CI on any error, memory leak (unique `flight_id` soak), or guard regression. All 4 distilled bundles passed (`0.0%` error, `105–6,683 win/s`, negative/zero RSS growth).

## Project Structure
```text
.
├── .github/workflows/ci.yml         # CI: ruff + pytest + hard-asserting Tier-2 stress scorecard
├── docs/                            # Splitting, preprocessing & strategy specs
├── eda/                             # Aircraft-family EDA reports & JSON summaries
├── scripts/colab_fast_parquet.py    # Zero-IPC TsFile -> Zstd Parquet converter (Linux/Colab)
├── src/
│   ├── consolidate_*.py, dedup_*.py # Flight-ID sorting & exact fingerprint dedup
│   ├── splits.py                    # Leakage-free purged global & 3-fold walk-forward splits
│   ├── preprocess.py                # Causal 1 Hz sanitization + pure-JSON scaler
│   ├── features.py                  # Causal bilateral/4-way physics features (all 9 subsets)
│   ├── metrics.py                   # Tied-score P@R10, AUROC, AUPRC, Lift, FA/100FH, Brier, ECE, PSI
│   ├── models/                      # BaselineAT, suite10, contrastive_recipes (R1/R2/R3)
│   ├── bench_tabular.py             # LightGBM + NVIDIA Kumo-Tabular (column-safe)
│   ├── distill_hard4.py             # Leakage-free OOF distillation (Tracks A & B)
│   ├── adaptive_conformal.py        # Causal Weighted Conformal & ACI thresholding
│   ├── export_distill_bundles.py    # Manifest export + Tier-2 stress verification
│   ├── flight_sim_05hz.py           # Airbus/Boeing-ready paced 0.5 Hz flight telemetry simulator
│   ├── prod_bench.py                # Hard-asserting Tier-2 load/soak/dropout benchmark
│   └── serve.py                     # Thread-safe hardened FastAPI + ONNX Runtime API
└── tests/                           # 23 unit, math-audit, deployment & production-hardening tests
```

## Quickstart
```bash
conda env create -f environment.yml
conda activate pneuma-ad
ruff check src tests
pytest tests -v
# Paced 0.5 Hz live flight telemetry demo (requires local Parquet + exported manifest):
python -m src.flight_sim_05hz --subset 787-CAC --manifest artifacts/distill/manifests/manifest_787_cac.json --pace-s 0.25
```

## Pipeline Documentation
- **Consolidated Results:** [RESULTS.md](RESULTS.md)
- **Splitting & Preprocessing Specs:** [SPLITTING_PIPELINE.md](docs/SPLITTING_PIPELINE.md) | [PREPROCESSING_PIPELINE.md](docs/PREPROCESSING_PIPELINE.md) | [STRATEGY_TASK_LOG.md](docs/STRATEGY_TASK_LOG.md)
