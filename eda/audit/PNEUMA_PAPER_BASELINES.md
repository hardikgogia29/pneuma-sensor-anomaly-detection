# Pneuma Paper Published Baselines Reference (`arXiv:2610.37563v1`)

Source: **Table 3 & Table 4**, *Pneuma: A Large-Scale Real-World Time Series Benchmark for Commercial Aircraft Predictive Maintenance* (accepted **KDD 2027 Datasets & Benchmarks Track**).

> [!IMPORTANT]
> **Protocol Caveat:** Pneuma's **AD track** (`Table 4` bottom) uses per-class chronological splits (`70/10/20` normal, `0/10/20` fault), whole-flight z-normalization, and resampled 200-step sequences (`321-WEAV` overrides to `anchor=predict_2_3`, `len=80`, `best_precision`). Our project evaluates on **deduplicated clean flights (`71,752` vs `74,633`)**, **strictly causal 1 Hz sanitization**, **purged embargoed global chronological splits** (and **3-fold expanding walk-forward CV** on `320-HPV` & `321-DIFF`), and **natural-prevalence `first_crossing` `P@R10`**.

## Table 4A — Supervised Fault Classification (`Precision@R10`, higher is better)

| Model | 320-DIFF | 320-HPV | 320-PRV | 320-WEAV | 320-LOW | 321-DIFF | 321-WEAV | 787-CAC | 777-PRSOV | **Score** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **VSFormer** (Xi et al., 2024) | 1.000 | **0.649** | **0.364** | **0.655** | 0.366 | 0.564 | **0.593** | 0.288 | 0.941 | **60.22** |
| **LITE** (Ismail-Fawaz et al., 2025) | 1.000 | 0.143 | 0.128 | 0.333 | **0.577** | **1.000** | 0.270 | 0.330 | **1.000** | 53.12 |
| **MultiROCKET** (Tan et al., 2022) | 0.913 | 0.313 | 0.203 | 0.352 | 0.283 | **1.000** | 0.223 | 0.156 | 0.571 | 44.60 |
| **TimesNet** (Wu et al., 2022) | 0.955 | 0.325 | 0.220 | 0.413 | 0.333 | **1.000** | 0.174 | 0.323 | 0.182 | 43.61 |
| **PatchTST** (Nie et al., 2022) | 0.949 | 0.202 | 0.220 | 0.625 | 0.283 | 0.231 | 0.234 | **0.587** | 0.435 | 41.84 |
| **MiniROCKET** (Dempster et al., 2021) | 0.913 | 0.237 | 0.232 | 0.322 | 0.319 | **1.000** | 0.226 | 0.190 | 0.258 | 41.08 |
| **MambaSL** (Jung & Kim, 2026) | 1.000 | 0.303 | 0.275 | 0.576 | 0.163 | 0.113 | 0.233 | 0.287 | 0.444 | 37.71 |
| **DLinear** (Zeng et al., 2023) | 0.778 | 0.545 | 0.200 | 0.373 | 0.228 | 0.611 | 0.190 | 0.182 | 0.205 | 36.80 |
| **iTransformer** (Liu et al., 2024) | 0.778 | 0.118 | 0.245 | 0.455 | 0.231 | 0.367 | 0.217 | 0.244 | 0.262 | 32.41 |

## Table 4B — Unsupervised Anomaly Detection (`Precision@R10`, higher is better)

| Model | 320-DIFF | 320-HPV | 320-PRV | 320-WEAV | 320-LOW | 321-DIFF | 321-WEAV | 787-CAC | 777-PRSOV | **Score** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AnomalyTransformer** (Xu et al., 2021) | **0.184** | **0.431** | 0.250 | 0.238 | 0.185 | **0.101** | **0.341** | 0.284 | 0.066 | **23.11** |
| **KAN-AD** (Zhou et al., 2024) | 0.137 | 0.129 | **0.305** | **0.292** | 0.263 | 0.077 | 0.330 | 0.230 | 0.165 | 21.42 |
| **USAD** (Audibert et al., 2020) | 0.102 | 0.125 | 0.224 | 0.275 | 0.333 | 0.069 | 0.222 | **0.376** | 0.174 | 21.11 |
| **TranAD** (Tuli et al., 2022) | 0.093 | 0.093 | 0.288 | 0.132 | 0.095 | 0.044 | 0.286 | 0.302 | **0.471** | 20.04 |
| **OmniAnomaly** (Su et al., 2019) | 0.059 | 0.129 | 0.151 | 0.235 | **0.341** | 0.070 | 0.204 | 0.311 | 0.271 | 19.68 |

## Table 3 — Forecasting Summary Score (for context)

- **Best Full-shot:** `DLinear` (`76.65`), `DUET` (`70.11`), `TimesNet` (`69.93`), `xPatch` (`69.78`), `OLinear` (`69.72`), `iTransformer` (`69.29`), `PatchTST` (`68.90`), `TimeXer` (`68.86`), `TimeMixer` (`67.70`), `Autoformer` (`64.10`).
- **Best 5-shot Foundation Model:** `Toto-2.0` (`70.95`), `Chronos-2` (`70.67`), `TiRex-2` (`70.12`), `TimesFM-2.5` (`69.22`), `Moirai-2.0` (`67.45`).
