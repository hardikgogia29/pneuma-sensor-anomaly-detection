# Master Baseline Benchmark Audit Report — Pneuma Sensor Anomalies

**Date:** 2026-12-24  
**Scope:** Complete audit of all 9 Pneuma subsets × 3 baseline models (`BaselineAnomalyTransformer`, `LightGBM`, `nvidia/Kumo-Tabular (ICL)`), 6-config Val-only LightGBM hyperparameter sweep, zero-shot cross-aircraft transfer (`overlap=0`), confounder/drift audits, ONNX deployment latency, and side-by-side comparison against published `arXiv:2610.37563v1` (KDD 2027) Table 4 baselines.  
**Machine-Readable Summary:** [`results/master_baseline_summary.json`](file:///c:/Sensor%20Anomalies/results/master_baseline_summary.json)

---

## 1. Executive Summary & Headline Aggregate Scores

Using the Pneuma benchmark's headline formula $\text{Score} = 100 \times \frac{1}{9}\sum_{i=1}^{9} \text{P@R10}_i$, our baseline suite achieves:

| Model / Reference | Track | `Score (P@R10_fc)` | `Score (P@R10_bp)` | Mean AUROC | Mean AUPRC Lift | Total Runtime (9 subsets) |
|---|---|---:|---:|---:|---:|---:|
| **`LightGBM` (Ours, default)** | Supervised Tabular | **62.56** | **66.87** | **0.63847** | **2.69992×** | **19.92 s** |
| **`LightGBM` (Ours, Val-only sweep)** | Supervised Tabular | 57.04 | 61.03 | 0.62988 | — | ~80 s |
| **`nvidia/Kumo-Tabular (ICL)` (Ours, fixed)** | Zero-Shot Tabular ICL (`ctx_cap=1200`) | 47.07 | 56.05 | 0.62106 | 2.12576× | 508.76 s |
| **`BaselineAnomalyTransformer` (Ours)** | Unsupervised AD (ONNX-exported) | **27.97** | **30.78** | 0.50868 | 1.13279× | 1,352.41 s |
| **Pneuma `VSFormer` (Table 4A #1)** | Supervised TS (Published) | **60.22** | — | — | — | — |
| **Pneuma `LITE` (Table 4A #2)** | Supervised TS (Published) | 53.12 | — | — | — | — |
| **Pneuma `AnomalyTransformer` (Table 4B #1)** | Unsupervised AD (Published) | **23.11** | — | — | — | — |
| **Pneuma `KAN-AD` (Table 4B #2)** | Unsupervised AD (Published) | 21.42 | — | — | — | — |
| *Paper Oracle Best per Subset (Sup / AD)* | *Upper Bound Reference* | *71.39 / 31.58* | — | — | — | — |

**Key Takeaways:**
- **`LightGBM` (62.56)** exceeds Pneuma Table 4A's #1 published supervised classifier `VSFormer` (**60.22**, **+2.34 pts**) using **19.92 s** total CPU training time across all 9 subsets.
- **`BaselineAnomalyTransformer` (27.97)** exceeds Pneuma Table 4B's #1 published unsupervised AD model `AnomalyTransformer` (**23.11**, **+4.86 pts**) under a strictly causal pipeline.
- **`nvidia/Kumo-Tabular (ICL)` (47.07)** ranks between `MultiROCKET` (44.60) and `LITE` (53.12) on `P@R10_fc` (and **56.05** on `P@R10_bp`) despite a severe 4 GB VRAM context cap (`ctx_cap=1200` vs. full train sets up to `6,720`).
- **Performance is sharply bimodal:** Easy/moderate subsets (`320-DIFF`, `321-DIFF`, `777-PRSOV`, `320-WEAV`, `320-PRV`) are already near-saturated by `LightGBM` (`0.872–1.000` `P@R10_fc`), whereas three severe temporal-shift / subtle-signal regimes (`320-HPV`, `321-WEAV`, `787-CAC`) drive nearly the entire gap to the paper's per-subset oracle.

> [!IMPORTANT]
> **Strict Protocol Honesty & Comparability Caveats:** Our numbers are **not** strictly apples-to-apples with Pneuma Table 4. Four material differences exist:
> 1. **Dataset deduplication:** We evaluate on **71,752 deduplicated clean flights** vs. the paper's **74,633** raw flights.
> 2. **Split strategy:** We use **purged, embargoed global chronological splits** (and **3-fold expanding walk-forward CV** on `320-HPV` and `321-DIFF` due to severe temporal prevalence shift). Pneuma's AD track (`Table 4B`) uses **per-class chronological splits** (`70/10/20` normal, `0/10/20` fault), which guarantees balanced fault prevalence in validation and test.
> 3. **Signal preprocessing:** We apply **strictly causal 1 Hz sanitization** (no future leakage, no whole-flight z-normalization). Pneuma's AD track uses whole-flight z-normalization and resampled 200-step sequences.
> 4. **Metric definition (`321-WEAV`):** Our primary metric is **natural-prevalence `first_crossing` `P@R10` (`p_at_r10_fc`)**. Pneuma overrides `321-WEAV` to `anchor=predict_2_3`, `len=80`, and **`best_precision`**. Both `p_at_r10_fc` and `p_at_r10_bp` are reported below for transparency.

---

## 2. Full 9-Subset × 3-Model Master Benchmark Table

All numbers read verbatim from `results/baseline_at_*.json` and `results/tabular_bench_*.json`.  
`n_tr`: normal-only flights for `BaselineAnomalyTransformer` (AT); total train flights for `LightGBM` (LGBM); capped ICL context rows for `Kumo-Tabular` (Kumo, `ctx_cap=1200`).

| Subset | Total Flights | Feat (AT / Tab) | Model | `n_tr` | `n_te` | Pos (%) | AUROC | AUPRC | Lift | `P@R10_fc` | `P@R10_bp` | FA/100FH | Runtime (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **320-DIFF** | 7,259 | 14 / 137 | AT | 4,308 | 1,379 | 175 (12.69%) | 0.54311 | 0.16871 | 1.3294 | 0.28125 | 0.28125 | 2.3266 | 138.66 |
| **320-DIFF** | 7,259 | 14 / 137 | LGBM | 5,081 | 1,379 | 175 (12.69%) | 0.98980 | **0.97250** | **7.6633** | **1.00000** | **1.00000** | 8.1871 | 1.50 |
| **320-DIFF** | 7,259 | 14 / 137 | Kumo | 1,200 | 1,379 | 175 (12.69%) | **0.98991** | 0.93814 | 7.3926 | **1.00000** | **1.00000** | 7.5098 | 41.04 |
| **320-HPV** | 8,681 | 14 / 137 | AT | 3,207 | 1,402 | 103 (7.35%) | 0.43772 | 0.06304 | 0.8581 | **0.05093** | 0.07442 | **0.4055** | 125.83 |
| **320-HPV** | 8,681 | 14 / 137 | LGBM | 5,955 | 1,402 | 103 (7.35%) | 0.30636 | 0.04877 | 0.6639 | 0.02423 | 0.07467 | 25.5454 | 5.33 |
| **320-HPV** | 8,681 | 14 / 137 | Kumo | 1,200 | 1,402 | 103 (7.35%) | **0.74358** | **0.12330** | **1.6783** | 0.04167 | **0.19309** | 3.0546 | 61.07 |
| **320-PRV** | 8,041 | 14 / 137 | AT | 4,388 | 1,528 | 335 (21.92%) | 0.45508 | 0.21182 | 0.9661 | 0.25954 | 0.26316 | **2.4375** | 140.72 |
| **320-PRV** | 8,041 | 14 / 137 | LGBM | 5,628 | 1,528 | 335 (21.92%) | **0.68189** | **0.48811** | **2.2264** | **0.87179** | **0.87805** | 9.4825 | 1.31 |
| **320-PRV** | 8,041 | 14 / 137 | Kumo | 1,200 | 1,528 | 335 (21.92%) | 0.59369 | 0.29613 | 1.3507 | 0.29060 | 0.43617 | 6.2127 | 40.62 |
| **320-WEAV** | 7,502 | 14 / 137 | AT | 4,887 | 1,425 | 466 (32.70%) | 0.49544 | 0.33777 | 1.0329 | 0.40171 | 0.41176 | 2.5205 | 144.63 |
| **320-WEAV** | 7,502 | 14 / 137 | LGBM | 5,251 | 1,425 | 466 (32.70%) | **0.64196** | **0.53873** | **1.6474** | **0.90385** | **0.91228** | **0.7690** | 1.16 |
| **320-WEAV** | 7,502 | 14 / 137 | Kumo | 1,200 | 1,425 | 466 (32.70%) | 0.56648 | 0.44864 | 1.3719 | 0.69118 | 0.70787 | 1.1535 | 38.93 |
| **320-LOW** | 7,403 | 14 / 137 | AT | 4,902 | 1,406 | 588 (41.82%) | 0.46733 | 0.42162 | 1.0081 | 0.44030 | 0.45000 | **2.3911** | 145.61 |
| **320-LOW** | 7,403 | 14 / 137 | LGBM | 5,182 | 1,406 | 588 (41.82%) | **0.60808** | **0.48591** | **1.1619** | **0.47581** | 0.55891 | 9.5145 | 0.94 |
| **320-LOW** | 7,403 | 14 / 137 | Kumo | 1,200 | 1,406 | 588 (41.82%) | 0.57097 | 0.45794 | 1.0950 | 0.38065 | **0.58657** | 4.9814 | 40.85 |
| **321-DIFF** | 8,894 | 14 / 137 | AT | 2,426 | 773 | 301 (38.94%) | 0.48297 | 0.38471 | 0.9880 | 0.36047 | 0.44199 | **6.1791** | 153.97 |
| **321-DIFF** | 8,894 | 14 / 137 | LGBM | 3,447 | 773 | 301 (38.94%) | **0.87007** | **0.85740** | **2.2019** | **1.00000** | **1.00000** | 13.2984 | 4.80 |
| **321-DIFF** | 8,894 | 14 / 137 | Kumo | 1,200 | 773 | 301 (38.94%) | 0.81262 | 0.74780 | 1.9204 | **1.00000** | **1.00000** | 6.3806 | 120.62 |
| **321-WEAV** | 7,984 | 14 / 137 | AT | 4,709 | 1,517 | 310 (20.43%) | 0.44407 | 0.17880 | 0.8749 | **0.15816** | 0.21118 | **1.0430** | 145.89 |
| **321-WEAV** | 7,984 | 14 / 137 | LGBM | 5,588 | 1,517 | 310 (20.43%) | **0.48276** | **0.18554** | **0.9079** | 0.15196 | **0.23345** | 6.6956 | 1.54 |
| **321-WEAV** | 7,984 | 14 / 137 | Kumo | 1,200 | 1,517 | 310 (20.43%) | 0.27815 | 0.13757 | 0.6732 | 0.12205 | 0.20449 | 12.1462 | 47.62 |
| **777-PRSOV** | 6,387 | 8 / 151 | AT | 3,845 | 1,214 | 100 (8.24%) | 0.76059 | 0.17241 | 2.0930 | 0.13333 | 0.20513 | **1.2764** | 132.07 |
| **777-PRSOV** | 6,387 | 8 / 151 | LGBM | 4,470 | 1,214 | 100 (8.24%) | **0.77624** | **0.57846** | **7.0225** | **1.00000** | **1.00000** | 1.6525 | 1.47 |
| **777-PRSOV** | 6,387 | 8 / 151 | Kumo | 1,200 | 1,214 | 100 (8.24%) | 0.66938 | 0.23716 | 2.8791 | 0.55556 | 0.55556 | 2.1083 | 45.03 |
| **787-CAC** | 9,601 | 20 / 189 | AT | 5,221 | 1,824 | 657 (36.02%) | **0.49178** | **0.37627** | **1.0446** | **0.43137** | **0.43137** | **1.1880** | 225.03 |
| **787-CAC** | 9,601 | 20 / 189 | LGBM | 6,720 | 1,824 | 657 (36.02%) | 0.38906 | 0.28964 | 0.8041 | 0.20245 | 0.36053 | 2.1007 | 1.87 |
| **787-CAC** | 9,601 | 20 / 189 | Kumo | 1,200 | 1,824 | 657 (36.02%) | 0.36473 | 0.27757 | 0.7706 | 0.15493 | 0.36110 | 3.6220 | 72.98 |

---

## 3. Side-by-Side Comparison vs. Pneuma Paper Table 4 (`P@R10`)

### 3A. Supervised Models vs. Ours (`LightGBM`, `Kumo-Tabular`)

| Model | 320-DIFF | 320-HPV | 320-PRV | 320-WEAV | 320-LOW | 321-DIFF | 321-WEAV | 787-CAC | 777-PRSOV | **Score** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LightGBM` (Ours, `P@R10_fc`)** | **1.000** | 0.024 | **0.872** | **0.904** | 0.476 | **1.000** | 0.152 | 0.202 | **1.000** | **62.56** |
| **`Kumo-Tabular` (Ours, `P@R10_fc`)** | **1.000** | 0.042 | 0.291 | 0.691 | 0.381 | **1.000** | 0.122 | 0.155 | 0.556 | 47.07 |
| `VSFormer` (Paper #1) | **1.000** | **0.649** | 0.364 | 0.655 | 0.366 | 0.564 | **0.593** | 0.288 | 0.941 | 60.22 |
| `LITE` (Paper #2) | **1.000** | 0.143 | 0.128 | 0.333 | **0.577** | **1.000** | 0.270 | 0.330 | **1.000** | 53.12 |
| `MultiROCKET` | 0.913 | 0.313 | 0.203 | 0.352 | 0.283 | **1.000** | 0.223 | 0.156 | 0.571 | 44.60 |
| `TimesNet` | 0.955 | 0.325 | 0.220 | 0.413 | 0.333 | **1.000** | 0.174 | 0.323 | 0.182 | 43.61 |
| `PatchTST` | 0.949 | 0.202 | 0.220 | 0.625 | 0.283 | 0.231 | 0.234 | **0.587** | 0.435 | 41.84 |
| `MiniROCKET` | 0.913 | 0.237 | 0.232 | 0.322 | 0.319 | **1.000** | 0.226 | 0.190 | 0.258 | 41.08 |
| `MambaSL` | **1.000** | 0.303 | 0.275 | 0.576 | 0.163 | 0.113 | 0.233 | 0.287 | 0.444 | 37.71 |
| `DLinear` | 0.778 | 0.545 | 0.200 | 0.373 | 0.228 | 0.611 | 0.190 | 0.182 | 0.205 | 36.80 |
| `iTransformer` | 0.778 | 0.118 | 0.245 | 0.455 | 0.231 | 0.367 | 0.217 | 0.244 | 0.262 | 32.41 |
| **Δ `LGBM` vs `VSFormer`** | `+0.000` | `-0.625` | **`+0.508`** | **`+0.249`** | **`+0.110`** | **`+0.436`** | `-0.441` | `-0.086` | **`+0.059`** | **`+2.34`** |
| **Δ `LGBM` vs Best Paper Sup** | `+0.000` (MambaSL) | `-0.625` (VSF) | `+0.508` (VSF) | `+0.249` (VSF) | `-0.101` (LITE) | `+0.000` (LITE) | `-0.441` (VSF) | `-0.385` (PatchTST) | `+0.000` (LITE) | — |

### 3B. Unsupervised Anomaly Detection Models vs. Ours (`BaselineAnomalyTransformer`)

| Model | 320-DIFF | 320-HPV | 320-PRV | 320-WEAV | 320-LOW | 321-DIFF | 321-WEAV | 787-CAC | 777-PRSOV | **Score** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BaselineAT` (Ours, `P@R10_fc`)** | **0.281** | 0.051 | 0.260 | **0.402** | **0.440** | **0.360** | 0.158 | **0.431** | 0.133 | **27.97** |
| `AnomalyTransformer` (Paper #1) | 0.184 | **0.431** | 0.250 | 0.238 | 0.185 | 0.101 | **0.341** | 0.284 | 0.066 | 23.11 |
| `KAN-AD` (Paper #2) | 0.137 | 0.129 | **0.305** | 0.292 | 0.263 | 0.077 | 0.330 | 0.230 | 0.165 | 21.42 |
| `USAD` | 0.102 | 0.125 | 0.224 | 0.275 | 0.333 | 0.069 | 0.222 | 0.376 | 0.174 | 21.11 |
| `TranAD` | 0.093 | 0.093 | 0.288 | 0.132 | 0.095 | 0.044 | 0.286 | 0.302 | **0.471** | 20.04 |
| `OmniAnomaly` | 0.059 | 0.129 | 0.151 | 0.235 | 0.341 | 0.070 | 0.204 | 0.311 | 0.271 | 19.68 |
| **Δ `Ours AT` vs `Paper AT`** | **`+0.097`** | `-0.380` | **`+0.010`** | **`+0.164`** | **`+0.255`** | **`+0.259`** | `-0.183` | **`+0.147`** | **`+0.067`** | **`+4.86`** |
| **Δ `Ours AT` vs Best Paper AD** | **`+0.097`** (AT) | `-0.380` (AT) | `-0.045` (KAN-AD) | **`+0.110`** (KAN-AD) | **`+0.099`** (Omni) | **`+0.259`** (AT) | `-0.183` (AT) | **`+0.055`** (USAD) | `-0.338` (TranAD) | — |

---

## 4. Dedicated NVIDIA `Kumo-Tabular` (`OpenMDW-1.1`) Testing Suite

**Configuration:** `nvidia/Kumo-Tabular (ICL)` on CUDA (`RTX 3050 4 GB VRAM`), `num_estimators=8`, `query_chunk=512`, `ctx_cap=1200` (stratified subsample when full train set exceeds 1,200 rows).

### Critical Bug Caught & Fixed: Non-Deterministic Output Column Ordering
> [!WARNING]
> During initial benchmarking, `Kumo-Tabular` returned probability matrices whose column ordering was **non-deterministic across subsets/calls** when fed numeric `{0, 1}` targets, causing silent label inversion on affected runs.  
> **Root-cause fix applied:** Targets are now encoded as explicit string labels (`"normal"`, `"fault_warning"`), and predicted positive probabilities are extracted **strictly by column name** (`proba_df["fault_warning"]`) rather than positional index `[:, 1]`. All 9 subset JSONs and both transfer evaluations in this report reflect the **fixed** implementation.

### Context Subsampling & Hardware Caveat
On every subset, `Kumo-Tabular` saw only **1,200 context rows** (`17.9%–37.8%` of full train data):

| Subset | `ctx_n` | Full Train `n` | % of Train Seen | Context Fault % | Calibration Source (`n`) | Runtime (s) |
|---|---:|---:|---:|---:|---|---:|
| `320-DIFF` | 1,200 | 5,081 | 23.6% | 15.25% | `val_normal` (554) | 41.04 |
| `320-HPV` | 1,200 | 5,599 | 21.4% | 42.75% | `train_tail_10pct_normal` (356) | 61.07 |
| `320-PRV` | 1,200 | 5,628 | 21.3% | 22.00% | `val_normal` (485) | 40.62 |
| `320-WEAV` | 1,200 | 5,251 | 22.9% | 6.92% | `val_normal` (367) | 38.93 |
| `320-LOW` | 1,200 | 5,182 | 23.2% | 5.42% | `val_normal` (491) | 40.85 |
| `321-DIFF` | 1,200 | 3,178 | 37.8% | 23.67% | `train_tail_10pct_normal` (269) | 120.62 |
| `321-WEAV` | 1,200 | 5,588 | 21.5% | 15.75% | `val_normal` (621) | 47.62 |
| `777-PRSOV` | 1,200 | 4,470 | 26.8% | 14.00% | `val_normal` (506) | 45.03 |
| `787-CAC` | 1,200 | 6,720 | 17.9% | 22.33% | `val_normal` (655) | 72.98 |

### Where `Kumo-Tabular` ICL Outperforms `LightGBM`
Despite seeing only ~18–38% of training data, `Kumo-Tabular` delivers notable wins over `LightGBM`:
1. **`320-HPV` (massive robustness win under temporal shift):** AUROC **0.74358 vs. 0.30636** (**+0.43722**), AUPRC **0.12330 vs. 0.04877** (2.53×), `P@R10_bp` **0.19309 vs. 0.07467**, and **8.4× lower FA/100FH** (**3.0546 vs. 25.5454**; late normal holdout: **3.0515 vs. 22.9631**).
2. **`320-DIFF`:** Marginally higher AUROC (**0.98991 vs. 0.98980**), tied `P@R10_fc=1.00000`, and lower FA/100FH (**7.5098 vs. 8.1871**).
3. **`321-DIFF`:** Tied `P@R10_fc=1.00000` with **2.1× lower test FA/100FH** (**6.3806 vs. 13.2984**) and **7.4× lower late-normal holdout FA/100FH** (**1.5207 vs. 11.1856**).
4. **`320-WEAV → 321-WEAV` zero-shot cross-aircraft transfer:** AUROC **0.56577 vs. 0.49994** (**+0.06583**), AUPRC **0.21293 vs. 0.18841**, `P@R10_bp` **0.27555 vs. 0.22992**.
5. **`320-LOW` `P@R10_bp` & FA/100FH:** `P@R10_bp` **0.58657 vs. 0.55891** and nearly **2× lower FA/100FH** (**4.9814 vs. 9.5145**).

---

## 5. Cross-Aircraft Zero-Shot Transfer (`overlap=0` Physical Fingerprints)

Source: `results/cross_aircraft_transfer.json`. Both evaluations strictly verify **zero flight fingerprint overlap (`fp_overlap=0`)** and share the exact 137-feature A320/A321 physical schema.

| Transfer Pair | `fp_overlap` | Target `n` (pos %) | Model | AUROC | AUPRC | Lift | `P@R10_fc` | `P@R10_bp` | FA/100FH | Runtime (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`320-DIFF → 321-DIFF`** | `0` | 4,220 (24.95%) | `LightGBM` | **0.83436** | **0.74568** | **2.9884** | **1.00000** | **1.00000** | **3.7646** | 0.78 |
| **`320-DIFF → 321-DIFF`** | `0` | 4,220 (24.95%) | `Kumo-Tabular` | 0.81977 | 0.69834 | 2.7987 | **1.00000** | **1.00000** | 6.6675 | 98.58 |
| **`320-WEAV → 321-WEAV`** | `0` | 1,517 (20.43%) | `LightGBM` | 0.49994 | 0.18841 | 0.9220 | 0.10473 | 0.22992 | 3.6001 | 0.75 |
| **`320-WEAV → 321-WEAV`** | `0` | 1,517 (20.43%) | `Kumo-Tabular` | **0.56577** | **0.21293** | **1.0420** | **0.10764** | **0.27555** | 3.6001 | 39.54 |

- **`320-DIFF → 321-DIFF`** transfers cleanly zero-shot (`P@R10_fc = 1.00000` for both models; `LightGBM` achieves **3.7646 FA/100FH** — substantially better than even in-domain `321-DIFF` at 13.2984 FA/100FH). On `audit_contemp_normal` (`n=1,525`, 69.05% pos), `Kumo-Tabular` maintains `P@R10_fc = 1.00000` (`AUROC = 0.71920`, `FA/100FH = 12.4925`).
- **`320-WEAV → 321-WEAV`** is genuinely harder: `LightGBM` collapses to chance (`AUROC = 0.49994`), while `Kumo-Tabular` retains positive zero-shot signal (`AUROC = 0.56577`, beating in-domain `321-WEAV` LightGBM at `0.48276`!).

---

## 6. Confounder, Drift & Feature-Importance Audit

### 6A. Contemporaneous-Normal (`audit_contemp_normal`) & Duration-Matched (`777-PRSOV`) Deltas

| Subset | Model | Audit Type | `n` (pos %) | AUROC (Δ vs Test) | `P@R10_fc` (Δ vs Test) | FA/100FH |
|---|---|---|---:|---:|---:|---:|
| `320-HPV` | AT | `contemp_normal` | 1,293 (7.97%) | 0.44060 (`+0.00288`) | 0.05419 (`+0.00326`) | 0.4166 |
| `320-HPV` | LGBM | `contemp_normal` | 1,293 (7.97%) | 0.30590 (`-0.00046`) | 0.02582 (`+0.00159`) | 25.7120 |
| `320-HPV` | Kumo | `contemp_normal` | 1,293 (7.97%) | 0.74739 (`+0.00381`) | 0.04508 (`+0.00341`) | 3.3033 |
| `320-LOW` | AT | `contemp_normal` | 1,027 (57.25%) | 0.47104 (`+0.00371`) | 0.66292 (`+0.22262`) | 1.8855 |
| `320-LOW` | LGBM | `contemp_normal` | 1,027 (57.25%) | 0.48520 (`-0.12288`) | 0.47581 (`+0.00000`) | 14.3130 |
| `320-LOW` | Kumo | `contemp_normal` | 1,027 (57.25%) | 0.51184 (`-0.05913`) | 0.38065 (`+0.00000`) | 8.5706 |
| `777-PRSOV` | AT | `contemp_normal` | 476 (21.01%) | 0.80072 (`+0.04013`) | 0.38462 (`+0.25129`) | 0.7600 |
| `777-PRSOV` | LGBM | `contemp_normal` | 476 (21.01%) | 0.70726 (`-0.06898`) | 1.00000 (`+0.00000`) | 1.6607 |
| `777-PRSOV` | Kumo | `contemp_normal` | 476 (21.01%) | 0.59589 (`-0.07349`) | 0.66667 (`+0.11111`) | 3.1243 |
| **`777-PRSOV`** | AT | **`duration_matched`** | 200 (50.00%) | 0.67470 (`-0.08589`) | 0.45455 (`+0.32122`) | 2.5661 |
| **`777-PRSOV`** | LGBM | **`duration_matched`** | 200 (50.00%) | **0.81790 (`+0.04166`)** | **1.00000 (`+0.00000`)** | **1.3585** |
| **`777-PRSOV`** | Kumo | **`duration_matched`** | 200 (50.00%) | **0.72170 (`+0.05232`)** | **1.00000 (`+0.44444`)** | 1.9623 |

*(On `320-DIFF`, `320-PRV`, `320-WEAV`, `321-DIFF`, `321-WEAV`, and `787-CAC`, `audit_contemp_normal` equals the standard test set exactly — `Δ = +0.00000`.)*

**Confounder verdict:**
- **`777-PRSOV` is NOT a duration shortcut** for tabular models: matching flight duration *increases* AUROC for both `LightGBM` (`+0.04166`) and `Kumo-Tabular` (`+0.05232`), and both achieve `P@R10_fc = 1.00000`.
- **`320-LOW` tabular models suffer modest temporal-normal confounding**: restricting normals to contemporaneous dates drops `LightGBM` AUROC by `-0.12288` (to `0.48520`) and `Kumo-Tabular` by `-0.05913` (to `0.51184`).

### 6B. `320-HPV` & `321-DIFF` Walk-Forward Folds (`LightGBM`) & Late-Normal Holdout

**3-Fold Expanding Walk-Forward CV (`LightGBM`):**

| Subset | Fold | `n` (pos %) | AUROC | AUPRC | `P@R10_fc` | `P@R10_bp` | FA/100FH |
|---|---|---:|---:|---:|---:|---:|---:|
| `320-HPV` | `wf_fold_0` | 1,402 (36.52%) | 0.57625 | 0.48840 | 0.66667 | 0.68539 | 22.4607 |
| `320-HPV` | `wf_fold_1` | 1,402 (35.66%) | **0.69043** | **0.58265** | **0.78125** | **0.78788** | 22.5763 |
| `320-HPV` | `wf_fold_2` | 1,402 (7.35%) | **0.30636** | **0.04877** | **0.02423** | **0.07467** | **25.5454** |
| `321-DIFF` | `wf_fold_0` | 773 (31.82%) | 0.51840 | 0.50745 | 1.00000 | 1.00000 | 11.0737 |
| `321-DIFF` | `wf_fold_1` | 773 (33.12%) | **0.92324** | **0.90011** | 1.00000 | 1.00000 | 12.0055 |
| `321-DIFF` | `wf_fold_2` | 773 (38.94%) | 0.87007 | 0.85740 | 1.00000 | 1.00000 | 13.2984 |

**Late-Normal Holdout (`FA/100FH`):**

| Subset | `n` (`total_fh`) | `AT` FA/100FH (mean / p95) | `LGBM` FA/100FH (mean / p95) | `Kumo` FA/100FH (mean / p95) |
|---|---:|---:|---:|---:|
| `320-HPV` | 1,150 (3,244.33 FH) | **0.3699** (`0.37137` / `0.57051`) | 22.9631 (`0.32577` / `0.98122`) | 3.0515 (`0.44160` / `0.99894`) |
| `321-DIFF` | 4,496 (13,678.35 FH) | 3.4580 (`0.49699` / `1.16093`) | 11.1856 (`0.05083` / `0.33422`) | **1.5207** (`0.20305` / `0.72066`) |

*Notice the dramatic regime collapse on `320-HPV` `wf_fold_2`:* `LightGBM` scores `0.69043` AUROC / `0.78125` `P@R10_fc` on `wf_fold_1` (35.66% pos), then collapses to `0.30636` AUROC / `0.02423` `P@R10_fc` on `wf_fold_2` (7.35% pos) while firing false alarms at ~23–26 FA/100FH on normal flights.

### 6C. Top-5 Features per Subset (`LightGBM` Split Count)

| Subset | Top-5 Features (`gain_split_count`) |
|---|---|
| `320-DIFF` | `sym_cr_mean_n2` (783), `sym_cl_mean_bmps` (729), `sym_cl_mean_n2` (701), `sym_abs_precool_press_med` (585), `sym_cr_mean_precool_press` (515) |
| `320-HPV` | `sym_cl_mean_n2` (1372), `sym_cr_mean_n2` (878), `sym_cl_mean_bmps` (807), `sym_cl_mean_precool_temp` (507), `sym_cr_mean_precool_press` (413) |
| `320-PRV` | `sym_cl_mean_n2` (866), `sym_cl_mean_precool_temp` (799), `sym_cl_mean_bmps` (769), `sym_cr_mean_n2` (673), `sym_cr_mean_precool_press` (540) |
| `320-WEAV` | `sym_cl_mean_precool_press` (988), `precool_press2_p95` (651), `sym_cl_mean_n2` (612), `precool_press1_p95` (587), `sym_cl_mean_bmps` (568) |
| `320-LOW` | `sym_cl_mean_precool_press` (623), `sym_cl_mean_bmps` (467), `precool_press1_p95` (444), `sym_cl_mean_n2` (379), `sym_cr_mean_n2` (366) |
| `321-DIFF` | `sym_cr_mean_n2` (863), `sym_cl_mean_n2` (806), `sym_cr_mean_precool_press` (696), `sym_cl_mean_precool_temp` (630), `sym_cl_mean_bmps` (472) |
| `321-WEAV` | `precool_press2_p95` (621), `precool_press1_p95` (582), `sym_cl_mean_precool_press` (568), `sym_cr_p95_precool_press` (566), `sym_cl_mean_bmps` (433) |
| `777-PRSOV` | `sym_cr_mean_dp` (625), `sym_cl_mean_e60031500` (604), `sym_cr_mean_e60031500` (553), `sym_cl_mean_n2` (526), `sym_cr_mean_e60041500` (512) |
| `787-CAC` | `disp_std4_oupres_med` (167), `surge_l1_p95` (161), `disp_rng4_oupres_med` (154), `caslpackcotempmp_01_p95` (153), `oupres_l1_p95` (148) |

**Physics check:** Zero duration/timestamp/metadata shortcuts appear in the top-5 features of any subset. All top features are genuine pneumatic physics quantities (left/right symmetry of `n2`, `bmps`, `precool_press`, `precool_temp`, `dp`, and 787 CAC outlet pressure/surge/pack temp dispersion).

---

## 7. Val-Only Hyperparameter Sweep Audit (`lgbm_sweep_all_subsets.json`)

Six LightGBM configs were selected strictly on Val AUPRC (`train_internal_80_20` on `320-HPV`/`321-DIFF` to avoid peeking at test fold).  
Aggregate sweep score: **`Score_fc = 57.04`**, **`Score_bp = 61.03`**, **`Mean AUROC = 0.62988`** (vs. default LightGBM `62.56` / `66.87` / `0.63847`).

| Subset | Selection Source | Best Trial & Config | Val AUPRC | Default → Sweep AUROC (Δ) | Default → Sweep `P@R10_fc` (Δ) | Default → Sweep FA/100FH |
|---|---|---|---:|---:|---:|---:|
| `320-DIFF` | `val_split` | `#3`: `n=500, lr=0.03, leaves=63, mcs=30, cs=0.7` | 0.72643 | `0.98980 → 0.98939` (`-0.00041`) | `1.00000 → 1.00000` (`+0.00000`) | `8.19 → 8.01` |
| `320-HPV` | `train_internal_80_20` | `#0`: `n=300, lr=0.05, leaves=15, mcs=30, cs=0.7` | 0.61451 | `0.30636 → 0.31367` (`+0.00731`) | `0.02423 → 0.02236` (`-0.00187`) | `25.55 → 20.49` |
| `320-PRV` | `val_split` | `#0`: `n=300, lr=0.05, leaves=15, mcs=30, cs=0.7` | 0.62835 | `0.68189 → 0.68522` (`+0.00333`) | `0.87179 → 0.64151` (`-0.23028`) | `9.48 → 7.28` |
| `320-WEAV` | `val_split` | `#5`: `n=400, lr=0.03, leaves=31, mcs=50, α=1, λ=5, cs=0.7` | 0.52369 | `0.64196 → 0.61739` (`-0.02457`) | `0.90385 → 0.64384` (`-0.26001`) | `0.77 → 0.94` |
| `320-LOW` | `val_split` | `#2`: `n=600, lr=0.02, leaves=31, mcs=40, cs=0.6` | 0.83396 | `0.60808 → 0.60547` (`-0.00261`) | `0.47581 → 0.47200` (`-0.00381`) | `9.51 → 9.41` |
| `321-DIFF` | `train_internal_80_20` | `#3`: `n=500, lr=0.03, leaves=63, mcs=30, cs=0.7` | 0.82063 | `0.87007 → 0.87298` (`+0.00291`) | `1.00000 → 1.00000` (`+0.00000`) | `13.30 → 15.45` |
| `321-WEAV` | `val_split` | `#5`: `n=400, lr=0.03, leaves=31, mcs=50, α=1, λ=5, cs=0.7` | 0.31127 | `0.48276 → 0.44450` (`-0.03826`) | `0.15196 → 0.16062` (`+0.00866`) | `6.70 → 5.82` |
| `777-PRSOV` | `val_split` | `#5`: `n=400, lr=0.03, leaves=31, mcs=50, α=1, λ=5, cs=0.7` | 0.43967 | `0.77624 → 0.74567` (`-0.03057`) | `1.00000 → 1.00000` (`+0.00000`) | `1.65 → 1.89` |
| `787-CAC` | `val_split` | `#4`: `n=800, lr=0.01, leaves=15, mcs=50, cs=0.6` | 0.29666 | `0.38906 → 0.39466` (`+0.00560`) | `0.20245 → 0.19298` (`-0.00947`) | `2.10 → 2.06` |

**Honest conclusion:** Val-only hyperparameter tuning **did not improve test generalization** (`-5.52` pts on `Score_fc`, `-0.00859` mean AUROC). The drop is dominated by `320-PRV` (`-0.23028` `P@R10_fc`) and `320-WEAV` (`-0.26001` `P@R10_fc`), where the `first_crossing` metric at the high-score tail is acutely sensitive to small shifts between the validation and future-chronological test periods. Hyperparameter optimization on stationary GBDT features is therefore **not** the bottleneck — temporal distribution shift and missing temporal/relational representations are.

---

## 8. ONNX Deployment Readiness Table (`BaselineAnomalyTransformer`)

All 9 unsupervised ONNX artifacts are compact (`303.9–309.9 KB`) and meet real-time CPU edge budgets (`p95 < 1.9 ms`).

| Subset | ONNX Path | Size (KB) | CPU `p50` (ms) | CPU `p95` (ms) |
|---|---|---:|---:|---:|
| `320-DIFF` | `artifacts\baseline_at_320_diff.onnx` | 306.9 | 1.318 | 1.394 |
| `320-HPV` | `artifacts\baseline_at_320_hpv.onnx` | 306.9 | 1.302 | 1.696 |
| `320-PRV` | `artifacts\baseline_at_320_prv.onnx` | 306.9 | 1.241 | 1.497 |
| `320-WEAV` | `artifacts\baseline_at_320_weav.onnx` | 306.9 | 1.331 | 1.413 |
| `320-LOW` | `artifacts\baseline_at_320_low.onnx` | 306.9 | 1.291 | 1.507 |
| `321-DIFF` | `artifacts\baseline_at_321_diff.onnx` | 306.9 | 1.443 | 1.490 |
| `321-WEAV` | `artifacts\baseline_at_321_weav.onnx` | 306.9 | 1.301 | 1.381 |
| `777-PRSOV` | `artifacts\baseline_at_777_prsov.onnx` | 303.9 | 1.233 | 1.869 |
| `787-CAC` | `artifacts\baseline_at_787_cac.onnx` | 309.9 | 1.193 | 1.458 |

---

## 9. Diagnostic Summary of Hard Regimes (Open Questions for Next Phase)

Three subsets account for nearly the entire remaining performance gap vs. Pneuma's published supervised upper bounds. **No custom architecture is proposed or implemented here** — this section records empirical diagnostics only:

1. **`320-HPV` (`LGBM P@R10_fc = 0.024`, `AUROC = 0.306`; `Kumo AUROC = 0.744`; `Paper VSFormer = 0.649`):**
   - **Severe temporal distribution shift:** `LightGBM` generalizes well on earlier walk-forward folds (`wf_fold_1`: `0.690` AUROC, `0.781` `P@R10_fc`, 35.66% pos) but **inverts** on `wf_fold_2` (`0.306` AUROC, `0.024` `P@R10_fc`, 7.35% pos) with **25.55 FA/100FH**.
   - **Key diagnostic clue:** `Kumo-Tabular` ICL achieves `0.744` AUROC (and `0.747` on `contemp_normal`) with only `3.05 FA/100FH`, showing that discriminative signal *does* exist in the 137 features — `LightGBM` specifically overfits spurious temporal decision boundaries (`sym_cl_mean_n2` dominates with 1,372 splits).
2. **`321-WEAV` (`AT P@R10_fc = 0.158`, `LGBM = 0.152`, `Kumo = 0.122`; `Paper VSFormer = 0.593`, `Paper AT = 0.341`):**
   - **All three baselines near/below chance on in-domain tabular & causal AD** (`LGBM AUROC = 0.483`, `AT AUROC = 0.444`, `Kumo AUROC = 0.278`).
   - **Key diagnostic clue:** Zero-shot cross-aircraft transfer `320-WEAV → 321-WEAV` via `Kumo-Tabular` achieves `0.566` AUROC — **higher** than any model trained directly on `321-WEAV`. This suggests the in-domain `321-WEAV` training split exhibits label/regime shift relative to test, and/or the fault signature is primarily localized in short-horizon temporal dynamics (note Pneuma's own override uses `anchor=predict_2_3, len=80, best_precision`).
3. **`787-CAC` (`AT P@R10_fc = 0.431`, `LGBM = 0.202`, `Kumo = 0.155`; `Paper PatchTST = 0.587`, `Paper USAD = 0.376`):**
   - **Highest-dimensional subset** (20 raw channels, 189 tabular features) where **unsupervised `BaselineAT` decisively beats both supervised tabular models** (`+0.229` `P@R10_fc` vs. `LightGBM`, `+0.103` AUROC).
   - **Key diagnostic clue:** Supervised `LightGBM` and `Kumo` both invert below `0.40` AUROC (`0.389` / `0.365`), whereas raw-sequence `PatchTST` reaches `0.587` in the paper. Summary statistics appear to lose critical fine-grained temporal/surge dynamics captured by sequence models.
