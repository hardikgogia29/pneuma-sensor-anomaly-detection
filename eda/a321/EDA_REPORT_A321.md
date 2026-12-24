# Airbus A321 Exploratory Data Analysis Report (`321-DIFF` & `321-WEAV`)

**Project:** Pneuma Aviation Sensor Anomaly Detection  
**Scope:** Full-shard metadata audit + balanced stratified flight/timestep EDA across `321-DIFF` (Pressure-Sensing Line Fault) and `321-WEAV` (Bleed-Air Duct Leakage), plus normal-flight cross-aircraft domain shift against `320-DIFF` and `320-WEAV`.  
**Reproducible Script:** [run_eda_a321.py](file:///c:/Sensor%20Anomalies/eda/run_eda_a321.py)  
**Machine-Readable Summary:** [eda_a321.json](file:///c:/Sensor%20Anomalies/eda/a321/eda_a321.json)  
**Consolidated Sorted Parquet:** `data/consolidated/airbus_a321_sorted.parquet` (`1.797 GiB`, `16,946` flights, `171,516,407` rows, sorted by `(subset, flight_ordinal, time)`, `col_0` dropped)

> [!IMPORTANT]
> **Post-Audit Errata & Full-Cohort Verification (`EDA_AUDIT_REPORT.md` & `AIRBUS_CONSOLIDATION_REPORT.md`):**
> - **Bug #1 fixed (`321-DIFF` ram-door `ffill`):** Computing `pack1_ram_i_dr - pack2_ram_i_dr` and `.corr()` without causal `ffill` restricted evaluation to just **140 overlap rows / 3.26M**. With causal `ffill`, `pack1 ↔ pack2` correlation is **`0.8580` (N) vs `0.8034` (F)** and `sym_pack_ram_i` gives **`AUROC = 0.5812` (`d = +0.3632`)**.
> - **Bug #2 fixed (non-contiguous Cruise PSD):** The headline **`7.365×` `321-WEAV` `prv_eng1_r` Cruise HF jump** was a **phantom artifact** from non-Cruise valve transitions leaking into `seg_slice` (contiguous Cruise HF power is **`0.0`** in both classes). `321-DIFF` `pack1_ram_i_dr` HF ratio flips `3.675× → 0.905×` (`bmps1` `1.360×` holds).
> - **Validated core signal:** `321-DIFF` `sym_precool_press` passes at scale (`AUROC = 0.7924`, `d = +1.180`; **`0.7520` / `d = +0.945`** on contemporaneous `ordinal ≤ 4309`).
> - **Critical `321-WEAV` physical-trace contradiction (`100%` of 24 shards):** While within-subset `flight_id` (`N ∩ F`) overlap is **`0`**, **`34` exact full-trace physical flights (`68` rows) appear in BOTH `normal` and `fault_warning`** under different `sample_XXXXXX` IDs (`34/34` element-wise identical across all 19 columns!). Deduplicate/exclude before training & evaluation. `321-DIFF` has `0` duplicates and `0` `N ↔ F` overlaps.

---

## 1. Literature & Industry Best Practices for QAR Bleed-Air EDA

Based on commercial aviation FOQA/FDAP research and the Pneuma benchmark protocol:
1. **Staggered & Mixed-Rate Sampling Diagnostics:** QAR frames record parameters asynchronously across bus rates (e.g., 1 Hz core engine/bleed vs. 0.5 Hz staggered pack door sensors). Naive global interpolation smooths sharp valve transients, whereas ignoring stagger causes spurious missingness or lag-induced false alarms; discrete valve states require step/hold-last handling while continuous pressures/temperatures tolerate linear/phase-aware alignment.
2. **Flight-Phase Non-Stationarity Segmentation:** Engine bleed pressures (`bmps`), precooler temperatures (`precool_temp`), and valve schedules (`hpv`, `prv`) shift sharply across taxi, takeoff, climb, cruise, descent, and approach. Global statistics confound operational regime changes with anomalies; phase-conditioned baselines and transition-aligned windows (`_STANDARD_WINDOWS` or `predict_2_3`) isolate true hardware deviations.
3. **Physics-Informed Dual-Engine Symmetry Residuals:** Twin-engine narrowbodies (A320/A321) operate dual Bleed Monitoring Computers (BMCs) under matched ambient and thrust inputs. Computing Engine-1 minus Engine-2 residuals (`|E1 - E2|`) cancels shared flight-phase/altitude/ambient variance while exposing single-side sensing-line (`DIFF`) or valve/duct faults regardless of which engine fails.
4. **Spectral (Welch PSD) & Rolling Volatility Screening:** Actuator stiction, regulator hunting, and pneumatic limit-cycle oscillations manifest as elevated local rolling variance and high-frequency spectral energy (≥ 0.05 Hz) even when flight-mean values appear normal.
5. **Heavy-Tail & Extreme Value Diagnostics:** Industrial QAR telemetry exhibits strong skewness and excess kurtosis (leptokurtic tails), breaking naive $3\sigma$ Gaussian thresholds and hurting rank-based `first_crossing` `P@R10` precision when normal tail outliers dominate top anomaly scores.
6. **Leakage-Free Chronological Validation & Drift Monitoring:** Flight IDs in Pneuma (`sample_000001..`) follow chronological order. Tracking Population Stability Index (PSI), Kolmogorov–Smirnov (KS), and Cohen's $d$ between early and late normal cohorts detects covariate shift between training (first 70%) and blind test (last 20%) splits.
7. **Cross-Aircraft Domain Shift (A320 ↔ A321):** Although A320 and A321 share BMC architecture and ECAM logic, the stretched A321 carries higher MTOW, higher thrust ratings (CFM56/LEAP-1A/V2500/PW1100G), larger cabin air-conditioning mass-flow demand (`ECON FLOW`), larger ram-air cooling channels, and distinct BMC calibration thresholds.

---

## 2. Dataset Inventory, Schema & Sampling Diagnostics

### 2.1 Full-Shard Inventory (100% of Parquet Metadata)

| Metric | `321-DIFF` | `321-WEAV` |
| --- | --- | --- |
| **Fault Scenario** | Pressure-sensing line fault | Bleed-air duct leakage |
| **Total Flights** | **8,894** (7,797 normal / 1,097 fault) | **8,052** (6,700 normal / 1,352 fault) |
| **Fault Rate** | **12.33%** | **16.79%** |
| **Total Timesteps (Rows)** | **98,791,139** | **72,725,268** |
| **Parquet Disk Size (Zstd)** | **973.59 MB** (8 normal + 4 fault shards) | **951.51 MB** (8 normal + 4 fault shards) |
| **Row Groups vs Flights** | 1 row group = 1 flight (`8,894 == 8,894`) | 1 row group = 1 flight (`8,052 == 8,052`) |
| **Normal Ordinal Range** | `sample_000117` – `sample_008894` (med `4996`) | `sample_000003` – `sample_008052` (med `3752`) |
| **Fault Ordinal Range** | **`sample_000001` – `sample_004309`** (med `2727`) | `sample_000001` – `sample_007961` (med `4279`) |
| **Normal Flight Length (rows / min)** | med `10,308` / `170.65 min` (p01 `74.1`, p99 `320.1`) | med `8,664` / `146.95 min` (p01 `67.5`, p99 `260.0`) |
| **Fault Flight Length (rows / min)** | med `11,276` / `185.12 min` (p01 `74.4`, p99 `344.5`) | med `8,636` / `144.55 min` (p01 `70.6`, p99 `262.4`) |

> **Critical Cohort Finding (`321-DIFF`):** Every single `fault_warning` flight in `321-DIFF` has ordinal `<= 4309` (first half of the 1–8894 range), whereas `normal` flights span `117..8894`. Under Pneuma's per-class 70/10/20 chronological split (`QARFlightDataset._split_by_flag_per_class`), the held-out `TEST` fault flights come from `~3440..4309`, while `TEST` normal flights come from `~7000..8894`. Models must be checked against calendar drift so they do not exploit fleet-era covariates instead of physical fault signatures.

### 2.2 Schema, Units, `col_0`, and Staggered vs. Resampled Telemetry

Both subsets share the exact 21-column Arrow schema (`time: int64`, 17 `float32` signals including `col_0` and `flight_phase`, `flight_id: string`, `label: int8`). Sampling rate is strictly **1 Hz (`dt = 1.0 s`)** across 100% of sampled flights (`time` is in **nanoseconds**, `1e9 ns = 1 s`; note that `eda_summary_w3.json` overstated `duration_min` by $10^6\times$ by dividing nanoseconds by `60,000` instead of `60e9`).

Despite identical schemas, **`321-DIFF` and `321-WEAV` differ fundamentally in telemetry preprocessing and engine sub-fleet:**
- **`col_0` Artifact:** **100.0% NaN** in every flight of both subsets (TsFile export artifact; must be dropped).
- **Staggered 0.5 Hz Ram-Air Doors (`321-DIFF`) vs. Dense 1 Hz Resampled (`321-WEAV`):**
  - In `321-DIFF`, `pack1_ram_i_dr`, `pack1_ram_o_dr`, `pack2_ram_i_dr`, `pack2_ram_o_dr` are **50.0% null** with **`xor_stagger_frac = 99.98%`** (Pack 1 logs on odd seconds, Pack 2 on even seconds; `both_ram_valid_frac = 0.01%`) and **0.00%** fractional `flight_phase`.
  - In `321-WEAV`, ram-air doors are **99.96% simultaneously non-null** (`null_frac = 0.024%`, `xor_stagger_frac = 0.024%`), `flight_phase` contains **25 distinct fractional values** (`0.1875`, `6.1875`, `6.375`, `6.8125`, `10.5625`, etc.; `0.189%` of rows), and cruise `bmps1` Welch PSD power at `0.5 Hz` is **~100× lower** (`~1e-3` vs `~5e-1` in `321-DIFF`). This proves `321-WEAV` underwent upstream 1 Hz resampling/linear interpolation prior to TsFile archival.
- **Distinct Engine Sub-Fleet Baselines (`DIFF` vs `WEAV`):**
  - `321-DIFF` normal `n21` has median `100.88%` (mean `94.63%`, p99 `107.88%`), consistent with **CFM56-5B** N2 scaling, and takeoff/climb `bmps1` reaches `~96 psi`.
  - `321-WEAV` normal `n21` has median `85.75%` (mean `80.08%`, p99 `92.88%`), consistent with **IAE V2500 / geared-turbofan** N2 scaling, and `bmps1` climbs to `~140 psi` at `2->3` transition.
- **Constant Ram-Air Outlet Doors:** `pack1_ram_o_dr` is identically `0.0` in both subsets; `pack2_ram_o_dr` is identically `0.0` in `321-WEAV` and `0.0` everywhere in `321-DIFF` except a single rare spike (`max = 32.0`, kurtosis `204,928`) in normal flights.

![Flight Metadata, Phases & Eligibility](file:///c:/Sensor%20Anomalies/eda/a321/fig01_flight_meta_and_phases.png)
![Missingness & Staggered Sampling](file:///c:/Sensor%20Anomalies/eda/a321/fig02_missingness_and_sampling.png)

---

## 3. Flight-Phase Distributions & Why `321-WEAV` Uses `predict_2_3` + `best_precision`

### 3.1 Flight-Phase Occupancy (%)

| Phase | `321-DIFF` Normal % | `321-DIFF` Fault % | `321-WEAV` Normal % | `321-WEAV` Fault % |
| --- | --- | --- | --- | --- |
| 0–1 (Ground/Taxi) | 2.65 | 2.69 | 2.88 | 2.90 |
| 2 (Takeoff) | 6.04 | 5.64 | 7.08 | 7.64 |
| 3–4 (Init Climb) | 0.32 | 0.32 | 1.26 | 1.25 |
| 5 (Climb) | 11.69 | 10.73 | 14.07 | 14.15 |
| 6 (Cruise) | **53.02** | **56.48** | **43.25** | **43.00** |
| 7–8 (Descent) | 17.76 | 16.45 | 19.43 | 19.71 |
| 9–12 (Approach/Land) | 3.47 | 3.24 | 5.79 | 5.52 |
| 13 (Rollout/Taxi-in) | 5.04 | 4.44 | 6.05 | 5.77 |

### 3.2 Why `321-WEAV` Requires `predict_2_3` (`seq_len=80`) & `best_precision`

Inspecting [pneuma_tsfile.py](file:///c:/Sensor%20Anomalies/Pneuma/data_provider/pneuma_tsfile.py) and [run_current_anomaly.sh](file:///c:/Sensor%20Anomalies/Pneuma/scripts/reproduce/run_current_anomaly.sh) against our empirical flight checks reveals **three concrete reasons** for `321-WEAV`'s special rules:
1. **Severe Cohort Attrition under `_STANDARD_WINDOWS`:** `_STANDARD_WINDOWS` (9 transitions, `seq_len=1865`) accepts **95.0% normal / 99.5% fault** flights in `321-DIFF`, but **drops 27.25% of normal and 34.75% of fault_warning flights in `321-WEAV`** (only `72.75%` normal / `65.25%` fault eligible!). The primary failure modes in `321-WEAV` are `short_0->1` (missing 30 pre-transition steps at start of recording: 72N / 88F out of 400), `missing_8->9` (20N / 25F), and `missing_0->1` (17N / 26F). By contrast, **`predict_2_3` (`[-30, +50]` around `2 -> 3`, `seq_len=80`) achieves 100.0% eligibility** on both classes.
2. **Physical Signal Concentration at `2 -> 3`:** At the takeoff-to-initial-climb transition (`[-30, +50]`), `321-WEAV` shows immediate separation in `precool_temp1` (Cohen's $d = -0.2647$), `pack1_ram_i_dr` ($d = -0.1861$), `precool_temp2` ($d = -0.1565$), `pack2_ram_i_dr` ($d = -0.1548$), and `prv_eng1_r` ($d = -0.1415$).
3. **Heavy Normal Tails + Strong Chronological Drift Explain `best_precision`:** `321-WEAV` normal flights exhibit extreme leptokurtic tails (`precool_temp1` excess kurtosis `12.04`, `skew = -2.75`; `pack1_ram_i_dr` kurtosis `10.16`, `skew = 3.03`; `n21` kurtosis `11.07`) alongside strong chronological drift (`precool_temp1` `PSI = 0.394`, `pack1_ram_i_dr` $d = +0.190$). Normal tail outliers and late-era drift pollute the very top of unsupervised anomaly score rankings, hurting strict `first_crossing` `P@R10` and motivating the upstream benchmark's switch to `best_precision` (max precision at recall $\ge 10\%$).

---

## 4. Per-Sensor Statistics & Fault Effect Sizes (`normal` vs. `fault_warning`)

*(Computed on 400 normal + 400 fault flights per subset for flight-level stats; 140 normal + 140 fault flights [~1.3–1.65M rows/class] for pooled timestep quantiles, moments, and KS tests.)*

### 4.1 `321-DIFF` (Pressure-Sensing Line Fault) — Top Discriminating Sensors

| Sensor | KS (ts) | $d_{\text{ts}}$ | $d_{\text{flight mean}}$ | $d_{\text{flight std}}$ | Normal Mean ± Std (Med) | Fault Mean ± Std (Med) | Normal Skew / Kurt | Fault Skew / Kurt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`precool_press2`** | **0.1456** | -0.1877 | **-0.6955** | +0.0851 | 36.72 ± 6.24 (38.0) | 35.54 ± 6.32 (36.5) | -3.40 / 20.59 | -2.50 / 11.46 |
| **`precool_press1`** | **0.0987** | **-0.2103** | **-0.6307** | **+0.3799** | 37.04 ± 4.34 (37.5) | 36.06 ± 4.96 (36.5) | -0.83 / 20.99 | -1.21 / 6.18 |
| `pack2_ram_i_dr` | 0.0828 | +0.0477 | +0.1783 | +0.0446 | 18.47 ± 20.71 (13.0) | 19.48 ± 21.66 (13.0) | +3.17 / 8.93 | +2.94 / 7.49 |
| `precool_temp2` | 0.0492 | +0.0272 | +0.0178 | -0.2232 | 176.13 ± 21.49 (186.5) | 176.71 ± 21.07 (187.5) | -0.78 / -0.69 | -0.91 / -0.18 |
| `bmps2` | 0.0472 | -0.0729 | -0.2137 | -0.2346 | 43.90 ± 15.53 (39.0) | 42.80 ± 14.84 (38.5) | +0.93 / 2.12 | +1.09 / 2.84 |
| `pack1_ram_i_dr` | 0.0403 | +0.0491 | +0.1943 | +0.0870 | 17.84 ± 19.86 (13.0) | 18.85 ± 21.16 (13.0) | +3.40 / 10.36 | +3.08 / 8.29 |
| `bmps1` | 0.0357 | -0.0729 | **-0.3028** | -0.1574 | 43.94 ± 14.60 (39.0) | 42.88 ± 14.33 (38.5) | +1.45 / 2.71 | +1.53 / 3.30 |
| `hpv_eng1_r` | 0.0277 | -0.0614 | -0.0995 | -0.2798 | 0.29 ± 0.45 (0.0) | 0.26 ± 0.44 (0.0) | +0.93 / -1.14 | +1.08 / -0.84 |

- **Phase-conditioned peaks (`321-DIFF`):** Cruise (phase 6) isolates `precool_press2` ($d = -0.4932$) and `precool_press1` ($d = -0.3506$); Takeoff (phase 2) shows `pack1_ram_i_dr` ($d = +0.3908$) and `precool_press2` ($d = -0.3723$); Climb (phase 5) highlights `precool_temp1/2` ($d = -0.256/-0.240$).

### 4.2 `321-WEAV` (Bleed-Air Duct Leakage) — Top Discriminating Sensors

| Sensor | KS (ts) | $d_{\text{ts}}$ | $d_{\text{flight mean}}$ | $d_{\text{flight std}}$ | Normal Mean ± Std (Med) | Fault Mean ± Std (Med) | Normal Skew / Kurt | Fault Skew / Kurt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`pack1_ram_i_dr`** | **0.1623** | **-0.2061** | **-0.4240** | **-0.2815** | 10.29 ± 17.05 (4.59) | 7.15 ± 13.12 (3.72) | +3.03 / 10.16 | +3.71 / 15.71 |
| **`pack2_ram_i_dr`** | **0.1497** | **-0.2119** | **-0.3675** | -0.1944 | 10.70 ± 17.87 (4.43) | 7.34 ± 13.50 (3.59) | +2.86 / 8.65 | +3.58 / 14.51 |
| **`precool_temp2`** | **0.1166** | +0.0463 | +0.1006 | +0.2487 | 187.73 ± 15.34 (191.59) | 188.50 ± 17.57 (194.5) | -2.79 / 9.58 | -2.61 / 8.01 |
| `precool_press1` | 0.0710 | -0.0541 | **-0.2618** | -0.0258 | 38.22 ± 8.56 (41.50) | 37.75 ± 8.50 (41.00) | -0.93 / -0.37 | -0.92 / -0.22 |
| `precool_temp1` | 0.0600 | -0.1200 | **-0.2447** | +0.2526 | 189.55 ± 17.39 (193.0) | 187.26 ± 20.65 (192.5) | -2.75 / 12.04 | -3.03 / 10.42 |
| `n22` | 0.0479 | -0.0088 | -0.0611 | -0.1098 | 79.26 ± 16.82 (85.77) | 79.11 ± 16.12 (85.62) | -2.89 / 9.71 | -2.87 / 9.98 |
| `n21` | 0.0429 | -0.0256 | -0.1112 | -0.0084 | 80.08 ± 14.40 (85.75) | 79.71 ± 14.45 (85.62) | -2.84 / 11.07 | -2.81 / 10.85 |
| `bmps1` | 0.0326 | +0.0196 | +0.0003 | +0.1414 | 48.60 ± 20.92 (49.28) | 49.01 ± 21.34 (49.50) | +1.30 / 3.07 | +1.29 / 3.02 |

- **Phase-conditioned peaks (`321-WEAV`):** Cruise (phase 6) shows **`precool_temp2`** ($d = +0.4819$) and `pack1/2_ram_i_dr` ($d = -0.256/-0.275$); Climb (phase 5) and Descent (phase 8) show `pack1/2_ram_i_dr` dropping sharply ($d = -0.293\text{ to }-0.343$).

![Per-Sensor Effect Sizes](file:///c:/Sensor%20Anomalies/eda/a321/fig03_sensor_distributions_effect_sizes.png)

---

## 5. Cross-Sensor Correlation Shifts & Dual-Engine Symmetry Residuals

### 5.1 Engine-1 vs. Engine-2 Symmetry Residuals (`|E1 - E2|`)

Because a fault can occur on either Engine 1 or Engine 2, signed residuals (`E1 - E2`) average out near zero, whereas **absolute asymmetry (`|E1 - E2|`)** directly isolates single-side pneumatic faults:
- **`321-DIFF` — Smoking-Gun Asymmetry:**
  - **`|precool_press1 - precool_press2|`:** Timestep **$\text{KS} = 0.4347$**, $d_{\text{ts}} = +0.2922$, and **flight-level mean achieves Cohen's $d = +1.0196$** (normal abs mean `1.291 psi` $\rightarrow$ fault `2.562 psi`, nearly $2\times$!).
  - **`|bmps1 - bmps2|`:** Timestep $\text{KS} = 0.1406$, flight-level $d = +0.2725$ (`1.956` $\rightarrow$ `2.604 psi`).
  - **`|n21 - n22|`:** Timestep $\text{KS} = 0.1463$.
- **`321-WEAV` — Localized Thermal Burst Asymmetry:**
  - Flight-mean `|E1 - E2|` is weaker or slightly negative (`precool_temp` $d = -0.1867$, `bmps` $d = -0.1548$), **but extreme-tail `p99(|precool_temp1 - precool_temp2|)` jumps from `49.09°C` (normal) to `86.50°C` (fault)**, confirming transient duct-leakage thermal spikes rather than continuous flight-wide pressure offset.

### 5.2 Top Cross-Sensor Correlation Coupling Shifts (`Fault - Normal`)

- **`321-DIFF`:**
  - `precool_press2 vs prv_eng2_r`: `0.6081 -> 0.5024` (**$\Delta = -0.1056$**)
  - `hpv_eng2_r vs pack1_ram_i_dr`: `0.2215 -> 0.3163` ($\Delta = +0.0948$)
  - `n22 vs precool_press2`: `0.7295 -> 0.6366` ($\Delta = -0.0929$)
  - `precool_temp1 vs prv_eng1_r`: `0.2745 -> 0.3600` ($\Delta = +0.0855$)
  - `precool_press1 vs precool_temp1`: `-0.2661 -> -0.1815` ($\Delta = +0.0846$)
- **`321-WEAV`:**
  - **`pack1_ram_i_dr vs pack2_ram_i_dr`:** `0.5179 -> 0.3063` (**$\Delta = -0.2117$**) — strongest structural decoupling in `321-WEAV`!
  - `n21 vs prv_eng1_r`: `0.6930 -> 0.5783` ($\Delta = -0.1148$)
  - `precool_temp1 vs prv_eng1_r`: `0.4744 -> 0.5766` ($\Delta = +0.1021$)
  - `prv_eng1_r vs prv_eng2_r`: `0.7154 -> 0.6481` ($\Delta = -0.0673$)

![Symmetry Residuals and Correlation Shifts](file:///c:/Sensor%20Anomalies/eda/a321/fig04_symmetry_residuals_and_correlations.png)

---

## 6. Chronological Drift & Cross-Aircraft Domain Shift (`A320 ↔ A321`)

### 6.1 Within-Subset Chronological Drift (Normal Early Q1 vs. Late Q4)

- **`321-DIFF` (Q1 $\le 2276$ vs Q4 $\ge 6944$):** Moderate drift in `precool_press1` ($d = +0.1174$, $\text{PSI} = 0.0945$, `36.75 -> 37.27`), `precool_press2` ($d = +0.1064$, $\text{PSI} = 0.1003$, `36.36 -> 37.03`), and `precool_temp2` ($d = -0.0893$, $\text{PSI} = 0.0841$).
- **`321-WEAV` (Q1 $\le 1777$ vs Q4 $\ge 5977$):** **Substantial drift** in **`precool_temp1` ($\text{PSI} = 0.3937$, $\text{KS} = 0.1524$)**, **`pack1_ram_i_dr`** ($d = +0.1904$, $\text{KS} = 0.1747$, `6.78 -> 9.55`), **`pack2_ram_i_dr`** ($d = +0.1797$, $\text{KS} = 0.1585$, `6.88 -> 9.52`), `precool_temp2` ($d = +0.1663$, $\text{PSI} = 0.1067$), and `precool_press1` ($d = +0.1178$, $\text{PSI} = 0.1524$). Crucially, normal `pack_ram_i_dr` drifts **upward** over time while `321-WEAV` faults shift **downward**.

### 6.2 Cross-Aircraft Domain Shift (`A320` vs `A321` Normal Flights)

| Pair | Top Shifted Sensors (Normal A321 vs. Normal A320) |
| --- | --- |
| **`320-DIFF` (6,186N) vs `321-DIFF` (7,797N)** | `pack1_ram_i_dr` ($\text{KS}=0.348, \text{PSI}=0.828$), `pack2_ram_i_dr` ($\text{KS}=0.308, \text{PSI}=0.642$), `precool_press1` ($\text{KS}=0.215, d=+0.287, \text{PSI}=0.287$, `35.72 -> 37.04`), `precool_press2` ($\text{KS}=0.212, \text{PSI}=0.308$), `bmps2/1` ($\text{KS}\approx 0.21, \text{PSI}\approx 0.30$), `n22/21` ($\text{KS}\approx 0.19, \text{PSI}\approx 0.25$) |
| **`320-WEAV` (6,300N) vs `321-WEAV` (6,700N)** | `pack1_ram_i_dr` ($\text{KS}=0.358, d=+0.227$, `6.43 -> 10.29`), `pack2_ram_i_dr` ($\text{KS}=0.355, d=+0.261$, `6.17 -> 10.70`), `bmps2/1` ($\text{KS}\approx 0.20, \text{PSI}\approx 0.27$, `45.0 -> 48.6`), `n22/21` ($\text{KS}\approx 0.18, \text{PSI}\approx 0.19$), `precool_temp1` ($\text{KS}=0.148, d=+0.170$) |

**Implication for A320↔A321 Transfer:** Direct zero-shot transfer of raw-scale models will fail primarily on `pack*_ram_i_dr`, `precool_press*`, `bmps*`, and `n2*` because A321 requires higher pack cooling airflow and bleed extraction; however, **within-flight `z`-normalization**, **phase-conditioned baselines**, and **E1–E2 symmetry residuals** are largely invariant to aircraft sizing!

![Chronological Drift & A320 vs A321 Domain Shift](file:///c:/Sensor%20Anomalies/eda/a321/fig05_chronological_drift_and_domain_shift.png)

---

## 7. Spectral & Rolling Volatility Diagnostics

- **30-Second Rolling Volatility (`std_30s`):**
  - `321-DIFF`: Fault flights show higher local volatility in `precool_temp2` (`ratio = 1.062`, $d = +0.2175$) and `pack2_ram_i_dr` (`ratio = 1.092`, $d = +0.1852$), and slightly damped `bmps2` ($d = -0.1945$).
  - `321-WEAV`: Fault flights show amplified local volatility in **`prv_eng1_r`** (`ratio = 1.190`, $d = +0.1718$), `pack2_ram_i_dr` (`ratio = 1.063`, $d = +0.1445$), and `precool_press1/2` ($d = +0.141/+0.139$).
- **Cruise Welch PSD ($\ge 0.05\text{ Hz}$ High-Frequency Power):**
  - `321-DIFF`: `pack1_ram_i_dr` HF power increases **$3.675\times$** in fault flights (`hf_share 0.0141 -> 0.0182`).
  - `321-WEAV`: `prv_eng1_r` HF power jumps **$7.365\times$** (`hf_share 0.0411 -> 0.6565`), reflecting intermittent PRV closure/oscillation during duct-leakage warnings, while `precool_temp1` HF power drops (`0.345×`) due to smoothed/damped thermal response.

![Spectral PSD, Rolling Volatility & predict_2_3 Anchor](file:///c:/Sensor%20Anomalies/eda/a321/fig06_spectral_rolling_var_and_weav_anchor.png)

---

## 8. Actionable Modeling Recommendations (Beating `P@R10` & Enabling A320↔A321 Transfer)

1. **Drop `col_0` & Constant Channels, Handle Staggered 0.5 Hz Properly:**
   - Drop `col_0` (100% NaN) and drop or exclude `pack1_ram_o_dr` / `pack2_ram_o_dr` (zero variance; single `32.0` spike in `321-DIFF` normal risks catastrophic false-positive explosion under standard scaling).
   - For `321-DIFF`, **forward-fill (or phase-shifted 2s sync)** `pack1_ram_i_dr` & `pack2_ram_i_dr` rather than zero-filling NaNs (`Pneuma`'s `na_value=0` turns every other second into a `0.0` square-wave artifact!).
   - Also normalize `flight_phase` with `np.floor(phase + 0.5)` so `321-WEAV`'s `0.1875`/`6.375` interpolated phases map cleanly to discrete phases `0..13`.
2. **Engineer Physics-Informed Dual-Engine Symmetry & Coupling Features:**
   - Add **`|precool_press1 - precool_press2|`**, **`|bmps1 - bmps2|`**, **`|precool_temp1 - precool_temp2|`**, and **`|pack1_ram_i_dr - pack2_ram_i_dr|`** (plus rolling 30s std and `p99` of these residuals!). On `321-DIFF` alone, flight-mean `|precool_press1 - precool_press2|` gives **$d = 1.02, \text{KS} = 0.435$**—already a powerhouse feature before any deep sequence model runs.
   - Add cross-sensor rolling correlation / residual features (`precool_press - f(n2, prv)`, `pack1_ram_i_dr - pack2_ram_i_dr` rolling correlation) to capture `321-WEAV`'s `-0.212` pack-door decoupling and `-0.115` N2–PRV decoupling.
3. **Use `predict_2_3` + Multi-Phase / Full-Flight Scoring (Never `_STANDARD_WINDOWS` on `321-WEAV`):**
   - `_STANDARD_WINDOWS` drops 34.75% of `321-WEAV` fault flights. Use `predict_2_3` (`seq_len=80`) or phase-indexed sliding windows across Takeoff (`2->3`), Climb (`5`), and Cruise (`6`, where `precool_temp2` hits $d = +0.482$ in `321-WEAV` and `precool_press2` hits $d = -0.493$ in `321-DIFF`) so Cruise thermal/pressure anomalies are never missed!
4. **Suppress Tail False Positives to Win `first_crossing` `P@R10`:**
   - Because `P@R10` (`first_crossing`) is hypersensitive to a few extreme normal-tail false positives (kurtosis `10–21`), replace raw MSE flight max-pooling with **quantile/trimmed top-$k$ pooling** (e.g., mean of top 5–10% window scores or Huber/quantile loss) and **chronological rolling/recent-normal calibration** (last 10–20% of validation normal flights) to counter `321-WEAV`'s `PSI = 0.39` chronological drift.
   - **Audit `321-DIFF` Epoch Confounding:** Verify any `321-DIFF` model on contemporaneous normal vs. fault cohorts (`ordinal <= 4309`) in addition to the full chronological test split so the detector learns sensing-line asymmetry rather than calendar drift.
5. **Cross-Aircraft A320 ↔ A321 Transfer Architecture:**
   - **Do NOT transfer raw `320` $\rightarrow$ `321` thresholds directly** (`pack_ram_i_dr` $\text{KS}=0.35$, `bmps` $\text{KS}=0.21$, `precool_press` $\text{KS}=0.21$).
   - **Do transfer** across A320 (`320-DIFF`, `320-WEAV`) and A321 (`321-DIFF`, `321-WEAV`) using: (a) **symmetry residuals (`|E1 - E2|`) and within-flight phase-conditioned z-scores**, (b) **same-engine-family pairing** (`320-DIFF` $\leftrightarrow$ `321-DIFF` [CFM56-like N2 ~93–95%], `320-WEAV` $\leftrightarrow$ `321-WEAV` [V2500/GTF-like N2 ~79–80%]), and (c) **lightweight target-aircraft normal calibration** (recomputing phase-conditioned scalers on A321 normal validation flights only).
