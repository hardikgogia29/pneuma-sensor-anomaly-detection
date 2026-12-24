# Boeing 777 (`777-PRSOV`) Exploratory Data Analysis Report

**Project:** Pneuma Commercial Aviation Sensor Anomaly Detection  
**Subset:** `777-PRSOV` (Boeing 777 Pressure-Regulating and Shutoff Valve Fault)  
**Reproducible Script:** [run_eda_b777.py](file:///c:/Sensor%20Anomalies/eda/run_eda_b777.py)  
**Machine-Readable Summary:** [eda_b777.json](file:///c:/Sensor%20Anomalies/eda/b777/eda_b777.json)  
**Data Location:** `c:\Sensor Anomalies\data\parquet\777-PRSOV\` (12 Zstd Parquet shards)  
**Consolidated Sorted Parquet:** `data/consolidated/boeing_777_sorted.parquet` (`1.419 GiB`, `6,400` flights, `183,164,597` rows, sorted by `(flight_ordinal, time)`, `col_0` dropped)

> [!IMPORTANT]
> **Post-Audit Errata & Full-Cohort Verification (`EDA_AUDIT_REPORT.md` & `BOEING_CONSOLIDATION_REPORT.md`):**
> - **Balanced-50% `P@R10` correction:** Metrics computed on a 50%-positive balanced sample overstate precision at `777-PRSOV`'s **natural `12.50%` prevalence**—for example, `cruise_sym_e6004` `P@R10` drops from `0.6897 →` **`0.1515`** (near the `0.125` random floor), whereas **`mean_dp_r` holds strong at `0.5882`**.
> - **Validated core signals (`N=6,400` scan):** `4095.0` 12-bit sentinel confirmed exact (`28/5,600 N` = `0.50%`, `10/800 F` = `1.25%`); Climb (`+0.370`) vs Cruise (`-0.536`) `dp_r` polarity flip confirmed; Cruise `n21 ↔ e60041500l` jump (`0.357 → 0.508`) confirmed.
> - **Minor timestamp edge case:** `200/200` audited `777-PRSOV` flights end with a single **`0.9375 s`** step at the final transition (`[n_rows-2 → n_rows-1]`), and `1` RG has a repeated timestamp (`0` backward jumps).
> - **Exact `flight_id` & physical-trace overlap audit:** **`0`** `flight_id` overlap (`N ∩ F`), **`0`** duplicate `flight_id`s, **`0`** `N ∩ F` physical-trace overlap, and **`13` exact duplicate pairs inside `normal`** (`6,387` unique physical traces across `6,400` flights).

---

## 1. Domain Context: Boeing 777 PRSOV Architecture & QAR Diagnostics

In the Boeing 777 engine bleed-air architecture, two **Air Supply and Cabin Pressure Controllers (ASCPCs)** interface with **AIMS** to regulate high-pressure, high-temperature compressor air (raw IP/HP bleed exceeding 200–300 psi and up to ~538 °C) before supplying air-conditioning packs, wing anti-ice, and engine starters:

1. **PRSOV (Pressure-Regulating and Shutoff Valve):** Dual-function primary gatekeeper combining pneumatic/torque-motor downstream pressure regulation (nominal target ~40–50 psig, biased higher up to ~46–49 psig under low-flow or cross-bleed demand) with active shutoff capability.
2. **HPSOV (High-Pressure Shutoff Valve):** Opens during low engine thrust (idle, taxi, descent) to tap HP compressor bleed and closes automatically via EEC pressure clamp logic once IP pressure suffices at high thrust (climb/cruise).
3. **FAMV & Precooler + OHDS:** The Fan Air Modulating Valve (RVDT feedback) modulates bypass cooling air across the precooler (nominal target ~193–204 °C; thermal limiting >232 °C; automatic PRSOV closure >254 °C or when dual-loop Overheat Detection System [OHDS] AND-logic detects a strut/wing/body duct leak).
4. **Key PRSOV Failure Modes & Signatures:**
   - **Fail-Open / Sluggish Regulation:** Valve fails to throttle upstream compressor surges during takeoff/climb or drifts in cruise, causing downstream pressure to track engine N2 speed rather than holding a flat regulated setpoint (`L/R ENG BLEED`).
   - **Stuck Closed / Latched Closed:** Loss of bleed source (`L/R ENG BLEED OFF`), collapsing pressure drop across one side and breaking Engine-1 vs. Engine-2 symmetry.
   - **Internal Leakage / Valve Stiction:** Slow actuation lag during thrust transients (phases 2→3, 5→6, 7→8) or limit-cycle oscillations visible in high-frequency Welch PSD and local volatility.

### Empirical Mapping of `777-PRSOV` Channels

Cross-referencing Pneuma's `_B777` channel list ([pneuma_tsfile.py](file:///c:/Sensor%20Anomalies/Pneuma/data_provider/pneuma_tsfile.py#L32-L33)) against phase-by-phase physical telemetry confirms exact sensor semantics:

| Channel | Physical Meaning | Observed Empirical Behavior (Normal Flights) |
| --- | --- | --- |
| `n21`, `n22` | Engine 1 & 2 high-pressure rotor speed (`% N2`) | `0%` pre-start (Ph 0), `~70–94%` takeoff (Ph 2), `~106–113%` climb (Ph 3–5), `~101.9%` cruise (Ph 6) |
| `e60031500l`, `e60031500r` | **Upstream / Pre-PRSOV bleed manifold pressure (psi)** (L/R) | Tracks thrust: `~117 psi` at initial climb (Ph 3), `~77 psi` climb (Ph 5), `~41–46 psi` cruise (Ph 6) |
| `e60041500l`, `e60041500r` | **Regulated Downstream PRSOV duct pressure (psi)** (L/R) | Clamped at `~48–50 psi` during Ph 3–5 despite >100 psi upstream; `~42–44 psi` in cruise (Ph 6) |
| `e60091515l`, `e60091515r` | **Discrete High-Stage / Valve State (`0.0` or `1.0`)** (L/R) | Active (`0.78–0.99`) in low-thrust taxi/takeoff (Ph 1–2) & descent/rollout (Ph 8–13: `0.62–0.87`); **`~0.001` in climb/cruise (Ph 3–6)** |
| `dp_l`, `dp_r` *(engineered)* | **PRSOV Pressure Drop** (`e60031500 - e60041500`) | `~+67 psi` in Ph 3–4 (active throttling), `~+2.2–2.4 psi` median in Cruise (Ph 6) |

---

## 2. Full-Shard Metadata Inventory & Cohort Confounder Audit

Scanning 100% of Parquet footers and `flight_id` columns across all 12 shards (`normal_shard_00..07.parquet`, `fault_warning_shard_00..03.parquet`) yields exact cohort totals:

| Metric | Value | Notes |
| --- | --- | --- |
| **Total Flights** | **6,400** (`5,600` normal / `800` fault_warning) | **12.50%** fault rate |
| **Total Timesteps (Rows)** | **183,164,597** (`155,114,205` N / `28,050,392` F) | Long-haul widebody telemetry |
| **Parquet Disk Size (Zstd)** | **1,522.44 MB** (`1.4179 GiB`) | 8 normal shards + 4 fault shards |
| **Schema & Integrity** | 13 columns (`time: int64`, 9 `float32`, `col_0: float32`, `flight_id: string`, `label: int8`) | **1 schema variant**, **0 duplicate columns** |
| **Row Group Mapping** | **1 row group = 1 flight** (`True` across all 6,400 RGs) | **0** `flight_id` overlap, **0** duplicate ordinals |
| **Normal Ordinal Range** | `sample_000005` – `sample_006383` (median `3,400.5`) | Shards are interleaved across ordinals! |
| **Fault Ordinal Range** | `sample_000001` – `sample_006400` (median `2,399.5`) | Non-uniform clustering across deciles (see below) |
| **Full-Cohort Normal Length** | med `25,832` rows / `430.5 min` (`p01=5,988`, `p99=59,148`, `max=65,601`) | Bimodal: short-haul ~2–3h + long-haul ~10–15h |
| **Full-Cohort Fault Length** | med `38,968` rows / `649.5 min` (`p01=6,400`, `p99=59,705`, `max=61,368`) | **Confounder: `d = +0.4379`, `KS = 0.2416`, `AUROC = 0.6200`** |

### Two Critical Cohort Findings (Full 6,400-Flight Audit)

1. **Flight-Duration Confounder (`AUROC = 0.6200` on raw row count):** Fault-warning flights are heavily skewed toward long-haul operations (`median 649.5 min` vs `430.5 min` normal; `mean 35,063` vs `27,699` rows). Because long-haul flights spend a higher proportion of time in steady Cruise (phase 6), **any whole-flight variance or asymmetry metric is artificially deflated on fault flights unless stratified by flight phase!**
2. **Non-Uniform Chronological Fault Clustering & Sharding:**
   - **Shards are NOT chronologically partitioned:** Every `normal_shard_00..07` spans ordinals `~5..6383` and every `fault_warning_shard_00..03` spans `~1..6400`. Chronological backtesting MUST sort by `sample_XXXXXX` ordinal rather than file order.
   - **Decile Fault Density Spikes & Zero-Fault Gap:** Across chronological ordinal deciles (`D1..D10`, 640 flights each):
     - `D1 (1..640)`: `15.62%` | `D2`: `10.00%` | `D3`: `16.88%` | **`D4 (1921..2560)`: `29.53%`** | `D5`: `19.38%`
     - `D6 (3201..3840)`: `2.34%` | `D7`: `4.22%` | `D8`: `11.41%` | **`D9 (5121..5760)`: `0.00%` (0 faults!)** | **`D10 (5761..6400)`: `15.62%`**
   - Under Pneuma's per-class 70/10/20 split, the last 20% of normal flights (`1,120` flights) falls largely in `D9–D10` (`~5121..6383`), whereas the last 20% of fault flights (`160` flights) spans `~4800..6400` (`D8` tail + `D10`), skipping the `D9` gap.

![Full-Shard Cohort Inventory, Durations & Ordinal Confounder](file:///c:/Sensor%20Anomalies/eda/b777/fig01_inventory_durations_ordinals.png)

---

## 3. Sampling, Data Quality, `4095` Sentinel Artifact & Window Retention

*(Balanced stratified sample: `200 normal + 200 fault_warning` flights for streaming per-flight analysis; `80 + 80` flights [`2,156,368` normal / `2,543,908` fault rows] for pooled timestep matrices.)*

### 3.1 Telemetry Quality & Data Artifacts

- **Sampling Rate (`Δt`):** Strictly **1.0 Hz** (`dt_median_s = 1.0 s`, `std = 0.0` across all 400 sampled flights; `time` is stored in nanoseconds, `1e9 ns = 1 s`; `dt_non1s_frac = 6.1e-5` N / `4.5e-5` F). *(Note: `eda_summary_w3.json` overstated `duration_min` by $10^6\times$ by treating ns as ms/µs.)*
- **`col_0` Artifact:** **100.0% NaN** in every flight of both classes (TsFile export artifact; must be dropped).
- **Sensor Missingness & Infs:** **0.000% NaN** and **0 Inf** across `flight_phase` and all 8 sensor channels (`n21`, `n22`, `e60031500l/r`, `e60041500l/r`, `e60091515l/r`). Unlike `321-WEAV`, **`777-PRSOV` has 0.000% fractional `flight_phase`** and **no staggered 0.5 Hz channels**.
- **Isolated Zero-Spikes:** `n21` and `n22` have virtually zero isolated zero-spikes (`0` in 200 normal flights; `1` total in 200 fault flights = `0.0015 / 10k` rows). Continuous pressure channels show tiny zero-spike rates (`0.011–0.075 / 10k` rows), while binary `e60091515l/r` shows brief 1-tick toggles (`0.29–0.74 / 10k` rows).
- **CRITICAL ARTIFACT — `4095.0` (12-bit Saturation Sentinel):** A full-cohort scan across all 6,400 flights (`183.2M` rows) reveals isolated `4095.0` (`2^12 - 1`) telemetry saturation/invalid sentinel spikes:
  - **Normal:** `708` rows `> 500` (`707` at `4095.0`, `1` at `883.0`) across **`28 / 5,600` flights (`0.50%`)**, mostly on `e60031500r` (`466`), `e60031500l` (`206`), `e60041500r` (`35`), `e60041500l` (`1`).
  - **Fault Warning:** `303` rows `> 500` (all `4095.0` on `e60031500l`) across **`10 / 800` flights (`1.25%` — 2.5× higher prevalence)**.
  - In our pooled sample, this single `4095.0` artifact inflates `e60031500l` fault excess kurtosis to **`27,450.0`** and `dp_l` fault excess kurtosis to **`51,905.4`**! **Unclipped MSE/z-score losses will explode on these flights unless values `> 250 psi` are winsorized/imputed while exposing a separate `is_sentinel_4095` flag.**

### 3.2 Flight-Phase Occupancy & Pneuma Window Attrition

| Phase | Regime | Normal % | Fault % | Δ (Fault − Normal) |
| --- | --- | --- | --- | --- |
| `0–1` | Ground / Engine Start | 1.135 | 0.901 | -0.234 |
| `2` | Takeoff | 2.895 | 2.322 | -0.573 |
| `3–4` | Initial Climb | 0.442 | 0.360 | -0.082 |
| `5` | Climb | 4.283 | 3.048 | -1.236 |
| **`6`** | **Cruise** | **79.463** | **84.344** | **+4.881** |
| `7–8` | Descent | 6.916 | 5.321 | -1.595 |
| `9–12` | Approach / Landing | 2.515 | 1.869 | -0.645 |
| `13` | Rollout / Taxi-in | 2.337 | 1.814 | -0.523 |
| `15` | Rare Auxiliary State | 0.014 | 0.022 | +0.008 |

- **`_STANDARD_WINDOWS` Retention (`len = 2,235`, 9 phase transitions):** Unlike `321-WEAV` (which lost ~27–35% of flights), `777-PRSOV` retains **97.5% normal (195/200)** and **95.5% fault (191/200)**. Attrition comes almost exclusively from `short_12->13` (4N, 6F lacking 200 post-touchdown samples), `missing_8->9` (1N, 1F), and `missing_5->6` (2F).
- **`FORECAST_ANCHORS` (`len = 80`):** `predict_2_3` (**100.0% N / 100.0% F**), `predict_4_5` (**100.0% / 100.0%**), `predict_5_6` (**100.0% / 99.0%**), `predict_8_9` (**99.5% / 99.5%**).

![Flight Phases, Pneuma Window Attrition & Zero-Spikes](file:///c:/Sensor%20Anomalies/eda/b777/fig02_phase_occupancy_and_windows.png)

---

## 4. Per-Sensor Distributions, Phase Stratification & Effect Sizes

### 4.1 Pooled Timestep Summary & Flight-Level Separability

| Channel | Normal Mean ± Std (Med) | Fault Mean ± Std (Med) | Normal Skew / Kurt | Fault Skew / Kurt | Timestep KS / $d_{\text{ts}}$ | Flight Mean $d$ / AUROC | Flight Cruise Mean $d$ / AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `n21` | 98.60 ± 13.09 (101.72) | 99.10 ± 11.12 (101.44) | -4.66 / 28.41 | -4.89 / 34.13 | 0.0660 / +0.041 | +0.422 / 0.596 | -0.252 / 0.562 |
| `n22` | 98.89 ± 11.75 (101.75) | 99.22 ± 9.95 (101.34) | -4.40 / 28.08 | -4.29 / 29.30 | 0.0847 / +0.030 | +0.315 / 0.580 | -0.321 / 0.582 |
| `e60031500l` | 45.82 ± 12.32 (45.0) | 46.34 ± 14.34* (46.0) | +2.22 / 12.71 | +98.69 / 27,450* | 0.0682 / +0.039 | +0.210 / 0.560 | +0.289 / 0.579 |
| `e60031500r` | 45.90 ± 12.08 (45.0) | 46.67 ± 11.46 (46.0) | +2.45 / 13.23 | +3.02 / 17.31 | 0.0781 / +0.066 | +0.251 / 0.579 | +0.371 / 0.600 |
| `e60041500l` | 42.16 ± 6.70 (43.0) | 43.04 ± 6.01 (44.0) | -0.51 / 0.56 | -0.63 / 0.81 | 0.0844 / +0.139 | +0.413 / 0.618 | **+0.429 / 0.616** |
| **`e60041500r`** | 42.38 ± 6.63 (43.0) | 43.53 ± 5.94 (44.0) | -0.53 / 0.54 | -0.81 / 1.61 | **0.0945 / +0.184** | **+0.442 / 0.626** | **+0.477 / 0.630** |
| `e60091515l` | 0.108 ± 0.310 (0.0) | 0.088 ± 0.284 (0.0) | +2.53 / 4.40 | +2.90 / 6.42 | 0.0201 / -0.066 | -0.409 / 0.628 | +0.067 / 0.550 |
| `e60091515r` | 0.112 ± 0.315 (0.0) | 0.092 ± 0.288 (0.0) | +2.46 / 4.05 | +2.83 / 6.02 | 0.0210 / -0.068 | -0.439 / 0.628 | +0.067 / 0.553 |
| **`dp_l`** | 3.66 ± 8.73 (2.0) | 3.31 ± 12.36* (2.0) | +4.59 / 34.52 | +158.7 / 51,905* | **0.1881 / -0.033** | **-0.466 / 0.638** | **-0.407 / 0.604** |
| **`dp_r`** | 3.53 ± 8.53 (2.0) | 3.15 ± 8.74 (2.0) | +4.93 / 35.31 | +5.39 / 38.23 | **0.1397 / -0.044** | **-0.506 / 0.660** | **-0.500 / 0.642** |

*\*Affected by `4095.0` sentinel spikes in `e60031500l`.*

### 4.2 Phase-Stratified Signal Localization & Duration-Confounder Sign Flip

Unstratified timestep effect sizes look weak (`|d| <= 0.18`), because **PRSOV fault polarity reverses across flight phases**:
- **Initial Climb (`Ph 3–4`):** Upstream `e60031500r` surges (`d = +0.3165 / +0.3374`) while regulated `e60041500r` is lower (`d = -0.2902 / -0.2520`), yielding strong positive pressure drop **`dp_r` (`d = +0.3720 / +0.3884`)**.
- **Climb (`Ph 5`):** Peak single-phase separation on **`dp_r` (`d = +0.4837`)**, **`e60031500r` (`d = +0.4701`)**, **`dp_l` (`d = +0.4484`)**, **`e60031500l` (`d = +0.4245`)**, and `n21/n22` (`d = +0.3024 / +0.2706`).
- **Cruise (`Ph 6`, 79–84% of flight):** Regulated **`e60041500r/l` shifts UP** (`mean 43.18 -> 44.28 psi` on R, `d = +0.1973` timestep / `+0.4774` flight-cruise mean) while `n21/n22` shifts slightly down (`d = -0.1703 / -0.2158`), causing **PRSOV pressure drop `dp_r/l` to drop** (`2.21 -> 1.79 psi` on R, `d = -0.2426` timestep / `-0.5002` flight-cruise mean; `KS = 0.1927` on `dp_l` and `0.1395` on `dp_r`).
- **Descent (`Ph 7–8`):** `dp_l/r` is `+0.203/+0.222` in Ph 7 and flips sharply to **`-0.420 / -0.413` in Ph 8**; `e60091515` active state in Ph 7 drops in fault flights (`0.1223 -> 0.0626`, `d = -0.3175`).
- **Proof of Duration-Confounder Sign Flip on Variance:** Whole-flight `std_e60041500r` (`d = -0.6159`) and whole-flight 30s rolling std (`0.68x–0.87x`) appear lower in fault flights solely because longer flights have higher Cruise occupancy. **Inside Cruise (`Ph 6`), variance flips positive:** `cruise_std_e60041500r` (`d = +0.2058`), `cruise_std_n22` (`d = +0.2270`), `cruise_std_e60031500r` (`d = +0.2632`).

![Sensor Distributions, Phase Heatmap & Flight-Level AUROC](file:///c:/Sensor%20Anomalies/eda/b777/fig03_sensor_distributions_and_effect_sizes.png)

---

## 5. PRSOV Physics, Bilateral Symmetry Residuals & Correlation Breakdown

### 5.1 Bilateral Engine-1 vs. Engine-2 Symmetry Residuals

| Residual (`\|L - R\|`) | Timestep `d` / KS | Cruise Timestep `d` / KS | Flight-Mean `d` / AUROC | Flight-Cruise-Mean `d` / AUROC |
| --- | --- | --- | --- | --- |
| `\|n21 - n22\|` | -0.064 / 0.086 | -0.142 / 0.103 | -0.446 / 0.621 | +0.069 / 0.545 |
| `\|e60031500l - r\|` | -0.000 / 0.101 | +0.067 / 0.121 | +0.072 / 0.580 | **+0.322 / 0.521** |
| **`\|e60041500l - r\|`** | +0.040 / 0.088 | +0.006 / 0.105 | -0.063 / 0.608 | **-0.197 / 0.648** (`MI=0.100`) |
| **`\|dp_l - dp_r\|`** | +0.037 / 0.067 | **+0.209 / 0.063** | +0.207 / 0.504 | **+0.407 / 0.556** |

In Cruise, **`|dp_l - dp_r|` increases strongly in fault flights (`d = +0.4070` flight-level, `d = +0.2092` timestep)**, and `cruise_sym_e60041500_abs_mean` achieves the highest Cruise-symmetry **`AUROC = 0.6481`** and **`KSG MI = 0.1000`** (`p_at_r10_fc = 0.6897` on balanced 200N/200F).

### 5.2 Cross-Sensor Correlation Breakdown (All Phases & Cruise-Only)

| Channel Pair | Regime | $r_{\text{normal}}$ | $r_{\text{fault}}$ | $\Delta r$ (Fault − Normal) | Physical Interpretation |
| --- | --- | --- | --- | --- | --- |
| **`dp_l <-> dp_r`** | All Phases | +0.9175 | +0.6639 | **-0.2536** | Severe loss of bilateral PRSOV throttling symmetry |
| **`e60041500l <-> dp_l`** | **Cruise (Ph 6)** | +0.1995 | -0.0250 | **-0.2245** | Left PRSOV pressure drop decouples from regulated duct pressure |
| **`dp_l <-> dp_r`** | **Cruise (Ph 6)** | +0.7935 | +0.5766 | **-0.2169** | Cruise bilateral pressure-drop coupling degrades |
| `e60031500r <-> dp_l` | All Phases | +0.8023 | +0.5893 | -0.2130 | Cross-side upstream vs. left valve drop decouples |
| `e60031500l <-> e60041500l` | All Phases | +0.7298 | +0.5172 | -0.2126 | Upstream-to-downstream transfer relationship breaks |
| `e60031500l <-> e60031500r` | All Phases | +0.9639 | +0.7795 | -0.1844 | Asymmetric upstream manifold behavior (+ `4095` spikes) |
| **`n21 <-> e60041500l`** | **Cruise (Ph 6)** | +0.3951 | +0.5343 | **+0.1392** | **Loss of regulation: downstream duct tracks N2 thrust directly!** |
| **`n22 <-> e60041500l`** | **Cruise (Ph 6)** | +0.3923 | +0.5269 | **+0.1346** | Regulated duct loses N2-rejection in Cruise |

![PRSOV Physics, Cruise Symmetry & Discrete States](file:///c:/Sensor%20Anomalies/eda/b777/fig04_prsov_physics_and_symmetry.png)
![Cross-Sensor Correlation Structure & Shifts](file:///c:/Sensor%20Anomalies/eda/b777/fig05_correlation_shifts.png)

---

## 6. Spectral (Welch PSD), Autocorrelation, Volatility & Chronological Drift

### 6.1 Cruise Spectral & Autocorrelation Dynamics

Across up to 200 normal and 199 fault contiguous Cruise segments (length up to 2,048 s, `fs = 1 Hz`, Welch `nperseg = 256`):
- **ADF Stationarity:** **93.5%–97.5%** of Cruise segments are stationary ($p < 0.05$) across both classes.
- **High-Frequency Power (`f >= 0.05 Hz`, period $\le 20\text{ s}$):** While raw `dp_l/r` HF power is slightly lower (`0.95–0.97x`), the **relative HF power fraction jumps in fault flights** on `dp_l` (`23.18% -> 27.54%`, spectral entropy `0.603 -> 0.631`) and `dp_r` (`21.34% -> 26.07%`, spectral entropy `0.585 -> 0.630`).
- **Faster Lag-1 Decorrelation on `dp`:** `dp_r` Cruise ACF lag-1 drops from `0.6856` (normal) to `0.6377` (fault), and `dp_l` drops from `0.6998` to `0.6775`, reflecting noisier/chattering pressure-drop regulation across the PRSOV.

![Spectral PSD, ACF Decay & Rolling 30s Volatility](file:///c:/Sensor%20Anomalies/eda/b777/fig06_spectral_acf_and_rolling_var.png)

### 6.2 Chronological Drift (Normal Q1 vs. Q4) & Univariate `P@R10` Ranking

Comparing the earliest 25% of sampled normal flights (`Q1`, ordinals `5..1,600`) against the latest 25% (`Q4`, ordinals `4,893..6,383`) reveals **severe covariate drift inside normal operations**:

| Channel | Q1 Normal Mean | Q4 Normal Mean | Timestep PSI | Timestep $d$ (Q4 vs Q1) | Timestep KS | Flight-Mean $d$ |
| --- | --- | --- | --- | --- | --- | --- |
| **`e60041500r`** | 41.17 | 44.54 | **0.3498** | **+0.5414** | 0.2492 | +0.3929 |
| **`e60041500l`** | 40.85 | 44.15 | **0.3328** | **+0.5178** | 0.2376 | +0.4012 |
| **`e60031500r`** | 44.31 | 48.74 | **0.3831** | **+0.3713** | 0.2439 | +0.5182 |
| `e60031500l` | 44.65 | 47.75 | **0.2145** | +0.2500 | 0.1913 | +0.2695 |
| `dp_l` | 3.80 | 3.60 | **0.4471** | -0.0218 | 0.1824 | -0.3525 |
| `dp_r` | 3.14 | 4.21 | **0.3471** | +0.1224 | 0.2107 | +0.3572 |
| `n21` | 99.26 | 98.05 | 0.0533 | -0.0893 | 0.0511 | -0.1986 |

**Critical Implication:** Normal `e60041500` drifts upward by **`+0.52` to `+0.54` SD (`PSI ~ 0.33–0.35`)** from Q1 to Q4—which is **larger than the Fault-vs-Normal effect size (`d = +0.14` to `+0.18` timestep, `+0.41` to `+0.44` flight mean)**! Consequently, any model relying on raw global `e60041500` levels trained on Q1–Q3 will misclassify Q4 blind-test normal flights (`D9–D10`) as faults.

**Top Univariate Flight-Level Features (Balanced 200N vs. 200F):**
- `air_e6004_gt55_frac`: `AUROC = 0.6744`, `KS = 0.310` *(partially confounded by flight duration)*
- **`mean_dp_r`**: `AUROC = 0.6597`, `KS = 0.330`, `d = -0.5056` (`P@R10_fc = 0.5882`)
- **`cruise_sym_e60041500_abs_mean`**: `AUROC = 0.6481`, `KS = 0.270`, `MI = 0.1000` (`P@R10_fc = 0.6897`)
- **`cruise_mean_dp_r`**: `AUROC = 0.6422`, `KS = 0.265`, `d = -0.5002` (`P@R10_fc = 0.6061`)
- **`mean_dp_l` / `cruise_mean_dp_l`**: `AUROC = 0.6384 / 0.6042`, `MI = 0.042 / 0.1002`, **balanced `P@R10_fc = 0.8000 / 1.0000`** (extreme tail precision in top-10% positives!)

![Normal Chronological Drift & Tail-Risk Kurtosis](file:///c:/Sensor%20Anomalies/eda/b777/fig07_chronological_drift_and_tails.png)

---

## 7. Actionable Recommendations to Beat Pneuma's `P@R10` Baselines

1. **Sanitize `col_0` & `4095.0` Sentinels Without Destroying Signal:**
   - Drop `col_0` (`100% NaN`).
   - Do **not** let raw `4095.0` (`2^12 - 1`) spikes enter standard scalers or MSE reconstruction losses (`kurtosis = 51,905`): clip/impute values `> 250 psi` via linear/phase-local interpolation for continuous modeling, **and** add an explicit binary/rate feature `has_sentinel_4095` (`2.5x` enriched in fault flights).
2. **Switch from Whole-Flight Windows/Stats to Phase-Stratified & Duration-Invariant Modeling:**
   - Do **not** use unstratified whole-flight variance (`std_*`), flight length, or phase-occupancy fractions as anomaly scores—they exploit the long-haul duration confounder (`AUROC 0.62`) and flip variance signs.
   - `_STANDARD_WINDOWS` retains `97.5% N / 95.5% F`, so Pneuma's phase-transition slicing is viable, **but** explicitly include **Climb (`Ph 5`)**, **Cruise (`Ph 6`)**, and **Descent (`Ph 7–8`)** statistics separately because `dp` reverses sign between Climb (`d = +0.48`) and Cruise (`d = -0.24`) / Ph 8 (`d = -0.42`).
3. **Engineer Drift-Resistant PRSOV Physics & Symmetry Features:**
   - Compute **`dp_l = e60031500l - e60041500l`** and **`dp_r = e60031500r - e60041500r`** (and `e6004 / clip(e6003, 1)`).
   - Compute bilateral residuals **`|dp_l - dp_r|`**, **`|e60041500l - e60041500r|`**, and **`|e60031500l - e60031500r|`** inside Cruise and Climb (`L - R` cancels fleet-wide Q1→Q4 pressure drift!).
   - Model **N2-conditioned regulation residuals** (`e60041500 - f(n2, flight_phase)`): Cruise `n2 <-> e60041500` correlation jumps `+0.139` (`0.395 -> 0.534`) when PRSOV loses regulation.
   - Add **windowed correlation-drop (`corr(dp_l, dp_r)`, `corr(e6004l, dp_l)`)** and **Cruise `dp` HF power fraction (`>= 0.05 Hz`) / lag-1 ACF**, which shift strongly even when mean levels drift.
4. **Defend Against Q1→Q4 Chronological Drift (`PSI = 0.35`) in Training & Calibration:**
   - Because `e60041500` drifts `+0.54 SD` between Q1 and Q4 normal flights, **avoid global static z-normalization across the entire training set without phase/bilateral centering**, or use **within-flight baseline normalization / recent-window calibration** (weight Q3–Q4 validation normals more heavily or normalize against rolling healthy cohorts when allowed without test leakage).
   - During validation threshold calibration for `P@R10` (`first_crossing`), verify thresholds on **late-validation normals** (near the 70–80% boundary) and check sensitivity to `D9` (zero-fault normal block) vs `D10` (15.6% fault block).
5. **Respect Sharded Parquet Ordering:**
   - Always sort flights by `sample_XXXXXX` ordinal before splitting (`70/10/20`), never by Parquet shard index (`normal_shard_00..07` are interleaved).
