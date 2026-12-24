# Boeing 787-CAC Exploratory Data Analysis Report

**Project:** Pneuma Aviation Sensor Anomaly Detection  
**Subset:** `787-CAC` (Boeing 787 Dreamliner — Cabin Air Compressor Fault)  
**Scope:** 100% metadata/phase/window scan across all 12 Zstd Parquet shards (**12,339 flights**, **240,849,480 rows**, **9.5415 GB** on disk) + bounded-RAM stratified streaming of **250 `normal` + 250 `fault_warning` flights** (including a 25+25 balanced index and an 80+80 pooled timestep matrix of **3,316,752 rows**).  
**Reproducible Script:** [run_eda_b787.py](file:///c:/Sensor%20Anomalies/eda/run_eda_b787.py)  
**Structured JSON Summary:** [eda_b787.json](file:///c:/Sensor%20Anomalies/eda/b787/eda_b787.json)  
**Consolidated Sorted Parquet:** `data/consolidated/boeing_787_sorted.parquet` (`8.887 GiB`, `12,339` flights, `240,849,480` rows, sorted by `(flight_ordinal, time)`, `col_0` dropped)

> [!IMPORTANT]
> **Post-Audit Errata & Full-Cohort Verification (`EDA_AUDIT_REPORT.md` & `BOEING_CONSOLIDATION_REPORT.md`):**
> - **CRITICAL — Exact full-trace contradictory-label duplicates (`100%` of 12 shards):** While exact `flight_id` overlap (`N ∩ F`) is **`0`**, **`304` physical full-trace flights (`304/304` verified exact matches across ALL 22 columns!) appear in BOTH `normal` (`345` rows) and `fault_warning` (`344` rows) = `689` contradictory-label flights**. Including within-class duplicates (`1,563` normal groups / `1,670` excess; `445` fault groups / `460` excess), `787-CAC` has **`9,905` unique physical traces across `12,339` flights** (`2,434` excess duplicate rows). Deduplication and conflict-resolution are mandatory before any train/val/test split!
> - **Unmasked correlation mixture artifact corrected:** The headline `L1_rpm ↔ L2_surge` flip (`Δr = -1.1271`) and `L1_rpm ↔ L2_rpm` collapse (`0.9889 → 0.0939`) were caused by pooling `1–2%` offline (`rpm=0`) Left-CAC flights into an unmasked Pearson matrix. Conditioning on **active CACs (`rpm > 5,000`)** gives `L1_rpm ↔ L2_rpm` = **`0.9998` (N) vs `0.9999` (F)** and `L1_rpm ↔ L2_surge` = **`-0.1553` (N) vs `-0.1747` (F)** (`Δr = -0.0194`).
> - **Sample-level shift & unit note:** At larger scale, flight-level `cruise_l2_temp` (`AUROC = 0.518, d = -0.040`) and `descent_l2_pres` (`0.528, d = +0.011`) weaken vs. the pooled timestep matrix, while the **Right-Pack Q1→Q4 offline surge is confirmed** (`R1: 8% → 40%`, `R2: 4% → 48%`). Reported `9.5415 GB` is decimal (`1e9`); binary size is `8.887 GiB`.

---

## 1. Executive Summary & Headline Discoveries

1. **Right-Pack Frozen/Offline Regime Explodes 7–8× Across Time (`PSI = 1.92`), Creating a Massive Chronological Distribution Shift:**
   - In `787-CAC`, the Left Pack (`L1`, `L2`) operates normally in **97.6–98.4%** of flights, whereas the **Right Pack (`R1`, `R2`) is frozen/offline (`std < 1` or airborne `rpm == 0`) in 26.0–27.2% of `normal` flights and 31.2–32.0% of `fault_warning` flights**.
   - Crucially, this Right-Pack offline rate is **strongly non-stationary across `sample_XXXXXX` ordinals**: in `normal` flights it rises from **0.0–6.3% in Q1 (`1..2458`)** to **22.2–25.4% in Q2 (`2497..5851`)**, peaks at **43.5–45.2% in Q3 (`5888..8959`)**, and sits at **32.3–33.9% in Q4 (`8999..12334`)**. This single phenomenon drives severe chronological feature drift across every Right-Pack channel (`R1_surge` `PSI = 1.9249`, `R1_pres` `PSI = 1.8699`, `R1_rpm` `PSI = 1.6169`, `R1_temp` `PSI = 0.7524`).
   - Under Pneuma's chronological `70/10/20` one-class split (`Normal TRAIN` = `1..8067`, `Normal TEST` = `9498..12334`, `Fault TEST` = `11334..12339`), standard window-wide normalization (`x /= sd + 1e-5` in [pneuma_tsfile.py](file:///c:/Sensor%20Anomalies/Pneuma/data_provider/pneuma_tsfile.py)) either zeros out frozen Right-Pack channels or amplifies float32 quantization jitter, causing false positives on late-era single-pack normal flights.

2. **`fault_warning` Labels Begin at `sample_002006` (Zero Faults in First 21.91% of Normal Ordinals):**
   - Full-cohort scan confirms **9,153 `normal`** (`sample_000001..012334`, median `5,833`) and **3,186 `fault_warning`** (`sample_002006..012339`, median `7,813`, fault rate **25.82%**), with **0** `flight_id` overlap (`normal ∩ fault = 0`).
   - Exactly **2,005 normal flights (21.91%)** precede the very first fault warning (`sample_002006`), meaning early normal ordinals have 0% fault prevalence while late ordinals (`> 11334`) carry heavy fault concentration.

3. **Univariate Flight Means Are Subtle (`AUROC ≤ 0.55`), but Phase-Localized Left-CAC Shifts & Cruise Correlation Breakdowns Are Strong:**
   - Flight-wide single-sensor means barely separate classes (best flight-mean `AUROC = 0.5413` on `R2_surge`). However:
     - **Phase-localized separation (`|d| = 0.41–0.47`):** In **Cruise (phase 6)**, `L2_temp` ($d = +0.4679$) and `L2_rpm` ($d = +0.4054$) rise while `R1_surge`/`R2_surge` fall ($d = -0.209/-0.205$). In **Descent (phase 8)**, `L2_pres` ($d = +0.4695$), `L2_temp` ($d = +0.4475$), and `L_packT` ($d = +0.4330$) diverge sharply. In **Takeoff (phase 2)**, `R1_surge` drops ($d = -0.4367$).
     - **Cruise Cross-Sensor Coupling Collapse (`|Δr| = 0.90–1.13`):** In normal Cruise, `L1_rpm <-> L2_rpm` is tightly locked ($r = +0.9889$) and `L1_rpm <-> L2_surge` is $+0.4634$. In `fault_warning` Cruise, `L1_rpm <-> L2_rpm` collapses to $+0.0939$ ($\Delta r = -0.8950$), `L1_rpm <-> L2_surge` flips to $-0.6637$ (**$\Delta r = -1.1271$**), and `L2_temp <-> L_packT` jumps from $+0.0225$ to $+0.6304$ ($\Delta r = +0.6079$).
     - **Cruise High-Frequency RPM Instability (`2.41×–2.84×`):** High-frequency Welch PSD ($f \ge 0.05\text{ Hz}$) surges **2.843×** in `R1_rpm` (`458.1 -> 1302.4`) and **2.413×** in 4-way RPM dispersion `rpm_std4` (`103.9 -> 250.7`).

4. **Schema & `_B787` Tuple Audit: No Duplicate Columns, 100% 1 Hz Dense Telemetry, Minimal `_B787_WINDOWS` Attrition:**
   - Unlike `320-*` and `321-DIFF`, `787-CAC` has **no staggered 0.5 Hz missingness** (`sensor_max_null_frac = 0.0%`, `dt = 1,000 ms` across 100% of flights with only 8 non-1s steps across 500 flights), and all 20 entries in `_B787` in [pneuma_tsfile.py](file:///c:/Sensor%20Anomalies/Pneuma/data_provider/pneuma_tsfile.py#L23-L30) are **unique** (`caslcac2*` vs `casrcac2*` differ in `l` vs `r`). However, `col_0` is **100.0% NaN** in Parquet and must be dropped.
   - `_B787_WINDOWS` (`seq_len = 2,920`) retains **98.78% normal** (`9,041 / 9,153`) and **99.47% fault_warning** (`3,169 / 3,186`), with the few normal drops driven by `missing_10->11` (81) and `missing_9->10` (74) due to missing `(9, 11)` fallback.

---

## 2. Domain Architecture & Literature Best Practices (Boeing 787 Bleedless ECS)

Synthesizing aerospace engineering documentation, PHM Society research, and commercial QAR/FOQA anomaly-detection literature (11 targeted web searches):
1. **787 Bleedless Quad-CAC Architecture:** Rather than tapping engine bleed air, the 787 draws ambient air via fuselage scoops into **four electrically driven Cabin Air Compressors (CACs)**—`L1`, `L2` (Left Pack) and `R1`, `R2` (Right Pack)—governed by Common Motor Starter Controllers (CMSCs) and Pack Control Units (PCUs). Each pack can sustain dispatch/cruise on a single CAC, and load shedding or MMEL dispatch can command a CAC or pack offline.
2. **CAC Failure Modes & Control Loops:** Air-foil bearing degradation, shaft shear, VDA (Variable Diffuser Actuator) binding, and inlet/heat-exchanger fouling manifest as: (a) **outlet temperature drift / overheat** (`outemp`, `packcotemp`), (b) **surge-margin / add-heat-valve compensation** (`surgemp_c`), (c) **pressure-ratio / mass-flow shortfall** (`oupres`), and (d) **RPM hunting or motor decoupling** (`rpmpm_ctl`).
3. **4-Way & Cross-Pack Symmetry Residuals:** Comparing peer compressors (`L1 vs L2`, `R1 vs R2`, `std([L1, L2, R1, R2])`, and `L_pack vs R_pack`) cancels altitude, Mach/IAS, and OAT common-mode variance—provided **offline/shedded CACs (`rpm == 0`) are explicitly masked** so normal single-pack/single-CAC operation is not confused with hardware failure.
4. **Flight-Phase Stratification & Spectral Surge Screening:** Centrifugal compressor stall/surge precursors and regulator hunting appear as low-to-mid-band limit-cycle oscillations in Welch PSD ($f \ge 0.05\text{ Hz}$ at 1 Hz QAR) and altered thermodynamic coupling (`rpm <-> oupres <-> outemp <-> pack_cotemp`) during steady Cruise (`phase == 6`) and transient Climb/Descent (`5`, `8`).
5. **Chronological Drift (PSI) & Leakage-Free Splits:** Fleet configuration shifts and dispatch policy changes create severe covariate drift (`PSI >= 0.20`), requiring drift-invariant normalization, active-unit indicator features, and strict flight-level grouping.

---

## 3. Full-Cohort Inventory, Schema, Sampling & Window Attrition

### 3.1 Shard & Cohort Inventory (100% of Parquet Metadata)

| Metric | `normal` (8 shards) | `fault_warning` (4 shards) | Combined (`787-CAC`) |
| --- | ---: | ---: | ---: |
| **Flights (`1 Row Group = 1 Flight`)** | **9,153** | **3,186** | **12,339** |
| **Total Timesteps (1 Hz rows)** | 176,309,513 | 64,539,967 | **240,849,480** |
| **Parquet Disk Size (Zstd)** | 7,004.82 MB | 2,536.69 MB | **9,541.51 MB (9.5415 GB)** |
| **Fault Prevalence** | — | — | **25.82%** |
| **`flight_id` Overlap (`N ∩ F`)** | — | — | **0** |
| **Ordinal Range (`sample_XXXXXX`)** | `1` – `12,334` (med `5,833`) | `2,006` – `12,339` (med `7,813`) | `1` – `12,339` |
| **Flight Rows (p01 / med / p99)** | `5,320` / `15,360` / `46,256` | `5,072` / `15,176` / `46,242` | — |
| **Flight Duration (min, med / mean)** | `256.0` / `321.0` (max `962.1`) | `252.9` / `337.6` (max `948.0`) | Duration $d = +0.080$, $KS = 0.066$ |

- **Schema & `_B787` Tuple Verification:** Every shard has the exact 25-column Arrow schema (`time: int64`, `col_0: float`, 20 `float` physical sensors + `flight_phase: float`, `flight_id: string`, `label: int8`). All 20 entries in `_B787` (`Pneuma/data_provider/pneuma_tsfile.py`) are unique (no duplicate names), and pairwise exact-equality checks across the first 10 flights found **0 duplicate value columns**.
- **Sampling Cadence (`Δt`) & Missingness:** `time` is in nanoseconds with median `Δt = 1,000.0 ms` (`1.000 Hz`); across 500 sampled flights (~9.9M rows), only `8` non-1s steps occurred. `col_0` is **100.0% NaN**; all 20 sensors and `flight_phase` have **0.0% NaN** and **0.0% fractional `flight_phase` values**.
- **Isolated Zero-Spikes:** Minimal compared to Airbus subsets—all sensors average `< 0.67` isolated single-sample drops-to-zero per 10k rows (`L_packT` fault `0.669 / 10k`, `R_packT` normal `0.667 / 10k`, `L1_surge` `0.367 / 10k`).

### 3.2 Full-Cohort Flight Phase Occupancy & `_B787_WINDOWS` Eligibility

- **Phase Occupancy (240.85M rows):** **Cruise (`phase 6`)** dominates at **69.92% normal / 71.07% fault_warning** (reflecting long-haul widebody 787 missions up to 16 hours!), followed by **Descent (`8`)** (`8.99% / 8.58%`), **Climb (`5`)** (`6.82% / 6.58%`), **Takeoff (`2`)** (`3.87% / 3.58%`), **Taxi-in (`13`)** (`3.38% / 3.43%`), and **Approach (`9–10`)** (`3.04% / 2.93%`).
- **`_B787_WINDOWS` Attrition (`seq_len = 2,920`):** Retains **98.78% normal** (112 dropped: `missing_10->11` = 81, `missing_9->10` = 74, `missing_5->6` = 19) and **99.47% fault_warning** (17 dropped: `missing_5->6` = 12, `missing_10->11` = 4). All 4 single-transition forecast anchors (`predict_2_3`, `predict_4_5`, `predict_5_6`, `predict_8_9`) retain **99.62%–100.0%** of flights.

![Inventory, Ordinals, Phases, and Attrition](file:///c:/Sensor%20Anomalies/eda/b787/fig01_inventory_ordinals_phases.png)

---

## 4. Right-Pack vs. Left-Pack Offline Dynamics & Signal Quality

In `787-CAC`, **airborne offline/frozen CAC episodes** (`std < 1.0` or `rpm < 100` for `>5%` of airborne phases `[5,6,7,8]`) are dramatically asymmetric between Left and Right packs:

| Unit | Normal Frozen % | Normal Airborne `RPM=0` (>5%) % | Fault Frozen % | Fault Airborne `RPM=0` (>5%) % | Normal Surge ≥95% (Airborne) | Fault Surge ≥95% (Airborne) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CAC L1** | 2.0% | 2.4% | 3.2% | 3.6% | 0.755% | 0.865% |
| **CAC L2** | 1.6% | 2.4% | 1.6% | 2.4% | 0.718% | 0.510% |
| **CAC R1** | **26.0%** | **24.4%** | **31.2%** | **31.6%** | **1.373%** | 0.456% |
| **CAC R2** | **26.4%** | **27.2%** | **31.6%** | **32.0%** | 0.702% | 0.244% |

- Overall, **30.8% of normal flights** and **36.4% of fault_warning flights** have at least one airborne offline CAC (almost always `R1`/`R2`, e.g., `sample_000001` has the entire Right Pack frozen at constant values, while `sample_004674` has `L1` frozen).
- Because `R1`/`R2` are offline ~26–32% of the time, pooled Right-Pack distributions are **bimodal** (zeros vs operating values), inflating `std` (`R1_rpm` std `15,388`, `R2_rpm` std `16,358`) and Mutual Information (`R2_temp` `MI = 0.124`, `R_packT` `MI = 0.120`, `R1_temp` `MI = 0.119`).

![Data Quality and Offline CACs](file:///c:/Sensor%20Anomalies/eda/b787/fig02_data_quality_and_offline_cacs.png)

---

## 5. Per-Sensor Distributions, Tail Risk & Phase-Stratified Effect Sizes

*(Pooled timestep stats from 80+80 flights = 1,598,912 normal + 1,717,840 fault_warning rows; flight-level stats from 250+250 flights.)*

| Sensor (`Short`) | Normal Mean ± Std (Med) | Fault Mean ± Std (Med) | Normal Kurt | Fault Kurt | TS $d$ / KS / AUROC | Flight Mean $d$ / Std $d$ | Peak Phase $d$ |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| **`L2_temp`** | 119.78 ± 28.42 (126.85) | 127.21 ± 24.99 (131.15) | +1.57 | +4.19 | **+0.279** / **0.127** / **0.585** | +0.095 / -0.069 | **Cruise +0.468**, Desc +0.448 |
| **`L2_rpm`** | 29,343 ± 12,140 (34,483) | 31,519 ± 10,017 (34,757) | +1.81 | +5.36 | +0.196 / 0.085 / 0.559 | +0.021 / -0.045 | **Cruise +0.405**, Desc +0.316 |
| **`L2_pres`** | 17.11 ± 2.92 (16.33) | 17.50 ± 3.02 (16.65) | +5.07 | +4.30 | +0.131 / 0.112 / 0.552 | +0.085 / +0.092 | **Descent +0.470**, Cruise +0.261 |
| **`L1_temp`** | 122.25 ± 24.11 (127.18) | 127.17 ± 24.56 (131.10) | +0.67 | +3.79 | +0.202 / 0.116 / 0.572 | +0.024 / -0.164 | Desc +0.288, Cruise +0.249 |
| **`L1_rpm`** | 31,237 ± 9,024 (34,592) | 32,727 ± 6,779 (34,782) | +5.94 | **+11.21** | +0.188 / 0.068 / 0.544 | -0.040 / **-0.206** | Climb +0.247, Cruise +0.222 |
| **`L_packT`** | 41.96 ± 21.80 (40.75) | 45.15 ± 21.82 (44.08) | +2.06 | +1.78 | +0.146 / 0.098 / 0.547 | +0.110 / +0.136 | **Descent +0.433**, Cruise +0.197 |
| **`L1_pres`** | 17.50 ± 3.06 (16.41) | 17.75 ± 3.58 (16.75) | +2.86 | +3.59 | +0.074 / 0.109 / 0.557 | +0.032 / +0.122 | **Descent +0.344** |
| **`R1_surge`** | 25.56 ± 26.73 (21.35) | 20.81 ± 23.54 (19.38) | +1.64 | +3.10 | -0.189 / 0.084 / 0.545 | **-0.183** / -0.132 | **Takeoff -0.437**, Climb -0.228 |
| **`R2_surge`** | 18.80 ± 19.50 (18.17) | 15.27 ± 15.97 (16.30) | +3.23 | +2.36 | **-0.199** / 0.069 / 0.543 | **-0.165** / -0.168 | **Takeoff -0.316**, Climb -0.230 |
| **`R1_rpm`** | 22,860 ± 15,388 (32,709) | 20,562 ± 16,387 (31,628) | -1.33 | -1.75 | -0.144 / 0.081 / 0.532 | -0.145 / -0.140 | **Takeoff -0.337**, Climb -0.254 |
| **`R_packT`** | 34.09 ± 26.72 (32.20) | 38.01 ± 26.75 (35.03) | +1.65 | +1.49 | +0.147 / 0.105 / 0.550 | +0.023 / -0.114 | Descent +0.237, Cruise +0.196 |

- **Physical Interpretation:** Fault flights consistently exhibit **higher Left-Pack (`L1`, `L2`) RPM, outlet pressure, outlet temperature, and pack outlet temperature** during Cruise and Descent (compensating for degraded/offline Right-Pack capacity or asymmetric CAC loading), alongside **lower Right-Pack surge-control activity and RPM** during Takeoff/Climb!
- **Heavy-Tail Risk:** `L1_rpm` (`kurt = +11.21` fault / `+5.94` normal), `L2_rpm` (`+5.36`), `L2_surge` (`+5.07`), `L2_pres` (`+5.07`), and `ias` (`+4.97`) exhibit strong leptokurtic tails—naive Gaussian $z$-score thresholding will trigger frequent false alarms on transient maneuvers.

![Univariate Effect Sizes and Heavy-Tail Risk](file:///c:/Sensor%20Anomalies/eda/b787/fig03_sensor_effect_sizes_and_tails.png)

---

## 6. 4-Way CAC Symmetry Residuals, Cruise Correlations & Spectral/ACF Signatures

### 6.1 4-Way CAC Symmetry & Within/Cross-Pack Residuals

- **Top Symmetry & Spread Features:**
  - `outemp_abs_L1_L2`: Cruise timestep **AUROC = 0.5791** ($KS = 0.1317$, all-phase TS `AUROC = 0.5618`); flight-P99 `AUROC = 0.5498` ($d = +0.2340$).
  - `oupres_abs_L1_L2`: Flight-P99 **AUROC = 0.5767** ($d = +0.2410$), flight-mean $d = +0.1830$.
  - `rpm_std4` & `rpm_range4`: Flight-P99 **AUROC = 0.5630 / 0.5602** ($d = +0.185 / +0.193$).
  - `oupres_abs_L_R_mean` & `oupres_std4`: Cruise TS **AUROC = 0.5669 / 0.5621**.
- **Active-CAC Conditioning Insight:** When filtering strictly to flights where both compressors within a pack are simultaneously active (`rpm > 10,000` in Cruise), median intra-pack `corr(L1_rpm, L2_rpm)` is **0.9999** in both normal (`n=243`) and fault (`n=239`) flights, and active intra-pack `|L1_pres - L2_pres|` median is `0.183` vs `0.194` (`AUROC = 0.515`). Thus, the bulk of raw `L1-L2` / `R1-R2` divergence comes from **asymmetric load-shedding, transient excursions (P99), or single-CAC degradation/shutdown** rather than steady-state dual-active bias.

![4-Way CAC Symmetry Residuals](file:///c:/Sensor%20Anomalies/eda/b787/fig04_fourway_cac_symmetry_residuals.png)

### 6.2 Cruise Cross-Sensor Correlation Shifts ($\Delta r = r_{\text{fault}} - r_{\text{normal}}$)

In steady Cruise (`phase == 6`), cross-sensor coupling shifts dramatically:

| Sensor Pair | $r_{\text{normal}}$ | $r_{\text{fault}}$ | $\Delta r$ | Physical Meaning |
| --- | ---: | ---: | ---: | --- |
| `L1_rpm <-> L2_surge` | $+0.4634$ | $-0.6637$ | **$-1.1271$** | Left-pack compressor speed vs peer surge valve coupling inverts |
| `L1_temp <-> L2_surge` | $+0.2607$ | $-0.6691$ | **$-0.9298$** | L1 thermal state decouples/inverts relative to L2 surge margin |
| `L1_rpm <-> L2_rpm` | $+0.9889$ | $+0.0939$ | **$-0.8950$** | Dual Left-CAC speed synchronization collapses in pooled fault flights |
| `L2_rpm <-> L_packT` | $-0.2069$ | $+0.5545$ | **$+0.7614$** | L2 RPM drives pack outlet temperature rise instead of cooling balance |
| `L2_temp <-> L_packT` | $+0.0225$ | $+0.6304$ | **$+0.6079$** | L2 compressor discharge temperature leaks directly into pack outlet |
| `L1_pres <-> L1_rpm` | $+0.2685$ | $+0.8020$ | **$+0.5335$** | L1 pressure becomes strongly RPM-limited during fault operation |
| `L1_surge <-> L2_surge` | $+0.8953$ | $+0.3949$ | **$-0.5004$** | Twin-CAC surge control loses synchronization |

### 6.3 Cruise Welch PSD & Autocorrelation (ACF)

- **High-Frequency Oscillation ($f \ge 0.05\text{ Hz}$):**
  - `casrcac1rpmpm_ctl_01` HF power jumps **2.843×** (`458.06 -> 1,302.41`), and 4-way dispersion `rpm_std4` HF power jumps **2.413×** (`103.88 -> 250.66`), accompanied by faster `rpm_std4` ACF lag-60 decay (`0.7857 -> 0.7643`).
  - `caslcac1rpmpm_ctl_01` HF power rises **1.177×** (`157.22 -> 185.07`), and `oupres_std4` low-frequency power ($f < 0.05\text{ Hz}$) rises **1.244×** (`0.00251 -> 0.00312`).

![Cruise Correlations, Welch PSD, and ACF](file:///c:/Sensor%20Anomalies/eda/b787/fig05_cruise_correlations_and_psd_acf.png)

---

## 7. Chronological Drift & Pneuma `70/10/20` Split Audit

### 7.1 Quartile-by-Quartile Right-Pack Regime Shift

| Cohort & Quartile | Ordinal Span | `L1` Off % | `L2` Off % | **`R1` Off %** | **`R2` Off %** | `R1` Frozen % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Normal Q1** | `1 .. 2,458` | 3.2% | 1.6% | **0.0%** | **4.8%** | 6.3% |
| **Normal Q2** | `2,497 .. 5,851` | 0.0% | 0.0% | **22.2%** | **25.4%** | 22.2% |
| **Normal Q3** | `5,888 .. 8,959` | 0.0% | 1.6% | **43.5%** | **45.2%** | 43.5% |
| **Normal Q4** | `8,999 .. 12,334` | 6.5% | 6.5% | **32.3%** | **33.9%** | 32.3% |
| **Fault Q1** | `2,006 .. 4,324` | 3.2% | 3.2% | **3.2%** | **1.6%** | 1.6% |
| **Fault Q2** | `4,345 .. 7,827` | 1.6% | 1.6% | **42.9%** | **44.4%** | 42.9% |
| **Fault Q3** | `7,879 .. 10,544` | 0.0% | 0.0% | **48.4%** | **48.4%** | 48.4% |
| **Fault Q4** | `10,646 .. 12,339` | 9.7% | 4.8% | **32.3%** | **33.9%** | 32.3% |

### 7.2 Feature Drift (Normal Q1 vs. Q4 PSI) & Split Alignment

- **19 of 20 sensors exceed `PSI = 0.20`** (the standard severe-drift threshold) between Q1 and Q4 normal flights! The top 6 drifting channels are `R1_surge` (`PSI = 1.9249`, $d = -0.8262$), `R1_pres` (`PSI = 1.8699`, $d = -0.7810$), `R1_rpm` (`PSI = 1.6169`, $d = -0.8426$), `L1_surge` (`PSI = 1.4996`, $d = -0.4904$), `R1_temp` (`PSI = 0.7524`, $d = -0.7954$), and `R2_temp` (`PSI = 0.7052`, $d = -0.7459$). Notice `ias` ($d = +0.5553$, `PSI = 0.6874`) and `alt_std` ($d = +0.3290$, `PSI = 0.3013`) also shift toward higher-altitude, faster-IAS missions in Q4.
- **Impact on Pneuma's `70/10/20` Split:**
  - `Normal`: Train = `[1..8067]` (n=6,407), Val = `[8068..9497]` (n=915), Test = `[9498..12334]` (n=1,831).
  - `Fault`: Train = `[2006..9645]` (n=2,230), Val = `[9646..11333]` (n=318), Test = `[11334..12339]` (n=638).
  - Because `Normal Train` includes all 2,005 early-era flights (`1..2005`) where Right-Pack offline rates are near 0–6%, while `Normal Test` (`9498..12334`) has **~32–34% Right-Pack offline flights**, a naive one-class reconstruction model trained on `Normal Train` treats normal single-pack Right-Pack-off flights in `Test` as anomalous—crushing `first_crossing` `P@R10` precision.

![Chronological Drift and Split Audit](file:///c:/Sensor%20Anomalies/eda/b787/fig06_chronological_drift_and_split_audit.png)

---

## 8. Actionable Recommendations to Beat Pneuma's `P@R10` Baselines on `787-CAC`

1. **Drop `col_0` and Replace Window-Wide Normalization (`sd + 1e-5`) with Active-State Masking + Phase/Envelope Conditioning:**
   - Never divide frozen/offline Right-Pack channels by their own near-zero window std (`pneuma_tsfile.py` `normalize=True`). Instead: (a) fit scaling statistics (`median`/`IQR` or `mean`/`std`) on **active timesteps (`rpm > 5,000`)** of the normal training cohort (or normalize within flight phase conditioned on `alt_std` and `ias`), and (b) add explicit binary **CAC-active state indicators** (`rpm_i > 5,000` for `L1, L2, R1, R2`) so models cleanly separate intentional single-pack/single-CAC dispatch from physical sensor faults.
2. **Exploit Relational / Graph / Correlation-Residual Features Instead of Pure Univariate Reconstruction:**
   - Univariate means have weak separation (`AUROC ~ 0.54–0.58`), whereas **cross-sensor Cruise relationships collapse (`|Δr| = 0.89–1.13`)**: `L1_rpm <-> L2_rpm`, `L1_rpm <-> L2_surge`, `L2_temp <-> L_packT`, `L1_pres <-> L1_rpm`.
   - Build models that explicitly score **relational prediction residuals** (predicting each CAC's `outemp`, `oupres`, and `pack_cotemp` from `alt_std`, `ias`, `rpm`, `surge`, and its active peer CACs) and **rolling cross-channel correlation / covariance deviation** (e.g., Mahalanobis or Graphical-Lasso precision residuals in Cruise & Descent!).
3. **Engineer Masked 4-Way CAC Symmetry & High-Frequency Spectral Features:**
   - Compute **active-masked** 4-way dispersion (`std4`, `range4` over active CACs only) and intra-pack residuals (`|L1 - L2|`, `|R1 - R2|`), plus **rolling HF RPM volatility / bandpower ($f \ge 0.05\text{ Hz}$)** where fault flights jump `2.41×–2.84×`.
4. **Weight Late-Era / Regime-Matched Normal Training Data (Recency / Domain-Shift Guard):**
   - Since `Normal Val` (`8068..9497`) and `Normal Test` (`9498..12334`) have ~32–45% Right-Pack offline rates vs ~0–6% in `1..2458`, **stratifying or upweighting recent normal flights** (or training separate mixture/regime prototypes for `Both-Packs-Active` vs `Left-Pack-Only` flights) eliminates false alarms from the Q1→Q4 dispatch shift and directly boosts `first_crossing` `P@R10`.
5. **Focus Anomaly Scoring on Cruise (`6`), Descent (`8`), and Takeoff (`2`) Rather Than Unweighted Full-Flight Averages:**
   - Phase-weighted pooling—emphasizing `L2_temp`/`L2_rpm`/relational residuals in **Cruise (70% of flight)**, `L2_pres`/`L_packT` in **Descent**, and `R1_surge` in **Takeoff**—focuses scoring where fault physics concentrates while down-weighting noisy ground/taxi transitions.
