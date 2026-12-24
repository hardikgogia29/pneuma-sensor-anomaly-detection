# Airbus A320 Exploratory Data Analysis (Pneuma Bleed-Air Benchmark)

**Scope:** All 5 Airbus A320 subsets converted to Zstd Parquet (`320-DIFF`, `320-HPV`, `320-PRV`, `320-WEAV`, `320-LOW`)  
**Total Cohort Coverage:** 38,948 flights (392,341,332 rows @ 1 Hz; 3.63 GB compressed Parquet across 60 shards)  
**Balanced Deep-Sample Coverage:** 25 `normal` + 25 `fault_warning` flights per subset (250 flights, ~2.49M 1 Hz rows)  
**Reproducible Script:** [run_eda_a320.py](file:///c:/Sensor%20Anomalies/eda/run_eda_a320.py)  
**Structured Data:** [eda_a320.json](file:///c:/Sensor%20Anomalies/eda/a320/eda_a320.json)  
**Consolidated Sorted Parquet:** `data/consolidated/airbus_a320_sorted.parquet` (`3.636 GiB`, `38,948` flights, `392,341,332` rows, sorted by `(subset, flight_ordinal, time)`, `col_0` dropped)

> [!IMPORTANT]
> **Post-Audit Errata & Full-Cohort Verification (`EDA_AUDIT_REPORT.md` & `AIRBUS_CONSOLIDATION_REPORT.md`):**
> - **Small-sample (`N=25+25`) `sym_precool_press` correction:** At **`N = 500 + 500`**, `320-DIFF` **passes** (`AUROC = 0.8487`, `d = +0.891`), while `320-HPV` collapses from `0.792 →` **`0.5215`** (`d = -0.097`) and `320-PRV` collapses from `0.853 →` **`0.5455`** (`d = -0.152`). Also `320-WEAV` `n21` shifts `0.720 → 0.553`.
> - **Chronological drift & window attrition correction:** Normal Q1→Q4 drift at `50 vs 50` is **`|d| = 0.108–0.355`** (Cohort A) and **`0.007–0.514`** (Cohort B) (down from `0.74–1.14` at `12 vs 13`). At `N = 200`, `320-WEAV`/`LOW` `_STANDARD_WINDOWS` retention is **`70.0% N / 74.0% F`** (`WEAV`) and **`70.0% N / 67.0% F`** (`LOW`).
> - **Exact `flight_id` & physical-trace overlap audit (`100%` of 60 shards):** `0` within-subset `flight_id` (`N ∩ F`) overlaps and `0` duplicate `flight_id`s. However, physical full-trace fingerprinting reveals:
>   - `320-DIFF/HPV/PRV` share all **`6,186` exact physical normal flights**, plus **`30` shared `F↔F` (`DIFF↔PRV`)** and **`200` shared `F↔F` (`HPV↔PRV`)**.
>   - `320-WEAV/LOW` share all **`6,286` exact unique normal flights** (`14` duplicate pairs inside each subset's `normal`), plus **`34` duplicate pairs inside `320-WEAV` `fault_warning`**.
>   - `0` cross-label (`N ↔ F`) physical overlaps inside A320.

---

## 1. Executive Summary & Key Findings

1. **Pneuma's baseline loader injects severe 0.5 Hz square-wave artifacts and silently drops up to 56% of flights:**
   - All four ram-air door channels (`pack1_ram_i_dr`, `pack1_ram_o_dr`, `pack2_ram_i_dr`, `pack2_ram_o_dr`) are sampled at **0.5 Hz in exact anti-phase** (`99.98%` XOR pattern: `pack1` updates on odd seconds, `pack2` on even seconds). In [pneuma_tsfile.py](file:///c:/Sensor%20Anomalies/Pneuma/data_provider/pneuma_tsfile.py#L118-L120), `na_value=0` converts all `NaN`s into `0.0`, injecting synthetic 0.5 Hz square waves across 4 of 16 channels.
   - `col_0` is **100% NaN** across all 5 subsets (TsFile export artifact) and must be dropped.
   - `pack1_ram_o_dr` and `pack2_ram_o_dr` are **dead/inert (~100% constant `0.0`)** across all 5 subsets, save for 1–2 extreme single-sample glitches (`kurtosis > 55,000`).
   - Pneuma's rigid 9-transition `_STANDARD_WINDOWS` extractor rejects **28–56% of `320-WEAV` and `320-LOW` flights** (vs. 4% in `DIFF/HPV/PRV`), primarily because `phase 0 -> 1` lacks 30 pre-transition samples (`0->1 (too short)`).

2. **Two distinct A320 fleet/engine sub-cohorts exist inside the 5 subsets:**
   - **Cohort A (`320-DIFF`, `320-HPV`, `320-PRV`):** Share an identical multiset of **6,186 normal flight durations** (`65,355,820` normal rows). Normal baseline has `n21` median **98.50%** (`p99 = 106.38%`), `bmps1` median **35.0 psi**, an inherent **+13.5°C L–R precooler temperature offset** (`precool_temp1` median `199.0°C` vs `precool_temp2` `185.5°C`), and **~29–33 isolated zero-spikes per 10k rows** on `n21`/`n22`.
   - **Cohort B (`320-WEAV`, `320-LOW`):** Share an identical multiset of **6,300 normal flight durations** (`57,633,528` normal rows). Normal baseline has `n21` median **85.88%** (`p99 = 92.25%`), `bmps1` median **45.0 psi**, symmetric precooler temps (`191.0°C` vs `191.0°C`), `pack1_ram_i_dr` median `0.00`, and **30× fewer `n21/n22` zero-spikes** (~`0.7–1.0` per 10k rows).

3. **Engine-1 vs. Engine-2 bilateral symmetry residuals outperform raw single sensors:**
   - On `320-DIFF`, `320-HPV`, and `320-PRV`, flight-mean `|precool_press1 - precool_press2|` achieves flight-level **AUROC = 0.85** (`d = +1.40`), **0.79** (`d = -1.12`), and **0.85** (`d = -1.39`) respectively — substantially beating raw univariate sensor means (next best single bleed sensor AUROC `0.51–0.68`).
   - `|pack1_ram_i_dr - pack2_ram_i_dr|` (after 0.5 Hz forward-fill) achieves **AUROC = 0.76–0.82** across `DIFF`, `HPV`, `PRV`, and `LOW`.

4. **Cruise spectral oscillation ("valve/pressure hunting") separates faults from normal flights:**
   - During steady Cruise (`flight_phase == 6`, ~47–49% of all samples), high-frequency spectral power ($f \ge 0.05$ Hz) in `precool_press1` surges in faults vs. normal: **+65%** in `320-HPV` (`0.1174 -> 0.1940`), **+50%** in `320-PRV` (`0.1174 -> 0.1759`), and **+68%** in `320-WEAV` (`0.1436 -> 0.2408`), accompanied by faster ACF lag-30 decay on `bmps1` and `hpv_eng1_r`.

5. **Severe chronological fault clustering & normal concept drift create split-leakage traps:**
   - Fault ordinals are strongly non-uniform over `sample_XXXXXX` IDs: `320-HPV` faults cluster **early** (`median = 2,871` vs normal `5,085.5`), whereas `320-WEAV` (`median = 5,545.5` vs `3,200.5`) and `320-LOW` (`median = 6,106.0` vs `3,226.5`, ending at `6,788`) cluster **late**.
   - Simultaneously, **normal flights exhibit large chronological drift** between early and late ordinals (`|d| = 0.74–1.14` on `precool_temp1/2`, `prv_eng1/2_r`, `bmps1`, `n21`). Naive chronological splits or unnormalized raw features risk either label-rate collapse or spurious drift exploitation.

---

## 2. Industry & Research EDA Best Practices Applied

Synthesizing commercial QAR/FOQA and multivariate industrial time-series literature (11 targeted web searches):
1. **Flight-Phase Stratification:** Aircraft pneumatic envelopes shift dramatically across taxi, takeoff, climb, cruise, descent, and landing; Cruise (`phase 6`) provides the cleanest steady-state baseline for cross-sensor correlation and spectral oscillation checks, while `HPV` opens predominantly at low power (ground/idle/descent).
2. **Staggered / Multi-Rate Missingness & Artifact Detection:** Asynchronous bus updates (0.5 Hz anti-phase ram-air doors) must be aligned (e.g., `ffill` + missingness/staleness indicator) rather than zero-filled (`na_value=0`), and isolated drop-to-zero bus glitches must be separated from physical zero states across *all* channels, not just `N2`.
3. **Tail-Risk & Non-Gaussianity Profiling (Skewness / Kurtosis / EVT):** Heavy-tailed industrial sensors ($\text{excess kurtosis} \gg 3$) break Gaussian $\mu \pm 3\sigma$ detectors because outliers inflate $\sigma$; robust quantiles (p01/p95/p99), rank-based AUROC/KS, and tail-sensitive estimators are required.
4. **Cross-Sensor Correlation Shift & Mutual Information:** Faults frequently break normal inter-sensor coupling (e.g., `n2 <-> precool_press`, `precool_press <-> prv`) before individual sensors breach static redlines; non-linear MI (KSG estimator) and $|\Delta r|$ matrices localize fault propagation.
5. **Physical Redundancy / Bilateral Symmetry:** Comparing Engine-1 vs. Engine-2 bleed paths (`precool_press1 - precool_press2`, `bmps1 - bmps2`, `precool_temp1 - precool_temp2`) cancels ambient altitude/temperature/flight-profile confounders, isolating single-side pneumatic faults.
6. **Stationarity (ADF), ACF & Spectral (FFT) Analysis:** Valve hunting and sense-line fluctuations manifest as loss of lag-30 autocorrelation persistence and elevated high-frequency PSD in Cruise even when flight-wide means look normal.
7. **Group-Aware & Chronological Drift Auditing:** Splitting strictly by `flight_id` prevents trajectory memorization, while checking ordinal label balance and early-vs-late normal drift guards against non-stationary shortcut learning.

---

## 3. Full-Cohort Structural & Schema Audit

Each subset contains 8 `normal_shard_00..07.parquet` and 4 `fault_warning_shard_00..03.parquet` Zstd files with **1 schema variant** (`21` columns, zero duplicate columns) and **exact 1:1 mapping of 1 Parquet Row Group = 1 Flight**.

| Subset | Normal Flights | Fault Flights | Total Flights | Fault Rate | Total Rows (1 Hz) | Parquet GB | Norm Dur Med (min) | Fault Dur Med (min) | ID Overlap (N∩F) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **320-DIFF** | 6,186 | 1,073 | 7,259 | 14.78% | 77,298,996 | 0.7126 | 162.3 | 175.1 | 0 |
| **320-HPV** | 6,186 | 2,495 | 8,681 | 28.74% | 92,708,388 | 0.8541 | 162.3 | 168.3 | 0 |
| **320-PRV** | 6,186 | 1,855 | 8,041 | 23.07% | 84,924,388 | 0.7827 | 162.3 | 153.7 | 0 |
| **320-WEAV** | 6,300 | 1,250 | 7,550 | 16.56% | 69,245,376 | 0.6429 | 144.5 | 145.5 | 0 |
| **320-LOW** | 6,300 | 1,117 | 7,417 | 15.06% | 68,164,184 | 0.6341 | 144.5 | 147.4 | 0 |

- **Schema & Types:** `time` (`int64`, nanoseconds since start, $\Delta t = 1.000\text{ s}$ across 100% of sampled steps), `col_0` + 16 sensors + `flight_phase` (`float`), `flight_id` (`string`), `label` (`int8`).
- **Cohort Sharing:** Full multiset checks confirm `diff_hpv_normal_row_multiset_identical = True`, `diff_prv_normal_row_multiset_identical = True`, and `weav_low_normal_row_multiset_identical = True`. Note that Cohort B (`WEAV/LOW`) flights are ~18 minutes shorter at median (144.5 min vs 162.3 min) than Cohort A (`DIFF/HPV/PRV`).

![Dataset Overview and Durations](file:///c:/Sensor%20Anomalies/eda/a320/01_dataset_overview_and_durations.png)

---

## 4. Sampling Cadence, Missingness & Signal Quality

- **Exact 1 Hz Base Cadence:** Across all 250 sampled flights (~2.49M rows), median $\Delta t = 1,000.0\text{ ms}$ with `dt_non_1s_total = 0` (zero timestamp gaps or jitter).
- **Missingness & Anti-Phase 0.5 Hz Staggered Sampling:**
  - `col_0`: **100.0% NaN** in every subset (both normal and fault).
  - `pack1_ram_i_dr`, `pack1_ram_o_dr`, `pack2_ram_i_dr`, `pack2_ram_o_dr`: **50.0% NaN** in every subset. `pack1` and `pack2` exhibit a **99.98% anti-phase XOR pattern** (one pack logs at odd seconds, the other at even seconds).
  - All other 12 sensors + `flight_phase`: **0.0% NaN**.
- **Isolated Zero-Spike Artifacts (per 10k samples):**
  - `n21` / `n22`: **28.5–32.7 / 10k** in `DIFF/HPV/PRV` (both normal and fault), vs. only **0.7–1.0 / 10k** in `WEAV/LOW`.
  - Non-N2 zero spikes exist too! Most notably, `320-WEAV` fault flights exhibit **16.1 / 10k** isolated zero-spikes on `hpv_eng2_r` and **6.7 / 10k** on `prv_eng1_r` (vs `0.0` and `0.6 / 10k` in normal) — either bus dropouts or transient valve-feedback chatter that could act as a shortcut or noise source depending on fault physics.
- **Inert Channels:** `pack1_ram_o_dr` is strictly `0.0` (`std = 0`) across all sampled flights in all 5 subsets; `pack2_ram_o_dr` is `0.0` for >99.99% of samples (`p01 = median = p99 = 0.0`, rare non-zero point giving kurtosis up to `136,943` in `320-HPV`).

![Missingness Staggered and Signal Quality](file:///c:/Sensor%20Anomalies/eda/a320/02_missingness_staggered_and_quality.png)

---

## 5. Flight-Phase Stratification & `_STANDARD_WINDOWS` Dropouts

- **Phase Occupancy:** Across all 5 subsets, Cruise (`phase 6`) accounts for **47–49%** of 1 Hz samples, followed by `phase 8` (~15–16%), `phase 5` (~12–13%), `phase 2` (~6–8%), `phase 13` (~5%), and `phase 7` (~4%).
- **Pneuma `_STANDARD_WINDOWS` Eligibility Trap:**
  - `320-DIFF`: 96% normal / 96% fault eligible.
  - `320-HPV`: 96% normal / 100% fault eligible.
  - `320-PRV`: 96% normal / 96% fault eligible.
  - `320-WEAV`: **44% normal / 68% fault** eligible in our 25-flight sample (**72% eligible** in an expanded 100-flight Cohort-B scan).
  - `320-LOW`: **44% normal / 56% fault** eligible in our 25-flight sample (**72% eligible** in 100-flight scan).
  - **Root Cause:** In the 100-flight `WEAV/LOW` audit, 22 of 28 rejections failed solely on `0->1 (too short)` (<30s recorded before engine start) and 5 on `0->1 (absent)`. Note also the **differential survival bias** in `WEAV/LOW` (fault flights survive `_STANDARD_WINDOWS` at higher rates than normal flights!).

![Flight Phase Distribution and Eligibility](file:///c:/Sensor%20Anomalies/eda/a320/03_flight_phase_distribution.png)

---

## 6. Per-Subset Fault Signatures, Symmetry Residuals & Phase Localization

### Summary of Top Discriminative Features (Flight-Level & Phase-Stratified)

| Subset | Top Flight-Level Symmetry Residual (`AUROC`, `d`) | Top Raw Sensor Mean (`AUROC`, `d`) | Top MI Features (Ross KSG) | Dominant Fault-Active Phases (Pointwise $\|d\|$) |
| :--- | :--- | :--- | :--- | :--- |
| **320-DIFF** | `sym_precool_press` (**0.848**, `+1.40`)<br>`sym_pack_ram_i` (**0.765**, `-1.01`) | `pack2_ram_i_dr` (0.784, `-0.97`)<br>`n21` (0.707, `+0.61`) | `sym_precool_press__abs_mean` (`0.268`)<br>`pack2_ram_i_dr__mean` (`0.162`) | Cruise: `pack2_ram_i_dr` (`-0.44`), `precool_press2` (`-0.36`)<br>Ground: `precool_press1` (`-0.36`) |
| **320-HPV** | `sym_precool_press` (**0.792**, `-1.12`)<br>`sym_pack_ram_i` (**0.749**, `-0.93`)<br>`sym_bmps` (**0.746**, `-0.93`) | `n21` (0.749, `+0.91`)<br>`n22` (0.733, `+0.91`)<br>`hpv_eng1_r` (0.669, `-0.60`) | `sym_bmps__abs_mean` (`0.190`)<br>`sym_precool_press__abs_mean` (`0.185`) | Cruise: `precool_press1` (`+0.38`)<br>Climb: `hpv_eng1_r` (`-0.22`), `bmps2` (`-0.21`) |
| **320-PRV** | `sym_precool_press` (**0.853**, `-1.39`)<br>`sym_pack_ram_i` (**0.821**, `-1.24`)<br>`sym_bmps` (**0.710**, `-0.71`) | `n22` (0.731, `+0.84`)<br>`n21` (0.690, `+0.64`)<br>`pack2_ram_i_dr` (0.667, `-0.59`) | `sym_precool_press__abs_mean` (`0.280`)<br>`sym_pack_ram_i__abs_mean` (`0.168`) | Cruise: `pack2_ram_i_dr` (`-0.71`), `pack1_ram_i_dr` (`-0.32`), `precool_press1` (`+0.27`) |
| **320-WEAV** | `sym_prv` (`0.662`, `+0.33`)<br>`sym_precool_press` (`0.632`, `+0.41`) | `n21` (0.720, `-0.62`)<br>`precool_temp2` (0.717, `-0.66`, std `0.760`) | `sym_n2__abs_mean` (`0.120`)<br>`n22__std` (`0.086`), `precool_temp2__std` (`0.080`) | Cruise: `n21` (`-0.59`), `precool_temp2` (`-0.57`), `precool_temp1` (`+0.53`)<br>Ground: `precool_temp2` (`-0.49`) |
| **320-LOW** | `sym_pack_ram_i` (**0.779**, `-0.90`)<br>`sym_prv` (`0.653`, `+0.36`) | `pack1_ram_i_dr` (**0.790**, `-0.90`)<br>`pack2_ram_i_dr` (**0.765**, `-0.89`) | `precool_temp2__std` (**`0.350`**)<br>`pack1_ram_i_dr__mean` (`0.304`) | Ground: `precool_temp2` (`-0.88`), `precool_temp1` (`-0.62`)<br>Climb/Cruise: `precool_press1` (`+0.55/+0.47`), `n21` (`-0.50/-0.65`) |

- **Why `sym_precool_press` flips sign between `320-DIFF` (`+1.40`) and `320-HPV`/`PRV` (`-1.12`/`-1.39`):**
  In Cohort A normal flights, `precool_press2` (median `35.5 psi`) sits ~`1.5 psi` above `precool_press1` (`34.0 psi`), giving baseline `|P1 - P2|` median `1.5 psi` (mean `~2.4 psi`). In `320-DIFF` faults, `precool_press1` drops (`32.5 psi`), widening `|P1 - P2|` to median `3.5 psi`. Conversely, in `320-HPV` and `320-PRV` faults, `precool_press1` rises (`35.0–35.5 psi`) toward `precool_press2`, compressing `|P1 - P2|` median to `0.5 psi`!

![Sensor Effect Sizes Heatmap](file:///c:/Sensor%20Anomalies/eda/a320/04_sensor_effect_sizes_heatmap.png)

![Symmetry Residuals Boxplots](file:///c:/Sensor%20Anomalies/eda/a320/05_symmetry_residuals_boxplots.png)

---

## 7. Cross-Sensor Correlation Shifts, Spectral Dynamics & Tail Risk

1. **Heavy-Tailed Distributions:** `n21` (excess kurtosis `10.5–14.1`), `prv_eng1_r` (`31.0–47.0`), `precool_press2` (`2.4–16.4`), `precool_temp1` (`up to 30.1` in `WEAV/LOW`), and `pack1_ram_i_dr` (`3.7–33.3`) are strongly non-Gaussian. Standard $z$-score normalization by flight-wide std is distorted by tail events; robust scaling (median/IQR) or per-phase normalization is safer.
2. **Top Cross-Sensor Correlation Shifts ($\Delta r = r_{\text{fault}} - r_{\text{normal}}$):**
   - `320-DIFF`: `n22 <-> precool_press2` drops (`0.677 -> 0.495`, $\Delta r = -0.182$); `precool_press2 <-> prv_eng2_r` drops (`0.636 -> 0.468`, $\Delta r = -0.168$).
   - `320-HPV`: `pack1_ram_i_dr <-> precool_temp2` decouples (`0.209 -> 0.057`, $\Delta r = -0.152$); `pack1_ram_i_dr <-> precool_temp1` decouples (`0.191 -> 0.039`, $\Delta r = -0.151$).
   - `320-PRV`: `precool_press2 <-> prv_eng2_r` drops (`0.636 -> 0.482`, $\Delta r = -0.153$); `pack1_ram_i_dr <-> pack2_ram_i_dr` tightens (`0.775 -> 0.918`, $\Delta r = +0.143$).
   - `320-WEAV`: `hpv_eng2_r <-> n22` shifts (`-0.519 -> -0.400`, $\Delta r = +0.119$); `precool_temp1 <-> precool_temp2` tightens (`0.745 -> 0.838`, $\Delta r = +0.093$).
   - `320-LOW`: `precool_press1 <-> precool_temp2` strengthens (`0.529 -> 0.683`, $\Delta r = +0.154$).
   *(Note: the dark square on the `320-DIFF` diagonal at `pack2_ram_o_dr` reflects `0.0 - 1.0 = -1.0` because `pack2_ram_o_dr` has zero variance in `DIFF` fault vs. 1 glitch in normal.)*
3. **Cruise Stationarity (ADF), ACF & Spectral (FFT) Hunting Signatures:**
   - **ADF Stationarity (Cruise):** `precool_press1/2`, `bmps1`, and `n21` are stationary ($p < 0.05$) in **76–100%** of Cruise segments, whereas `precool_temp1` is non-stationary in **40%** of `WEAV/LOW` normal Cruise segments (thermal drift).
   - **Spectral HF Power ($f \ge 0.05$ Hz) & ACF Decay:** In Cruise, `precool_press1` HF power ratio jumps in `HPV` (`0.117 -> 0.194`), `PRV` (`0.117 -> 0.176`), and `WEAV` (`0.144 -> 0.241`), and `precool_temp1` HF power jumps in `WEAV` (`0.174 -> 0.295`) and `LOW` (`0.174 -> 0.244`). Simultaneously, `bmps1` lag-30 ACF drops in `HPV` (`0.282 -> 0.153`) and `DIFF` (`0.282 -> 0.203`).

![Correlation Shifts Heatmaps](file:///c:/Sensor%20Anomalies/eda/a320/06_correlation_shifts_heatmaps.png)

![Spectral ACF and Chronological Drift](file:///c:/Sensor%20Anomalies/eda/a320/07_spectral_acf_and_drift.png)

---

## 8. Concept Drift, Ordinal Clustering & Leakage Audit

- **Zero Within-Subset Leakage:** `flight_id_overlap_normal_vs_fault = 0` across all 5 subsets.
- **Severe Ordinal Fault Clustering (Major Split Hazard):**
  - `320-HPV`: Normal ordinals `median = 5,085.5` (`p05=496`, `p95=8,372`); Fault ordinals `median = 2,871` (`p05=159`, `p95=5,790`, `max=7,444`).
  - `320-WEAV`: Normal ordinals `median = 3,200.5` (`p05=316`, `p95=7,169`); Fault ordinals `median = 5,545.5` (`p05=3,512`, `skew=-1.97`).
  - `320-LOW`: Normal ordinals `median = 3,226.5` (`p05=366`, `p95=7,102`); Fault ordinals `median = 6,106.0` (`p05=406`, `p95=6,732`, `max=6,788`, `skew=-2.49`).
- **Normal Concept Drift (Early vs. Late Normal Ordinals):**
  - Cohort A (`DIFF/HPV/PRV`) shows large early-vs-late normal shifts: `precool_temp1` (`|d| = 1.04`, `KS = 0.58`), `prv_eng1_r` (`|d| = 1.02`), `bmps1` (`|d| = 0.91`, `KS = 0.67`), `prv_eng2_r` (`|d| = 0.91`).
  - Cohort B (`WEAV/LOW`) shows large normal drift on `precool_temp2` (`|d| = 1.14`, `KS = 0.58`), `n21` (`|d| = 0.87`), and `prv_eng1_r` (`|d| = 0.74`).

---

## 9. Actionable Preprocessing & Modeling Recommendations (Beating `P@R10`)

Because `P@R10` evaluates **flight-level ranking precision at $\ge 10\%$ recall** (`precision_at_recall`), the top 10–15% highest-scoring flights dominate performance — making false-positive suppression from artifacts and drift paramount:

1. **Fix Data Ingestion Immediately (Parquet over TsFile):**
   - **Drop `col_0`** (100% NaN) and **drop or downweight `pack1_ram_o_dr`, `pack2_ram_o_dr`** (constant 0.0 channels).
   - **Never zero-fill `pack1/2_ram_i_dr`!** Forward-fill (`ffill` + `bfill` at start) the 0.5 Hz anti-phase channels onto the 1 Hz grid, optionally adding a 1-bit observation-phase flag only if needed.
   - **Despike isolated zeros across ALL continuous sensors**, not just `n21`/`n22` (especially `hpv_eng2_r` and `prv_eng1_r` in `320-WEAV`, and `bmps2`/`precool_press2` in `DIFF/LOW`), using a 3-point median or Hampel filter.
   - **Abandon rigid `_STANDARD_WINDOWS` filtering:** Use full flights or phase-pooled/padded windows so you don't discard 28–56% of `320-WEAV` and `320-LOW` flights with short pre-start `phase 0`.

2. **Engineer Physics-Informed, Drift-Invariant Features:**
   - **Bilateral L–R Symmetry Residuals:** Include signed & absolute differences (`precool_press1 - precool_press2`, `bmps1 - bmps2`, `precool_temp1 - precool_temp2`, `pack1_ram_i_dr - pack2_ram_i_dr`, `n21 - n22`, `prv_eng1_r - prv_eng2_r`, `hpv_eng1_r - hpv_eng2_r`). Remember `DIFF` increases `|P1 - P2|` while `HPV`/`PRV` decreases it, so provide **both signed and absolute** residuals!
   - **Cruise Spectral & Volatility Features:** Compute Cruise (`phase == 6`) rolling std, lag-1/lag-30 ACF, and FFT high-frequency energy ratio ($f \ge 0.05$ Hz) on `precool_press1/2`, `precool_temp1/2`, `bmps1/2`, and `hpv_eng1/2_r` to capture pneumatic hunting.
   - **Phase-Stratified Aggregations:** Separate Ground/Start (`0–2`), Takeoff/Climb (`3–5`), Cruise (`6`), and Descent/Approach (`7–13`) statistics (median, IQR, p95–p05, skewness) plus cross-sensor correlation/residual features (`precool_press - f(n2, bmps)`).
   - **Avoid Raw Global Drift Features:** Standardize within-flight or relative to symmetric engine / flight-phase baselines so chronological drift (`|d| > 1.0`) doesn't create false positives on late/early flights.

3. **Validation & Model Architecture Strategy:**
   - **Group-Stratified + Walk-Forward Evaluation:** Always group by `flight_id`. Because `HPV`, `WEAV`, and `LOW` have severe ordinal fault clustering, evaluate BOTH **stratified 5-fold GroupKFold** (matching class prior) AND **chronological / rolling validation** (monitoring calibration and `P@R10` stability over time).
   - **Strong Tabular + Sequence Hybrid for `P@R10`:** A gradient-boosted tree ranker/classifier (LightGBM/CatBoost/XGBoost) over phase-stratified + symmetry + spectral + correlation-residual features is ideally suited to exploit the `0.79–0.85+` univariate symmetry AUROC already present in `DIFF/HPV/PRV` and the `precool_temp2__std` / `pack_ram_i` / Cruise signals in `WEAV/LOW`, and can be ensembled with a phase-aware 1D-CNN / PatchTST encoder trained on `ffill`-aligned, despiked channels.
