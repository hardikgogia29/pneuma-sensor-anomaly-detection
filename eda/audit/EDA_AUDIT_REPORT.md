# Pneuma Aviation Sensor Anomaly Detection — Independent EDA Re-Audit & Real-Time Streaming Evaluation Protocol

**Audit Scope:** Full code & report audit of all 4 aircraft EDAs ([run_eda_a320.py](file:///c:/Sensor%20Anomalies/eda/run_eda_a320.py), [run_eda_a321.py](file:///c:/Sensor%20Anomalies/eda/run_eda_a321.py), [run_eda_b777.py](file:///c:/Sensor%20Anomalies/eda/run_eda_b777.py), [run_eda_b787.py](file:///c:/Sensor%20Anomalies/eda/run_eda_b787.py)), full 108-shard Parquet structural verification (**74,633 flights**, **987,871,816 rows**), large-scale re-verification across **1,800 streamed flights** (`100 normal + 100 fault_warning` per subset × 9 subsets) + **1,000-flight** A320 Cohort-A stress check + **6,400-flight** B777 sentinel scan, and exact specification of the **real-time onboard 1 Hz streaming test protocol**.

**Reproducible Audit Script:** [run_eda_audit.py](file:///c:/Sensor%20Anomalies/eda/run_eda_audit.py)  
**Machine-Readable Audit Results:** [eda_audit.json](file:///c:/Sensor%20Anomalies/eda/audit/eda_audit.json)

---

## 1. Executive Audit Verdict: What Passed, What Shifted, and What Failed

| Claim / Finding | Original EDA Report | Independent Re-Audit (`N=108 shards` / `1,800` / `1,000` flights) | Verdict |
| :--- | :--- | :--- | :--- |
| **`1 row group = 1 flight` & zero leakage** | Claimed across all 4 EDAs (with incomplete cross-shard checks in A321/B787 scripts) | Confirmed across **108/108 shards, 74,633 RGs, 987.87M rows**: `0` multi-flight RGs, `0` within-class duplicate `flight_id`s, `0` `N∩F` overlaps | **PASSED** |
| **Strict 1 Hz timestamp monotonicity** | `0` non-1s steps (A320/A321); tiny `dt_non1s` in B777/B787 | `0` backward jumps & `0` duplicate timestamps across all `1,800` flights (`24.59M` rows). **New finding:** `200/200` `777-PRSOV` flights end with one **`0.9375 s`** (`937.5 ms`) final step (`n_rows-2 -> n_rows-1`); `2/200` `787-CAC` flights have `>1s` gaps | **PASSED (with caveats)** |
| **`col_0` is 100% NaN** | `100%` NaN across all 9 subsets | `min_null_frac = 1.0` across all `1,800` flights in all 9 subsets | **PASSED** |
| **A320 `320-DIFF` `sym_precool_press`** | `AUROC = 0.848, d = +1.40` (`N=25+25`) | `AUROC = 0.8258` (`[0.7669, 0.8820]`, `d=+1.318`) at `N=200`; **`0.8487`** (`[0.8249, 0.8721]`, `d=+0.891`) at **`N=1,000`** | **PASSED** |
| **A320 `320-HPV` & `320-PRV` `sym_precool_press`** | `HPV: AUROC = 0.792 (d=-1.12)`; `PRV: AUROC = 0.853 (d=-1.39)` (`N=25+25`) | **`320-HPV`: `AUROC = 0.5215` (`d=-0.097`)**; **`320-PRV`: `AUROC = 0.5455` (`d=-0.152`)** at **`N=500+500`** (`1,000` flights each) | **FAILED (Small-N artifact)** |
| **A320 `320-WEAV` & `320-LOW` signals & eligibility** | `WEAV n21 AUROC=0.720`; `LOW sym_pack_ram_i=0.779`; `_STANDARD_WINDOWS = 44%` (`N=25+25`) | `WEAV n21` drops to **`0.5525`** (`precool_temp2_std=0.611`); `LOW sym_pack_ram_i` = **`0.7083`** (`precool_temp2_std=0.707`); `_STANDARD_WINDOWS` = **`70% N / 74% F` (`WEAV`), `70% N / 67% F` (`LOW`)** | **SHIFTED / PARTIAL FAIL** |
| **A320 normal chronological drift** | `|d| = 0.74 – 1.14` (`12 vs 13` normal flights!) | `|d| = 0.11 – 0.36` (Cohort A) and `0.01 – 0.51` (Cohort B) at `50 vs 50` normal flights | **FAILED (Overstated by N=25)** |
| **A321 `321-DIFF` `sym_precool_press` & contemporaneity** | `d = +1.02` (`N=400+400`) | `AUROC = 0.7924` (`[0.7256, 0.8556]`, `d=+1.180`) overall; **`0.7520` (`d=+0.945`)** on contemporaneous `ordinal <= 4309` | **PASSED** |
| **A321 `321-DIFF` `pack_ram_i` symmetry & correlation** | `r_norm = 0.204, r_fault = 0.277`; `d_abs = -0.188` | **Code bug:** missing `ffill` evaluated on only `140` overlapping rows (`100` in audit)! Fixed causal `ffill`: **`r_norm = 0.858, r_fault = 0.803`**, `sym_pack_ram_i AUROC = 0.581 (d=+0.363)` | **FAILED (Missing ffill bug)** |
| **A321 `321-WEAV` `prv_eng1_r` `7.365×` & `321-DIFF` `pack1` `3.675×` Cruise HF PSD** | `321-WEAV prv_eng1_r HF = 7.365×`; `321-DIFF pack1 HF = 3.675×` | **Code bug:** `slice(cruise_idx[0], cruise_idx[2048])` leaked non-Cruise phases into Welch PSD. Contiguous Cruise: `prv_eng1_r` HF = **`0.0` in both classes**; `321-DIFF pack1` ratio = **`0.905×`** (`321-WEAV bmps1 = 1.36×` holds) | **FAILED (Slice bug)** |
| **B777 `4095.0` sentinel & `dp` Climb/Cruise sign flip** | `28/5,600 N` (`708 > 500`), `10/800 F` (`303 == 4095`); Climb `+d`, Cruise `-d` | Exact match on all `6,400` flights (`28 N / 10 F`, `708 / 303` rows); `climb5 dp_r d=+0.370`, `cruise dp_r d=-0.536`, `cruise sym_dp d=+0.604` | **PASSED** |
| **B777 `P@R10` on balanced sample** | `mean_dp_r=0.588, cruise_sym_e6004=0.690, mean_dp_l=0.800` (`50%` balanced) | At true **`12.5%` prevalence**, `mean_dp_r` = `0.5882` (vs `0.9091` balanced) and `cruise_sym_e6004` collapses from `0.5556` to **`0.1515`** (near `0.125` random) | **SHIFTED (Prevalence trap)** |
| **B787 Right-Pack offline drift (`Q1->Q4`)** | `R1/R2` offline rises `0–6%` (Q1) $\to$ `32–45%` (Q3–Q4) | `R1` offline rises `8%` (Q1) $\to$ `32%` (Q3) $\to$ `40%` (Q4); `R2` rises `4%` (Q1) $\to$ `48%` (Q4) | **PASSED** |
| **B787 Cruise `L1_rpm <-> L2_surge` (`Δr=-1.13`) & `L1_rpm <-> L2_rpm` (`Δr=-0.90`) collapse** | Reported as headline Cruise coupling breakdown (`+0.463 -> -0.664`, `+0.989 -> +0.094`) | **Mixture artifact:** caused by pooling `1–2%` offline (`rpm=0`) Left-CAC flights. On **active CACs (`rpm > 5000`)**, `L1_rpm <-> L2_rpm` = **`0.9998` vs `0.9999`** and `L1_rpm <-> L2_surge` = **`-0.1553` vs `-0.1747`** (`Δr = -0.019`!) | **FAILED (Offline-CAC mixture artifact)** |

![Signal Re-Verification and EDA Bug Discrepancies](file:///c:/Sensor%20Anomalies/eda/audit/audit_fig01_signal_reverification_and_bugs.png)

---

## 2. Detailed Code & Methodology Audit of the 4 Original EDAs

### 2.1 Bugs & Flaws Found in `run_eda_a320.py` / `EDA_REPORT_A320.md`
1. **Severe Small-Sample Fragility (`N = 25 normal + 25 fault` per subset) + Symmetric AUROC Upward Bias:**
   - [run_eda_a320.py](file:///c:/Sensor%20Anomalies/eda/run_eda_a320.py#L993) defaulted to `samples_per_label=25` (only 50 flights/subset, vs. 400–800 flights/subset in A321/B777/B787), and `separation_metrics` ([L159](file:///c:/Sensor%20Anomalies/eda/run_eda_a320.py#L159)) reported `max(auc, 1.0 - auc)` as `auroc`. Under the null at $N=25+25$ ($\text{SE}_{\text{AUC}} \approx 0.082$), folding `AUC` around `0.50` creates a structural positive bias ($\mathbb{E}[\max(U, 1-U)] \approx 0.565$).
   - **Catastrophic False Positive in `320-HPV` & `320-PRV`:** In `eda_a320.json`, the 25 sampled normal flights of Cohort A happened to contain extreme `|P1 - P2|` tail excursions (`p99 = 32.5 psi`, `max = 199.0 psi`, pulling normal mean `|P1 - P2|` to `2.32 psi` vs. the true population normal mean of **`1.557 psi`** at $N=500$). That single sampling fluke inflated `sym_precool_press` to `AUROC = 0.792 (d = -1.12)` on `320-HPV` and `0.853 (d = -1.39)` on `320-PRV`. At `N = 500 + 500`, **`320-HPV` is `AUROC = 0.5215 (95% CI [0.483, 0.555], d = -0.097)`** and **`320-PRV` is `AUROC = 0.5455 (95% CI [0.509, 0.578], d = -0.152)`**, while **`320-DIFF` genuinely holds at `AUROC = 0.8487 (95% CI [0.825, 0.872], d = +0.891)`**.
   - **Inflated Normal Drift (`12 vs 13` flights):** [L650–660](file:///c:/Sensor%20Anomalies/eda/run_eda_a320.py#L650-L660) split 25 normal flights in half (`12 vs 13`) and reported normal drift up to `|d| = 1.04` (`precool_temp1`) and `1.02` (`prv_eng1_r`) in Cohort A, and `1.14` (`precool_temp2`) in Cohort B. At `50 vs 50` normal flights, true drift is modest: `|d| = 0.349` (`precool_temp1`), `0.108` (`prv_eng1_r`), `0.355` (`bmps1`) in Cohort A, and `0.430` (`precool_temp2`), `0.514` (`n21`) in Cohort B.
   - **Overstated `_STANDARD_WINDOWS` Attrition in `320-WEAV/LOW`:** The `N=25` sample reported `44% normal` eligibility (`68% fault` in WEAV, `56%` in LOW), suggesting severe differential survival bias. At `N = 200`, eligibility is **`70.0% N / 74.0% F` (`320-WEAV`)** and **`70.0% N / 67.0% F` (`320-LOW`)**, matching the report's own 100-flight follow-up (`72%`) with negligible class-survival skew.
2. **Shard-Order Sampling & `fillna(0.0)` before KSG MI:**
   - [sample_flights_from_rgs](file:///c:/Sensor%20Anomalies/eda/run_eda_a320.py#L292-L313) sampled by Parquet shard/row-group index rather than `sample_XXXXXX` ordinal; [L547](file:///c:/Sensor%20Anomalies/eda/run_eda_a320.py#L547) applied `.fillna(0.0)` before KSG MI; [L90](file:///c:/Sensor%20Anomalies/eda/run_eda_a320.py#L90) used `re.search(r"(\d+)")` instead of `(\d+)$`.
3. **Cohort A/B Normal Pool Identity Subtlety:**
   - `EDA_REPORT_A320.md` checked only sorted row-count multisets (`6,186` and `6,300` flights). Our audit found that **`flight_id` sets are NOT equal across subsets** (`sample_000012` in `320-DIFF` normal is missing from `320-HPV` normal because each subset independently numbers `sample_000001..N` across its own combined normal+fault pool). However, matching unique-row-count normal flights across `320-DIFF`/`HPV`/`PRV` and `320-WEAV`/`LOW` yields **5/5 exact sensor-value matches**—proving the underlying normal recordings are identical, only re-indexed per subset!

### 2.2 Bugs Found in `run_eda_a321.py` / `EDA_REPORT_A321.md`
1. **Critical Bug — Missing Forward-Fill on Staggered 0.5 Hz Ram-Air Doors (`L353`, `L517–518`, `L538–539`):**
   - In `321-DIFF`, `pack1_ram_i_dr` and `pack2_ram_i_dr` alternate at 0.5 Hz (`xor_stagger_frac = 99.98%`). Because `run_eda_a321.py` computed `df[c1] - df[c2]` and `.corr()` **without forward-filling**, `eda_a321.json` evaluated `321-DIFF` `pack_ram_i` symmetry on only **`140` non-null overlap rows out of `3,258,484` total pooled rows (`0.0043%`)**!
   - Re-Audit fix (causal `ffill`): `321-DIFF` `pack1 <-> pack2` correlation jumps from the bogus `0.151 N / 0.209 F` (no-ffill, 100 rows) to **`0.8580 N / 0.8034 F`**, and `sym_pack_ram_i` separates classes at **`AUROC = 0.5812 (d = +0.3632)`** instead of `d = -0.137`.
2. **Critical Bug — Non-Contiguous Cruise Slice in Welch PSD (`L368–373`):**
   - [run_eda_a321.py L371](file:///c:/Sensor%20Anomalies/eda/run_eda_a321.py#L371) used `seg_slice = slice(int(cruise_idx[0]), int(cruise_idx[min(cruise_idx.size - 1, 2048)]))`. Whenever a flight briefly exited and re-entered Cruise (`phase 6`), `seg_slice` swept **non-Cruise climb/descent transitions** into the Welch PSD! Furthermore, `.interpolate(limit_direction="both")` linearly interpolated 0.5 Hz NaNs in `321-DIFF`.
   - **Impact:** In `321-WEAV`, `prv_eng1_r` is constant `1.0` during true contiguous Cruise (`HF power = 0.0` in both classes!). The headline **`7.365×` HF jump** (`hf_share 0.041 -> 0.657`) in `EDA_REPORT_A321.md` was a phantom ratio from non-Cruise valve transitions leaking into `seg_slice` (in our audit, the buggy slice yielded `2,251,426×` from dividing near-zeros). Likewise, `321-DIFF` `pack1_ram_i_dr` HF power ratio drops from `3.675×` to **`0.905×`** on contiguous Cruise blocks with causal `ffill`. (By contrast, `321-WEAV` `bmps1` HF amplification holds at **`1.360×`**.)
3. **Incomplete `1 RG = 1 Flight` Verification (`L111`, `L131`):**
   - Checked only `len({r["flight_id"]})` per shard using the first row of each row group—never checked within-RG purity or cross-shard duplicates.

### 2.3 Flaws Found in `run_eda_b787.py` / `EDA_REPORT_B787.md`
1. **Critical Artifact — Pooled Unmasked Cruise Correlations (`L815–829`):**
   - `EDA_REPORT_B787.md` headlined a dramatic Cruise correlation collapse: `L1_rpm <-> L2_surge` flipping from `+0.4634` to `-0.6637` (`Δr = -1.1271`), `L1_rpm <-> L2_rpm` collapsing from `+0.9889` to `+0.0939` (`Δr = -0.8950`), and `L2_temp <-> L_packT` jumping from `+0.0225` to `+0.6304` (`Δr = +0.6079`).
   - **Audit Proof:** Because `L1` or `L2` is offline/frozen (`rpm = 0`) in `1–2%` of flights, pooling `80` flights into a single unmasked Pearson matrix lets 1–3 offline-CAC flights act as massive `(0, 35000)` lever arms! Conditioning strictly on **active Left CACs (`L1_rpm > 5000 & L2_rpm > 5000`)** completely removes the effect:
     - `L1_rpm <-> L2_rpm`: **`0.9998` (N) vs `0.9999` (F)** (zero collapse; within-flight median = `0.9999` vs `0.9999`).
     - `L1_rpm <-> L2_surge`: **`-0.1553` (N) vs `-0.1747` (F)** (`Δr = -0.0194`; no sign flip!).
     - `L2_temp <-> L_packT`: **`+0.6781` (N) vs `+0.6187` (F)** (`Δr = -0.0594`).
2. **Timestep vs Flight-Level Effect Dilution & Unit Mixing:**
   - Flight-level `cruise_l2_temp` (`AUROC = 0.518, d = -0.040`) and `descent_l2_pres` (`AUROC = 0.528, d = +0.011`) at `N=100+100` are substantially weaker than the pooled `80+80` timestep $d$ (`+0.468`, `+0.470`) highlighted in the report.
   - `total_parquet_gb` in `run_eda_b787.py` ([L423](file:///c:/Sensor%20Anomalies/eda/run_eda_b787.py#L423)) divided by decimal `1e9` (`9.5415 GB`), whereas `run_eda_a320.py` and `run_eda_b777.py` divided by binary `1024**3` (`GiB`, where `787-CAC` is `8.8862 GiB`). Also [L430](file:///c:/Sensor%20Anomalies/eda/run_eda_b787.py#L430) checked `num_row_groups == num_unique_flights` only per shard using row 0 of each RG.

### 2.4 Flaws Found in `run_eda_b777.py` / `EDA_REPORT_B777.md`
1. **Balanced-50% `P@R10` Inflation + In-Sample Direction Leakage (`L908–925`):**
   - `run_eda_b777.py` computed `P@R10` (`first_crossing`) on a `200N + 200F` (`50%` positive rate) sample after selecting feature sign from `auroc_signed >= 0.5` on the same sample, reporting `mean_dp_r = 0.5882`, `cruise_sym_e6004 = 0.6897`, `mean_dp_l = 0.8000`.
   - When evaluated at `777-PRSOV`'s **true `12.50%` fault prevalence**, `mean_dp_r` drops from `0.9091` (at `N=100+100` balanced) to **`0.5882`**, `cruise_mean_dp_r` drops from `0.8333` to **`0.4167`**, and `cruise_sym_e6004_abs_mean` collapses from `0.5556` to **`0.1515`** (barely above the `0.125` random baseline!).
2. **Unscripted Full-Cohort `4095` Claim & i.i.d. Timestep `p`-values:**
   - The 6,400-flight `4095.0` scan reported in `EDA_REPORT_B777.md` L77–79 was not included in `run_eda_b777.py` (our audit script now reproduces and confirms those exact counts: `28 N / 10 F` flights, `708 / 303` rows).
   - Across all 4 scripts, pooled timestep `ks_2samp` / `mannwhitneyu` p-values (`0.0`) treat autocorrelated 1 Hz rows as independent samples.

---

## 3. Large-Scale Verification & Label Semantics Findings

### 3.1 Full 108-Shard Structural & Timestamp Audit
- **108/108 shards (`74,633` flights, `987,871,816` rows, `15.73 GiB` / `16.89 GB`):** `100%` pass `1 row group = 1 unique flight`, `0` multi-flight RGs, `0` duplicate `flight_id`s within `normal` or `fault_warning`, `0` `N∩F` overlaps, `1` schema variant per subset.
- **Timestamp Integrity across `1,800` flights (`24,592,624` rows):**
  - `0` backward jumps (`dt < 0`) and `0` duplicate timestamps (`dt == 0`) anywhere.
  - All 7 Airbus subsets (`1,400` flights): `100.0%` exact `dt = 1,000,000,000 ns` (`0` non-1s steps).
  - **`777-PRSOV` (`200/200` flights):** Every flight ends with **exactly one `0.9375 s` (`937,500,000 ns` = `15/16 s`) step** at the final index `[n_rows - 2 -> n_rows - 1]` (16 Hz sub-frame truncation at recording end).
  - **`787-CAC` (`2/200` flights):** `2` gaps `> 1 s` across `200` flights (`0` backward/duplicate steps).

### 3.2 Label Semantics & Within-Flight Temporal Localization (`Early` vs `Mid` vs `Late`)
- **Strict Flight-Level Binary Labels:** Across all **1,800** flights, `flights_mixed_labels = 0` (`label` is constant `0` or `1` from index `0` to `n_rows - 1`). There are **no** ground-truth timestep onset annotations.
- **Empirical Within-Flight Localization** (comparing `Early [0–20%)`, `Mid [30–70%)`, `Late [80–100%]`, plus Cruise-only `cr_early / cr_mid / cr_late`):
  - **`320-DIFF` & `321-DIFF` (`sym_precool_press`):** Fault asymmetry is **present from initial takeoff/early flight through late cruise** (`320-DIFF`: Early $d=+1.634$, Mid $d=+1.917$, Cruise-Late $d=+1.706$; `321-DIFF`: Early $d=+1.469$, Mid $d=+1.626$, Cruise-Late $d=+1.575$), dropping to $d \approx +0.11\text{–}0.12$ only during final descent/landing/shutdown (`Late 80–100%`) when bleed pressures drop to ambient.
  - **`777-PRSOV` (`dp_r` & `sym_dp`):** `dp_r` divergence **builds during Cruise**, from `cr_early` ($d=-0.153$) to `cr_mid` ($d=-0.683, \text{AUROC}=0.686$) and `cr_late` ($d=-0.628$), while `sym_dp` (`|dp_l - dp_r|`) stays elevated across Cruise (`cr_early +0.532`, `cr_mid +0.592`, `cr_late +0.497`).
  - **`320-LOW` & `321-WEAV` (`pack1_ram_i_dr`):** Present **throughout the flight** from `Early` (`320-LOW`: $d=-0.817, \text{AUROC}=0.716$; `321-WEAV`: $d=-0.555, \text{AUROC}=0.625$) through `Cruise` ($d=-0.50\text{ to }-0.27$ and $-0.53\text{ to }-0.45$).
  - **`787-CAC`:** Subtle throughout (`R1_surge` Early $d=-0.330$ $\to$ Late $-0.174$; `abs_L1_L2_temp` Early $+0.131$ $\to$ Late $+0.261$).

![Within-Flight Temporal Localization](file:///c:/Sensor%20Anomalies/eda/audit/audit_fig02_within_flight_temporal_localization.png)

---

## 4. Finalized Real-Time On-Board Streaming Test Protocol

### 4.1 Why Pneuma's Baseline Evaluation Violates Real-Time Causality
Inspecting [pneuma_tsfile.py](file:///c:/Sensor%20Anomalies/Pneuma/data_provider/pneuma_tsfile.py), [data_loader.py](file:///c:/Sensor%20Anomalies/Pneuma/data_provider/data_loader.py), and [exp_anomaly_detection.py](file:///c:/Sensor%20Anomalies/Pneuma/exp/exp_anomaly_detection.py) reveals 4 non-causal / deployment-breaking behaviors in Pneuma's baseline (`QARCompactAnomalyDataset`):
1. **Whole-Flight Lookahead & Resampling:** `_flight_window()` waits until landing to detect 9 phase transitions (`_STANDARD_WINDOWS`), then `QARCompactAnomalyDataset._resample()` downsamples the entire variable-length flight to fixed `win_size = 200` via `np.linspace(0, t_len - 1, 200)`.
2. **Whole-Flight Future-Leaking Normalization:** `_flight_window(..., normalize=True)` subtracts the **entire flight's mean** and divides by the **entire flight's std**, leaking cruise/descent distributions into takeoff inference and zeroing/exploding offline 787 CAC channels.
3. **Artifact Injection (`na_value=0`):** Zero-filling 0.5 Hz anti-phase ram-air doors injects synthetic 0.5 Hz square waves into 4 of 16 Airbus channels (`320-*`, `321-DIFF`).
4. **Non-Streaming Evaluation (`adjustment()` + Prevalence/Split Traps):** Point-adjust (`PA`) inflates scores on `level='point'`, and `321-WEAV` swaps the ranking rule to `best_precision` while `321-DIFF` / `787-CAC` / `777-PRSOV` suffer from chronological covariate shift and class clustering.

---

### 4.2 Exact Causal On-Board Streaming Architecture (1 Hz Frame-by-Frame)

An onboard detector receives a single 1 Hz telemetry frame $\mathbf{x}_t \in \mathbb{R}^{C}$ (plus timestamp $t_{\text{ns}}$ and `flight_phase_t`) sequentially for $t = 0, 1, \dots, T-1$ within a flight:

1. **Per-Flight State Initialization & Gap Handling:**
   - At $t = 0$ of each flight, initialize causal rolling ring buffers of max history $W_{\max}$ (e.g., `256 s` for spectral/ACF features, `30 s` for local volatility/correlation, `3 s` for causal despiking).
   - **Warm-up:** No alert is emitted during the initial causal warm-up $t < W_{\min}$ (e.g., $W_{\min} = 60\text{ s}$).
   - **Timestamp `dt` Watchdog:** Compute $\Delta t_t = (t_{\text{ns}, t} - t_{\text{ns}, t-1}) / 10^9$. Ignore `777-PRSOV`'s benign final `0.9375 s` step (or resample only if $\Delta t_t > 2\text{ s}$); if $\Delta t_t > 5\text{ s}$ (rare `787-CAC` gaps), reset derivative/PSD/EMA buffers and re-warm for `30 s` rather than computing corrupted finite differences.

2. **Strictly Causal Preprocessing & Validity Masking (Frame $t$ Only):**
   - **Channel Selection:** Drop `col_0` (100% NaN across all 9 subsets) and drop or exclude inert `pack1_ram_o_dr`, `pack2_ram_o_dr` on Airbus subsets.
   - **Causal 0.5 Hz Stagger Alignment (A320 & `321-DIFF`):** Maintain a per-channel last-valid register $v_{c, t} = x_{c, t}$ if finite else $v_{c, t-1}$ (**strictly `ffill`, NEVER `bfill`**). Before the first valid reading ($t < 2\text{ s}$), set `valid_mask[c, t] = 0` and impute to phase-0 training median. Emit a binary `is_updated_c,t` flag if staleness exceeds `3 s`.
   - **Causal Phase Normalization (`321-WEAV`):** Convert raw `flight_phase_t` causally via $p_t = \lfloor \text{clip}(\text{flight\_phase}_t, 0, 15) + 0.5 \rfloor$ so fractional interpolated phases (`0.1875`, `6.375`) map cleanly to `{0..13}`.
   - **Causal Despiking & `4095.0` Sentinel Sanitization:**
     - Maintain a 3-point causal buffer $[x_{c, t-2}, x_{c, t-1}, x_{c, t}]$.
     - **B777 `4095` Sentinel:** If `e60031500*` or `e60041500*` $> 250.0\text{ psi}$, set binary indicator `is_sentinel_4095_t = 1` and replace continuous model input causally with `last_valid_lt_250` (clipped `[0, 250]`).
     - **Isolated Zero-Spike Guard:** On continuous Airbus/B777/B787 sensors (`n21/22`, `hpv`, `prv`, `bmps`, `precool_press`), if $x_{c, t} = 0$ immediately following $x_{c, t-1} > \theta_{\text{min}}$ (e.g., `10% N2` or `10 psi`) while airborne (`p_t >= 3`), hold `last_valid` for 1 tick (`t`) before confirming a real drop at `t+1` (1-second causal glitch hold) and record `is_zero_glitch_t = 1`.
   - **B787 Active-CAC Masking:** Compute causal compressor active mask $m_{u, t} = \mathbb{I}[\text{rpm}_{u, t} > 5000]$ for $u \in \{\text{L1, L2, R1, R2}\}$. Never divide offline channels by near-zero window std; compute 4-way dispersion (`std4`, `range4`) and intra-pack residuals (`|L1 - L2|`, `|R1 - R2|`) **only across currently active units** ($\sum m_{u, t} \ge 2$).
   - **Leakage-Free Causal Scaling:** Standardize features at frame $t$ using **frozen `Train`-only phase-conditioned robust scalers** $(\text{median}_{c, p}, \text{IQR}_{c, p})$ (fitted on `Normal Train` active timesteps only, upweighting recent normal flights in `Train`/`Val` to counter `787-CAC` and `777-PRSOV` drift). **Zero future frames and zero whole-flight statistics are permitted.**

3. **Causal Sliding-Window Inference & Physics Residual Computation:**
   - At each 1 Hz step $t \ge W_{\min}$, extract the trailing causal window $\mathbf{X}_{t-W+1 : t}$ ($W \in \{60, 120, 256\}\text{ s}$, stride `1 s`):
     - Causal bilateral symmetry residuals (`|E1 - E2|`, signed `E1 - E2`, B777 `dp_l/r`, B787 active-masked 4-way spread);
     - Causal trailing 30 s volatility (`std_30s`) & trailing correlation / predictive residual errors;
     - Causal trailing Welch/FFT high-frequency bandpower ($f \ge 0.05\text{ Hz}$) when the trailing `128–256 s` buffer lies inside a single steady flight phase (e.g., Cruise `p_t == 6`).

4. **Streaming Alerting Logic, Hysteresis & Phase Gating:**
   - Map raw model output $s_t$ through a **causal Exponential Moving Average** $\tilde{s}_t = \alpha s_t + (1-\alpha)\tilde{s}_{t-1}$ (e.g., $\alpha = 2/(15+1)$, ~15 s smoothing) or **causal $k$-of-$m$ persistence trigger** (alert latches only if $s_\tau > \tau_{\text{deploy}}$ for at least $k = 10$ of the last $m = 15$ seconds).
   - **Phase Gating:** Gate alerting by operational regime (`p_t in {2..11}` for airborne pneumatic faults; include `{0..13}` only for ground/pack-door faults like `320-LOW`) to avoid taxi/shutdown boundary spikes (`Late 80–100%` in `320-DIFF`/`321-DIFF`).
   - **Causal Flight-Level Ranking Score:** At any time $t$, the flight's cumulative anomaly score is $S_{\text{flight}}(t) = \max_{\tau \le t} \tilde{s}_\tau$ (or causal trimmed top-$q\%$ exceedance above a baseline floor up to $t$), evaluated at landing $t = T - 1$. Notice $S_{\text{flight}}(t)$ is monotonically causal at every second $t$.

---

### 4.3 Exact Streaming Evaluation Metrics & Split Governance

| Metric | Mathematical Definition & Exact Protocol | Purpose / Why Required |
| :--- | :--- | :--- |
| **`P@R10` (Natural Prevalence, Chronological + Contemporaneous)** | Precision at the **first descending-score threshold** reaching $\ge 10\%$ flight-level recall (`first_crossing`, tied-score safe per [benchmark_metrics.py](file:///c:/Sensor%20Anomalies/Pneuma/utils/benchmark_metrics.py)) on the **natural test class ratio** (never 50%-balanced!). Report `best_precision` only as a secondary diagnostic on `321-WEAV`. **Mandatory:** Also report `P@R10` on contemporaneous normal cohorts (`321-DIFF` `ord <= 4309`, `320-LOW` `<= 6788`, `320-HPV` `<= 7444`, `787-CAC` `>= 2006`) so era-drift shortcuts cannot pass. | Measures real maintenance triage precision at the top 10% of flagged fault flights under true fleet base rates (`12.3%–28.7%`). |
| **Flight-Level `AUROC` & `AUPRC`** | Standard rank-based ROC-AUC (signed, directional, **not** `max(auc, 1-auc)`!) and Average Precision on $S_{\text{flight}}(T)$ at natural test prevalence. | Measures full-ranking quality and precision-recall area under class imbalance. |
| **Frame / Window `VUS-PR`** | Volume Under the Precision-Recall Surface over threshold and buffer tolerance $\ell \in [0, L]$ on continuous streaming score sequences $\tilde{s}_t$ (without point-adjust `PA` inflation). | Evaluates temporal score separation inside flights without arbitrary single-threshold or `PA` bias. |
| **False Alarms per 100 Flight-Hours (`FA / 100 FH`)** | $\frac{N_{\text{FA episodes on Normal Test}}}{\sum_{i \in \text{Normal Test}} (\text{rows}_i / 3600)} \times 100$, counting distinct latched alert episodes (with a `300 s` refractory cooldown) at deployment threshold $\tau_{\text{deploy}}$ frozen from `Normal Val`. Also report flight-level FPR. | Directly quantifies cockpit/maintenance nuisance-alert burden over operational flight hours (crucial for long-haul B777/B787 vs short-haul A320). |
| **Time-to-First-Alert (`TTFA`) & Lead Time** | On true-positive fault flights at $\tau_{\text{deploy}}$: (a) $\text{TTFA}_{\text{air}}$ = seconds from takeoff (`phase >= 2`) to first latched alert (median & p90); (b) **Remaining-Flight Lead Time** $\text{Lead}_{\text{rem}} = t_{\text{landing}} - t_{\text{alert}}$ (minutes before touchdown); (c) **Fractional Progress** $t_{\text{alert}} / T_{\text{flight}}$. | Distinguishes early-detecting models (`320-DIFF`/`321-DIFF` should trigger in Climb/Early Cruise) from late-flight / end-of-flight triggers (`777-PRSOV` builds into Mid-Cruise). |
| **Per-Frame Inference Latency (`p50` / `p95` / `p99`) & RAM** | Wall-clock milliseconds per **single 1 Hz frame step** (`batch=1, step=1` incremental causal update) benchmarked across `100` flights on target CPU/edge hardware. Hard SLO: **`p95 <= 50 ms`** (20× margin below the `1,000 ms` 1 Hz frame interval) and constant $O(W_{\max} \cdot C)$ RAM per flight. | Proves the model can run live onboard an aircraft avionics/QAR compute module, not just offline in batch GPUs. |

**Chronological Split Governance:** Always sort flights by `sample_XXXXXX` ordinal (never Parquet shard order), split strictly by `flight_id` (`70/10/20` chronological + rolling walk-forward folds), freeze all scalers and $\tau_{\text{deploy}}$ on `Train`/`Val` **Normal** flights only (upweighting late `Val` normals to match test dispatch regimes), and never allow `adjustment()` point-adjust or whole-flight lookahead in final benchmark scores.
