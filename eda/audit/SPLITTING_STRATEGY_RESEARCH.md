# Leakage-Free Chronological & Grouped Splitting Strategy for Pneuma Aviation Anomaly Detection

**Research & Engineering Design Report for `src/splits.py`**  
**Scope:** Extensive literature & industrial benchmark synthesis (18 targeted searches across NeurIPS/ICML/KDD/Annals of Statistics/PHM/industrial benchmarks) mapped directly onto all **9 Pneuma subsets** (`74,633` flights, `987.87M` rows) verified in [EDA_AUDIT_REPORT.md](file:///c:/Sensor%20Anomalies/eda/audit/EDA_AUDIT_REPORT.md), [AIRBUS_CONSOLIDATION_REPORT.md](file:///c:/Sensor%20Anomalies/eda/audit/AIRBUS_CONSOLIDATION_REPORT.md), and [BOEING_CONSOLIDATION_REPORT.md](file:///c:/Sensor%20Anomalies/eda/audit/BOEING_CONSOLIDATION_REPORT.md).

---

## 1. Executive Summary & Core Architectural Decisions

Auditing Pneuma's baseline data loaders ([data_loader.py](file:///c:/Sensor%20Anomalies/Pneuma/data_provider/data_loader.py#L873-L1443)) alongside the consolidated Airbus and Boeing manifests reveals that **neither naive global 70/10/20 chronological splitting nor Pneuma's per-class chronological splitting is valid across all 9 subsets**:

1. **Pneuma's Per-Class Split Leaks Calendar Era:** `QARCompactAnomalyDataset` and `QARForecastAnomalyDataset` sort `normal` and `fault_warning` independently (`split_group()`), creating **4,000-ordinal calendar disjointness** in `321-DIFF` (`N_test=[7335..8894]` vs. `F_test=[3643..4309]`, putting `F_test` inside `N_train`'s `[117..6554]` era) and near-disjointness in `320-HPV` (`N_test=[7441..8681]` vs. `F_test=[5126..7444]`). Any detector that exploits secular drift scores artificially high without detecting pneumatic faults.
2. **Naive Global 70/10/20 Breaks on Fault-Clustered Subsets:** A single global chronological cut leaves `321-DIFF` with **`0` faults in Val and `0` in Test** (`[tr:1097, va:0, te:0]`) and `320-HPV` with only **`4` faults in Test** (`[tr:2392, va:99, te:4]`).
3. **Physical Duplicates & Contradictory Labels Corrupt Uncleaned Splits:** Across all 9 subsets, `content_fingerprint` auditing exposes **`338` contradictory physical traces** (`34` in `321-WEAV` = `68` rows; `304` in `787-CAC` = `689` rows), **`2,205` excess within-class duplicate flights**, and **`18,888` shared physical flights across `320-DIFF/HPV/PRV` and `320-LOW/WEAV`**.
4. **Confounders & Drift Distort Uncontrolled Evaluation:** `777-PRSOV` fault flights are **`+218.9 min`** longer than normals (`AUROC = 0.620` from duration alone), `787-CAC` Right-Pack offline rates surge from `0–8%` (Q1) to `32–48%` (Q3–Q4), and evaluating `P@R10` on `50%`-balanced samples inflates `777-PRSOV` `cruise_sym_e6004` from **`0.1515`** (true `12.50%` prevalence) to **`0.5556`**.

### Five Non-Negotiable Rules for `src/splits.py`

| Rule | Design Choice | Grounding |
| :--- | :--- | :--- |
| **1. Deduplicate & Quarantine First** | Quarantine `338` contradictory `N∩F` fingerprints (`321-WEAV`, `787-CAC`) out of primary splits; deduplicate exact within-class copies keeping earliest `flight_ordinal` (or group by `content_fingerprint`). | Petrobras 3W / `GroupKFold` entity hygiene; eliminates `2,434` duplicate rows in `787-CAC`. |
| **2. Multi-Track Evaluation (No Single Split)** | Separate **(A) Primary Temporal Protocol** (Expanding-Window Purged Walk-Forward CV for fault-clustered subsets; Purged Global Chrono 70/10/20 for well-distributed subsets) from **(B) Contemporaneous-Normal Audit** (exact era matching). | López de Prado (*AFML* Ch. 7), CARE to Compare, TSB-AD. |
| **3. Purge & Embargo Buffers** | Enforce an embargo buffer $\Delta_{\text{emb}}$ between Train, Val, and Test boundaries: $\Delta_{\text{emb}} = \max(50,\ \lceil 0.01 N \rceil)$ ordinals (always exceeding `max_ord_span = 27` of `787-CAC` multi-flight campaign clusters). | Purged & Embargoed CV (López de Prado, 2018); prevents maintenance-campaign autocorrelation leakage. |
| **4. Natural Prevalence + Normal-Only Calibration** | Evaluate `P@R10`, `AUPRC` (`Lift = AUPRC / pi`), `VUS-PR`, and `FA / 100 FH` strictly at **natural subset prevalence**. Freeze scalers and $\tau_{\text{deploy}}$ on **Normal Train/Val** only, using recency-weighted or Weighted Conformal calibration on drifting fleets (`787-CAC`, `777-PRSOV`). | McDermott et al. (NeurIPS 2024), TSB-AD (NeurIPS 2024), Tibshirani et al. (NeurIPS 2019), Barber et al. (*Ann. Stat.* 2023). |
| **5. Confounder-Matched & Cross-Fleet Audits** | Never downsample Train for duration balance; evaluate an auxiliary **1:1 Duration-Caliper Matched Test Slice** (`±15 min` on `777-PRSOV` + early-window censoring) and **Cross-Subset / Cross-Aircraft Transfer Splits** grouped by `content_fingerprint`. | Propensity/caliper matching in PHM; N-CMAPSS & CARE to Compare unit-disjoint transfer. |

---

## 2. How Comparable Industrial Benchmarks & Industry Teams Split Time-Series Anomaly Data

| Benchmark / Domain | Entity & Structure | Official Split Protocol | Drift, Confounder & Threshold Handling | Key Lesson for Pneuma |
| :--- | :--- | :--- | :--- | :--- |
| **Pneuma** (Lin et al., `arXiv:2610.37563`) | 4 aircraft types, 9 BAS subsets (`74,633` flights). `sample_XXXXXX` ordinals. | **Supervised (`QARFlightDataset`):** default global chronological 70/10/20, optional `per_class_chrono`. **One-class AD (`QARCompactAnomalyDataset`):** *always* per-class chrono (`70/10/20` normal; `0/10/20` fault) + `best_precision` override on `321-WEAV`. | Resamples flights to 200 points; z-normalizes whole flight; `95th` pct threshold on `Normal Val`. | Per-class splitting breaks contemporaneity (`321-DIFF`, `320-HPV`, `787-CAC`); whole-flight norm leaks future cruise into takeoff. |
| **Petrobras 3W** (Vargas et al., 2019) | Offshore oil wells; 3 knowledge sources (`Real`, `Simulated` OLGA, `Hand-Drawn`). | **File/Well-ID `GroupKFold`** ($K=5$) on sliding windows; **Cross-Domain (`Simulated → Real`)** transfer splits. Never split overlapping windows across folds. | Scalers (`RobustScaler`/`StandardScaler`) fitted strictly inside training fold; evaluates real-only vs synthetic-augmented generalization. | Physical trace / file identity must be the atomic split key (`content_fingerprint`), never row/window index or re-indexed `flight_id`. |
| **NASA C-MAPSS / N-CMAPSS** (Saxena et al.; Arias Chao et al., PHM 2021) | Turbofan fleets (`DS01–DS08`); 3 flight classes (`alt`, `Mach`, `TRA`, `T2`), 7 failure modes. | **Engine-unit disjoint splits** (e.g., DS02: 6 train units `{2,5,10,16,18,20}`, 3 test units `{11,14,15}`); truncated partial test trajectories for RUL. | Flight-condition normalization & thermodynamic health indicators (residuals relative to operating envelope) prevent flight-profile confounding. | Must normalize/condition by operating phase/envelope (`flight_phase`, `alt_std`, `ias`, `n2`) and test cross-entity generalization. |
| **CARE to Compare** (Fraunhofer IEE, 2024) | 89 years SCADA across 36 wind turbines, 3 farms (`44–45` fault, `50–51` normal series). | **Turbine/Farm-disjoint holdouts** + **within-turbine chronological blocks** (early normal block $\to$ later test block). Excludes curtailed/stopped states. | Evaluates with **CARE score** (Coverage $F_{0.5}$, Accuracy, Reliability, Earliness) + status-code gating of inactive regimes. | Status/regime gating (like `787-CAC` active-CAC mask `rpm > 5000` and airborne phase gating) prevents mixture artifacts. |
| **SWaT & WADI** (iTrust SUTD) | Continuous ICS plant telemetry (7 days normal + 4 days attack in SWaT). | **Strict contiguous prefix/suffix split:** 100% normal prefix for Train/Val (last `15–20%` of normal prefix as Val); attack-bearing suffix for Test. | **Strict rule:** never tune threshold $\tau$ on test attack labels; calibrate $\tau$ on normal Val tail (percentile / EVT) using training-only scalers. | One-class AD threshold $\tau_{\text{deploy}}$ must come solely from `Normal Val`, **never** from `fault_val` or test labels. |
| **TSB-AD** (Liu & Paparrizos, NeurIPS 2024) | 1,070 curated series auditing TSAD "illusion of progress". | Strict chronological prefix/suffix split; training-only scaling; standardized hyperparameter tuning protocol without test peeking. | Replaces point-adjusted PA-F1 with **VUS-PR** (Volume Under Surface of PR over tolerance buffer $\ell$) to eliminate threshold/PA inflation. | Ban `adjustment()` point-adjust on streaming scores; adopt frame-level `VUS-PR` alongside flight-level `P@R10`. |
| **PHM Data Challenges & Aviation FOQA/QAR (Boeing / Airbus / GE / SLB / AWS)** | Fleet-wide QAR/telemetry under seasonal, route, & hardware drift. | **Rolling-origin / walk-forward temporal CV** + **Tail-disjoint holdouts** (`StratifiedGroupKFold` by aircraft tail); **SageMaker Model Monitor / GE SmartSignal** drift gates. | Track feature drift via **PSI ($>0.2$)**, Wasserstein, & adversarial validation; adaptive thresholding via **EVT (Peaks-Over-Threshold)** and **Weighted/Adaptive Conformal Prediction**. | Static Q1 normal thresholds fail on Q4 (`777-PRSOV` `PSI=0.35`, `787-CAC` offline pack drift); requires recency-weighted or conformal calibration. |

---

## 3. Deep Dive: Addressing All Five Pneuma Data Complications

### 3.1 Per-Class vs. Global Chronological Splitting & Temporal CV

Empirically testing `global 70/10/20` vs. Pneuma's `per_class_chrono 70/10/20` across all 9 consolidated manifests exposes two complementary failure modes:

| Subset | `F` Ordinal Range | Global `70/10/20` Faults `[Tr / Va / Te]` | Pneuma `per_class` `N_test` vs `F_test` Ordinals | Failure Mode Diagnosed |
| :--- | :---: | :---: | :---: | :--- |
| **`321-DIFF`** | `1..4309` (out of `8894`) | `[1097 / 0 / 0]` | `N=[7335..8894]` vs `F=[3643..4309]` | **Global:** `0` Val/Test faults! **Per-Class:** `3,026`-flight calendar gap; `F_test` sits inside `N_train [117..6554]`. |
| **`320-HPV`** | `1..7444` (out of `8681`) | `[2392 / 99 / 4]` | `N=[7441..8681]` vs `F=[5126..7444]` | **Global:** Only `4` Test faults! **Per-Class:** Only `4` overlapping normal ordinals (`7441..7444`). |
| **`777-PRSOV`** | `1..6400` (`D8 = 0` faults) | `[627 / 73 / 100]` | `N=[5181..6383]` vs `F=[4616..6400]` | Global works (`100` Test faults in D9), but Val `[4481..5120]` spans D7/D8 fault trough (`0` faults in D8). |
| **`787-CAC`** | `2006..12339` (`1..2005` 100% N) | `[1963 / 341 / 882]` | `N=[9498..12334]` vs `F=[11334..12339]` | **Per-Class:** `N_val [8068..9497]` precedes `F_test [11334..12339]` across Right-Pack drift (`8% -> 48%` offline). |
| **`320-LOW`** | `1..6788` (`D1–D3, D5 = 0` F) | `[289 / 240 / 588]` | `N=[5570..7417]` vs `F=[6565..6788]` | **Per-Class:** `F_val [6453..6564]` sits inside `N_test`, misaligned with `N_val [4507..5569]`. |
| **`320-WEAV`** | `436..7330` | `[389 / 361 / 500]` | `N=[5783..7550]` vs `F=[6672..7330]` | **Per-Class:** `F_val [6432..6671]` sits inside `N_test`, not `N_val [4511..5782]`. |
| **`320-DIFF`** | `1..7220` | `[773 / 99 / 201]` | `N=[5826..7259]` vs `F=[5527..7220]` | Mild mismatch (`299` ordinals); Global `70/10/20` is clean (`201` Test faults). |
| **`320-PRV`** | `1..7901` | `[1240 / 253 / 362]` | `N=[6446..8041]` vs `F=[6413..7901]` | Clean alignment; Global `70/10/20` has `362` Test faults. |
| **`321-WEAV`** | `1..7961` | `[898 / 111 / 343]` | `N=[6363..8052]` vs `F=[6949..7961]` | Global `70/10/20` has `343` Test faults (after removing `34` contradictory FPs). |

#### Resolution: Four-Way Split Taxonomy
1. **Global Chronological Split (with Embargo):** Required as the **Primary Deployment Split** whenever Val and Test both contain adequate fault counts ($\ge 50$ faults each after deduplication, i.e., `320-DIFF`, `320-LOW`, `320-PRV`, `320-WEAV`, `321-WEAV`, `777-PRSOV`, `787-CAC`). Directly simulates fleet deployment without calendar leakage.
2. **Per-Class Chronological Split (Banned as Primary):** Must **not** be used as a primary metric on any subset because pairing late-era normals with early-era faults invites **era-shortcut leakage**.
3. **Expanding-Window / Rolling-Origin Temporal CV with Purge & Embargo (López de Prado, *AFML* Ch. 7; `rsample::rolling_origin`):** Required as the **Primary Protocol for Early-Clustered Subsets (`321-DIFF`, `320-HPV`)** and as a **Multi-Fold Stability Audit** across all 9 subsets.
   - For `321-DIFF` (all `1,097` faults in `1..4309`): evaluate expanding-window folds strictly inside the fault-active era `[1..4309]` (e.g., 3 expanding folds: Train `[1..1600] → Test [1651..2500]`, Train `[1..2500] → Test [2551..3400]`, Train `[1..3400] → Test [3451..4309]`), plus a **False-Alarm-Only Forward Holdout** on `[4360..8894]` (`4,535` pure normal flights) to measure `FA / 100 FH` under late-era drift!
   - For `320-HPV` (faults in `1..7444`): expanding-window CV over `[1..7444]` (3 folds) + late normal-only false-alarm holdout `[7495..8681]` (`1,187` pure normals).
4. **Contemporaneous-Normal Matched Evaluation (Era-Controlled Audit):** For every fault flight $f_i$ in Test (or in `321-DIFF` / `320-HPV` / `787-CAC` / `320-LOW`), pair it with $k$ normal flights ($k=3$ to $5$, or all available normals) drawn from a **local calendar window** $| \text{ordinal}(n) - \text{ordinal}(f_i) | \le W_{\text{era}}$ (e.g., `±250` ordinals) that are strictly excluded from Train. Comparing `AUROC_global` vs. `AUROC_contemp` immediately exposes any model relying on calendar-era drift shortcuts (consistent with [EDA_AUDIT_REPORT.md §4.3](file:///c:/Sensor%20Anomalies/eda/audit/EDA_AUDIT_REPORT.md#L147)).

---

### 3.2 Duplicate & Shared Physical Entities (`content_fingerprint` Governance)

Consolidated manifest audits ([AIRBUS_CONSOLIDATION_REPORT.md](file:///c:/Sensor%20Anomalies/eda/audit/AIRBUS_CONSOLIDATION_REPORT.md), [BOEING_CONSOLIDATION_REPORT.md](file:///c:/Sensor%20Anomalies/eda/audit/BOEING_CONSOLIDATION_REPORT.md)) prove that Pneuma re-indexed identical physical flights across subsets and occasionally duplicated them within subsets:

1. **Contradictory-Label Physical Duplicates (`N ∩ F`):**
   - `321-WEAV`: **`34` physical traces** (`68` rows, `max_ord_span = 16`, median `11`) appear as both `normal` and `fault_warning`.
   - `787-CAC`: **`304` physical traces** (`689` rows, `345 N + 344 F`, `max_ord_span = 27`) appear as both `normal` and `fault_warning`.
   - **Rule:** Contradictory fingerprints represent ambiguous/mislabeled maintenance-boundary records. **Quarantine and exclude all `34` (`321-WEAV`) and `304` (`787-CAC`) contradictory fingerprints** from Train, Val, and Test before splitting (following TSB-AD label-noise filtering). Never allow one copy in Train and the opposite-labeled copy in Test.
2. **Within-Class Exact Physical Duplicates:**
   - `320-LOW`: `14` extra Normal rows (`max_ord_span = 1`).
   - `320-WEAV`: `14` extra Normal + `34` extra Fault rows (`max_ord_span = 1`).
   - `777-PRSOV`: `13` extra Normal rows (`max_ord_span = 4`).
   - `787-CAC`: `1,563` Normal dup groups / `1,670` excess Normal rows + `445` Fault dup groups / `460` excess Fault rows (`max_ord_span = 27`, `p95 = 11`).
   - **Rule:** Deduplicate within-class exact `content_fingerprint` copies **keeping the earliest `flight_ordinal`** so `787-CAC` shrinks from `12,339` rows to **`9,601` clean unique physical flights** (`12,339 - 689` contradictory = `11,650`, minus within-class duplicates; or group by `content_fingerprint` in CV via `StratifiedGroupKFold`). This prevents duplicate memorization across Train/Test and avoids overweighting duplicated flights in `AUPRC` / `P@R10`.
3. **Cross-Subset Shared Entities (Multi-Task & Transfer Leakage):**
   - `320-DIFF ∩ 320-HPV` = `6,186` identical Normal FPs (`100%` of Cohort A normals!).
   - `320-DIFF ∩ 320-PRV` = `6,186` Normal + `30` Fault FPs.
   - `320-HPV ∩ 320-PRV` = `6,186` Normal + `200` Fault FPs.
   - `320-LOW ∩ 320-WEAV` = `6,286` identical Normal FPs (`99.78%` of Cohort B normals!).
   - **Rule:** For any multi-task model, joint foundation pretraining, or cross-subset transfer (`320-DIFF → 320-PRV`), split **jointly by `content_fingerprint` group** (`StratifiedGroupKFold` / `GroupSplit` keyed on `content_fingerprint`), never by subset-local `flight_id` (`sample_XXXXXX` is re-indexed per subset and mismatches across subsets).

---

### 3.3 Strong Covariate / Regime Drift & Threshold Calibration

In `787-CAC`, Right-Pack offline rates (`R1/R2 rpm = 0`) climb from `0–8%` in Q1 to `32–48%` in Q3–Q4; in `777-PRSOV`, Q4 pressure/sensor distributions exhibit **`PSI = 0.35`** (well above the `0.20` industry redline used in FOQA/AWS Model Monitor).

How industrial teams (Boeing/Airbus QAR, GE SmartSignal, SLB, Amazon Monitron) and recent statistical theory solve threshold calibration under drift:

1. **Strict `Normal Val`-Only Threshold Freezing (Zero Fault Leakage):**
   - For one-class anomaly detectors, $\tau_{\text{deploy}}$ must **never** use `fault_val` or test labels (unlike Pneuma's `threshold` flag in `QARCompactAnomalyDataset`, which mixes `normal_val + fault_val`). Calibrate $\tau_{\text{deploy}}$ strictly on `Normal Val` to target an operational false-alarm budget (e.g., `FPR <= 1%` or `FA / 100 FH <= target`).
2. **Recency-Weighted & Regime-Conditional Normal Calibration:**
   - Static Q1 `Normal Train` percentiles trigger massive false-alarm spikes in Q4 when dispatch configurations shift (e.g., MEL Right-Pack-off dispatch in `787-CAC`).
   - **Solution A (Mask-Out Regime Conditioning):** Separate structural dispatch state from sensor physics via causal active-unit masking (`rpm > 5000` on `787-CAC`) and phase-conditioned robust scalers $(\text{median}_{c,p}, \text{IQR}_{c,p})$ fitted on `Normal Train` with exponential recency decay $w_i = \exp(-\lambda (t_{\text{train\_end}} - t_i))$.
   - **Solution B (Weighted / Adaptive Conformal Calibration):** Following Tibshirani et al. (NeurIPS 2019, *Conformal Prediction Under Covariate Shift*) and Barber et al. (*Annals of Statistics* 2023, *Conformal Prediction Beyond Exchangeability*), re-weight `Normal Val` non-conformity scores using either exponential decay weights $w_t = \rho^{T-t}$ (recent normal flights weighted higher) or density-ratio weights $\hat{w}(x) = P_{\text{recent}}(x) / P_{\text{val}}(x)$ estimated from **unlabeled** recent operational telemetry via a domain classifier (with no labels). For online deployment, **Adaptive Conformal Inference (ACI)** (Gibbs & Candès, NeurIPS 2021) updates $\alpha_{t+1} = \alpha_t + \gamma(\alpha_{\text{target}} - \text{err}_t)$ over rolling unlabeled/confirmed normal streams.
   - **Solution C (Extreme Value Theory Tail Bound):** Fit Peaks-Over-Threshold (GPD) on the upper tail of `Normal Val` scores (Siffer et al., KDD 2017 *SPOT*) when setting rare-alarm budgets (`< 0.5 FA / 100 FH`).

---

### 3.4 Confounder Control: Flight Duration & Operating Envelope

In `777-PRSOV`, fault flights have a median duration of **`649.5 min`** vs. **`430.5 min`** for normal flights (**`+218.9 min`**, **`AUROC = 0.620` from duration alone!**). Smaller duration gaps also exist in `321-DIFF` (`+16.1 min`, `AUROC = 0.553`) and `320-DIFF` (`+12.8 min`, `AUROC = 0.549`). Any uncalibrated `max_t` or cumulative exceedance flight score $S_{\text{flight}}(T) = \max_{t \le T} \tilde{s}_t$ has extreme-value duration bias: longer flights get more draws from the noise tail!

**Industry & Causal-Inference Protocol (Without Biasing Training):**
1. **Never Balance or Filter Training Data by Duration:** Downsampling or truncating normal flights during training throws away long-haul normal cruise baselines and distorts `FA / 100 FH` calibration. Keep the **full natural training distribution** in `Train`.
2. **De-Confouned Streaming Aggregation:** Replace naive `max` over variable $T$ with **duration-invariant or rate-normalized flight scores** (e.g., fixed-quantile exceedance rate $\frac{1}{|T_{\text{cruise}}|} \sum_{t \in \text{cruise}} \mathbb{I}[\tilde{s}_t > \tau_0]$ or `trimmed top-k%` frame score) rather than raw cumulative `max` or sum.
3. **Dual Evaluation — Natural Test + Matched Confounder-Audit Slice:**
   - **Primary Test Set:** Keep 100% natural duration distribution for realistic fleet `FA / 100 FH` and `P@R10`.
   - **Confounder-Audit Test Slice (`Caliper / Propensity-Matched`):** For every Test fault flight $f_i$, perform **1:1 (or 1:k) nearest-neighbor matching without replacement on `duration_s`** within a strict caliper (`±900 s` = `±15 min`, plus exact `flight_phase` profile availability) from Test normals, verifying residual `duration AUROC in [0.48, 0.52]`.
   - **Exposure-Normalized Prefix Audit (Right-Censoring):** Truncate every Test flight in `777-PRSOV` to a common exposure horizon (e.g., first `240 min` / `14,400 s`, or first `120 min` of steady Cruise) and re-score. A true pneumatic PRSOV detector must retain separation when exposure time is equalized.

---

### 3.5 Natural Prevalence, Metric Integrity & Embargo Buffer Width

1. **Ban Balanced Test Sets (`50/50`) for `P@R10` and `AUPRC`:**
   - As proved in McDermott et al. (NeurIPS 2024, *A Closer Look at AUROC and AUPRC under Class Imbalance*) and our audit ([EDA_AUDIT_REPORT.md §2.4](file:///c:/Sensor%20Anomalies/eda/audit/EDA_AUDIT_REPORT.md#L68-L70)), AUPRC's random baseline equals prevalence $\pi$ and precision scales nonlinearly with $\pi$. On `777-PRSOV` (`\pi = 12.50%`), a 50%-balanced test sample inflated `cruise_sym_e6004` `P@R10` from **`0.1515`** (barely above `0.125` random) to **`0.5556`**.
   - **Mandatory Metrics on Test:** Natural-prevalence `P@R10` (`first_crossing`, never `best_precision` as primary on `321-WEAV`), `AUPRC` + **Prevalence Lift (`AUPRC / pi`)**, directional `AUROC` (never `max(auc, 1-auc)`), frame-level **`VUS-PR`** (TSB-AD), and **`FA / 100 FH`** at frozen `Normal Val` threshold $\tau_{\text{deploy}}$.
2. **Choosing Purge & Embargo Buffer Width ($\Delta_{\text{emb}}$):**
   - Pneuma lacks explicit `tail_id` or timestamps, using monotonic `sample_XXXXXX` ordinals where maintenance warnings and duplicated/re-indexed flights cluster locally.
   - Measured empirical maximum ordinal spans of duplicate/campaign clusters in our manifest audit: **`27` ordinals in `787-CAC`** (`p95 = 11`), **`16` ordinals in `321-WEAV`**, **`4` ordinals in `777-PRSOV`**.
   - Combining this physical campaign correlation length (`27` ordinals) with López de Prado's `1%` embargo rule ($\lceil 0.01 N \rceil \approx 64\text{–}123$ ordinals):
     $$\Delta_{\text{emb}} = \max\left(50,\ \lceil 0.01 \cdot N_{\text{clean}} \rceil\right) \text{ ordinals}$$
   - This yields an embargo gap of **`64–96` flights** between Train $\to$ Val and Val $\to$ Test (approx. `2×–3.5×` the empirical `27`-ordinal max cluster span), cleanly separating sequential flights of the same maintenance campaign or aircraft tail without discarding excessive data (`~1.5–2%` of total flights).

---

## 4. Concrete Recommended Split Matrix for All 9 Pneuma Subsets (`src/splits.py`)

Before applying any split, `src/splits.py` must execute **Stage 0 Hygiene**:
1. Sort by `flight_ordinal` ascending (never Parquet shard order).
2. **Quarantine contradictory `N∩F` `content_fingerprint`s** (`34` in `321-WEAV`, `304` in `787-CAC`).
3. **Deduplicate exact within-class `content_fingerprint`s** keeping earliest `flight_ordinal` (`14` in `320-LOW`, `48` in `320-WEAV`, `13` in `777-PRSOV`, `2,130` excess in `787-CAC`). *(Option: keep group IDs in metadata for `StratifiedGroupKFold`.)*

### 4.1 Master Split Matrix (Primary + Contemporaneous Audit + Confounder Audit + Transfer)

| Subset | Clean Unique Flights (`N` / `F`, `pi%`) | Primary Evaluation Split (`src/splits.py` `primary`) | Embargo $\Delta_{\text{emb}}$ | Contemporaneous-Normal Audit (`contemp_audit`) | Confounder-Audit Split (`confounder_audit`) | Cross-Entity Transfer Role (`transfer`) |
| :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| **`320-DIFF`** | `7,259` (`6,186` / `1,073`, `14.78%`) | **Global Chrono 70/10/20** (`Tr:[1..5009]`, `Va:[5082..5735]`, `Te:[5808..7259]`; `~201` Te faults) + 3-fold Walk-Forward CV | `73` | **Test-Window Matched:** pair each Test fault (`[5808..7220]`) with `1:3` Test normals within `±200` ordinals. | **1:1 Duration-Caliper Match (`±15 min`)** on Test (`dur_AUC: 0.549 → ~0.50`) + Cruise-only slice. | **Source/Target A320 Cohort A:** Train `320-DIFF` $\to$ Test `321-DIFF` (**cross-aircraft**); group by `FP` vs `320-HPV/PRV`. |
| **`320-HPV`** | `8,681` (`6,186` / `2,495`, `28.74%`) | **3-Fold Expanding Purged Walk-Forward CV inside active era `[1..7444]`** (e.g., Fold 3 `Tr:[1..4900]`, `Va:[4987..5650]`, `Te:[5737..7444]`) **+ Late Normal Holdout `[7531..8681]`** (`FA/100 FH` only) | `87` | **Per-Fold Contemporaneous:** normals strictly within each fold's `[Te_start..Te_end]` (`<= 7444`), eliminating `per_class` era gap. | **1:1 Duration-Caliper Match (`±15 min`)** inside Fold Test (`dur_AUC: 0.530 → ~0.50`). | **Cohort A (`6,186` N + `200` F shared with `320-PRV`):** group by `content_fingerprint` in multi-task training. |
| **`320-LOW`** | `7,403` (`6,286` / `1,117`, `15.09%`) | **Global Chrono 70/10/20** (`Tr:[1..5117]`, `Va:[5192..5859]`, `Te:[5934..7417]`; `~588` Te faults) + 3-fold Walk-Forward (note: `F` surges late) | `74` | **Test-Window Matched:** pair Test faults (`[5934..6788]`) strictly with normals in `[5934..6900]` (exclude post-`6788` fault-free tail for era check). | Optional caliper check (`dur_AUC = 0.524`, minimal skew); gate phases `{0..13}` for ground/door faults. | **Cohort B (`6,286` N shared with `320-WEAV`):** joint `content_fingerprint` group split. |
| **`320-PRV`** | `8,041` (`6,186` / `1,855`, `23.07%`) | **Global Chrono 70/10/20** (`Tr:[1..5548]`, `Va:[5629..6352]`, `Te:[6433..8041]`; `~362` Te faults) + 3-fold Walk-Forward CV | `80` | **Test-Window Matched:** all Test faults (`[6433..7901]`) matched 1:3 against Test normals within `±200` ordinals. | Minimal duration confounder (`dur_AUC = 0.486`); verify phase-gated airborne invariance. | **Cohort A (`30` F shared w/ `DIFF`, `200` F w/ `HPV`):** exclude shared `FP`s when testing zero-shot transfer from `DIFF`/`HPV`. |
| **`320-WEAV`** | `7,502` (`6,286` / `1,216`, `16.21%`) | **Global Chrono 70/10/20** (`Tr:[1..5210]`, `Va:[5286..5965]`, `Te:[6041..7550]`; `~500` Te faults) + 3-fold Walk-Forward CV | `75` | **Test-Window Matched:** Test faults (`[6041..7330]`) matched 1:3 against Test normals within `±200` ordinals. | Minimal duration confounder (`dur_AUC = 0.504`); evaluate HF `bmps1` PSD on contiguous Cruise blocks. | **Source/Target Cohort B:** `320-WEAV` $\leftrightarrow$ `321-WEAV` **cross-aircraft** WEAV transfer (`0` shared FPs). |
| **`321-DIFF`** | `8,894` (`7,797` / `1,097`, `12.33%`) | **3-Fold Expanding Purged Walk-Forward CV inside active era `[1..4309]`** (`F1 Te:[1450..2400]`, `F2 Te:[2490..3350]`, `F3 Te:[3440..4309]`) **+ Late Normal Holdout `[4398..8894]`** (`4,497` pure N for `FA/100 FH`) | `89` | **Mandatory Era Audit:** strictly compare faults in `[1..4309]` ONLY against normals in `[1..4309]` within `±150` ordinals (fixes `4,000`-flight `per_class` leak). | **1:1 Duration-Caliper Match (`±15 min`)** (`dur_AUC: 0.553 → ~0.50`). | **Cross-Aircraft Target (`A320 → A321`):** Train on `320-DIFF` (`Tr:[1..5009]`), Test zero-shot on `321-DIFF` `[1..4309]` (`0` shared FPs). |
| **`321-WEAV`** | `7,984` (`6,666` / `1,318`, `16.51%`) *(after dropping `34` `N∩F`)* | **Global Chrono 70/10/20** (`Tr:[1..5556]`, `Va:[5637..6361]`, `Te:[6442..8052]`; `~330+` clean Te faults) + 3-fold Walk-Forward CV | `80` | **Test-Window Matched:** clean Test faults (`[6442..7961]`) matched 1:3 against clean Test normals within `±200` ordinals. | Minimal duration confounder (`dur_AUC = 0.494`); verify `first_crossing` `P@R10` (not `best_precision` only). | **Cross-Aircraft Target (`A320 → A321`):** Train `320-WEAV` $\to$ Test `321-WEAV` (`0` shared FPs). |
| **`777-PRSOV`** | `6,387` (`5,587` / `800`, `12.53%`) *(after dedup `13` N)* | **Global Chrono 70/10/20** (`Tr:[1..4416]`, `Va:[4481..5056]`, `Te:[5121..6400]`; `100` Te faults in D9; Val covers D7/D8) + **Recency/Conformal Val Calibration** for Q4 `PSI=0.35` drift | `64` | **Test-Window Matched:** Test faults (`[5121..6400]`) matched against Test normals in `[5121..6383]` (`±150` ordinals, skipping `D8` 0-fault trough). | **Mandatory Dual Confounder Audit:** (1) **1:1 Duration Match (`±15 min`, `dur_AUC: 0.620 → ~0.50`)**; (2) **Prefix Censoring** at `240 min` (`14,400 s`). | **Cross-Fleet Boeing Transfer:** `777-PRSOV` $\leftrightarrow$ `787-CAC` (`0` shared FPs; pneumatic valve/pack transfer via physical residuals). |
| **`787-CAC`** | `9,601` (`7,179` / `2,422`, `25.23%`) *(after dropping `304` `N∩F` & `2,130` excess dup rows)* | **Global Chrono 70/10/20 on Clean Unique FPs** (faults begin at `ord=2006`; `Tr` spans Q1–Q3, `Va` Q3–Q4, `Te` late Q4) + **Recency-Weighted Normal Val Calibration** (`R1/R2` offline `8%→48%` drift) | `96` *(>27 max dup span)* | **Test-Window & Active-CAC Matched:** match Test faults (`>= 9872`) with Test normals (`±250` ordinals) stratified by active CAC count (`4/4` vs `2/4` active). | Minimal duration confounder (`dur_AUC = 0.515`); **mandatory stratification by Right-Pack online/offline regime**. | **Cross-Fleet Boeing Transfer:** `787-CAC` $\to$ `777-PRSOV` (`0` shared FPs). |

*(Note: Exact ordinal boundaries in `src/splits.py` for deduplicated `321-WEAV` and `787-CAC` should be computed dynamically on the post-quarantine, post-dedup sorted DataFrame using `N_clean` and $\Delta_{\text{emb}}$ so split counts remain exact.)*

---

## 5. Implementation Blueprint for `src/splits.py`

1. **Manifest-Driven Deterministic Splitter:** Read [airbus_flight_manifest.parquet](file:///c:/Sensor%20Anomalies/data/consolidated/airbus_flight_manifest.parquet) and [boeing_flight_manifest.parquet](file:///c:/Sensor%20Anomalies/data/consolidated/boeing_flight_manifest.parquet) (already containing `subset`, `flight_ordinal`, `label`, `num_rows`, `content_fingerprint`).
2. **Stage 0 Hygiene API (`clean_subset_manifest`):**
   - Detect and drop all rows whose `content_fingerprint` has `nunique(label) > 1` within the subset (`quarantined_contradictory_fps`), logging exact dropped IDs.
   - Deduplicate within-class exact `content_fingerprint` copies keeping `flight_ordinal.min()`, preserving a `fingerprint_group_id` column.
3. **Four Split Generators (`build_splits(subset, mode=...)`):**
   - `mode="primary"`: Dispatches **`purged_global_chrono`** (`320-DIFF`, `320-LOW`, `320-PRV`, `320-WEAV`, `321-WEAV`, `777-PRSOV`, `787-CAC`) or **`expanding_walk_forward_active_era`** (`321-DIFF`, `320-HPV`) with `embargo_ordinals = max(50, ceil(0.01 * N_clean))` and **strict `Normal`-only `train`/`val`** for one-class AD (while keeping `fault_val` optional only for supervised threshold/hyperparameter selection, never mixed into one-class `normal_val` calibration).
   - `mode="contemp_audit"`: Given a Test fault set, samples $1:k$ disjoint non-train Test normals within `|ord(n) - ord(f)| <= W_era` via Hungarian/greedy bipartite matching.
   - `mode="confounder_audit"`: Performs 1:1 nearest-neighbor caliper matching (`|dur_n - dur_f| <= 900 s`) on Test flights (plus optional `max_duration_s = 14400` prefix censoring flag for `777-PRSOV`), asserting `0.45 <= roc_auc_score(y_audit, dur_audit) <= 0.55`.
   - `mode="transfer"`: Accepts `(source_subsets, target_subset)`, builds `StratifiedGroupKFold(n_splits=5)` or source-train/target-test grouped strictly by `content_fingerprint` so shared Cohort A (`6,186` N + `230` F) and Cohort B (`6,286` N) physical flights **never** cross train/test boundaries.
4. **Hard Verification Assertions in `src/splits.py`:** Every generated split must assert:
   - `set(train_fps).isdisjoint(val_fps | test_fps)` and `set(val_fps).isdisjoint(test_fps)` (zero physical-trace leakage);
   - `min(test_ord) - max(val_ord) > embargo` and `min(val_ord) - max(train_ord) > embargo` (for chronological splits);
   - `0` contradictory `N∩F` fingerprints in any split;
   - `train_label_set == {0}` when `task == "one_class_ad"`;
   - Test fault prevalence within `±2%` of natural post-clean prevalence (no artificial 50% balancing).

---

## 6. Key References

1. **Pneuma:** Lin, J. et al. *"Pneuma: A Large-Scale Real-World Time Series Benchmark for Commercial Aircraft Predictive Maintenance"*, `arXiv:2610.37563`.
2. **Purged & Embargoed CV:** López de Prado, M. (2018). *Advances in Financial Machine Learning*, Ch. 7 (*Cross-Validation in Finance: Purging, Embargoing, and Combinatorial Purged CV*), Wiley.
3. **Time-Series AD Benchmarks:** Liu, Q. & Paparrizos, J. (2024). *"The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark (TSB-AD)"*, NeurIPS 2024 Datasets & Benchmarks Track.
4. **Industrial Benchmarks:** Vargas, R. E. V. et al. (2019). *Petrobras 3W Dataset*; Arias Chao, M. et al. (2021). *N-CMAPSS* (PHM Society 2021); Fraunhofer IEE (2024). *CARE to Compare: A Real-World Benchmark Dataset for Early Fault Detection in Wind Turbine Data*; iTrust SUTD *SWaT & WADI*.
5. **Prevalence & Metric Distortion:** McDermott, M. B., Zhang, H., Hansen, L. H., Angelotti, G., & Gallifant, J. (2024). *"A Closer Look at AUROC and AUPRC under Class Imbalance"*, NeurIPS 2024.
6. **Drift-Aware Conformal Calibration:** Tibshirani, R. J., Barber, R. F., Candès, E. J., & Ramdas, A. (2019). *"Conformal Prediction Under Covariate Shift"*, NeurIPS 2019; Gibbs, I. & Candès, E. J. (2021). *"Adaptive Conformal Inference Under Distribution Shift"*, NeurIPS 2021; Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). *"Conformal prediction beyond exchangeability"*, *The Annals of Statistics*.
