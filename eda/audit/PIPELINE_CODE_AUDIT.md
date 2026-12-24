# Independent Code & Specification Audit Report: `src/splits.py` & `src/preprocess.py`

**Project:** Pneuma Aviation Sensor Anomaly Detection  
**Audit Scope:** Line-by-line code vs. specification audit, edge-case & real-data verification across all 9 generated split manifests (`data/splits/*_splits.parquet`, `data/splits/splits_summary.json`) and real 1 Hz flights from all 4 aircraft families (`320-DIFF`, `321-WEAV`, `777-PRSOV`, `787-CAC`), unit tests (`tests/test_splits.py`, `tests/test_preprocess.py`), linting (`ruff`), and industry production-scalability benchmarking.  
**Files Audited:**
- Spec 1 & Code 1: [SPLITTING_PIPELINE.md](file:///c:/Sensor%20Anomalies/docs/SPLITTING_PIPELINE.md), [splits.py](file:///c:/Sensor%20Anomalies/src/splits.py), [test_splits.py](file:///c:/Sensor%20Anomalies/tests/test_splits.py), [splits_summary.json](file:///c:/Sensor%20Anomalies/data/splits/splits_summary.json), `data/splits/*_splits.parquet`
- Spec 2 & Code 2: [PREPROCESSING_PIPELINE.md](file:///c:/Sensor%20Anomalies/docs/PREPROCESSING_PIPELINE.md), [preprocess.py](file:///c:/Sensor%20Anomalies/src/preprocess.py), [test_preprocess.py](file:///c:/Sensor%20Anomalies/tests/test_preprocess.py)
- Upstream Context: [STRATEGY_TASK_LOG.md](file:///c:/Sensor%20Anomalies/docs/STRATEGY_TASK_LOG.md), [SPLITTING_STRATEGY_RESEARCH.md](file:///c:/Sensor%20Anomalies/eda/audit/SPLITTING_STRATEGY_RESEARCH.md), [EDA_AUDIT_REPORT.md](file:///c:/Sensor%20Anomalies/eda/audit/EDA_AUDIT_REPORT.md)

---

## 1. Executive Summary & Severity Rollup

| Severity | Count | Headline Findings |
| :--- | :---: | :--- |
| **CRITICAL** | **2** | 1. `mark_contemporaneous_normal_audit` leaks `114` **`train` normal flights** into `321-DIFF`'s `audit_contemp_normal` (and `135–295` non-`test` normals in 8/9 subsets).<br>2. `PhaseRobustScaler.fit` does **not** mask offline `787-CAC` rows (`rpm <= 5,000`), corrupting Normal Train `(median, IQR)` baselines across bimodal `0 ↔ 35,000 RPM` distributions. |
| **HIGH** | **5** | 1. `assign_walk_forward_splits` orphans `87` (`320-HPV`) and `89` (`321-DIFF`) post-fault embargo flights as `"unused"` in `split` and silently drops them from `splits_summary.json`.<br>2. `assign_walk_forward_splits` leaves `split == "val"` empty (`0` rows) on `320-HPV` and `321-DIFF`, and `build_all_splits` omits FP-overlap assertions on `wf_fold_*` and `late_normal_holdout`.<br>3. Missing **causal 3-tap glitch hold** on isolated zero-spikes (verified: `5,001` spikes in first 100 `320-DIFF` flights and `4` in `777-PRSOV` pass through uncleaned).<br>4. Row-0 `NaN` & post-`gap_reset` initialization to `0.0` re-injects fake `0.0` startup/gap artifacts on staggered `0.5 Hz` Airbus ram doors and `777-PRSOV` sentinels.<br>5. Missing `*_age_s` staleness tracking promised in `preprocess.py` docstring and `STRATEGY_TASK_LOG.md`. |
| **MEDIUM** | **4** | 1. `PhaseRobustScaler.transform` casts `NaN` `flight_phase` to `int16(0)`, silently applying Phase 0 stats instead of global fallback.<br>2. `sanitize_flight_causal` has no monotonic-`time` guard (`dt < 0` silently forward-fills backward in time) and hardcodes nanosecond scale.<br>3. `777-PRSOV` `np.clip` inside Python `for` loop causes **93× per-flight / 28.6× per-row slowdown** (`414.45 ms/flight`, `78.4k rows/s` vs `2.24M rows/s` on `320-DIFF`).<br>4. `assign_walk_forward_splits` / `assign_purged_global_split` silently emit empty `val`/`test` on small `n` and enforce embargo by row count rather than ordinal delta. |
| **LOW** | **4** | 1. `ruff check` fails on `src/preprocess.py:108` (`UP037` quoted forward ref).<br>2. `777-PRSOV` negative readings (`raw < 0`) hold `last` without flagging `is_sentinel_4095` or invalid mask.<br>3. `787-CAC` `rpm > 5000` lacks hysteresis/debouncing and `PhaseRobustScaler` lacks serialization/versioning.<br>4. Unit tests (`tests/test_splits.py`, `tests/test_preprocess.py`) cover only small synthetic happy paths. |
| **PASS** | **4** | 1. Strict **1 Hz causality** verified bit-identically on **20/20 real flights** across all 4 aircraft (`320-DIFF`, `321-WEAV`, `777-PRSOV`, `787-CAC`).<br>2. **Zero `content_fingerprint` leakage** across all splits (`train`/`val`/`test`/`late_normal_holdout`/`embargo`/`unused`) and `0` within-subset `N ∩ F` overlaps across all 9 Parquet files.<br>3. Embargo ordinal gaps on all 9 real Parquet files strictly satisfy `gap >= emb + 1` (`65–146` ordinals).<br>4. `777-PRSOV` `audit_duration_matched` cleanly yields `200` balanced test flights (`100 N + 100 F`), residual `duration_s` AUROC = **`0.5004`**, max sorted diff = `144.00 s` (`<= 900 s`). |

**Test & Lint Verification Baseline:**
- `C:\Users\harsi\.conda\envs\ai\python.exe -m pytest tests/ -p no:zarr -v`: **8/8 passed** (`0.40s`). *(Note: running `pytest -p no:zarr -v` at repo root fails collection with 2 errors in `Pneuma/tests/test_native_tsfile.py` [Windows Application Control DLL block on `tsfile_reader`] and `Pneuma/tests/test_release_protocol.py` [`ModuleNotFoundError: No module named 'data_provider'`].)*
- `C:\Users\harsi\.conda\envs\ai\python.exe -m ruff check src/splits.py src/preprocess.py tests/test_splits.py tests/test_preprocess.py`: **1 error** (`UP037` at [preprocess.py:108](file:///c:/Sensor%20Anomalies/src/preprocess.py#L108)).

---

## 2. Audit of `src/splits.py` vs. `docs/SPLITTING_PIPELINE.md` & Generated Artifacts

### 2.1 Critical & High Findings

#### [CRITICAL] `mark_contemporaneous_normal_audit` Leaks `train`, `val`, `embargo`, and `unused` Normals into `audit_contemp_normal`
- **Location:** [splits.py:94-109](file:///c:/Sensor%20Anomalies/src/splits.py#L94-L109) (specifically L104); [SPLITTING_PIPELINE.md:50](file:///c:/Sensor%20Anomalies/docs/SPLITTING_PIPELINE.md#L50)
- **Root Cause:** Line 104 defines `is_norm = (df["label"] == 0).to_numpy()` across the **entire DataFrame** without restricting to `df["split"] == target_split` (or excluding `train` / `val` / `embargo` / `unused`). Because `window = 250` ordinals is **2.6×–3.9× larger** than `emb = 64–97` ordinals, any `test` fault within `250` ordinals of a split boundary sweeps neighboring non-`test` normal flights into `audit_contemp_normal`.
- **Empirical Proof on `data/splits/*_splits.parquet`:**

| Subset | Total `audit_contemp_normal` | `test` Normals | Leaked Non-`test` Normals Breakdown |
| :--- | ---: | ---: | :--- |
| **`321-DIFF`** | `881` | `472` | **`114 train`** + `161 late_normal_holdout` + `89 unused` + `45 embargo` (**`409` non-test!**) |
| **`320-HPV`** | `1,456` | `1,190` | `163 late_normal_holdout` + `87 unused` + `16 embargo` (`266` non-test) |
| **`320-WEAV`** | `1,175` | `959` | `158 val` + `58 embargo` (`216` non-test) |
| **`320-DIFF`** | `1,419` | `1,204` | `168 val` + `47 embargo` (`215` non-test) |
| **`321-WEAV`** | `1,403` | `1,207` | `139 val` + `57 embargo` (`196` non-test) |
| **`320-LOW`** | `624` | `439` | `110 val` + `75 embargo` (`185` non-test) |
| **`320-PRV`** | `1,352` | `1,193` | `105 val` + `54 embargo` (`159` non-test) |
| **`787-CAC`** | `1,302` | `1,167` | `78 embargo` + `57 val` (`135` non-test) |
| **`777-PRSOV`** | `376` | `376` | `0` (only clean subset, due to `D9` zero-fault trough before `test` faults) |

- **Impact:** In `321-DIFF`, **12.9% of `audit_contemp_normal` (`114/881`) are literal `train` flights**—directly violating [SPLITTING_STRATEGY_RESEARCH.md:67](file:///c:/Sensor%20Anomalies/eda/audit/SPLITTING_STRATEGY_RESEARCH.md#L67) (*"strictly excluded from Train"*). Across 8/9 subsets, `val` and `embargo` flights also contaminate the test audit pool.
- **Concrete Fix:** Filter `is_norm` in [splits.py:104](file:///c:/Sensor%20Anomalies/src/splits.py#L104) to `is_norm = ((df["split"] == target_split) & (df["label"] == 0)).to_numpy()` (and update [SPLITTING_PIPELINE.md:50](file:///c:/Sensor%20Anomalies/docs/SPLITTING_PIPELINE.md#L50) to state *"normal flights within `target_split` (`test`) within `±250` ordinals"*). If `late_normal_holdout` normals are ever intentionally included for `320-HPV`/`321-DIFF`, make that explicit via an `allowed_normal_splits` parameter that **always excludes `{"train", "val", "embargo", "unused"}`**.

---

#### [HIGH] `assign_walk_forward_splits` Orphans Post-Fault Embargo Flights as `"unused"` & Drops Them from `splits_summary.json`
- **Location:** [splits.py:72-89](file:///c:/Sensor%20Anomalies/src/splits.py#L72-L89), [splits.py:206-218](file:///c:/Sensor%20Anomalies/src/splits.py#L206-L218), [splits_summary.json:45-86, 213-254](file:///c:/Sensor%20Anomalies/data/splits/splits_summary.json#L45-L86)
- **Root Cause:** In `assign_walk_forward_splits`, `era` covers `g["flight_ordinal"] <= max_fault_ord` (`m` rows). For the final fold `k = n_folds - 1` (`cuts[k+1] = 1.00`), `va_end = m`. Lines 76–81 initialize `col = np.full(n, "unused")`, write `train` / `embargo` / `val` only up to index `m`, and write `"late_normal_holdout"` only for `flight_ordinal > max_fault_ord + emb`. Flights in **`max_fault_ord < flight_ordinal <= max_fault_ord + emb`** remain **`"unused"`** in `wf_fold_2`. Lines 84–88 then initialize `primary = np.full(n, "embargo")` and overwrite it entirely with `primary[:] = last`, turning the post-fault embargo buffer into `"unused"` in `split`!
- **Empirical Proof on Disk:**
  - `320-HPV_splits.parquet`: **`87` normal flights** (`flight_ordinal` `7445..7531`, `max_fault_ord = 7444`) have `split == "unused"`. `splits_summary.json` accounts for `5,955 + 0 + 1,402 + 87 + 1,150 = 8,594` vs `total.n = 8,681` (**87 flights missing**).
  - `321-DIFF_splits.parquet`: **`89` normal flights** (`flight_ordinal` `4310..4398`, `max_fault_ord = 4309`) have `split == "unused"`. `splits_summary.json` accounts for `3,447 + 0 + 773 + 89 + 4,496 = 8,805` vs `total.n = 8,894` (**89 flights missing**).
- **What happens if `emb` pushes past `max_fault_ord`?** Line 80 (`col[tr_end:va_start] = "embargo"`) would write past `m` into `(max_fault_ord, ...]`—harmless for `late_normal_holdout` because line 81 runs afterward and overwrites `> max_fault_ord + emb`, **but** `va_start >= va_end` would leave `val` (and `primary` `test`) empty (`0` rows).
- **Concrete Fix:**
  1. Explicitly label the post-fault buffer `(g["flight_ordinal"] > max_fault_ord) & (g["flight_ordinal"] <= max_fault_ord + emb)` as `"embargo"` (in `primary`, and optionally in all `wf_fold_k` so future active-era tails `(va_end..m-1]` stay `"unused"` while the post-fault buffer is `"embargo"`).
  2. In `build_all_splits` ([splits.py:213-218](file:///c:/Sensor%20Anomalies/src/splits.py#L213-L218)), track `"unused"` in `rec` if any remain and assert `sum(counts) == len(g)`.

---

#### [HIGH] `320-HPV` & `321-DIFF` Have `0` `val` Rows in `split`, and `build_all_splits` Omits Multi-Fold / Holdout Leakage Assertions
- **Location:** [splits.py:85-88](file:///c:/Sensor%20Anomalies/src/splits.py#L85-L88), [splits.py:197-201](file:///c:/Sensor%20Anomalies/src/splits.py#L197-L201), [SPLITTING_PIPELINE.md:23, 27, 45](file:///c:/Sensor%20Anomalies/docs/SPLITTING_PIPELINE.md#L23)
- **Details:** Mapping `wf_fold_2`'s `val` directly to `test` leaves `split == "val"` with **`0` rows** in `320-HPV` and `321-DIFF`. Any training/calibration script reading `df["split"] == "val"` (e.g., to calibrate one-class `tau_deploy` on `Normal Val` or run early stopping) receives an empty DataFrame unless it explicitly switches to `wf_fold_0/1/2`—a convention undocumented in `SPLITTING_PIPELINE.md` beyond a one-line note.
- Furthermore, [splits.py:197-201](file:///c:/Sensor%20Anomalies/src/splits.py#L197-L201) only checks `tr_fps & te_fps` and `tr_fps & va_fps` on `g["split"]`. It does **not** assert:
  - `va_fps & te_fps == ∅`,
  - `late_normal_holdout` FP disjointness vs `train`/`val`/`test`,
  - per-fold FP disjointness across `wf_fold_0`, `wf_fold_1`, `wf_fold_2`,
  - `0` contradictory `N ∩ F` fingerprints within the subset.
  *(Verification note: We verified all of these invariants on the 9 existing Parquet files—all 9 currently have `0` FP overlaps across all split labels and `0` `N ∩ F` contradictions—so this is a defensive-assertion gap in code.)*

---

### 2.2 Medium, Low & Pass Checks on `src/splits.py`

- **[MEDIUM] Row-count embargo vs. ordinal-gap embargo & small-`N` silent emptiness ([splits.py:35-51, 72-82](file:///c:/Sensor%20Anomalies/src/splits.py#L35-L51)):**
  - `assign_purged_global_split` offsets by `emb` **rows** (`va_start = tr_end + emb`), not directly by `flight_ordinal`. Because all 9 deduped manifests have strictly increasing, unique `flight_ordinal`s (even with post-dedup gaps in `320-LOW`, `320-WEAV`, `321-WEAV`, `777-PRSOV`, `787-CAC`), skipping `emb` rows guarantees `min(next) - max(prev) >= emb + 1` on all 9 real outputs (verified below). However, if called on data with duplicate `flight_ordinal`s, row-offset embargo would silently violate ordinal separation.
  - On small inputs (`n < 500` with default `compute_embargo` min `50`, e.g., `n = 400`), `va_start >= va_end` silently yields `0` `val` rows (and for `n < 250`, `0` `test` rows) without raising an error.
- **[LOW] `mark_duration_matched_slice` assumes unique DataFrame index ([splits.py:139](file:///c:/Sensor%20Anomalies/src/splits.py#L139)):** `s.loc[matched_pos] = True` would mark unintended rows if a caller passes a DataFrame with duplicate index labels. Use positional indexing or assert `df.index.is_unique`.
- **[LOW] `tests/test_splits.py` coverage gaps ([test_splits.py:1-55](file:///c:/Sensor%20Anomalies/tests/test_splits.py#L1-L55)):** Tests pass (`3/3`), but only exercise contiguous synthetic `1..n` ordinals with small explicit `embargo=10/15/20`, never testing `compute_embargo`, ordinal gaps, `"unused"` vs `"embargo"` in walk-forward, `audit_contemp_normal` excluding `train`/`val`, `content_fingerprint` disjointness, or `777-PRSOV` caliper bounds.
- **[PASS] Real Parquet Verification Summary (All 9 Subsets):**
  - `flight_ordinal` strictly sorted and unique on **9/9** subsets; unique `content_fingerprint` count equals `len(df)` on **9/9** subsets (`0` within-subset duplicates, `0` `N ∩ F` contradictions, `0` FP overlaps across any pair of split labels).
  - Real ordinal embargo gaps (`min_next - max_prev` vs `emb`):
    - `320-DIFF` (`emb=73`): `tr->va = 74`, `va->te = 74`
    - `320-HPV` (`emb=87`): `tr->te = 88`, `te->lateN = 88`, `wf_fold_0/1/2 tr->va = 88`
    - `320-LOW` (`emb=75`): `tr->va = 76`, `va->te = 76`
    - `320-PRV` (`emb=81`): `tr->va = 82`, `va->te = 82`
    - `320-WEAV` (`emb=76`): `tr->va = 77`, `va->te = 77`
    - `321-DIFF` (`emb=89`): `tr->te = 90`, `te->lateN = 90`, `wf_fold_0/1/2 tr->va = 90`
    - `321-WEAV` (`emb=80`): `tr->va = 81`, `va->te = 81`
    - `777-PRSOV` (`emb=64`): `tr->va = 65`, `va->te = 65`
    - `787-CAC` (`emb=97`): `tr->va = 98`, `va->te = 146`
  - `777-PRSOV` `audit_duration_matched`: exactly `200` rows (`100` Normal + `100` Fault, all in `test`); residual `duration_s` AUROC = **`0.5004`** (target `[0.48, 0.52]`); mean duration diff = `1.04 s`; sorted pairwise max diff = `144.00 s` (`<= 900 s` caliper). *(Note: greedy matching in ascending fault duration order matches 100/100 test faults cleanly here, though globally optimal 1:1 bipartite matching would be strictly better in tighter pools.)*

---

## 3. Audit of `src/preprocess.py` vs. `docs/PREPROCESSING_PIPELINE.md` & Real Flight Telemetry

### 3.1 Critical & High Findings

#### [CRITICAL] `PhaseRobustScaler.fit` Fails to Mask Offline `787-CAC` Rows (`rpm <= 5,000`), Corrupting `(median, IQR)`
- **Location:** [preprocess.py:108-134](file:///c:/Sensor%20Anomalies/src/preprocess.py#L108-L134), [PREPROCESSING_PIPELINE.md:26, 30-35](file:///c:/Sensor%20Anomalies/docs/PREPROCESSING_PIPELINE.md#L26)
- **Details:** `PhaseRobustScaler.fit(df_normal_train)` computes `np.percentile(vals, [25, 50, 75])` across **all** finite rows of `df_normal_train` per `flight_phase`. In `787-CAC`, Right-Pack compressors (`R1`, `R2`) are offline (`rpm == 0`, frozen output channels) in **26–32%** of normal flights (up to `48%` in Q4). Pooling offline `0`s with active `~35,000 RPM` values creates a bimodal distribution, dragging `phase_med` down and inflating `phase_iqr` across the offline-to-active gap (verified in unit probe: 50% offline yields `median = 17,500`, `IQR = 35,000`), distorting scaled `rpm`, `outemp`, `oupres`, and `surgemp_c` whenever packs run normally.
- **Also missing:** Exponential recency weighting recommended in [SPLITTING_STRATEGY_RESEARCH.md:104](file:///c:/Sensor%20Anomalies/eda/audit/SPLITTING_STRATEGY_RESEARCH.md#L104) and [EDA_AUDIT_REPORT.md:128](file:///c:/Sensor%20Anomalies/eda/audit/EDA_AUDIT_REPORT.md#L128) to mitigate Q1→Q4 Right-Pack drift (`PSI = 1.92`) and `777-PRSOV` drift (`PSI = 0.35`).
- **Concrete Fix:** Add optional per-feature `active_mask_col` (or `active_masks: dict[str, str]`) to `PhaseRobustScaler.fit` so `L1*` features fit only where `caslcac1_active == 1`, `R1*` only where `casrcac1_active == 1`, etc., and add optional `sample_weight` support for weighted quantiles.

---

#### [HIGH] Missing Causal 3-Tap Glitch Hold for Isolated Zero-Spikes (Spec & Strategy Gap)
- **Location:** [preprocess.py:69-85](file:///c:/Sensor%20Anomalies/src/preprocess.py#L69-L85), [PREPROCESSING_PIPELINE.md:25](file:///c:/Sensor%20Anomalies/docs/PREPROCESSING_PIPELINE.md#L25), vs. [STRATEGY_TASK_LOG.md:32](file:///c:/Sensor%20Anomalies/docs/STRATEGY_TASK_LOG.md#L32) & [EDA_AUDIT_REPORT.md:126](file:///c:/Sensor%20Anomalies/eda/audit/EDA_AUDIT_REPORT.md#L126)
- **Details:** Both `STRATEGY_TASK_LOG.md` L32 and `EDA_AUDIT_REPORT.md` L126 explicitly specify a **causal 3-tap glitch hold** on isolated zero-spikes for `777-PRSOV` (`e60031500*`, `e60041500*`) and continuous Airbus/Boeing sensors (`n21`, `n22`, `precool_press*`, `bmps*`), whereas `PREPROCESSING_PIPELINE.md` and `src/preprocess.py` omitted it entirely.
- **Empirical Proof on Real Flights:**
  - In `777-PRSOV` (`data/dedup/boeing_777_dedup.parquet`, first 500 RGs), `rg=330` (`sample_000331`, `e60031500l`: `[43.0, 0.0, 43.0]`; `e60041500l`: `[40.0, 0.0, 40.0]`) and `rg=429` (`sample_000430`, `e60031500r`: `[52.0, 0.0, 52.0]`) pass through `sanitize_flight_causal` **completely untouched** (`clean_around == [43.0, 0.0, 43.0]`, etc.).
  - In `320-DIFF` (`data/dedup/airbus_a320_dedup.parquet`, first 100 RGs), **`2,464` (`n21`) + `2,537` (`n22`) = `5,001` isolated zero-spikes** pass through untouched!
- **Concrete Fix:** Implement a strictly causal 1-tick confirmation hold: when airborne (`flight_phase >= 3`) and `last_valid > theta_min` (e.g., `10.0`), a sudden single-tick drop to `0.0` holds `last_valid` for 1 tick (`t`) and emits `is_zero_glitch = 1.0`, accepting `0.0` only if sustained at `t + 1` (zero future lookahead).

---

#### [HIGH] Row-0 `NaN` & Post-`gap_reset` Initialization to `0.0` Injects Fake Zeroes
- **Location:** [preprocess.py:59-65, 77-83](file:///c:/Sensor%20Anomalies/src/preprocess.py#L59-L65)
- **Root Cause:** Both Airbus `ffill` (`last = np.float32(0.0)`) and `777-PRSOV` sentinel hold (`last = np.float32(0.0)`) initialize `last` to `0.0` at `t = 0` and on every `gap_reset` (`dt > 5 s`).
- **Real-Data Impact:** On **5/5** real `320-DIFF` flights sampled (`sample_000001..000005`), **both** `pack1_ram_i_dr` and `pack2_ram_i_dr` are `NaN` at row 0 (`50.0%` NaN overall). On flights where one ram door logs on even seconds (`t = 0`) and the anti-phase door starts `NaN` (`t = 0`), `|pack1 - pack2|` equals `|val1 - 0.0| = val1` at `t = 0` and after any `dt > 5 s` gap! Similarly, in `777-PRSOV`, if row 0 or a `gap_reset` row is `4095.0` or `NaN`, `clipped` emits `0.0` instead of `NaN`.
- **Concrete Fix:** Initialize and reset `last = np.float32(np.nan)` (keep `*_valid = 0.0` so downstream models/imputers replace unobserved startup/post-gap ticks with Phase-0 training medians or masked attention rather than fake `0.0 psi` / `0%` door positions).

---

#### [HIGH] Missing `*_age_s` Staleness Tracking (Docstring & Strategy Drift)
- **Location:** [preprocess.py:5, 52-66, 69-85](file:///c:/Sensor%20Anomalies/src/preprocess.py#L5) vs. [STRATEGY_TASK_LOG.md:30](file:///c:/Sensor%20Anomalies/docs/STRATEGY_TASK_LOG.md#L30)
- **Details:** `preprocess.py` docstring line 5 explicitly advertises *"validity/staleness tracking for 0.5 Hz ram doors"*, yet only `*_valid` (`1` if finite at `t`, else `0`) is created; `*_age_s` (seconds elapsed since last valid observation, reset to `0` on valid reading and incremented by `dt_s`, capped or reset to `inf`/`NaN` across `gap_reset`) is missing. Without `*_age_s`, a normal 1-second `0.5 Hz` stagger (`age = 1 s`) is indistinguishable from a 60-second stuck/frozen sensor or prolonged `4095.0` hold.

---

### 3.2 Medium, Low & Pass Checks on `src/preprocess.py`

- **[MEDIUM] `PhaseRobustScaler.transform` silently maps `NaN` `flight_phase` to Phase `0` ([preprocess.py:138](file:///c:/Sensor%20Anomalies/src/preprocess.py#L138)):**
  - Verified in edge-case test: passing `flight_phase = [np.nan, 6.0, ...]` into `PhaseRobustScaler.transform` triggers `RuntimeWarning: invalid value encountered in cast` on `to_numpy(dtype=np.int16)`, casting `NaN -> 0` and scaling those rows with **Phase 0 (Ground/Engine-Off)** statistics instead of `global_med` / `global_iqr` (even though `fit()` skips `NaN` phases in `groupby`). Also, in `sanitize_flight_causal` L40-42, `flight_phase` is neither clipped to `[0, 15]` (unlike [EDA_AUDIT_REPORT.md:122](file:///c:/Sensor%20Anomalies/eda/audit/EDA_AUDIT_REPORT.md#L122), so `np.inf` overflows `int16`) nor reset on `gap_reset`.
- **[MEDIUM] Unsorted `time` (`dt < 0`) & timestamp unit assumptions ([preprocess.py:45-49](file:///c:/Sensor%20Anomalies/src/preprocess.py#L45-L49)):**
  - `dt = np.diff(t, prepend=t[0])`, `gap_reset = dt > 5_000_000_000` assumes `time` is pre-sorted ascending in integer **nanoseconds** without `NaT`/`NaN`. If `time` has an out-of-order row (`dt < 0`), `gap_reset` is `False` and `ffill` propagates backward in wall-clock time; if `time` is in `us`/`ms`, the `5_000_000_000` threshold silently breaks. Add an assertion/check `dt >= 0` (resetting buffer or raising on negative `dt`) and normalize `datetime64` units explicitly.
- **[MEDIUM] Pure-Python `np.clip` bottleneck in `777-PRSOV` (`28.6×` slower per row than `320-DIFF`):**
  - Benchmarked on real `data/dedup/` flights (20 flights each):
    - `320-DIFF`: `199,944` rows in `0.0891 s` (**`2,243,262 rows/s`**, **`4.46 ms/flight`**).
    - `777-PRSOV`: `650,160` rows in `8.2889 s` (**`78,437 rows/s`**, **`414.45 ms/flight`**).
  - Reason: [preprocess.py:83](file:///c:/Sensor%20Anomalies/src/preprocess.py#L83) invokes `np.clip(last, 0.0, 250.0)` inside the Python `for i in range(len(raw))` loop on every timestep of all 4 pressure columns (~130k NumPy ufunc dispatches/flight). At `78.4k rows/s`, processing `777-PRSOV`'s `183.2M` rows single-threaded takes **`~39 minutes`**!
- **[LOW] Lint, negative B777 pressures, B787 RPM hysteresis, & test gaps:**
  - `ruff check`: `UP037` on [preprocess.py:108](file:///c:/Sensor%20Anomalies/src/preprocess.py#L108) (`-> "PhaseRobustScaler"`).
  - [preprocess.py:74, 81](file:///c:/Sensor%20Anomalies/src/preprocess.py#L74): negative pressure readings (`raw[i] < 0.0`) hold `last` without setting `is_sentinel_4095` or any invalid flag.
  - [preprocess.py:92](file:///c:/Sensor%20Anomalies/src/preprocess.py#L92): `rpm > 5000.0` has no hysteresis/debouncing against single-tick jitter around `5,000 RPM`.
  - [test_preprocess.py:1-50](file:///c:/Sensor%20Anomalies/tests/test_preprocess.py#L1-L50): lacks tests for `dt > 5 s` gap resets, `321-WEAV` fractional `flight_phase` rounding, `787-CAC` active-CAC masking, row-0 `NaN`, unsorted `time`, and future-mutation causality on `777-PRSOV`, `787-CAC`, and `321-WEAV`.
- **[PASS] Strict 1 Hz Causality Verified Across All 4 Aircraft Families (20/20 Real Flights):**
  - Sampled 5 real flights each from `320-DIFF`, `321-WEAV` (confirming 12–18 fractional `flight_phase` values/flight rounded cleanly to `{0..13}`), `777-PRSOV` (`18k–56k` rows/flight), and `787-CAC` (`6.8k–20.4k` rows/flight). Mutating all numeric sensor columns + `time` at `t >= k` (`k = n // 2`) yielded **bit-identical** outputs (`assert_frame_equal(..., check_exact=True)`) for all rows `t < k` on **20/20** flights.

---

## 4. Industry Benchmark & Production-Grade Scalability

To benchmark `src/preprocess.py` against production aviation/IIoT standards (Boeing/Airbus FOQA, GE Vernova SmartSignal, Amazon Monitron/Kinesis, Apache Flink + Kafka + ONNX Runtime), we evaluated 6 architectural dimensions:

| Dimension | Current `src/preprocess.py` | Industry Production Standard | Honest Verdict & Concrete Upgrade |
| :--- | :--- | :--- | :--- |
| **1. Frozen `Normal Train` Phase `(median, IQR)` vs. Adaptive / RevIN** | Static frozen `(median, IQR)` per `flight_phase` (`PhaseRobustScaler`); no active-unit masking; no recency weights. | **Hybrid:** Aviation/FOQA & industrial systems (GE SmartSignal, AWS/Monitron) reject whole-flight normalization (future leakage) and naive global z-scores; they pair **regime/phase-conditioned robust baselines** with **recency weighting** or **adaptive/conformal recalibration** under drift (`PSI > 0.20`). **RevIN** is used *inside* deep nets only causally or over fixed trailing windows (never whole-flight). | **Partially Aligned (B-).** Freezing on `Normal Train` avoids lookahead, but **static Q1 stats fail Q4 drift** (`787-CAC` `PSI=1.92`, `777-PRSOV` `PSI=0.35`) and **unmasked `787-CAC` fit corrupts `IQR`**. **Upgrade:** Add `active_mask` filtering + exponential recency weights in `fit()` + `Normal Val` weighted conformal threshold calibration. |
| **2. Python `for` Loop vs. Vectorized / Numba / Stateful Ring Buffer** | Pure Python `for i in range(len(raw))` loop calling `np.clip` per row (`78.4k rows/s`, `414 ms/flight` on `777-PRSOV`). | **Batch training:** Polars/Arrow vectorized expressions or **Numba `@njit`** (`10^7–10^9 rows/s`). **Live 1 Hz serving:** Pre-allocated **Numba/C++ stateful ring buffer** or Flink `RocksDBStateBackend` keyed by `aircraft_tail`/`flight_id` (`< 10 µs` p99 per tick, zero GC pauses). | **Below Production Standard (D).** `414 ms/flight` makes 929M-row batch prep slow (~39 min on B777 alone) and mixes batch DataFrame APIs with row-loop code. **Upgrade:** Implement a **single-frame causal `StepProcessor` state struct** (for live 1 Hz ring-buffer / Flink / C++ serving) + **Numba `@njit` batch kernel** (zero training–serving skew, >50× faster). |
| **3. Asynchronous / Missing Sensors (`0.5 Hz` stagger & gaps)** | Causal `ffill` + `*_valid` binary mask + `dt > 5 s` reset; initializes `last = 0.0`; no `*_age_s`. | **GRU-D / ZOH+Staleness / Multi-rate KF:** Aerospace control loops prefer **multi-rate Kalman Filters** to eliminate ZOH phase lag; ML telemetry pipelines (GRU-D, Flink) use **ZOH `ffill` + binary mask $m_t$ + staleness age $\delta_t$ (`*_age_s`)** (and exponential decay toward baseline when $\delta_t$ grows), never `0.0` startup fill. | **Acceptable Core, Missing Staleness (C+).** Causal `ffill` + `*_valid` beats Pneuma's `na_value=0` square-wave bug, but lacks **`*_age_s`**, **`np.nan` startup initialization**, and **decay/masking** on prolonged dropouts. |
| **4. Sentinel & Glitch Handling (`4095.0` & zero-spikes)** | Hard threshold (`raw > 250` / non-finite) + hold-last + `is_sentinel_4095`; **no** zero-spike guard. | **Causal 1-sided Hampel filter (rolling MAD) + glitch-hold:** Holds last good value on spike and feeds filtered value back into buffer to prevent buffer poisoning, with flatline `eps` guard and separate outlier flag. | **Incomplete (C).** `4095.0` clipping is essential and verified (`clean_max = 158.0`), but missing the **causal 3-tap zero-spike hold** leaves `5,001` `n21/n22` spikes in 100 A320 flights and `0.0` drops in B777 unmitigated. |
| **5. B787 Offline-Unit Masking & Hysteresis** | Pointwise `rpm > 5000.0` binary flag (`*_active`). | **SCADA/IIoT Inactive-Unit Gating + Hysteresis:** Dual-threshold hysteresis (e.g., activate `> 5,500`, deactivate `< 4,500` or $k$-of-$m$ ticks) prevents chatter/re-ignition jitter, and **gates downstream residual/scaler math** whenever inactive. | **Half-Implemented (C).** Having `*_active` is right, but without **hysteresis** and **scaler/symmetry gating** (`PhaseRobustScaler` + `|L1-L2|` / `std4`), offline packs still leak into scaling and dispersion. |
| **6. Serialization, Versioning & Training–Serving Skew** | In-memory Python `@dataclass` (`PhaseRobustScaler`) with `dict` fields; **no** JSON/ONNX export, schema contract, or drift alarm. | **Zero Training–Serving Skew:** Either bake `PhaseRobustScaler` lookups into **ONNX graph initializers** or serialize **versioned JSON metadata** (`schema_version`, `feature_cols`, `eps`, `phase_med/iqr`, training PSI bin edges) validated via Pydantic/Protobuf at the API/Flink boundary. | **Prototype Only (D+).** Cannot deploy safely to ONNX Runtime / C++ / Flink without versioned artifact serialization and input schema validation. |

---

## 5. Prioritized Action Plan Before Model Training

1. **Fix `src/splits.py` (Critical/High):**
   - Restrict `mark_contemporaneous_normal_audit` to `df["split"] == target_split` (never `train`/`val`/`embargo`/`unused`).
   - Fix `assign_walk_forward_splits` so `(max_fault_ord, max_fault_ord + emb]` is labeled `"embargo"` (not `"unused"`), clarify/fix `val` access for `320-HPV` & `321-DIFF`, assert full-manifest FP disjointness (`train`/`val`/`test`/`late_normal_holdout`/`wf_fold_*`) and `sum(counts) == len(g)`, then **regenerate `data/splits/*_splits.parquet` and `splits_summary.json`**.
2. **Fix `src/preprocess.py` (Critical/High):**
   - Mask offline `787-CAC` rows (`*_active == 1`) inside `PhaseRobustScaler.fit` (plus optional recency weights) and guard `NaN` `flight_phase` in `transform` so it falls back to `global_med` / `global_iqr` rather than casting `NaN -> int16(0)`.
   - Add the **causal 3-tap zero-spike hold** (airborne `phase >= 3`, `last > 10.0`) + `is_zero_glitch` flag, change startup/gap-reset `last` from `0.0` to `np.nan`, and emit `*_age_s` staleness counters.
   - Replace `np.clip` inside the `777-PRSOV` Python loop with a **Numba `@njit` batch kernel + stateful `StepProcessor`** (eliminating the `414 ms/flight` bottleneck and unifying batch/streaming logic).
   - Add `PhaseRobustScaler.to_json()` / `from_json()` with `schema_version` & column-order validation, plus monotonic `time` checks.
3. **Harden `tests/test_splits.py` & `tests/test_preprocess.py` + Fix `ruff` `UP037`:**
   - Add regression tests covering every bug above (audit-pool `train` exclusion, walk-forward zero-`"unused"` check, `787-CAC` offline-masked scaler fit, `777-PRSOV` zero-spike causal hold, row-0 `NaN`, `dt > 5s` reset, `NaN` phase in scaler, and 4-aircraft future-mutation causality).
