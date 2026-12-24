# Engineering Task Log: Splitting & Causal Preprocessing Strategy

## Task Log 1 — Leakage-Free Splitting Strategy (`src/splits.py`)

**Inputs:** Deduplicated, strictly sorted manifests (`data/dedup/airbus_dedup_manifest.parquet`, `data/dedup/boeing_dedup_manifest.parquet`) totaling **71,752 clean flights / 929,256,824 rows** (`0` within-subset `N∩F` overlaps, `0` within-subset duplicates).

### Rules Enforced
1. **Primary Split — 7 Well-Distributed Subsets** (`320-DIFF`, `320-LOW`, `320-PRV`, `320-WEAV`, `321-WEAV`, `777-PRSOV`, `787-CAC`):
   - **Purged Global Chronological `70/10/20`** ordered strictly by `flight_ordinal`.
   - Embargo gap between `train`/`val` and `val`/`test`: $\Delta_{\text{emb}} = \max(50, \lceil 0.01 N_{\text{clean}} \rceil)$ (`64–97` ordinals).
   - No future flights enter `train` or `val`; all metrics evaluated at **natural prevalence** (`P@R10`, `AUPRC`, `Lift = AUPRC / π`, `VUS-PR`, `FA / 100 FH`).
2. **Primary Split — 2 Early-Fault Subsets** (`321-DIFF` faults end at `4309`; `320-HPV` faults end at `7444`):
   - **3-Fold Expanding-Window Purged Walk-Forward CV** strictly within the fault-active era (`flight_ordinal <= max_fault_ordinal`), with embargo $\Delta_{\text{emb}}$ separating expanding train and validation blocks.
   - **Late Normal-Only Holdout** (`flight_ordinal > max_fault_ordinal + Δ_emb`) reserved exclusively to measure out-of-time **`FA / 100 flight-hours`**.
3. **Confounder Audits (Every Subset):**
   - **Contemporaneous-Normal Matched Audit (`audit_contemp_normal`):** Pairs every test/val fault with nearest-in-time normal flights (`±250` ordinals) to verify models learn physical fault signatures rather than calendar-era drift.
   - **`777-PRSOV` Duration-Caliper Slice (`audit_duration_matched`):** 1:1 duration-matched normal/fault test subset (`±15 min`) controlling for the `+219 min` long-haul fault duration confounder.
   - **Cross-Subset / Cross-Aircraft Grouping:** Every row carries `content_fingerprint` so multi-subset training or transfer (`320-DIFF → 321-DIFF`, `320-WEAV ↔ 321-WEAV`) never leaks any of the `18,888` shared Airbus physical flights.

---

## Task Log 2 — Causal 1 Hz Preprocessing Strategy (`src/preprocess.py`)

### Normalization Policy (Production-Grade)
- **Raw physical units** are preserved for physics/tree features (`|E1 - E2|`, `dp = e60031500 - e60041500`, `is_sentinel_4095_t`).
- **For neural/DL models**, we fit a **phase-conditioned robust scaler `(median, IQR)` strictly on `Normal Train` rows only** and freeze it forever. Incoming live 1 Hz frames during `val`, `test`, and real-time deployment are transformed with those frozen parameters—**never** recomputed on the live flight or test batch (zero lookahead, zero leakage).

### Online Frame-by-Frame Sanitization
1. **Drop dead/artifact columns everywhere:** `col_0` (100% NaN), `pack1_ram_o_dr`, `pack2_ram_o_dr` (~100% constant `0.0`).
2. **Staggered `0.5 Hz` ram-air doors (`320-*`, `321-DIFF`):** Strictly **causal forward-fill** (never zero-fill, never `bfill`) + binary staleness/validity mask (`*_valid`, `*_age_s`).
3. **Fractional `flight_phase` (`321-WEAV`):** Causal integer rounding `floor(phase + 0.5)`.
4. **Isolated zero-spikes & `4095.0` saturation sentinels (`777-PRSOV`):** Causal 3-tap glitch hold + physical range clipping `[0, 250] psi` + explicit binary `is_sentinel_4095_t` indicator.
5. **Offline CAC masking (`787-CAC`):** Explicit active-CAC binary masks (`rpm > 5,000`) for `L1/L2/R1/R2` so normal single-pack/Right-Pack-off dispatch is not amplified into fake anomalies.
6. **Reset Watchdog:** Reset causal state buffer on any `dt > 5 s` gap or new `flight_id`.
