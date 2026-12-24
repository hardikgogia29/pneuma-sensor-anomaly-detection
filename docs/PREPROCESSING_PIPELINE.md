# Causal 1 Hz Preprocessing Pipeline Specification (`src/preprocess.py`)

**Scope:** Strict real-time, frame-by-frame causal sanitization and frozen `Normal Train`-only scaling for all 4 aircraft families (`A320`, `A321`, `B777`, `B787`).

---

## 1. Core Guarantees
1. **Strict causality (zero future lookahead):** Output at timestamp $t$ depends **only** on inputs at timestamps $\le t$ within the same flight. Mutating any future row ($> t$) must produce bit-identical outputs for all rows $\le t$.
2. **Per-flight state reset:** Any `flight_id` boundary or telemetry gap with `dt > 5 s` (`5,000,000,000 ns`) resets all causal forward-fill buffers.
3. **Production-grade normalization policy:**
   - **Raw physical units** are retained for physics/symmetry features (`|E1 - E2|`, `dp = e60031500 - e60041500`, `is_sentinel_4095`).
   - **For neural/DL models**, `PhaseRobustScaler` computes per-`flight_phase` `(median, IQR)` **strictly on `Normal Train` rows only** (never Val, never Test, never live flight batches).
   - Live/Val/Test frames are transformed with those frozen `(median, IQR)` parameters. On-the-go whole-flight normalization (`x /= sd + 1e-5`) is **prohibited**.

---

## 2. Channel-Level Sanitization Rules

| Scope | Rule | Rationale (from EDA & Audit) |
| :--- | :--- | :--- |
| **All subsets** | Drop `col_0`, `pack1_ram_o_dr`, `pack2_ram_o_dr` | `col_0` is 100% NaN; `pack*_ram_o_dr` are ~100% constant `0.0` with rare kurtosis `>55k–205k` glitches |
| **All subsets** | Monotonic timestamp check (`dt >= 0`) & gap watchdog (`dt > 5 s`) | Raises on backward jumps; resets vectorized `ffill` buffers to `NaN` across outages |
| **All subsets** | Causal integer phase: `floor(flight_phase + 0.5)` after causal `ffill`; missing → `-1` | Repairs fractional `flight_phase` values (`321-WEAV`); routes missing phases to global scaler fallback |
| **Airbus (`320-*`, `321-*`)** | Vectorized causal `ffill` (init=`NaN`) on `pack1/2_ram_i_dr` + `*_valid` + `*_age_s` + 3-tap zero-glitch hold on `n21/n22` | Fixes `0.5 Hz` staggered square waves, avoids fabricating `0.0` at startup, removes isolated zero-dropouts |
| **Boeing `777-PRSOV`** | Flag `raw > 250.0` / `< 0.0` / non-finite via `is_sentinel_4095`; vectorized causal hold/clip `[0, 250] psi` + 3-tap zero-glitch hold | Eliminates 12-bit `4095.0` spikes (`0.50% N` vs `1.25% F`) & isolated zero-dropouts at **~4.7M rows/s** |
| **Boeing `787-CAC`** | Add explicit binary active-CAC masks (`rpm > 5,000`) for `L1/L2/R1/R2`; auto-masked inside `PhaseRobustScaler.fit` | Prevents normal offline Right-Pack dispatch (`8% → 48%` Q1→Q4 drift) from corrupting `(median, IQR)` |

---

## 3. `PhaseRobustScaler` Specification
- **Fit:** Executed strictly on `Normal Train` (`split == "train"` and `label == 0`).
  - Global fallback `(median, max(IQR, eps))` with `eps = 1e-4`.
  - Per-`flight_phase` `(median, max(IQR, eps))`; falls back to global stats when a phase has `< 10` finite samples.
- **Transform:** Elementwise `float32` scaling `((x - median) / IQR)` using frozen training dicts. Does not mutate input DataFrame.

---

## 4. Verification
- Unit tests: `pytest tests/test_preprocess.py`
  - Future-mutation causality test (`clean1.iloc[:5] == clean2.iloc[:5]` when future rows are set to `999.0`).
  - `777-PRSOV` `4095.0` sentinel flagging & clipping test.
  - Frozen `PhaseRobustScaler` test confirming Test outliers do not shift transform stats.
