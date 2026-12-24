"""Causal 1 Hz preprocessing & frozen Normal-Train robust scaling for Pneuma.

Zero future lookahead:
  - Drops dead/artifact channels (`col_0`, `pack1_ram_o_dr`, `pack2_ram_o_dr`).
  - Strictly causal forward-fill (`ffill`) + validity/staleness tracking for 0.5 Hz ram doors.
  - Causal phase rounding `floor(phase + 0.5)` for `321-WEAV`.
  - Causal physical clipping `[0, 250] psi` + `is_sentinel_4095` flag for `777-PRSOV`.
  - Active-CAC binary masks (`rpm > 5000`) for `787-CAC`.
  - `PhaseRobustScaler`: fits `(median, IQR)` ONLY on Normal Train rows; transforms
    live/val/test streams causally with frozen statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DROP_COLS = ("col_0", "pack1_ram_o_dr", "pack2_ram_o_dr")
AIRBUS_RAM_DOORS = ("pack1_ram_i_dr", "pack2_ram_i_dr")
B777_PRESS_COLS = ("e60031500l", "e60031500r", "e60041500l", "e60041500r")
B787_CAC_RPM_COLS = (
    "caslcac1rpmpm_ctl_01",
    "caslcac2rpmpm_ctl_01",
    "casrcac1rpmpm_ctl_01",
    "casrcac2rpmpm_ctl_01",
)


def sanitize_flight_causal(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    """Apply strictly causal, row-by-row-equivalent sanitization to a single flight."""
    out = df.copy()
    for c in DROP_COLS:
        if c in out.columns:
            out = out.drop(columns=[c])

    # Causal integer flight_phase (fixes fractional phases in 321-WEAV)
    if "flight_phase" in out.columns:
        out["flight_phase"] = np.floor(
            pd.to_numeric(out["flight_phase"], errors="coerce").ffill().fillna(0.0).to_numpy() + 0.5
        ).astype(np.int16)

    # Reset forward-fill across any dt > 5 s telemetry gap
    gap_reset = np.zeros(len(out), dtype=bool)
    if "time" in out.columns and len(out) > 1:
        t = out["time"].to_numpy(dtype=np.int64)
        dt = np.diff(t, prepend=t[0])
        gap_reset = dt > 5_000_000_000  # 5 seconds in ns

    # Airbus 0.5 Hz staggered ram doors: causal ffill + validity flag (NEVER zero-fill)
    if subset.startswith(("320-", "321-")):
        for col in AIRBUS_RAM_DOORS:
            if col in out.columns:
                raw = out[col].to_numpy(dtype=np.float32)
                valid = np.isfinite(raw)
                out[f"{col}_valid"] = valid.astype(np.float32)
                ff = np.empty_like(raw)
                last = np.float32(0.0)
                for i in range(len(raw)):
                    if gap_reset[i]:
                        last = np.float32(0.0)
                    if valid[i]:
                        last = raw[i]
                    ff[i] = last
                out[col] = ff

    # B777: 12-bit 4095.0 sentinel flag + causal hold/clip to [0, 250] psi
    if subset == "777-PRSOV":
        any_sentinel = np.zeros(len(out), dtype=np.float32)
        for col in B777_PRESS_COLS:
            if col in out.columns:
                raw = out[col].to_numpy(dtype=np.float32)
                is_sent = (raw > 250.0) | (~np.isfinite(raw))
                any_sentinel = np.maximum(any_sentinel, is_sent.astype(np.float32))
                clipped = np.empty_like(raw)
                last = np.float32(0.0)
                for i in range(len(raw)):
                    if gap_reset[i]:
                        last = np.float32(0.0)
                    if not is_sent[i] and raw[i] >= 0.0:
                        last = raw[i]
                    clipped[i] = np.clip(last, 0.0, 250.0)
                out[col] = clipped
        out["is_sentinel_4095"] = any_sentinel

    # B787: explicit active-CAC masks (rpm > 5,000) to avoid offline-pack false alarms
    if subset == "787-CAC":
        for col in B787_CAC_RPM_COLS:
            if col in out.columns:
                tag = col.replace("rpmpm_ctl_01", "_active")
                out[tag] = (out[col].to_numpy(dtype=np.float32) > 5000.0).astype(np.float32)

    return out


@dataclass
class PhaseRobustScaler:
    """Frozen per-phase (median, IQR) scaler fitted strictly on Normal Train rows."""

    feature_cols: list[str]
    eps: float = 1e-4
    global_med: dict[str, float] = field(default_factory=dict)
    global_iqr: dict[str, float] = field(default_factory=dict)
    phase_med: dict[int, dict[str, float]] = field(default_factory=dict)
    phase_iqr: dict[int, dict[str, float]] = field(default_factory=dict)

    def fit(self, df_normal_train: pd.DataFrame) -> "PhaseRobustScaler":
        for c in self.feature_cols:
            vals = df_normal_train[c].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                self.global_med[c], self.global_iqr[c] = 0.0, 1.0
            else:
                q25, q50, q75 = np.percentile(vals, [25, 50, 75])
                self.global_med[c] = float(q50)
                self.global_iqr[c] = float(max(q75 - q25, self.eps))

        if "flight_phase" in df_normal_train.columns:
            for ph, grp in df_normal_train.groupby("flight_phase"):
                ph_i = int(ph)
                self.phase_med[ph_i] = {}
                self.phase_iqr[ph_i] = {}
                for c in self.feature_cols:
                    vals = grp[c].to_numpy(dtype=np.float64)
                    vals = vals[np.isfinite(vals)]
                    if len(vals) < 10:
                        self.phase_med[ph_i][c] = self.global_med[c]
                        self.phase_iqr[ph_i][c] = self.global_iqr[c]
                    else:
                        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
                        self.phase_med[ph_i][c] = float(q50)
                        self.phase_iqr[ph_i][c] = float(max(q75 - q25, self.eps))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        phases = out["flight_phase"].to_numpy(dtype=np.int16) if "flight_phase" in out.columns else None
        for c in self.feature_cols:
            x = out[c].to_numpy(dtype=np.float64)
            if phases is None or not self.phase_med:
                med = self.global_med[c]
                iqr = self.global_iqr[c]
                out[c] = ((x - med) / iqr).astype(np.float32)
            else:
                med_arr = np.full(len(x), self.global_med[c], dtype=np.float64)
                iqr_arr = np.full(len(x), self.global_iqr[c], dtype=np.float64)
                for ph_i, mdict in self.phase_med.items():
                    mask = phases == ph_i
                    if mask.any():
                        med_arr[mask] = mdict[c]
                        iqr_arr[mask] = self.phase_iqr[ph_i][c]
                out[c] = ((x - med_arr) / iqr_arr).astype(np.float32)
        return out
