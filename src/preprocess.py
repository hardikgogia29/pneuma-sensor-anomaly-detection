"""Vectorized, strictly causal 1 Hz preprocessing & frozen Normal-Train robust scaling.

All operations depend ONLY on timestamps <= t within the same flight (zero future lookahead):
  - Drops dead/artifact channels (`col_0`, `pack1_ram_o_dr`, `pack2_ram_o_dr`).
  - Validates monotonic timestamps (`dt >= 0`); resets causal hold buffers on `dt > 5 s`.
  - Vectorized causal `ffill` (initialized to `NaN`, NEVER `0.0`) + `*_valid` mask
    + `*_age_s` staleness age for Airbus staggered 0.5 Hz ram-air doors.
  - Causal integer rounding `floor(phase + 0.5)` preserving `NaN` as `-1` sentinel
    (routed cleanly to global scaler fallback instead of Phase 0).
  - Vectorized causal 3-tap glitch hold (`[t-2, t-1, t]`) on isolated zero-dropouts
    for continuous pressure/rotor channels (`n21`, `n22`, B777 pressures).
  - B777: physical clipping `[0, 250] psi` + explicit `is_sentinel_4095` flag.
  - B787: explicit active-CAC binary masks (`rpm > 5,000`) for `L1/L2/R1/R2`.
  - `PhaseRobustScaler`: fits `(median, IQR)` strictly on active `Normal Train` rows only
    (auto-masking offline B787 CAC channels so `rpm == 0` never corrupts statistics).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DROP_COLS = ("col_0", "pack1_ram_o_dr", "pack2_ram_o_dr")
AIRBUS_RAM_DOORS = ("pack1_ram_i_dr", "pack2_ram_i_dr")
AIRBUS_GLITCH_COLS = ("n21", "n22")
B777_PRESS_COLS = ("e60031500l", "e60031500r", "e60041500l", "e60041500r")
B787_CAC_GROUPS: dict[str, tuple[str, ...]] = {
    "caslcac1_active": (
        "caslcac1rpmpm_ctl_01",
        "caslcac1outempmp_01",
        "caslcac1oupresmp_01",
        "caslcac1surgemp_c_01",
    ),
    "caslcac2_active": (
        "caslcac2rpmpm_ctl_01",
        "caslcac2outempmp_01",
        "caslcac2oupresmp_01",
        "caslcac2surgemp_c_01",
    ),
    "casrcac1_active": (
        "casrcac1rpmpm_ctl_01",
        "casrcac1outempmp_01",
        "casrcac1oupresmp_01",
        "casrcac1surgemp_c_01",
    ),
    "casrcac2_active": (
        "casrcac2rpmpm_ctl_01",
        "casrcac2outempmp_01",
        "casrcac2oupresmp_01",
        "casrcac2surgemp_c_01",
    ),
}
B787_CAC_RPM_COLS = (
    "caslcac1rpmpm_ctl_01",
    "caslcac2rpmpm_ctl_01",
    "casrcac1rpmpm_ctl_01",
    "casrcac2rpmpm_ctl_01",
)
MISSING_PHASE_SENTINEL = -1
GAP_NS = 5_000_000_000  # 5 seconds in nanoseconds


def _default_b787_mask_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for mask_col, cols in B787_CAC_GROUPS.items():
        for c in cols:
            mapping[c] = mask_col
    return mapping


def _vectorized_causal_ffill_with_age(
    raw: np.ndarray,
    valid: np.ndarray,
    time_ns: np.ndarray | None,
    gap_reset: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal vectorized forward-fill (init=NaN) + staleness age (seconds).

    Resets hold state to `NaN` across any `gap_reset` tick (`dt > 5 s`).
    """
    n = len(raw)
    if n == 0:
        return raw.astype(np.float32), np.empty(0, dtype=np.float32)

    idx = np.arange(n, dtype=np.int64)
    # Segment id increments on every gap reset so ffill never crosses a telemetry gap
    seg_id = np.cumsum(gap_reset.astype(np.int64))
    last_valid_idx = np.where(valid, idx, -1)
    # Segment-local cumulative max index
    last_valid_idx = pd.Series(last_valid_idx).groupby(seg_id).cummax().to_numpy()

    has_prev = last_valid_idx >= 0
    safe_idx = np.where(has_prev, last_valid_idx, 0)
    filled = np.where(has_prev, raw[safe_idx], np.nan).astype(np.float32)

    if time_ns is not None:
        age_s = np.where(has_prev, (time_ns - time_ns[safe_idx]) / 1e9, np.nan).astype(np.float32)
    else:
        age_s = np.where(has_prev, (idx - safe_idx).astype(np.float64), np.nan).astype(np.float32)
    return filled, age_s


def _vectorized_causal_3tap_zero_hold(
    vals: np.ndarray,
    gap_reset: np.ndarray,
    threshold: float = 5.0,
) -> np.ndarray:
    """Causal 3-tap glitch hold: replaces isolated `<= 0.0` dropout if `[t-2, t-1] > threshold`.

    Strictly causal — only inspects `[t-2, t-1, t]` inside the same contiguous segment.
    """
    n = len(vals)
    if n < 3:
        return vals
    p1 = np.empty(n, dtype=vals.dtype)
    p2 = np.empty(n, dtype=vals.dtype)
    p1[0] = np.nan
    p1[1:] = vals[:-1]
    p2[:2] = np.nan
    p2[2:] = vals[:-2]

    same_seg = (~gap_reset) & (~np.r_[True, gap_reset[:-1]])
    is_glitch = (
        same_seg
        & np.isfinite(vals)
        & (vals <= 0.0)
        & np.isfinite(p1)
        & (p1 > threshold)
        & np.isfinite(p2)
        & (p2 > threshold)
    )
    return np.where(is_glitch, p1, vals).astype(np.float32)


def sanitize_flight_causal(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    """Apply vectorized, strictly causal sanitization to a single flight DataFrame."""
    out = df.copy()
    for c in DROP_COLS:
        if c in out.columns:
            out = out.drop(columns=[c])

    n = len(out)
    time_ns: np.ndarray | None = None
    gap_reset = np.zeros(n, dtype=bool)
    if "time" in out.columns and n > 0:
        time_ns = out["time"].to_numpy(dtype=np.int64)
        if n > 1:
            dt = np.diff(time_ns, prepend=time_ns[0])
            if np.any(dt < 0):
                raise ValueError("Timestamps are not monotonically non-decreasing (found dt < 0).")
            gap_reset = dt > GAP_NS

    # Causal integer flight_phase; NaNs map to MISSING_PHASE_SENTINEL (-1) -> global scaler fallback
    if "flight_phase" in out.columns:
        raw_ph = pd.to_numeric(out["flight_phase"], errors="coerce").to_numpy(dtype=np.float32)
        ph_ff, _ = _vectorized_causal_ffill_with_age(raw_ph, np.isfinite(raw_ph), time_ns, gap_reset)
        out["flight_phase"] = np.where(
            np.isfinite(ph_ff), np.floor(ph_ff + 0.5), MISSING_PHASE_SENTINEL
        ).astype(np.int16)

    # Airbus: staggered 0.5 Hz ram doors -> causal ffill (init=NaN) + *_valid + *_age_s
    if subset.startswith(("320-", "321-")):
        for col in AIRBUS_RAM_DOORS:
            if col in out.columns:
                raw = out[col].to_numpy(dtype=np.float32)
                valid = np.isfinite(raw)
                filled, age_s = _vectorized_causal_ffill_with_age(raw, valid, time_ns, gap_reset)
                out[col] = filled
                out[f"{col}_valid"] = valid.astype(np.float32)
                out[f"{col}_age_s"] = age_s

        # Causal 3-tap glitch hold on isolated N2 zero-dropouts
        for col in AIRBUS_GLITCH_COLS:
            if col in out.columns:
                out[col] = _vectorized_causal_3tap_zero_hold(
                    out[col].to_numpy(dtype=np.float32), gap_reset, threshold=5.0
                )

    # B777: 4095.0 sentinel flag + causal hold/clip [0, 250] psi + causal 3-tap zero-glitch hold
    if subset == "777-PRSOV":
        any_sentinel = np.zeros(n, dtype=np.float32)
        for col in B777_PRESS_COLS:
            if col in out.columns:
                raw = out[col].to_numpy(dtype=np.float32)
                is_sent = (raw > 250.0) | (~np.isfinite(raw)) | (raw < 0.0)
                any_sentinel = np.maximum(any_sentinel, is_sent.astype(np.float32))
                valid = ~is_sent
                filled, _ = _vectorized_causal_ffill_with_age(
                    np.clip(raw, 0.0, 250.0), valid, time_ns, gap_reset
                )
                out[col] = _vectorized_causal_3tap_zero_hold(filled, gap_reset, threshold=5.0)
        out["is_sentinel_4095"] = any_sentinel

    # B787: explicit active-CAC masks (rpm > 5,000) to avoid offline-pack contamination
    if subset == "787-CAC":
        for col in B787_CAC_RPM_COLS:
            if col in out.columns:
                rpm = out[col].to_numpy(dtype=np.float32)
                tag = col.replace("rpmpm_ctl_01", "_active")
                out[tag] = (np.isfinite(rpm) & (rpm > 5000.0)).astype(np.float32)

    return out


@dataclass
class PhaseRobustScaler:
    """Frozen per-phase (median, IQR) scaler fitted strictly on active Normal Train rows."""

    feature_cols: list[str]
    eps: float = 1e-4
    active_mask_map: dict[str, str] | None = None
    global_med: dict[str, float] = field(default_factory=dict)
    global_iqr: dict[str, float] = field(default_factory=dict)
    phase_med: dict[int, dict[str, float]] = field(default_factory=dict)
    phase_iqr: dict[int, dict[str, float]] = field(default_factory=dict)

    def _active_values(self, df: pd.DataFrame, col: str) -> np.ndarray:
        vals = df[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(vals)
        mask_map = self.active_mask_map if self.active_mask_map is not None else _default_b787_mask_map()
        mask_col = mask_map.get(col)
        if mask_col and mask_col in df.columns:
            mask &= df[mask_col].to_numpy(dtype=np.float64) > 0.5
        return vals[mask]

    def fit(self, df_normal_train: pd.DataFrame) -> PhaseRobustScaler:
        for c in self.feature_cols:
            vals = self._active_values(df_normal_train, c)
            if len(vals) == 0:
                self.global_med[c], self.global_iqr[c] = 0.0, 1.0
            else:
                q25, q50, q75 = np.percentile(vals, [25, 50, 75])
                self.global_med[c] = float(q50)
                self.global_iqr[c] = float(max(q75 - q25, self.eps))

        if "flight_phase" in df_normal_train.columns:
            for ph, grp in df_normal_train.groupby("flight_phase"):
                ph_i = int(ph)
                if ph_i == MISSING_PHASE_SENTINEL:
                    continue
                self.phase_med[ph_i] = {}
                self.phase_iqr[ph_i] = {}
                for c in self.feature_cols:
                    vals = self._active_values(grp, c)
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
        phases = (
            pd.to_numeric(out["flight_phase"], errors="coerce")
            .fillna(MISSING_PHASE_SENTINEL)
            .to_numpy(dtype=np.int16)
            if "flight_phase" in out.columns
            else None
        )
        for c in self.feature_cols:
            x = out[c].to_numpy(dtype=np.float64)
            if phases is None or not self.phase_med:
                out[c] = ((x - self.global_med[c]) / self.global_iqr[c]).astype(np.float32)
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

    def save(self, path: str | Path) -> Path:
        """Serialize fitted scaler parameters to pure JSON (no pickle risk)."""
        import json

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_cols": list(self.feature_cols),
            "eps": float(self.eps),
            "active_mask_map": self.active_mask_map,
            "global_med": {k: float(v) for k, v in self.global_med.items()},
            "global_iqr": {k: float(v) for k, v in self.global_iqr.items()},
            "phase_med": {str(ph): {k: float(v) for k, v in md.items()} for ph, md in self.phase_med.items()},
            "phase_iqr": {str(ph): {k: float(v) for k, v in id_.items()} for ph, id_ in self.phase_iqr.items()},
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> PhaseRobustScaler:
        """Load a previously serialized pure-JSON `PhaseRobustScaler`."""
        import json

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            feature_cols=list(payload["feature_cols"]),
            eps=float(payload.get("eps", 1e-4)),
            active_mask_map=payload.get("active_mask_map"),
            global_med={k: float(v) for k, v in payload["global_med"].items()},
            global_iqr={k: float(v) for k, v in payload["global_iqr"].items()},
            phase_med={int(ph): {k: float(v) for k, v in md.items()} for ph, md in payload.get("phase_med", {}).items()},
            phase_iqr={int(ph): {k: float(v) for k, v in id_.items()} for ph, id_ in payload.get("phase_iqr", {}).items()},
        )
