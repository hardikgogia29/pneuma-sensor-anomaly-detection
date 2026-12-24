"""Unit tests verifying vectorized strict 1 Hz causality and sanitization in preprocess.py."""

import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    MISSING_PHASE_SENTINEL,
    PhaseRobustScaler,
    sanitize_flight_causal,
)


def test_airbus_causal_ffill_age_and_no_future_leak():
    n = 10
    df = pd.DataFrame({
        "time": np.arange(n, dtype=np.int64) * 1_000_000_000,
        "col_0": np.full(n, np.nan, dtype=np.float32),
        "flight_phase": np.full(n, 6.0, dtype=np.float32),
        "pack1_ram_i_dr": np.array([np.nan, 10.0, np.nan, 12.0, np.nan, 14.0, np.nan, 16.0, np.nan, 18.0], dtype=np.float32),
        "pack2_ram_i_dr": np.array([20.0, np.nan, 22.0, np.nan, 24.0, np.nan, 26.0, np.nan, 28.0, np.nan], dtype=np.float32),
        "pack1_ram_o_dr": np.zeros(n, dtype=np.float32),
        "n21": np.array([80.0, 81.0, 0.0, 82.0, 83.0, 84.0, 85.0, 86.0, 87.0, 88.0], dtype=np.float32),
    })
    clean1 = sanitize_flight_causal(df, "320-DIFF")
    assert "col_0" not in clean1.columns
    assert "pack1_ram_o_dr" not in clean1.columns
    # Row 0 NaN stays NaN (never fabricated 0.0)
    assert np.isnan(clean1["pack1_ram_i_dr"].iloc[0])
    assert np.isnan(clean1["pack1_ram_i_dr_age_s"].iloc[0])
    # Causal ffill + staleness age
    assert clean1["pack1_ram_i_dr"].iloc[2] == 10.0
    assert clean1["pack1_ram_i_dr_valid"].iloc[2] == 0.0
    assert clean1["pack1_ram_i_dr_age_s"].iloc[2] == 1.0
    # Causal 3-tap glitch hold removes isolated n21=0.0 at t=2
    assert clean1["n21"].iloc[2] == 81.0

    # Mutate future rows (index >= 5) and ensure past (index < 5) is bit-identical
    df_mut = df.copy()
    df_mut.loc[5:, "pack1_ram_i_dr"] = 999.0
    df_mut.loc[5:, "n21"] = 0.0
    clean2 = sanitize_flight_causal(df_mut, "320-DIFF")
    pd.testing.assert_frame_equal(clean1.iloc[:5], clean2.iloc[:5])


def test_b777_sentinel_clip_and_flag():
    df = pd.DataFrame({
        "time": np.arange(5, dtype=np.int64) * 1_000_000_000,
        "col_0": np.full(5, np.nan, dtype=np.float32),
        "flight_phase": np.full(5, 6.0, dtype=np.float32),
        "e60031500l": np.array([45.0, 4095.0, 46.0, 47.0, 0.0], dtype=np.float32),
    })
    clean = sanitize_flight_causal(df, "777-PRSOV")
    assert clean["is_sentinel_4095"].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert clean["e60031500l"].tolist() == [45.0, 45.0, 46.0, 47.0, 47.0]


def test_unsorted_timestamps_raise():
    df = pd.DataFrame({
        "time": np.array([2_000_000_000, 1_000_000_000], dtype=np.int64),
        "flight_phase": np.array([6.0, 6.0], dtype=np.float32),
    })
    with pytest.raises(ValueError, match="monotonically"):
        sanitize_flight_causal(df, "320-DIFF")


def test_b787_active_mask_excludes_offline_from_scaler():
    # Half of rows are offline (rpm=0), half active (rpm ~ 30000)
    tr = pd.DataFrame({
        "flight_phase": [6] * 20,
        "casrcac1rpmpm_ctl_01": [0.0] * 10 + [29000.0 + i * 100.0 for i in range(10)],
    })
    tr_clean = sanitize_flight_causal(tr, "787-CAC")
    sc = PhaseRobustScaler(["casrcac1rpmpm_ctl_01"]).fit(tr_clean)
    assert sc.phase_med[6]["casrcac1rpmpm_ctl_01"] > 28000.0

    # NaN flight_phase routes cleanly to global stats (not Phase 0)
    te = pd.DataFrame({"flight_phase": [np.nan], "casrcac1rpmpm_ctl_01": [29450.0]})
    out = sc.transform(te)
    assert np.isfinite(out["casrcac1rpmpm_ctl_01"]).all()
    assert MISSING_PHASE_SENTINEL == -1
