"""Unit tests verifying strict 1 Hz causality and sanitization in preprocess.py."""

import numpy as np
import pandas as pd

from src.preprocess import PhaseRobustScaler, sanitize_flight_causal


def test_airbus_causal_ffill_no_future_leak():
    n = 10
    df = pd.DataFrame({
        "time": np.arange(n, dtype=np.int64) * 1_000_000_000,
        "col_0": np.full(n, np.nan, dtype=np.float32),
        "flight_phase": np.full(n, 6.0, dtype=np.float32),
        "pack1_ram_i_dr": np.array([10.0, np.nan, 12.0, np.nan, 14.0, np.nan, 16.0, np.nan, 18.0, np.nan], dtype=np.float32),
        "pack2_ram_i_dr": np.array([np.nan, 20.0, np.nan, 22.0, np.nan, 24.0, np.nan, 26.0, np.nan, 28.0], dtype=np.float32),
        "pack1_ram_o_dr": np.zeros(n, dtype=np.float32),
    })
    clean1 = sanitize_flight_causal(df, "320-DIFF")
    assert "col_0" not in clean1.columns
    assert "pack1_ram_o_dr" not in clean1.columns
    assert clean1["pack1_ram_i_dr"].iloc[1] == 10.0
    assert clean1["pack1_ram_i_dr_valid"].iloc[1] == 0.0

    # Mutate future timestamps (index >= 5) and ensure past (index < 5) is bit-identical
    df_mut = df.copy()
    df_mut.loc[5:, "pack1_ram_i_dr"] = 999.0
    clean2 = sanitize_flight_causal(df_mut, "320-DIFF")
    pd.testing.assert_frame_equal(clean1.iloc[:5], clean2.iloc[:5])


def test_b777_sentinel_clip_and_flag():
    df = pd.DataFrame({
        "time": np.arange(4, dtype=np.int64) * 1_000_000_000,
        "col_0": np.full(4, np.nan, dtype=np.float32),
        "flight_phase": np.full(4, 6.0, dtype=np.float32),
        "e60031500l": np.array([45.0, 4095.0, 46.0, 47.0], dtype=np.float32),
    })
    clean = sanitize_flight_causal(df, "777-PRSOV")
    assert clean["is_sentinel_4095"].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert clean["e60031500l"].tolist() == [45.0, 45.0, 46.0, 47.0]


def test_phase_robust_scaler_frozen():
    tr = pd.DataFrame({"flight_phase": [6, 6, 6, 6], "x": [10.0, 12.0, 14.0, 16.0]})
    te = pd.DataFrame({"flight_phase": [6, 6], "x": [100.0, 12.0]})
    sc = PhaseRobustScaler(["x"]).fit(tr)
    out = sc.transform(te)
    assert np.isfinite(out["x"]).all()
    assert out["x"].iloc[0] > 10.0
