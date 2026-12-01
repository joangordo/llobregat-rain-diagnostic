import numpy as np
import pandas as pd

from llobregat_diag.oracle import columns_for_horizon, oracle_features


def test_oracle_sums_the_next_window_only():
    idx = pd.date_range("2020-01-01", periods=40, freq="30min", tz="UTC")
    rain = pd.DataFrame({"a": np.arange(40, dtype=float), "b": 2 * np.ones(40)}, index=idx)
    f = oracle_features(rain, idx[:30], [1, 3], {"a": 1, "b": 3})
    # Row t gets the rain of (t, t + 1 h]: the next two half hours, never the current one
    assert f["fr_a_next_1h"].iloc[0] == 1 + 2
    assert f["fr_a_next_3h"].iloc[10] == sum(range(11, 17))
    assert f["fr_b_next_3h"].iloc[5] == 12
    # Basin: area-weighted mean of the sub-basins
    assert np.isclose(f["fr_basin_next_1h"].iloc[0], (3 * 1 + 4 * 3) / 4)
    assert f["fr_basin_imax_next_1h"].iloc[0] == (2 * 1 + 2 * 3) / 4 * 0 + (2 + 2 * 3) / 4


def test_oracle_is_nan_beyond_the_series():
    idx = pd.date_range("2020-01-01", periods=10, freq="30min", tz="UTC")
    rain = pd.DataFrame({"a": np.ones(10)}, index=idx)
    f = oracle_features(rain, idx, [3], {"a": 1})
    assert f["fr_a_next_3h"].iloc[:4].notna().all()
    assert f["fr_a_next_3h"].iloc[4:].isna().all()


def test_columns_for_horizon_keep_windows_up_to_h():
    cols = ["fr_a_next_1h", "fr_a_next_6h", "fr_basin_next_12h", "q_now"]
    assert columns_for_horizon(cols, 6) == ["fr_a_next_1h", "fr_a_next_6h"]
