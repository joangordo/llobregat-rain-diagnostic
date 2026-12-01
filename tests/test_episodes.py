import numpy as np
import pandas as pd

from llobregat_diag.config import EpisodeConfig
from llobregat_diag.episodes import (
    assign_groups,
    group_folds,
    hydro_year,
    in_windows,
    select_episodes,
)


def _flow(peaks: dict[str, float]) -> pd.Series:
    idx = pd.date_range("2015-10-01", "2020-09-30 23:30", freq="30min", tz="UTC")
    q = pd.Series(10.0, index=idx)
    for t, v in peaks.items():
        c = idx.get_loc(pd.Timestamp(t, tz="UTC"))
        q.iloc[c - 12 : c + 13] = v * np.exp(-np.abs(np.arange(-12, 13)) / 6)
    return q


def test_close_crossings_are_one_flood_and_the_largest_are_kept():
    q = _flow(
        {
            "2016-01-10 12:00": 300,
            "2016-01-11 00:00": 200,  # 12 h later: same flood
            "2017-03-01": 150,
            "2018-11-05": 400,
            "2019-05-01": 120,
        }
    )
    ep = select_episodes(q, 100, EpisodeConfig(n=3, window_before_h=24, window_after_h=24))
    assert list(ep["peak_m3s"].round()) == [300, 150, 400]
    assert list(ep["hydro_year"]) == [2016, 2017, 2019]


def test_groups_are_consecutive_and_folds_exclude_test_years():
    q = _flow({f"{y}-02-01": 100 + y - 2016 for y in range(2016, 2021)})
    ec = EpisodeConfig(n=5, window_before_h=24, window_after_h=24)
    ep = assign_groups(select_episodes(q, 50, ec), n_groups=3)
    assert ep["group"].is_monotonic_increasing and ep["group"].nunique() == 3
    folds = group_folds(pd.DatetimeIndex(q.index), ep, gap_days=7, inner_val_years=1)
    years = hydro_year(pd.DatetimeIndex(q.index))
    for f in folds:
        assert not np.isin(years[f.train], f.test_years).any()
        assert not (f.inner_val & f.inner_train).any()
        assert f.inner_val[f.train].any()


def test_in_windows_prefers_the_closest_peak():
    ep = pd.DataFrame(
        {
            "episode": ["a", "b"],
            "peak_time": pd.to_datetime(["2020-01-01 00:00", "2020-01-02 00:00"], utc=True),
        }
    )
    ep["window_start"] = ep["peak_time"] - pd.Timedelta(hours=20)
    ep["window_end"] = ep["peak_time"] + pd.Timedelta(hours=20)
    t = pd.DatetimeIndex(pd.to_datetime(["2020-01-01 10:00", "2020-01-01 14:00"], utc=True))
    assert list(in_windows(t, ep)) == ["a", "b"]
