"""Oracle features: the observed rain in (t, t + w], as if the rain forecast were perfect.

Same columns and conventions as llobregat-nwp-forecasting (its `series_features` without
errors), so the two projects measure the same oracle:

  fr_<sub-basin>_next_<w>h      observed rain in (t, t + w] (mm, sub-basin mean)
  fr_basin_next_<w>h            the same for the basin (mean weighted by area)
  fr_basin_imax_next_<w>h       highest 30-min basin rain in (t, t + w]

A model for horizon h only gets windows w <= h: rain after t + h cannot change the flow at
t + h. Time convention: UTC, a 30-min value is labelled with the END of its interval.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PREFIX = "fr_"
MAX_MISSING = 0.5  # a window sum is NaN if more than half of its values are missing


def hlabel(h: float) -> str:
    return f"{h:g}h".replace(".", "p")


def window_of(col: str) -> float:
    return float(col.rsplit("_next_", 1)[1].removesuffix("h").replace("p", "."))


def columns_for_horizon(cols: list[str], h: float) -> list[str]:
    return [c for c in cols if c.startswith(PREFIX) and window_of(c) <= h + 1e-9]


def area_weights(subbasins: list[str], areas: dict[str, float]) -> np.ndarray:
    w = np.array([areas[s] for s in subbasins], dtype=float)
    return w / w.sum()


def basin_mean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Area-weighted mean of a (time, sub-basin) array, ignoring missing sub-basins."""
    ok = np.isfinite(x)
    wsum = (ok * w).sum(axis=1)
    return np.where(wsum > 0, np.nansum(x * w, axis=1) / np.where(wsum > 0, wsum, 1), np.nan)


def _future_sum(x: np.ndarray, pos: np.ndarray, n: int) -> np.ndarray:
    """Sum of x[pos+1 .. pos+n], NaN outside the series or if too sparse."""
    valid = np.isfinite(x)
    c = np.concatenate([[0.0], np.cumsum(np.where(valid, x, 0.0))])
    m = np.concatenate([[0], np.cumsum(~valid)])
    lo, hi = pos + 1, pos + n + 1
    ok = (pos >= 0) & (hi <= len(x))
    out = np.full(len(pos), np.nan)
    s = c[hi[ok]] - c[lo[ok]]
    s[(m[hi[ok]] - m[lo[ok]]) > MAX_MISSING * n] = np.nan
    out[ok] = s
    return out


def _future_max(x: np.ndarray, pos: np.ndarray, n: int) -> np.ndarray:
    roll = pd.Series(x).rolling(n, min_periods=1).max().to_numpy()
    end = pos + n
    out = np.full(len(pos), np.nan)
    ok = (pos >= 0) & (end < len(x))
    out[ok] = roll[end[ok]]
    return out


def oracle_features(
    rain: pd.DataFrame,
    index: pd.DatetimeIndex,
    windows_h: list[float],
    areas: dict[str, float],
    step_min: int = 30,
) -> pd.DataFrame:
    """Oracle features for the issue times `index` from the 30-min series `rain`.

    `rain` may extend beyond `index` (the future of the last rows); its columns are the
    sub-basins of the network.
    """
    rain = rain.sort_index()
    sbs = list(rain.columns)
    x = rain.to_numpy(dtype=float)
    pos = rain.index.get_indexer(index)
    if (pos < 0).any():
        raise ValueError("Some issue times are not on the rain grid")
    w = area_weights(sbs, areas)
    basin = basin_mean(x, w)
    cols: dict[str, np.ndarray] = {}
    for win in windows_h:
        n = round(win * 60 / step_min)
        s = np.column_stack([_future_sum(x[:, j], pos, n) for j in range(len(sbs))])
        for j, sb in enumerate(sbs):
            cols[f"{PREFIX}{sb}_next_{hlabel(win)}"] = s[:, j]
        cols[f"{PREFIX}basin_next_{hlabel(win)}"] = basin_mean(s, w)
        cols[f"{PREFIX}basin_imax_next_{hlabel(win)}"] = _future_max(basin, pos, n)
    return pd.DataFrame(cols, index=index).astype("float32")
