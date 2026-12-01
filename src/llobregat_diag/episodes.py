"""The largest floods of the period and the folds that predict them.

Floods: the flow at Sant Joan Despí above the threshold; two crossings belong to the same
flood unless the flow stays at least `min_separation_h` below the threshold between them.
The `n` floods with the highest peak are kept. Each is scored on a window around its peak
(by target time: the flow being forecast, not the issue time).

Folds: the hydrological years with floods are split into `n_groups` consecutive groups with
about the same number of floods. The floods of a group are predicted by models trained on
every other year of the period (with a gap of `gap_days` around the test years). This is a
diagnostic, not the operational validation of the reference: models also see years after
the flood, which is fine because every arm sees exactly the same years.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from llobregat_diag.config import EpisodeConfig

log = logging.getLogger("episodes")

HYDRO_YEAR_START_MONTH = 10


def hydro_year(index: pd.DatetimeIndex) -> np.ndarray:
    """Hydrological year starting in October, named by the year it ends in."""
    idx = pd.DatetimeIndex(index)
    return (idx.year + (idx.month >= HYDRO_YEAR_START_MONTH)).to_numpy()


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) positions (end excluded) of the runs of True."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def select_episodes(q: pd.Series, threshold: float, ec: EpisodeConfig) -> pd.DataFrame:
    """Independent floods above `threshold`, the `ec.n` largest, in time order."""
    q = q.sort_index()
    idx = pd.DatetimeIndex(q.index)
    step = idx.to_series().diff().median()
    x = q.to_numpy(dtype=float)
    runs = _runs(np.nan_to_num(x, nan=-np.inf) >= threshold)
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and (idx[a] - idx[merged[-1][1] - 1]) < pd.Timedelta(hours=ec.min_separation_h):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    rows = []
    before, after = pd.Timedelta(hours=ec.window_before_h), pd.Timedelta(hours=ec.window_after_h)
    for a, b in merged:
        k = a + int(np.nanargmax(x[a:b]))
        peak = idx[k]
        w0, w1 = peak - before, peak + after
        if w0 < idx[0] or w1 > idx[-1]:
            continue
        expected = int((w1 - w0) / step) + 1
        n_obs = int(q[(idx >= w0) & (idx <= w1)].notna().sum())
        complete = n_obs / expected
        if complete < ec.min_complete:
            log.info("Flood %s skipped: %.0f %% of the window observed", peak, 100 * complete)
            continue
        rows.append(
            {
                "peak_time": peak,
                "peak_m3s": float(x[k]),
                "crossing_time": idx[a],
                "rise_h": (peak - idx[a]) / pd.Timedelta(hours=1),
                "window_start": w0,
                "window_end": w1,
                "complete": round(complete, 3),
            }
        )
    ep = pd.DataFrame(rows)
    if ep.empty:
        raise ValueError(f"No flood above {threshold:.1f} m³/s with a complete window")
    if len(ep) < ec.n:
        log.warning("Only %d floods above %.1f m³/s (asked for %d)", len(ep), threshold, ec.n)
    ep = ep.nlargest(ec.n, "peak_m3s").sort_values("peak_time").reset_index(drop=True)
    ep.insert(0, "episode", ep["peak_time"].dt.strftime("%Y-%m-%d"))
    dup = ep["episode"].duplicated(keep=False)
    ep.loc[dup, "episode"] = ep.loc[dup, "peak_time"].dt.strftime("%Y-%m-%d_%H%M")
    ep["hydro_year"] = hydro_year(pd.DatetimeIndex(ep["peak_time"]))
    ep["threshold_m3s"] = threshold
    return ep


def assign_groups(ep: pd.DataFrame, n_groups: int) -> pd.DataFrame:
    """Consecutive groups of hydrological years with about the same number of floods."""
    counts = ep.groupby("hydro_year").size().sort_index()
    n_groups = min(n_groups, len(counts))
    target = len(ep) / n_groups
    group_of: dict[int, int] = {}
    g, acc = 0, 0
    for i, (year, c) in enumerate(counts.items()):
        remaining_years = len(counts) - i
        if acc >= target * (g + 1) - 1e-9 and g < n_groups - 1:
            g += 1
        # Never leave fewer years than groups still to fill
        g = max(g, n_groups - remaining_years)
        group_of[int(year)] = g
        acc += c
    out = ep.copy()
    out["group"] = out["hydro_year"].map(group_of).astype(int)
    return out


@dataclass
class GroupFold:
    group: int
    test_years: list[int]
    train: np.ndarray
    inner_train: np.ndarray
    inner_val: np.ndarray

    @property
    def name(self) -> str:
        return f"g{self.group}"


def _near(index: pd.DatetimeIndex, years: np.ndarray, sel: list[int], gap: pd.Timedelta):
    """Rows within `gap` of the start or end of any of the years `sel`."""
    out = np.zeros(len(index), dtype=bool)
    for y in sel:
        y0 = pd.Timestamp(year=y - 1, month=HYDRO_YEAR_START_MONTH, day=1, tz=index.tz)
        y1 = pd.Timestamp(year=y, month=HYDRO_YEAR_START_MONTH, day=1, tz=index.tz)
        for b in (y0, y1):
            out |= (index >= b - gap) & (index < b + gap)
    return out


def group_folds(
    index: pd.DatetimeIndex, ep: pd.DataFrame, gap_days: int, inner_val_years: int
) -> list[GroupFold]:
    years = hydro_year(index)
    gap = pd.Timedelta(days=gap_days)
    folds = []
    for g, sub in ep.groupby("group"):
        test_years = sorted(int(y) for y in sub["hydro_year"].unique())
        train = ~np.isin(years, test_years) & ~_near(index, years, test_years, gap)
        train_years = sorted(set(years[train].tolist()))
        if len(train_years) <= inner_val_years:
            raise ValueError(f"Group {g}: not enough training years")
        iv_years = train_years[-inner_val_years:]
        inner_val = train & np.isin(years, iv_years)
        inner_train = train & ~inner_val & ~_near(index, years, iv_years, gap)
        folds.append(GroupFold(int(g), test_years, train, inner_train, inner_val))
    return folds


def in_windows(times: pd.DatetimeIndex, ep: pd.DataFrame) -> pd.Series:
    """Episode of each time (by target time), or NA when outside every window.

    When two windows overlap, the time goes to the flood whose peak is closer.
    """
    times = pd.DatetimeIndex(times)
    out = pd.Series(pd.NA, index=times, dtype="string")
    dist = pd.Series(np.inf, index=times)
    for _, e in ep.iterrows():
        m = (times >= e["window_start"]) & (times <= e["window_end"])
        d = np.abs((times - e["peak_time"]) / pd.Timedelta(hours=1))
        better = m & (d < dist.to_numpy())
        out[better] = e["episode"]
        dist[better] = d[better]
    return out
