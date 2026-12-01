"""Synthetic basin with the same tables as `llobregat-diag build`.

Used by the tests and by `llobregat-diag demo`: the whole diagnostic runs end to end without
the ACA and Meteocat data (which cannot be redistributed).

The basin is built so that both limits exist and can be detected:
  - the flow is produced by a GR4H model from the TRUE areal rain of three sub-basins
    (so a calibrated GR4H can, in principle, reach the peaks);
  - a dense network ("xema", 4 gauges per sub-basin) sees that rain with little error; a
    sparse one ("aca9", one gauge in two sub-basins, none in the third) sees it badly;
  - a few storms are much larger than the rest, so the largest floods are beyond most of the
    training data (where trees cannot extrapolate).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from llobregat_diag import gr4h as G
from llobregat_diag.config import GR4HConfig
from llobregat_diag.data import RES_TOTAL, DiagData, NetworkRain, past_rain_features, subbasin_means

AREAS = {"alt_llobregat": 900.0, "anoia": 925.0, "baix_llobregat": 500.0}
TRUE_X = np.array([300.0, -0.05, 60.0, 5.0])
PARAMS = {
    "objective": "regression",
    "learning_rate": 0.1,
    "num_leaves": 15,
    "min_data_in_leaf": 50,
    "verbose": -1,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
}


def true_rain(index: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    """30-min areal rain (mm) per sub-basin: storms of varying size and position."""
    rng = np.random.default_rng(seed)
    n, k = len(index), len(AREAS)
    rain = np.zeros((n, k))
    years = n / (365.25 * 48)
    for _ in range(int(45 * years)):
        t0 = int(rng.integers(0, n - 96))
        dur = int(rng.integers(4, 40))
        # Heavy tail: a few storms are far larger than the rest
        size = rng.lognormal(0.0, 0.9) * (6 if rng.random() < 0.04 else 1)
        share = rng.dirichlet(np.ones(k) * 0.8)  # where it rains most
        shape = np.sin(np.linspace(0.1, np.pi - 0.1, dur)) ** 2
        rain[t0 : t0 + dur] += np.outer(shape, share * k) * size * rng.uniform(0.3, 1.2)
    return pd.DataFrame(rain, index=index, columns=list(AREAS))


def gauges_from(truth: pd.DataFrame, per_sb: dict[str, int], sd: float, seed: int) -> tuple:
    """Point gauges: the areal rain times a log-normal factor per storm day and gauge."""
    rng = np.random.default_rng(seed)
    day = truth.index.floor("D")
    days = day.unique()
    cols, groups = {}, {}
    for sb, m in per_sb.items():
        groups[sb] = []
        for j in range(m):
            code = f"{sb[:3].upper()}{j}"
            factor = pd.Series(rng.lognormal(-(sd**2) / 2, sd, len(days)), index=days)
            s = truth[sb] * factor.reindex(day).to_numpy()
            gaps = rng.random(len(s)) < 0.01
            cols[code] = s.where(~gaps)
            groups[sb].append(code)
    return pd.DataFrame(cols, index=truth.index), groups


def _hourly_to_30(values: np.ndarray, hidx: pd.DatetimeIndex, grid: pd.DatetimeIndex):
    return G.to_grid(values, hidx, grid)


def synthetic_data(
    years: int = 8,
    start: str = "2014-10-01",
    horizons: tuple[float, ...] = (3, 6, 12),
    seed: int = 0,
) -> DiagData:
    full = pd.date_range(start, periods=int(years * 365.25 * 48), freq="30min", tz="UTC")
    truth = true_rain(full, seed)
    rng = np.random.default_rng(seed + 1)
    # Flow from GR4H on the true areal rain (hourly) + a regulated release
    w = np.array(list(AREAS.values()))
    basin = pd.Series(truth.to_numpy() @ (w / w.sum()), index=full)
    rain_h = basin.resample("h", label="right", closed="right").sum()
    hidx = pd.DatetimeIndex(rain_h.index)
    gc = GR4HConfig()
    pet = G.oudin_hourly(hidx, 41.9, gc.monthly_temperature_c)
    area = float(w.sum())
    qh = G.mm_h_to_m3s(G.run(rain_h.to_numpy(), pet, TRUE_X), area)
    release = 4 + 2 * np.cos(2 * np.pi * (full.day_of_year.to_numpy() - 200) / 365.25)
    q = _hourly_to_30(qh, hidx, full) + release
    q = np.clip(q * rng.lognormal(0, 0.03, len(q)), 0.1, None)
    alt_h = truth["alt_llobregat"].resample("h", label="right", closed="right").sum()
    up = _hourly_to_30(
        G.mm_h_to_m3s(G.run(alt_h.to_numpy(), pet, TRUE_X), AREAS["alt_llobregat"]), hidx, full
    )
    qs = pd.Series(q, index=full)
    for _ in range(int(4 * years)):  # gaps in the observed flow
        t0 = int(rng.integers(0, len(q) - 40))
        qs.iloc[t0 : t0 + int(rng.integers(1, 12))] = np.nan
    ups = pd.Series(up, index=full).shift(4)  # upstream gauge, ~2 h of travel

    # Hold-out: the last hydrological year (never written, as in the real build)
    holdout = pd.Timestamp(year=full[-1].year - 1, month=10, day=1, tz="UTC")
    max_h = max(max(horizons), 24)
    cut = holdout - pd.Timedelta(hours=max_h)
    base_idx = full[(full >= full[0] + pd.Timedelta(days=60)) & (full < cut)]
    df = pd.DataFrame(index=full)
    df["q_now"] = qs
    for lag in (0.5, 1, 2, 3, 6, 12, 24):
        df[f"q_lag_{lag:g}h".replace(".", "p")] = qs.shift(round(2 * lag))
    df["q_diff_1h"] = qs - qs.shift(2)
    for lag in (0, 2, 4, 6, 8):
        df[f"up_balsareny_lag_{lag}h"] = ups.shift(2 * lag)
    df["res_la_baells_out_now"] = release
    angle = 2 * np.pi * (full.day_of_year.to_numpy() - 1) / 365.25
    df["doy_sin"], df["doy_cos"] = np.sin(angle), np.cos(angle)
    for h in horizons:
        df[f"y_{h:g}h"] = qs.shift(-round(2 * h))
    df[RES_TOTAL] = release
    base = df.loc[base_idx].astype("float32")

    nets = {
        "xema": gauges_from(truth, {sb: 4 for sb in AREAS}, sd=0.25, seed=seed + 2),
        "aca9": gauges_from(truth, {"alt_llobregat": 1, "baix_llobregat": 1}, 0.7, seed + 3),
    }
    rain = {}
    keep = full < holdout
    for name, (g, groups) in nets.items():
        g = g[keep]
        sb = subbasin_means(g, groups)
        past = past_rain_features(g, groups, [0.5, 1, 3, 6, 12, 24, 72], [0.85, 0.9, 0.95])
        rain[name] = NetworkRain(name, list(g.columns), sb, past.reindex(base.index))
    return DiagData(
        base=base,
        rain=rain,
        holdout_start=holdout,
        warning_m3s=float(base["q_now"].quantile(0.99)),
        lgbm_params={float(h): dict(PARAMS) for h in horizons},
        source="synthetic",
    )


def synthetic_config(root, horizons=(3, 6, 12), n_episodes: int = 12, max_rounds: int = 300):
    from llobregat_diag.config import DiagConfig

    return DiagConfig.model_validate(
        {
            "outputs": str(root),
            "start": "2014-12-01",
            "networks": {
                "aca9": {"label": "sparse (synthetic)", "kind": "aca_long"},
                "xema": {"label": "dense (synthetic)", "kind": "xema"},
            },
            "subbasin_areas_km2": AREAS,
            "horizons_h": list(horizons),
            "lgbm_arms": ["aca9_past", "aca9_oracle", "xema_past", "xema_oracle"],
            "future_windows_h": [1, 3, 6, 12, 24],
            "max_rounds": max_rounds,
            "gr4h": {
                "networks": ["aca9", "xema"],
                "area_km2": sum(AREAS.values()),
                "maxiter": 15,
                "popsize": 8,
                "warmup_days": 120,
            },
            "episodes": {"n": n_episodes, "n_groups": 3, "inner_val_years": 1},
            "decision": {
                "horizons_h": [6, 12] if 12 in horizons else [max(horizons)],
                "questions": {
                    "observation": {"better": "xema_oracle", "worse": "aca9_oracle"},
                    "structure_aca9": {"better": "gr4h_aca9_corrected", "worse": "aca9_oracle"},
                    "structure_xema": {"better": "gr4h_xema_corrected", "worse": "xema_oracle"},
                },
            },
            "evaluation": {"n_boot": 500, "figure_horizon_h": 6},
        }
    )
