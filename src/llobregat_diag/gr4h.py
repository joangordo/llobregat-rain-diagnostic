"""GR4H: the hourly version of the GR4J rainfall-runoff model (Perrin et al., 2003;
Mathevet, 2005), as in the R package airGR (`RunModel_GR4H`).

Four parameters: X1 production store capacity (mm), X2 groundwater exchange (mm/h), X3
routing store capacity (mm), X4 time base of the unit hydrograph (h). Hourly specifics with
respect to GR4J: percolation constant (21/4)^4 instead of (9/4)^4, and unit hydrograph
exponent 1.25 instead of 2.5.

Used here as a diagnostic: does a model with a water balance and a unit hydrograph, driven by
the OBSERVED basin rain up to the target time, reproduce the flood peaks that the LightGBM
oracle does not reach?

Two outputs per horizon h, for the issue time t and target time T = t + h:
  sim         Q_sim(T): pure simulation with the observed rain (does not use the observed
              flow at all)
  corrected   Q_sim(T) · [Q_obs(t) / Q_sim(t)]^k, k = exp(-h / tau): the error at the issue
              time (as a ratio) persists and fades; tau is chosen per horizon on the
              training years
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from llobregat_diag.config import GR4HConfig

log = logging.getLogger("gr4h")

PERC_CONST = (21 / 4) ** 4
UH_EXP = 1.25
MAX_UH = 2 * 96 + 2


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _sh1(t: float, x4: float) -> float:
    if t <= 0:
        return 0.0
    if t < x4:
        return (t / x4) ** UH_EXP
    return 1.0


@njit(cache=True)
def _sh2(t: float, x4: float) -> float:
    if t <= 0:
        return 0.0
    if t < x4:
        return 0.5 * (t / x4) ** UH_EXP
    if t < 2 * x4:
        return 1.0 - 0.5 * (2 - t / x4) ** UH_EXP
    return 1.0


@njit(cache=True)
def _run(p, e, x1, x2, x3, x4, s0, r0):
    n = p.shape[0]
    n1 = math.ceil(x4)
    n2 = math.ceil(2 * x4)
    uh1 = np.zeros(n1)
    uh2 = np.zeros(n2)
    for k in range(n1):
        uh1[k] = _sh1(k + 1.0, x4) - _sh1(float(k), x4)
    for k in range(n2):
        uh2[k] = _sh2(k + 1.0, x4) - _sh2(float(k), x4)
    st1 = np.zeros(n1)  # pending outflow of each unit hydrograph
    st2 = np.zeros(n2)
    s = s0 * x1
    r = r0 * x3
    q = np.empty(n)
    for i in range(n):
        pi = p[i]
        ei = e[i]
        if pi >= ei:
            pn = pi - ei
            ws = min(pn / x1, 13.0)
            tws = math.tanh(ws)
            sr = s / x1
            ps = x1 * (1 - sr * sr) * tws / (1 + sr * tws)
            es = 0.0
        else:
            pn = 0.0
            en = ei - pi
            ws = min(en / x1, 13.0)
            tws = math.tanh(ws)
            sr = s / x1
            es = s * (2 - sr) * tws / (1 + (1 - sr) * tws)
            ps = 0.0
        s = s - es + ps
        perc = s * (1 - (1 + (s / x1) ** 4 / PERC_CONST) ** -0.25)
        s -= perc
        pr = perc + (pn - ps)
        # Unit hydrographs
        for k in range(n1 - 1):
            st1[k] = st1[k + 1] + uh1[k] * 0.9 * pr
        st1[n1 - 1] = uh1[n1 - 1] * 0.9 * pr
        for k in range(n2 - 1):
            st2[k] = st2[k + 1] + uh2[k] * 0.1 * pr
        st2[n2 - 1] = uh2[n2 - 1] * 0.1 * pr
        q9 = st1[0]
        q1 = st2[0]
        f = x2 * (r / x3) ** 3.5
        r = max(0.0, r + q9 + f)
        qr = r * (1 - (1 + (r / x3) ** 4) ** -0.25)
        r -= qr
        qd = max(0.0, q1 + f)
        q[i] = qr + qd
    return q


def run(p: np.ndarray, e: np.ndarray, x: np.ndarray, s0: float = 0.3, r0: float = 0.5):
    """Simulated runoff (mm/h) for hourly rain p and PET e (mm/h, no gaps)."""
    x1, x2, x3, x4 = (float(v) for v in x)
    return _run(
        np.ascontiguousarray(p, dtype=np.float64),
        np.ascontiguousarray(e, dtype=np.float64),
        x1,
        x2,
        x3,
        x4,
        s0,
        r0,
    )


def mm_h_to_m3s(q_mm_h, area_km2: float):
    return np.asarray(q_mm_h) * area_km2 / 3.6


# --------------------------------------------------------------------------- #
# Potential evapotranspiration (Oudin et al., 2005)
# --------------------------------------------------------------------------- #
def extraterrestrial_radiation(doy: np.ndarray, lat_deg: float) -> np.ndarray:
    """Daily extraterrestrial radiation (MJ m-2 day-1), FAO-56 eq. 21."""
    phi = math.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    return (
        24
        * 60
        / np.pi
        * 0.0820
        * dr
        * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    )


def daily_temperature(days: pd.DatetimeIndex, monthly: list[float]) -> np.ndarray:
    """Climatological temperature of each day: monthly means interpolated at mid-month."""
    mid = np.array([15 + 30.44 * m for m in range(12)])
    vals = np.asarray(monthly, dtype=float)
    doy = days.day_of_year.to_numpy(dtype=float)
    x = np.concatenate([mid - 365.25, mid, mid + 365.25])
    y = np.concatenate([vals, vals, vals])
    return np.interp(doy, x, y)


def oudin_hourly(index: pd.DatetimeIndex, lat: float, monthly: list[float]) -> np.ndarray:
    """Hourly PET (mm/h) for an hourly index (labelled at the end of the hour, UTC)."""
    days = index.floor("D")
    doy = days.day_of_year.to_numpy(dtype=float)
    t = daily_temperature(days, monthly)
    re = extraterrestrial_radiation(doy, lat)
    pe_day = np.where(t + 5 > 0, re / 2.45 * (t + 5) / 100, 0.0)  # mm/day
    # Daylight-shaped profile: sin between 06 and 18 UTC (the middle of each hour)
    hour = ((index - pd.Timedelta(minutes=30)).hour + 0.5).to_numpy(dtype=float)
    shape = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    return pe_day * shape / (shape.sum() / len(shape) * 24)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def score(obs: np.ndarray, sim: np.ndarray, objective: str) -> float:
    """Higher is better. NaN observations are ignored."""
    ok = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[ok], sim[ok]
    if len(o) < 10:
        return -np.inf
    if objective == "nse_sqrt":
        o, s = np.sqrt(np.maximum(o, 0)), np.sqrt(np.maximum(s, 0))
    if objective in ("nse", "nse_sqrt"):
        return float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))
    if objective == "kge":
        r = np.corrcoef(o, s)[0, 1]
        a = s.std() / o.std()
        b = s.mean() / o.mean()
        return float(1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2))
    raise ValueError(objective)


@dataclass
class Forcing:
    """Hourly forcing and flow of the whole period (no gaps in rain and PET)."""

    index: pd.DatetimeIndex
    rain: np.ndarray  # basin mean, mm/h (gaps filled with 0)
    pet: np.ndarray  # mm/h
    q_obs: np.ndarray  # m³/s at the outlet (NaN allowed)
    extra_m3s: np.ndarray  # reservoir releases added to the simulation
    rain_gap: np.ndarray  # True where the basin rain was missing


@dataclass
class Fit:
    x: np.ndarray
    score: float
    objective: str
    n_hours: int


def simulate(f: Forcing, x: np.ndarray, area_km2: float, spinup_h: int = 0) -> np.ndarray:
    """Flow at the outlet (m³/s). The states are spun up by running the first `spinup_h`
    hours once before the period (and discarding them), so the first floods are usable."""
    k = min(spinup_h, len(f.rain))
    p = np.concatenate([f.rain[:k], f.rain])
    e = np.concatenate([f.pet[:k], f.pet])
    return mm_h_to_m3s(run(p, e, x)[k:], area_km2) + f.extra_m3s


def _to_params(u: np.ndarray) -> np.ndarray:
    """Optimiser space -> parameters: X1, X3, X4 on a log scale, X2 linear."""
    return np.array([math.exp(u[0]), u[1], math.exp(u[2]), math.exp(u[3])])


def _space(bounds: dict) -> list[tuple[float, float]]:
    return [
        (math.log(bounds["x1"][0]), math.log(bounds["x1"][1])),
        tuple(bounds["x2"]),
        (math.log(bounds["x3"][0]), math.log(bounds["x3"][1])),
        (math.log(bounds["x4"][0]), math.log(bounds["x4"][1])),
    ]


def calibrate(f: Forcing, mask: np.ndarray, gc: GR4HConfig) -> Fit:
    """Differential evolution on the hours of `mask` (training years).

    The model always runs over the whole period (the states need continuity, spun up with
    the first `warmup_days`); only the hours in `mask` count in the objective.
    """
    from scipy.optimize import differential_evolution

    use = mask & np.isfinite(f.q_obs) & ~f.rain_gap
    obs = f.q_obs[use]
    spin = gc.warmup_days * 24

    def loss(u):
        sim = simulate(f, _to_params(u), gc.area_km2, spin)[use]
        return -score(obs, sim, gc.objective)

    res = differential_evolution(
        loss,
        _space(gc.bounds),
        maxiter=gc.maxiter,
        popsize=gc.popsize,
        seed=gc.seed,
        polish=False,
        tol=1e-6,
        updating="deferred",
    )
    x = _to_params(res.x)
    return Fit(x, -float(res.fun), gc.objective, int(use.sum()))


LOG_EPS = 0.1  # m³/s, so that a dry simulation does not break the log


def correct(sim_T: np.ndarray, q_t: np.ndarray, sim_t: np.ndarray, k: float) -> np.ndarray:
    """Forecast from the simulation and the error at the issue time, in log space:
    log Q(T) = log Q_sim(T) + k · [log Q_obs(t) − log Q_sim(t)], with k = exp(−h / tau).

    The ratio obs/sim at t persists and fades: never negative, and a simulation that is
    too low (or too high) by a factor is corrected by the same factor."""
    lt = np.log(np.maximum(q_t, 0) + LOG_EPS) - np.log(np.maximum(sim_t, 0) + LOG_EPS)
    return np.maximum((np.maximum(sim_T, 0) + LOG_EPS) * np.exp(k * lt) - LOG_EPS, 0.0)


def choose_tau(
    q_obs: np.ndarray, q_sim: np.ndarray, steps: int, mask: np.ndarray, grid_h: list[float]
) -> float:
    """Decay time (h) of the issue-time error that minimises the squared log error at lead
    `steps` (30-min steps), on the rows of `mask` (training years). inf = no correction."""
    n = len(q_obs)
    t = np.arange(n - steps)
    ok = (
        mask[t]
        & mask[t + steps]
        & np.isfinite(q_obs[t])
        & np.isfinite(q_obs[t + steps])
        & np.isfinite(q_sim[t])
        & np.isfinite(q_sim[t + steps])
    )
    t = t[ok]
    target = np.log(np.maximum(q_obs[t + steps], 0) + LOG_EPS)
    h = steps / 2
    best, best_mse = math.inf, np.inf
    for tau in [*grid_h, math.inf]:
        k = 0.0 if math.isinf(tau) else math.exp(-h / tau)
        pred = correct(q_sim[t + steps], q_obs[t], q_sim[t], k)
        mse = float(np.mean((np.log(np.maximum(pred, 0) + LOG_EPS) - target) ** 2))
        if mse < best_mse:
            best, best_mse = tau, mse
    return best


# --------------------------------------------------------------------------- #
# Forcing from the 30-min tables
# --------------------------------------------------------------------------- #
def build_forcing(
    subbasin_rain: pd.DataFrame,
    areas: dict[str, float],
    q30: pd.Series,
    extra30: pd.Series | None,
    gc: GR4HConfig,
) -> Forcing:
    """30-min sub-basin rain (mm) and flow (m³/s) -> hourly forcing (end-of-hour labels)."""
    from llobregat_diag.oracle import area_weights, basin_mean

    sbs = list(subbasin_rain.columns)
    w = area_weights(sbs, areas)
    basin30 = pd.Series(basin_mean(subbasin_rain.to_numpy(float), w), index=subbasin_rain.index)
    hourly = basin30.resample("h", label="right", closed="right")
    rain = hourly.sum(min_count=2)  # an hour needs both halves
    idx = pd.DatetimeIndex(rain.index)
    gap = rain.isna().to_numpy()
    if gap.mean() > 0.05:
        log.warning("%.1f %% of the hours have no basin rain (filled with 0)", 100 * gap.mean())
    q = q30.resample("h", label="right", closed="right").mean().reindex(idx)
    if extra30 is not None and gc.add_reservoir_outflow:
        extra = extra30.resample("h", label="right", closed="right").mean().reindex(idx)
        extra = extra.interpolate(limit_direction="both").fillna(0.0).to_numpy()
    else:
        extra = np.zeros(len(idx))
    pet = oudin_hourly(idx, gc.latitude, gc.monthly_temperature_c)
    return Forcing(idx, rain.fillna(0.0).to_numpy(), pet, q.to_numpy(float), extra, gap)


def to_grid(hourly: np.ndarray, hidx: pd.DatetimeIndex, grid: pd.DatetimeIndex) -> np.ndarray:
    """Hourly values (end of hour) -> 30-min grid, linear interpolation in time."""
    s = pd.Series(hourly, index=hidx)
    full = s.reindex(s.index.union(grid)).interpolate(method="time", limit_area="inside")
    return full.reindex(grid).to_numpy()
