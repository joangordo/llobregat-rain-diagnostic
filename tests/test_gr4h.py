import numpy as np
import pandas as pd

from llobregat_diag import gr4h as G
from llobregat_diag.config import GR4HConfig


def test_no_rain_gives_a_recession():
    n = 24 * 60
    q = G.run(np.zeros(n), np.zeros(n), np.array([300, 0.0, 80, 10]))
    assert (q >= 0).all()
    assert (np.diff(q[50:]) <= 1e-12).all()


def test_water_balance_without_exchange():
    rng = np.random.default_rng(0)
    n = 24 * 365 * 3
    p = np.where(rng.random(n) < 0.05, rng.gamma(0.8, 3, n), 0.0)
    q = G.run(p, np.zeros(n), np.array([200, 0.0, 60, 12]), s0=0.0, r0=0.0)
    # Without evaporation or exchange, the outflow cannot exceed the rain
    assert q.sum() <= p.sum() + 1e-6
    assert q.sum() > 0.5 * p.sum()


def test_unit_hydrograph_delays_the_response():
    n = 400
    p = np.zeros(n)
    p[10] = 50
    fast = G.run(p, np.zeros(n), np.array([100, 0.0, 50, 3]), s0=0.9, r0=0.0)
    slow = G.run(p, np.zeros(n), np.array([100, 0.0, 50, 30]), s0=0.9, r0=0.0)
    assert fast.argmax() < slow.argmax()


def test_pet_is_seasonal_and_daytime():
    idx = pd.date_range("2020-01-01 01:00", "2020-12-31 23:00", freq="h", tz="UTC")
    pet = G.oudin_hourly(idx, 41.9, GR4HConfig().monthly_temperature_c)
    daily = pd.Series(pet, index=idx).resample("D").sum()
    assert 0.3 < daily.loc["2020-01"].mean() < 1.5
    assert 3.5 < daily.loc["2020-07"].mean() < 6.5
    assert pet[(idx.hour == 1)].max() == 0


def test_calibration_recovers_the_time_base():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2018-01-01 01:00", periods=24 * 365 * 2, freq="h", tz="UTC")
    p = np.where(rng.random(len(idx)) < 0.03, rng.gamma(0.8, 6, len(idx)), 0.0)
    pet = G.oudin_hourly(idx, 41.9, GR4HConfig().monthly_temperature_c)
    true = np.array([300, 0.0, 70, 8])
    q = G.mm_h_to_m3s(G.run(p, pet, true), 1000)
    f = G.Forcing(idx, p, pet, q, np.zeros(len(idx)), np.zeros(len(idx), bool))
    gc = GR4HConfig(area_km2=1000, maxiter=25, popsize=10, warmup_days=60)
    mask = np.ones(len(idx), bool)
    mask[: 24 * 180] = False  # the true run starts from other states: skip its first months
    fit = G.calibrate(f, mask, gc)
    assert fit.score > 0.95
    assert abs(fit.x[3] - 8) < 2


def test_log_correction_never_negative_and_fades():
    sim_T, q_t, sim_t = np.array([100.0]), np.array([50.0]), np.array([200.0])
    assert G.correct(sim_T, q_t, sim_t, 0.0)[0] == 100
    half = G.correct(sim_T, q_t, sim_t, 1.0)[0]
    assert 24 < half < 26  # the ratio 50/200 applied in full
    assert (G.correct(np.array([0.0]), np.array([0.0]), np.array([500.0]), 1.0) >= 0).all()
