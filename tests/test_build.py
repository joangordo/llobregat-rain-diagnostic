"""build_from_project with the reference project replaced by small fakes."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from llobregat_diag.config import DiagConfig
from llobregat_diag.data import DiagData, build_from_project, gauges_from_dataset


def _fake_reference(monkeypatch, tmp_path):
    idx = pd.date_range("2009-06-01", "2011-06-01", freq="30min", tz="UTC")
    rng = np.random.default_rng(0)
    q = pd.Series(10 + rng.gamma(1, 5, len(idx)), index=idx)
    a1 = pd.Series(np.where(rng.random(len(idx)) < 0.05, 2.0, 0.0), index=idx)
    data = pd.DataFrame(
        {
            "q_now": q,
            "q_lag_1h": q.shift(2),
            "rain_st_A1_sum_0p5h": a1,
            "rain_st_A1_sum_1h": a1.rolling(2, min_periods=1).sum(),
            "rain_sb_alt_llobregat_sum_1h": a1.rolling(2, min_periods=1).sum(),
            "api_kd0p9": a1.cumsum(),
            "res_la_baells_out_now": 3.0,
            **{f"y_{h}h": q.shift(-2 * h) for h in (3, 6, 12, 24)},
        },
        index=idx,
    )
    holdout = pd.Timestamp("2011-01-01", tz="UTC")
    scfg = SimpleNamespace(
        station_id="sjd",
        resolution_min=30,
        antecedent_kd=[0.9],
        variant=lambda name: SimpleNamespace(name=name),
        rain=SimpleNamespace(
            xema_stations=["X1", "X2"],
            subbasins={"alt_llobregat": ["A1", "X1"], "anoia": ["X2"]},
            windows_h=[0.5, 1, 3, 6, 12, 24, 72],
        ),
        thresholds=SimpleNamespace(warning_m3s=None, warning_quantile=0.99),
    )

    def xema(root, st, cfg):
        s = pd.Series(np.where(rng.random(len(idx)) < 0.05, 1.0, 0.0), index=idx)
        return s if st == "X1" else s.where(idx > pd.Timestamp("2010-09-01", tz="UTC"))

    import llobregat.config
    import llobregat.dataset
    import llobregat.experiment
    import llobregat.probabilistic

    monkeypatch.setattr(llobregat.config, "load_station_config", lambda p: scfg)
    monkeypatch.setattr(llobregat.experiment, "load_dataset", lambda *a: (data, {}))
    monkeypatch.setattr(
        llobregat.experiment,
        "dataset_folds",
        lambda *a: [SimpleNamespace(name="final", test=(idx >= holdout))],
    )
    monkeypatch.setattr(llobregat.experiment, "dataset_dir", lambda *a: tmp_path / "ds")
    monkeypatch.setattr(llobregat.probabilistic, "lgbm_params_for", lambda *a: {"seed": 0})
    monkeypatch.setattr(llobregat.dataset, "rain_xema_30min", xema)
    (tmp_path / "ref" / "data" / "raw" / "xema" / "readings").mkdir(parents=True)
    return data, holdout


def test_gauges_from_dataset_reads_the_30min_columns():
    df = pd.DataFrame({"rain_st_E14_sum_0p5h": [1.0], "rain_st_E14_sum_1h": [2.0], "q": [3]})
    assert list(gauges_from_dataset(df).columns) == ["E14"]


def test_build_from_a_fake_reference(monkeypatch, tmp_path):
    _, holdout = _fake_reference(monkeypatch, tmp_path)
    cfg = DiagConfig.model_validate(
        {
            "source": {"project_dir": str(tmp_path / "ref")},
            "networks": {
                "aca9": {"label": "a", "kind": "aca_long"},
                "xema": {"label": "x", "kind": "xema"},
            },
            "subbasin_areas_km2": {"alt_llobregat": 900, "anoia": 925},
            "lgbm_arms": ["aca9_oracle", "xema_oracle"],
            "decision": {"questions": {}},
        }
    )
    d = build_from_project(cfg)
    # Period from the start to the hold-out minus the longest horizon, never beyond
    assert d.index.min() == pd.Timestamp("2009-10-01", tz="UTC")
    assert d.index.max() < holdout - pd.Timedelta(hours=24)
    assert d.holdout_start == holdout
    # Non-rain features only in the base table; total release for GR4H
    assert "q_lag_1h" in d.base_features
    assert not any(c.startswith(("rain_", "api_")) for c in d.base_features)
    assert (d.base["res_outflow_total"] == 3).all()
    # Networks: the ACA gauge from the dataset; X2 lacks coverage since 2009
    assert d.rain["aca9"].gauges == ["A1"]
    assert d.rain["xema"].gauges == ["X1"]
    assert d.rain["aca9"].subbasins == ["alt_llobregat"]
    assert d.rain["xema"].past.index.equals(d.base.index)
    assert d.warning_m3s > 10
    d.save(tmp_path / "out")
    back = DiagData.load(tmp_path / "out")
    assert back.params(6) == {"seed": 0}


def _xema_fixed(holdout_gap=False):
    """Deterministic XEMA series (the same on every call), optionally empty in the hold-out."""

    def xema(root, st, cfg):
        idx = pd.date_range("2009-06-01", "2011-06-01", freq="30min", tz="UTC")
        r = np.random.default_rng(1 if st == "X1" else 2)
        s = pd.Series(np.where(r.random(len(idx)) < 0.05, 1.0, 0.0), index=idx)
        if st == "X2":
            s = s.where(idx > pd.Timestamp("2010-09-01", tz="UTC"))
        if holdout_gap:
            s = s.where(idx < pd.Timestamp("2011-01-01", tz="UTC"))
        return s

    return xema


def _cfg(tmp_path):
    return DiagConfig.model_validate(
        {
            "source": {"project_dir": str(tmp_path / "ref")},
            "outputs": str(tmp_path / "out"),
            "networks": {
                "aca9": {"label": "a", "kind": "aca_long"},
                "xema": {"label": "x", "kind": "xema"},
            },
            "subbasin_areas_km2": {"alt_llobregat": 900, "anoia": 925},
            "lgbm_arms": ["aca9_oracle", "xema_oracle"],
            "decision": {"questions": {}},
        }
    )


def test_export_holdout_keeps_the_gauges_and_the_series_of_the_build(monkeypatch, tmp_path):
    import llobregat.dataset

    from llobregat_diag.data import export_holdout_rain, holdout_file

    data, holdout = _fake_reference(monkeypatch, tmp_path)
    monkeypatch.setattr(llobregat.dataset, "rain_xema_30min", _xema_fixed())
    cfg = _cfg(tmp_path)
    build_from_project(cfg).save(cfg.data_path)
    rep = export_holdout_rain(cfg, ["xema", "aca9"])
    x = pd.read_parquet(holdout_file(cfg.data_path, "xema"))
    old = pd.read_parquet(cfg.data_path / "rain_xema_subbasins.parquet")
    # Same gauges (X2 left out by the build stays out), same columns, up to the dataset end
    assert rep["xema"]["gauges"] == 1 and list(x.columns) == list(old.columns)
    assert x.index.max() == data.index.max() and x.index.min() == old.index.min()
    pd.testing.assert_frame_equal(x.loc[old.index], old, check_freq=False)
    assert rep["xema"]["changed_before_holdout"] == 0
    assert (x.index >= holdout).sum() > 0
    # The diagnostic still loads (it does not read the new file) and stays before the hold-out
    DiagData.load(cfg.data_path)


def test_export_holdout_refuses_a_hold_out_without_readings(monkeypatch, tmp_path):
    import llobregat.dataset
    import pytest

    from llobregat_diag.data import export_holdout_rain

    _fake_reference(monkeypatch, tmp_path)
    monkeypatch.setattr(llobregat.dataset, "rain_xema_30min", _xema_fixed())
    cfg = _cfg(tmp_path)
    build_from_project(cfg).save(cfg.data_path)
    monkeypatch.setattr(llobregat.dataset, "rain_xema_30min", _xema_fixed(holdout_gap=True))
    with pytest.raises(SystemExit, match="Download the readings"):
        export_holdout_rain(cfg, ["xema"])
