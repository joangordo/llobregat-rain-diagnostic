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
