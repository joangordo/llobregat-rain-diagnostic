import pandas as pd
import pytest

from llobregat_diag.data import DiagData


def test_save_and_load_roundtrip(synth, tmp_path):
    synth.save(tmp_path)
    back = DiagData.load(tmp_path)
    pd.testing.assert_frame_equal(back.base, synth.base, check_freq=False)
    assert set(back.rain) == {"aca9", "xema"}
    assert back.rain["aca9"].subbasins == ["alt_llobregat", "baix_llobregat"]
    assert back.params(6)["num_leaves"] == 15


def test_nothing_reaches_the_holdout(synth):
    synth.check_before_holdout()
    assert synth.index.max() < synth.holdout_start
    for r in synth.rain.values():
        assert r.subbasin_rain.index.max() < synth.holdout_start


def test_holdout_rows_are_refused(synth):
    bad = DiagData(
        synth.base,
        synth.rain,
        holdout_start=synth.index[-10],
        warning_m3s=synth.warning_m3s,
        lgbm_params=synth.lgbm_params,
    )
    with pytest.raises(ValueError, match="hold-out"):
        bad.check_before_holdout()


def test_networks_share_the_non_rain_features(synth):
    feats = synth.base_features
    assert "q_now" in feats and not any(c.startswith("rain_") for c in feats)
    a, x = synth.rain["aca9"].past, synth.rain["xema"].past
    assert "rain_sb_anoia_sum_3h" in x and "rain_sb_anoia_sum_3h" not in a
    assert not any(c.startswith("rain_st_") for c in list(a) + list(x))
