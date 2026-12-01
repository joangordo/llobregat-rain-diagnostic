import numpy as np
import pandas as pd

from llobregat_diag.evaluate import NOT_ANSWERABLE, episode_scores, gr4h_validity, verdict


def _flood(arm: str, pred, h: float = 6, n: int = 160) -> pd.DataFrame:
    t = pd.date_range("2020-01-01", periods=n, freq="30min", tz="UTC")
    obs = 100 + 900 * np.exp(-(((np.arange(len(t)) - 60) / 8.0) ** 2))
    return pd.DataFrame(
        {
            "target_time": t,
            "h": h,
            "episode": "e1",
            "arm": arm,
            "obs": obs,
            "pred": pred(obs),
        },
        index=t - pd.Timedelta(hours=h),
    )


def test_a_late_copy_of_the_peak_is_not_a_peak_on_time():
    right = _flood("right", lambda o: o, h=6)
    late = _flood("late", lambda o: np.concatenate([np.full(12, 100.0), o[:-12]]), h=6)
    sc = episode_scores(pd.concat([right, late]), tolerance_h=2).set_index("arm")
    assert np.isclose(sc.loc["right", "peak_on_time"], 1)
    # The plain peak ratio cannot tell them apart (the mistake of v1)...
    assert np.isclose(sc.loc["late", "peak_ratio"], 1)
    assert sc.loc["late", "peak_timing_h"] == 6
    # ...the peak on time can
    assert sc.loc["late", "peak_on_time"] < 0.5
    assert sc.loc["late", "abs_log_peak_on_time"] > 0.7


def test_gr4h_validity_and_verdict():
    sc = pd.DataFrame(
        {"arm": "gr4h_aca9_sim", "h": [6, 6, 12, 12], "peak_on_time": [0.2, 0.3, 0.6, 0.7]}
    )
    ok, med = gr4h_validity(sc, "aca9", [6, 12], 0.5)
    assert not ok and np.isclose(med[6], 0.25)
    assert gr4h_validity(sc, "aca9", [12], 0.5)[0]
    na = f"{NOT_ANSWERABLE} (...)"
    assert verdict({"observation": "NO", "structure_a": na, "structure_b": na}) == (
        "NO",
        "UNKNOWN",
    )
    assert verdict({"observation": "YES", "structure_a": na, "structure_b": "YES"}) == (
        "YES",
        "YES",
    )
    assert verdict({"observation": "NO", "structure_a": "NO", "structure_b": na})[1] == "NO"
