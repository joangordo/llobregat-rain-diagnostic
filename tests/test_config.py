from pathlib import Path

import pytest

from llobregat_diag.config import DiagConfig, load_config, split_arm

ROOT = Path(__file__).resolve().parents[1]


def test_repository_config_is_valid():
    cfg = load_config(ROOT / "configs" / "diagnostic.yaml")
    assert cfg.root == ROOT
    assert "aca9_oracle" in cfg.arm_names and "gr4h_xema_corrected" in cfg.arm_names
    assert cfg.arm_names[0] == "persistence"
    assert cfg.decision.metric == "abs_log_peak_on_time" and cfg.gr4h.objective == "kge"
    assert set(cfg.decision.questions) == {"observation", "structure_aca9", "structure_xema"}
    assert cfg.project_path == (ROOT.parent / "llobregat-flood-forecasting").resolve()


def test_split_arm():
    assert split_arm("aca9_oracle") == ("lgbm", "aca9", "oracle")
    assert split_arm("gr4h_xema_corrected") == ("gr4h", "xema", "corrected")
    assert split_arm("persistence") == ("persistence", "", "")


def _base(**kw):
    d = {
        "networks": {"aca9": {"label": "a", "kind": "aca_long"}},
        "subbasin_areas_km2": {"x": 1},
        "lgbm_arms": ["aca9_oracle"],
        "gr4h": {"networks": ["aca9"]},
    }
    d.update(kw)
    return d


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError, match="arm"):
        DiagConfig.model_validate(_base(lgbm_arms=["radar_oracle"]))


def test_decision_must_use_known_arms():
    bad = {"questions": {"q": {"better": "xema_oracle", "worse": "aca9_oracle"}}}
    with pytest.raises(ValueError, match="unknown arm"):
        DiagConfig.model_validate(_base(decision=bad))
