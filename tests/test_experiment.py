import json

from llobregat_diag import evaluate, experiment, figures
from llobregat_diag.synthetic import synthetic_config


def test_end_to_end_on_the_synthetic_basin(synth, tmp_path):
    cfg = synthetic_config(tmp_path, horizons=(3, 6), n_episodes=6, max_rounds=60)
    cfg.gr4h.maxiter, cfg.gr4h.popsize = 3, 5
    cfg.decision.horizons_h = [6]
    cfg.episodes.n_groups = 2
    synth.save(cfg.data_path)
    pred = experiment.run(cfg, synth, tmp_path)
    assert set(pred["arm"]) == set(cfg.arm_names)
    # Every arm is scored on exactly the same rows
    counts = pred.groupby(["h", "arm"]).size().unstack()
    assert (counts.nunique(axis=1) == 1).all()
    # Targets in a flood window and issue times before them
    assert ((pred["target_time"] - pred.index).dt.total_seconds() / 3600 == pred["h"]).all()
    assert (pred.loc[pred["arm"] == "gr4h_xema_corrected", "pred"] >= 0).all()
    per = pred[pred["arm"] == "persistence"]
    assert (per["pred"] == per["q_now"]).all()

    res = evaluate.run(cfg, tmp_path)
    assert set(res["answers"]) == {"observation", "structure_aca9", "structure_xema"}
    assert all(v.startswith(("YES", "NO")) for v in res["answers"].values())
    assert json.loads((tmp_path / "answers.json").read_text()) == res["answers"]

    files = figures.run(tmp_path, tmp_path / "figures", [6], 6)
    assert files and all(f.exists() for f in files)

    # Resuming does not recompute anything
    before = {f: f.stat().st_mtime for f in (tmp_path / "pieces").rglob("*.parquet")}
    experiment.run(cfg, synth, tmp_path)
    after = {f: f.stat().st_mtime for f in (tmp_path / "pieces").rglob("*.parquet")}
    assert before == after

    # Changing a GR4H setting only throws away the GR4H pieces
    cfg.gr4h.objective = "nse"
    lgbm_before = {f: t for f, t in after.items() if "gr4h_" not in str(f)}
    experiment.run(cfg, synth, tmp_path, arms=["persistence"])
    left = {f: f.stat().st_mtime for f in (tmp_path / "pieces").rglob("*.parquet")}
    assert left == lgbm_before
