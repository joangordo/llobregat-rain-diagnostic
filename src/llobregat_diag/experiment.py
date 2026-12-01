"""The diagnostic: every arm on the same flood windows.

For each group of floods (see episodes.py) and each horizon h, the test rows are the issue
times t whose target time t + h falls in the window of one of the group's floods, with the
current and future flow observed and every input of every arm available. All arms are scored
on exactly these rows.

  persistence                      the flow at t (reference)
  LightGBM arms <network>_past     the published procedure, rain of the network up to t
                <network>_oracle   + the observed rain of the network in (t, t + w], w <= h
  GR4H arms     gr4h_<network>_sim        simulation with the observed basin rain
                gr4h_<network>_corrected  × the ratio obs/sim at t, fading with the lead time

Each (arm, horizon, group) is saved as soon as it finishes, so a long run can be stopped and
resumed; a change in the configuration or the data invalidates the saved pieces.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from llobregat_diag import gr4h as G
from llobregat_diag.config import DiagConfig, split_arm
from llobregat_diag.data import DiagData, target_column
from llobregat_diag.episodes import GroupFold, assign_groups, group_folds, in_windows
from llobregat_diag.episodes import select_episodes as _select
from llobregat_diag.models import fit_point
from llobregat_diag.oracle import columns_for_horizon, oracle_features

log = logging.getLogger("experiment")


# --------------------------------------------------------------------------- #
# Episodes and folds
# --------------------------------------------------------------------------- #
def select_episodes(cfg: DiagConfig, data: DiagData) -> pd.DataFrame:
    thr = cfg.episodes.threshold_m3s or data.warning_m3s
    if thr is None:
        raise ValueError("No threshold: set episodes.threshold_m3s")
    ep = _select(data.q, float(thr), cfg.episodes)
    return assign_groups(ep, cfg.episodes.n_groups)


def folds_for(cfg: DiagConfig, data: DiagData, ep: pd.DataFrame) -> list[GroupFold]:
    return group_folds(data.index, ep, cfg.episodes.gap_days, cfg.episodes.inner_val_years)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
class Inputs:
    """Features of every network (oracle built once), cached in memory."""

    def __init__(self, cfg: DiagConfig, data: DiagData):
        self.cfg, self.data = cfg, data
        self._oracle: dict[str, pd.DataFrame] = {}

    def oracle(self, net: str) -> pd.DataFrame:
        if net not in self._oracle:
            r = self.data.rain[net]
            self._oracle[net] = oracle_features(
                r.subbasin_rain,
                self.data.index,
                self.cfg.future_windows_h,
                self.cfg.subbasin_areas_km2,
            )
        return self._oracle[net]

    def X(self, arm: str, h: float) -> pd.DataFrame:
        _, net, mode = split_arm(arm)
        parts = [self.data.base[self.data.base_features], self.data.rain[net].past]
        if mode == "oracle":
            fr = self.oracle(net)
            parts.append(fr[columns_for_horizon(list(fr.columns), h)])
        return pd.concat(parts, axis=1)

    def required(self, arms: list[str], h: float) -> np.ndarray:
        """Rows where every arm has its inputs: the oracle sums of each network (the
        shortest window and the window up to h) and a basin rain for GR4H."""
        ok = np.ones(len(self.data.index), dtype=bool)
        nets = set()
        for arm in arms:
            kind, net, mode = split_arm(arm)
            if kind == "gr4h" or mode == "oracle":
                nets.add(net)
        for net in sorted(nets):
            fr = self.oracle(net)
            cols = [c for c in columns_for_horizon(list(fr.columns), h) if "_basin_next_" in c]
            ok &= fr[cols].notna().all(axis=1).to_numpy()
        return ok


def test_rows(data: DiagData, ep_group: pd.DataFrame, h: float, extra: np.ndarray) -> pd.Series:
    """Episode of each test row (issue time) of a group at horizon h (NA = not a test row)."""
    idx = data.index
    target = idx + pd.Timedelta(hours=h)
    episode = in_windows(target, ep_group)
    episode.index = idx
    y = data.base[target_column(h)]
    ok = episode.notna().to_numpy() & data.q.notna().to_numpy() & y.notna().to_numpy() & extra
    return episode.where(ok)


# --------------------------------------------------------------------------- #
# GR4H
# --------------------------------------------------------------------------- #
class GR4HRunner:
    def __init__(self, cfg: DiagConfig, data: DiagData):
        self.cfg, self.data = cfg, data
        self._forcing: dict[str, G.Forcing] = {}

    def forcing(self, net: str) -> G.Forcing:
        if net not in self._forcing:
            from llobregat_diag.data import RES_TOTAL

            self._forcing[net] = G.build_forcing(
                self.data.rain[net].subbasin_rain,
                self.cfg.subbasin_areas_km2,
                self.data.q,
                self.data.base.get(RES_TOTAL),
                self.cfg.gr4h,
            )
        return self._forcing[net]

    def hourly_mask(self, mask30: np.ndarray, f: G.Forcing) -> np.ndarray:
        m = pd.Series(mask30, index=self.data.index)
        # An hour counts if its 30-min slot ending on the hour is in the mask
        return m.reindex(f.index).fillna(False).to_numpy(dtype=bool)

    def fit(self, net: str, fold: GroupFold) -> tuple[G.Fit, np.ndarray]:
        """Calibrate on the training years of the fold; simulated flow on the 30-min index."""
        f = self.forcing(net)
        fit = G.calibrate(f, self.hourly_mask(fold.train, f), self.cfg.gr4h)
        sim_h = G.simulate(f, fit.x, self.cfg.gr4h.area_km2, self.cfg.gr4h.warmup_days * 24)
        sim = G.to_grid(sim_h, f.index, self.data.index)
        return fit, sim


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
KINDS = ("persistence", "lgbm", "gr4h")
# Settings that do not change the predictions of each kind of arm
_IRRELEVANT = {
    "persistence": {"lgbm_arms", "max_rounds", "keep_future_rain", "gr4h"},
    "lgbm": {"gr4h"},
    "gr4h": {"lgbm_arms", "max_rounds", "keep_future_rain"},
}


def fingerprint(cfg: DiagConfig, data: DiagData, ep: pd.DataFrame, kind: str) -> str:
    """Hash of everything that can change the predictions of one kind of arm. Each kind has
    its own, so changing the GR4H settings does not throw away the LightGBM models."""
    payload = cfg.model_dump(mode="json")
    drop = {"evaluation", "decision", "horizons_h", "persistence", *_IRRELEVANT[kind]}
    for k in drop:
        payload.pop(k, None)
    payload["data"] = [data.source, len(data.base), str(data.index.min()), str(data.index.max())]
    payload["episodes"] = ep["episode"].tolist()
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _check_fingerprints(cfg: DiagConfig, data: DiagData, ep: pd.DataFrame, out: Path) -> set:
    """Delete the saved pieces of a kind whose settings or data changed.

    Without a fingerprint file for a kind (first run of this version), its saved pieces are
    adopted as they are: delete them by hand if their settings changed.
    """
    reset = set()
    for kind in KINDS:
        f = out / f"fingerprint_{kind}.txt"
        fp = fingerprint(cfg, data, ep, kind)
        if f.exists() and f.read_text(encoding="utf-8").strip() != fp:
            log.warning("%s: settings or data changed since the last run, starting again", kind)
            for d in (out / "pieces").glob("*"):
                if d.is_dir() and split_arm(d.name)[0] == kind:
                    shutil.rmtree(d)
            reset.add(kind)
        f.write_text(fp, encoding="utf-8")
    return reset


def _piece(out: Path, arm: str, h: float, fold: GroupFold) -> Path:
    return out / "pieces" / arm / f"h{h:g}_{fold.name}.parquet"


def run(
    cfg: DiagConfig,
    data: DiagData,
    out: Path,
    arms: list[str] | None = None,
    horizons: list[float] | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Run (or resume) the arms and horizons asked for; returns all predictions so far."""
    out.mkdir(parents=True, exist_ok=True)
    ep = select_episodes(cfg, data)
    ep.to_csv(out / "episodes.csv", index=False)
    folds = folds_for(cfg, data, ep)
    reset = _check_fingerprints(cfg, data, ep, out)
    all_arms = cfg.arm_names
    todo_arms = arms or all_arms
    unknown = set(todo_arms) - set(all_arms)
    if unknown:
        raise ValueError(f"Unknown arms {sorted(unknown)}; configured: {all_arms}")
    todo_h = horizons or cfg.horizons_h
    inp = Inputs(cfg, data)
    g4 = GR4HRunner(cfg, data)
    info = _load_info(out) if not force else {}
    if "gr4h" in reset:
        info.pop("gr4h", None)
    info.setdefault("gr4h", {})
    q = data.q
    log.info(
        "%d floods in %d groups: %s",
        len(ep),
        len(folds),
        {f.name: f.test_years for f in folds},
    )
    for fold in folds:
        ep_g = ep[ep["group"] == fold.group]
        masks = {k: getattr(fold, k) for k in ("train", "inner_train", "inner_val")}
        sims: dict[str, tuple[G.Fit, np.ndarray]] = {}
        for h in todo_h:
            rows_ep = test_rows(data, ep_g, h, inp.required(all_arms, h))
            rows = rows_ep.notna().to_numpy()
            if not rows.any():
                log.warning("%s %g h: no test rows", fold.name, h)
                continue
            y = data.base[target_column(h)]
            base = pd.DataFrame(
                {
                    "target_time": data.index[rows] + pd.Timedelta(hours=h),
                    "h": h,
                    "group": fold.name,
                    "episode": rows_ep[rows].to_numpy(),
                    "obs": y[rows].to_numpy(),
                    "q_now": q[rows].to_numpy(),
                },
                index=data.index[rows],
            )
            base.index.name = "time"
            for arm in todo_arms:
                f = _piece(out, arm, h, fold)
                if f.exists() and not force:
                    continue
                f.parent.mkdir(parents=True, exist_ok=True)
                t0 = time.perf_counter()
                kind, net, mode = split_arm(arm)
                if kind == "persistence":
                    pred = base.assign(arm=arm, pred=base["q_now"].to_numpy())
                elif kind == "lgbm":
                    X = inp.X(arm, h)
                    model = fit_point(
                        X, y, q, masks, data.params(h), cfg.max_rounds, cfg.keep_future_rain
                    )
                    p = model.predict(X[rows], q[rows].to_numpy())
                    pred = base.assign(arm=arm, pred=p["pred"].to_numpy())
                    model.importance.assign(arm=arm, h=h, group=fold.name).to_csv(
                        f.with_suffix(".importance.csv"), index=False
                    )
                else:
                    if net not in sims:
                        sims[net] = g4.fit(net, fold)
                        fit = sims[net][0]
                        info["gr4h"][f"{net}/{fold.name}"] = {
                            "x1": fit.x[0],
                            "x2": fit.x[1],
                            "x3": fit.x[2],
                            "x4": fit.x[3],
                            "objective": fit.objective,
                            "score_train": fit.score,
                            "hours": fit.n_hours,
                        }
                    sim = sims[net][1]
                    steps = round(h * 60 / 30)
                    pos = np.flatnonzero(rows)
                    sim_T = np.full(len(pos), np.nan)
                    ok = pos + steps < len(sim)
                    sim_T[ok] = sim[pos[ok] + steps]
                    if mode == "sim":
                        pred = base.assign(arm=arm, pred=sim_T)
                    else:
                        tau = G.choose_tau(
                            q.to_numpy(float), sim, steps, fold.train, cfg.gr4h.tau_grid_h
                        )
                        k = 0.0 if math.isinf(tau) else math.exp(-h / tau)
                        corr = G.correct(sim_T, q[rows].to_numpy(), sim[pos], k)
                        pred = base.assign(arm=arm, pred=corr)
                        info["gr4h"][f"{net}/{fold.name}/tau_{h:g}h"] = tau
                pred.to_parquet(f)
                log.info(
                    "%s %g h %s: %d rows, %d floods (%.0f s)",
                    fold.name,
                    h,
                    arm,
                    len(pred),
                    pred["episode"].nunique(),
                    time.perf_counter() - t0,
                )
                _save_info(out, info)
    meta = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": data.source,
        "period": [str(data.index.min()), str(data.index.max())],
        "holdout_start": str(data.holdout_start),
        "networks": {n: data.rain[n].gauges for n in data.rain},
        "folds": [{"group": f.name, "test_years": f.test_years} for f in folds],
    }
    info.update(meta)
    _save_info(out, info)
    return collect(out)


def _load_info(out: Path) -> dict:
    f = out / "run.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def _save_info(out: Path, info: dict) -> None:
    (out / "run.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")


def collect(out: Path) -> pd.DataFrame:
    files = sorted((out / "pieces").glob("*/*.parquet"))
    if not files:
        return pd.DataFrame()
    pred = pd.concat([pd.read_parquet(f) for f in files])
    pred.to_parquet(out / "predictions.parquet")
    return pred
