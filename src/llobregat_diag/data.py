"""Data of the diagnostic: one table without rain, plus the rain of each network.

`llobregat-diag build` writes, in outputs/data/:

  base.parquet         30-min rows from `start` to the cut: the non-rain features of the
                       published model (own flow, upstream flows, reservoirs, calendar; the
                       same columns and values as the reference `long` dataset), the targets
                       y_<h>h and the total reservoir release (for GR4H)
  rain_<network>.parquet
                       sb:<sub-basin>  30-min mean rain of the network's gauges in it (mm)
                       past features   rain_sb_*, rain_basin_*, api_*, hours_since_rain,
                                       built with the reference project's own function
  meta.json            gauges and sub-basins of each network, hold-out start, warning
                       threshold and LightGBM parameters per horizon

Every arm uses the same rows and the same non-rain columns: only the rain changes. To compare
networks of very different size on equal terms, the rain features are per sub-basin and for
the basin, never per gauge (the published model also has per-gauge columns).

Nothing on or after the first day of the reference hold-out is read into these files.

`llobregat-diag export-holdout` is the one exception. It writes a separate file that the
diagnostic never reads:

  rain_<network>_subbasins_with_holdout.parquet
                       the same sub-basin series, with the same gauges, from `start` to the
                       end of the reference dataset (hold-out included), for the single
                       hold-out run of llobregat-hybrid-forecasting
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from llobregat_diag.config import DiagConfig

log = logging.getLogger("data")

OWN_FLOW = "q_now"
TARGET_PREFIX = "y_"
SB_PREFIX = "sb:"
RES_TOTAL = "res_outflow_total"
RAIN_FEATURE = re.compile(r"^(rain_|api_|hours_since_rain)")
RES_OUT_NOW = re.compile(r"^res_(.+)_out_now$")
WARMUP = pd.Timedelta(days=60)  # rain before `start` for the 72-h sums and the API


def target_column(h: float) -> str:
    return f"{TARGET_PREFIX}{h:g}h"


@dataclass
class NetworkRain:
    name: str
    gauges: list[str]
    subbasin_rain: pd.DataFrame  # 30-min mm per sub-basin (columns = sub-basin names)
    past: pd.DataFrame  # past rain features on the base index

    @property
    def subbasins(self) -> list[str]:
        return list(self.subbasin_rain.columns)


@dataclass
class DiagData:
    base: pd.DataFrame
    rain: dict[str, NetworkRain]
    holdout_start: pd.Timestamp
    warning_m3s: float | None
    lgbm_params: dict[float, dict]
    source: str = "reference"
    extra: dict = field(default_factory=dict)

    @property
    def index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.base.index)

    @property
    def q(self) -> pd.Series:
        return self.base[OWN_FLOW]

    @property
    def base_features(self) -> list[str]:
        return [c for c in self.base.columns if not c.startswith(TARGET_PREFIX) and c != RES_TOTAL]

    def params(self, h: float) -> dict:
        for k, v in self.lgbm_params.items():
            if abs(float(k) - h) < 1e-9:
                return dict(v)
        raise KeyError(f"No LightGBM parameters for {h} h")

    # ------------------------------------------------------------------ #
    def check_before_holdout(self) -> None:
        """The diagnostic never contains hold-out rows (nor rain of the hold-out)."""
        last = [self.index.max()] + [r.subbasin_rain.index.max() for r in self.rain.values()]
        if max(last) >= self.holdout_start:
            raise ValueError(
                f"Data reach the hold-out ({self.holdout_start:%Y-%m-%d}): rebuild the data"
            )

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.base.to_parquet(d / "base.parquet")
        nets = {}
        for name, r in self.rain.items():
            sb = r.subbasin_rain.add_prefix(SB_PREFIX)
            # Sub-basin series (longer: up to the hold-out) and features (base index)
            sb.to_parquet(d / f"rain_{name}_subbasins.parquet")
            r.past.to_parquet(d / f"rain_{name}_features.parquet")
            nets[name] = {"gauges": r.gauges, "subbasins": r.subbasins}
        meta = {
            "source": self.source,
            "start": str(self.index.min()),
            "end": str(self.index.max()),
            "rows": len(self.base),
            "holdout_start": str(self.holdout_start),
            "warning_m3s": self.warning_m3s,
            "networks": nets,
            "lgbm_params": {f"{float(h):g}": p for h, p in self.lgbm_params.items()},
            **self.extra,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    @classmethod
    def load(cls, d: Path) -> DiagData:
        f = d / "meta.json"
        if not f.exists():
            raise SystemExit(f"Missing {f}: run `llobregat-diag build` (or `demo`) first")
        meta = json.loads(f.read_text(encoding="utf-8"))
        base = pd.read_parquet(d / "base.parquet")
        rain = {}
        for name, info in meta["networks"].items():
            sb = pd.read_parquet(d / f"rain_{name}_subbasins.parquet")
            sb.columns = [c.removeprefix(SB_PREFIX) for c in sb.columns]
            past = pd.read_parquet(d / f"rain_{name}_features.parquet")
            rain[name] = NetworkRain(name, info["gauges"], sb, past)
        data = cls(
            base=base,
            rain=rain,
            holdout_start=pd.Timestamp(meta["holdout_start"]),
            warning_m3s=meta.get("warning_m3s"),
            lgbm_params={float(h): p for h, p in meta["lgbm_params"].items()},
            source=meta.get("source", "reference"),
        )
        data.check_before_holdout()
        return data


# --------------------------------------------------------------------------- #
# Rain features (the reference project's own function)
# --------------------------------------------------------------------------- #
def subbasin_means(gauges: pd.DataFrame, subbasins: dict[str, list[str]]) -> pd.DataFrame:
    """30-min mean of the gauges of each sub-basin (sub-basins without gauges left out)."""
    out = {}
    for name, codes in subbasins.items():
        present = [c for c in codes if c in gauges.columns]
        if present:
            out[name] = gauges[present].mean(axis=1, skipna=True)
    return pd.DataFrame(out, index=gauges.index)


def past_rain_features(
    gauges: pd.DataFrame,
    subbasins: dict[str, list[str]],
    windows_h: list[float],
    antecedent_kd: list[float],
    resolution_min: int = 30,
) -> pd.DataFrame:
    """Rain known at t: per sub-basin, for the basin, API and hours since rain."""
    from llobregat.features import FeatureSpec, rain_features

    spec = FeatureSpec(
        target_col="q",
        resolution_min=resolution_min,
        rain_cols={c: c for c in gauges.columns},
        subbasins=subbasins,
        rain_windows_h=list(windows_h),
        per_station_rain=False,
        per_subbasin_rain=True,
        antecedent_kd=list(antecedent_kd),
    )
    f = rain_features(gauges, spec)
    return pd.DataFrame(f, index=gauges.index).astype("float32")


def coverage(s: pd.Series) -> float:
    return float(s.notna().mean()) if len(s) else 0.0


# --------------------------------------------------------------------------- #
# From the reference project
# --------------------------------------------------------------------------- #
GAUGE_30MIN = re.compile(r"^rain_st_(.+)_sum_0p5h$")


def gauges_from_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """30-min rain of each gauge of a reference dataset.

    The reference dataset keeps, for each gauge of the variant, the column
    rain_st_<code>_sum_0p5h: the sum over one 30-min step, i.e. the 30-min rain itself
    (NaN where the gauge has no reading). The gauges of the published model are read from
    there, so `data/interim` is not needed.
    """
    cols = {m.group(1): c for c in data.columns if (m := GAUGE_30MIN.match(c))}
    return pd.DataFrame({code: data[c].astype(float) for code, c in cols.items()})


def _network_gauges(
    cfg: DiagConfig, scfg, data: pd.DataFrame, xema_root: Path, grid: pd.DatetimeIndex, start
) -> dict[str, pd.DataFrame]:
    from llobregat.dataset import rain_xema_30min

    period = grid >= start
    out: dict[str, pd.DataFrame] = {}
    for name, net in cfg.networks.items():
        if net.kind == "aca_long":
            df = gauges_from_dataset(data).reindex(grid)
            if df.empty:
                raise SystemExit(
                    "The reference dataset has no per-gauge rain columns (rain_st_*_sum_0p5h)"
                )
        elif net.kind == "xema":
            if not (xema_root / "readings").exists():
                raise SystemExit(
                    f"Missing {xema_root / 'readings'}: download the XEMA history in the "
                    "reference project (llobregat xema data, see README)"
                )
            cols = {}
            for st in scfg.rain.xema_stations:
                s = rain_xema_30min(xema_root, st, scfg).reindex(grid)
                cov = coverage(s[period])
                if cov >= net.min_coverage:
                    cols[st] = s
                else:
                    log.info("XEMA %s: coverage %.2f since %s, left out", st, cov, cfg.start)
            df = pd.DataFrame(cols, index=grid)
        else:
            continue
        cov_net = {c: round(coverage(df.loc[period, c]), 3) for c in df.columns}
        log.info("%s: %d gauges, coverage %s", name, df.shape[1], cov_net)
        out[name] = df
    for name, net in cfg.networks.items():
        if net.kind == "union":
            out[name] = pd.concat([out[n] for n in net.of], axis=1)
            out[name] = out[name].loc[:, ~out[name].columns.duplicated()]
    return out


def build_from_project(cfg: DiagConfig) -> DiagData:
    from llobregat.config import load_station_config
    from llobregat.experiment import dataset_dir, dataset_folds, load_dataset
    from llobregat.probabilistic import lgbm_params_for

    project = cfg.project_path
    scfg = load_station_config(project / cfg.source.station_config)
    var = scfg.variant(cfg.source.variant)
    proc = project / cfg.source.processed
    xema_root = project / cfg.source.xema_root
    data, _ = load_dataset(proc, scfg, var)

    # Hold-out of the reference: nothing from its first day on is used
    folds = dataset_folds(data, scfg, var)
    final = [f for f in folds if f.name == "final"]
    if not final:
        raise SystemExit("The reference variant has no hold-out fold ('final')")
    holdout_start = data.index[np.flatnonzero(final[0].test)[0]]
    start = pd.Timestamp(cfg.start, tz="UTC")
    step = pd.Timedelta(minutes=scfg.resolution_min)
    cut = holdout_start - pd.Timedelta(hours=cfg.max_horizon_h)  # targets stay before it
    log.info("Period %s - %s (hold-out from %s)", start, cut, holdout_start)

    # Non-rain columns of the published model (after its near-duplicate removal)
    feats = [c for c in data.columns if not c.startswith(TARGET_PREFIX)]
    sel = dataset_dir(proc, scfg, var) / "feature_analysis" / "feature_selection.csv"
    if sel.exists():
        keep = set(pd.read_csv(sel, encoding="utf-8-sig").query("keep == 1")["feature"])
        feats = [c for c in feats if c in keep or c == OWN_FLOW]
    else:
        log.warning("Missing %s: every reference feature is used", sel)
    feats = [c for c in feats if not RAIN_FEATURE.match(c)]
    targets = [target_column(h) for h in cfg.horizons_h]
    missing = [t for t in targets if t not in data]
    if missing:
        raise SystemExit(f"The reference dataset has no {missing}")
    rows = (data.index >= start) & (data.index < cut)
    base = data.loc[rows, feats + targets].copy()
    out_cols = [c for c in data.columns if RES_OUT_NOW.match(c)]
    base[RES_TOTAL] = data.loc[rows, out_cols].sum(axis=1, min_count=1) if out_cols else np.nan

    # Rain of each network, from 60 days before the start up to the hold-out (excluded)
    grid = pd.date_range(start - WARMUP, holdout_start - step, freq=step)
    gauges = _network_gauges(cfg, scfg, data, xema_root, grid, start)
    rain = {}
    for name, g in gauges.items():
        if g.empty:
            raise SystemExit(f"Network {name} has no gauges")
        sb = subbasin_means(g, scfg.rain.subbasins)
        past = past_rain_features(g, scfg.rain.subbasins, scfg.rain.windows_h, scfg.antecedent_kd)
        rain[name] = NetworkRain(
            name,
            list(g.columns),
            sb[sb.index >= start],
            past.reindex(base.index),
        )
    params = {float(h): lgbm_params_for(proc, scfg, var, h) for h in cfg.horizons_h}
    warning = scfg.thresholds.warning_m3s
    if warning is None:
        q = base[OWN_FLOW]
        warning = float(q.quantile(scfg.thresholds.warning_quantile))
    out = DiagData(
        base=base,
        rain=rain,
        holdout_start=holdout_start,
        warning_m3s=warning,
        lgbm_params=params,
        source=f"{scfg.station_id}/{var.name} since {cfg.start}",
        extra={"reference_features": len(feats)},
    )
    out.check_before_holdout()
    return out


# --------------------------------------------------------------------------- #
# Rain of the hold-out (for llobregat-hybrid-forecasting only)
# --------------------------------------------------------------------------- #
WITH_HOLDOUT = "rain_{name}_subbasins_with_holdout.parquet"
MIN_HOLDOUT_COVERAGE = 0.85


def holdout_file(d: Path, name: str) -> Path:
    return d / WITH_HOLDOUT.format(name=name)


def _gauges_of(name: str, kind: str, codes: list[str], data, xema_root, grid, scfg):
    """30-min rain of the given gauges of a network on `grid` (no coverage rule)."""
    from llobregat.dataset import rain_xema_30min

    if kind == "aca_long":
        df = gauges_from_dataset(data).reindex(grid)
    elif kind == "xema":
        df = pd.DataFrame({st: rain_xema_30min(xema_root, st, scfg).reindex(grid) for st in codes})
    else:
        raise SystemExit(f"{name}: export the networks of a union one by one")
    missing = [c for c in codes if c not in df.columns]
    if missing:
        raise SystemExit(f"{name}: gauges {missing} of the build are not available")
    return df[codes]


def export_holdout_rain(
    cfg: DiagConfig, networks: list[str], min_coverage: float = MIN_HOLDOUT_COVERAGE
) -> dict[str, dict]:
    """Sub-basin rain of each network from `start` to the end of the reference dataset.

    The gauges are those of the last `build` (meta.json), so the series up to the hold-out
    is the one the cross-validation used; the part before the hold-out is checked against
    rain_<network>_subbasins.parquet. Fails if a sub-basin covers less than `min_coverage`
    of the hold-out (XEMA readings not downloaded up to its end).
    """
    from llobregat.config import load_station_config
    from llobregat.experiment import dataset_folds, load_dataset

    d = cfg.data_path
    meta_f = d / "meta.json"
    if not meta_f.exists():
        raise SystemExit(f"Missing {meta_f}: run `llobregat-diag build` first")
    meta = json.loads(meta_f.read_text(encoding="utf-8"))
    project = cfg.project_path
    scfg = load_station_config(project / cfg.source.station_config)
    var = scfg.variant(cfg.source.variant)
    data, _ = load_dataset(project / cfg.source.processed, scfg, var)
    final = [f for f in dataset_folds(data, scfg, var) if f.name == "final"]
    if not final:
        raise SystemExit("The reference variant has no hold-out fold ('final')")
    test = np.flatnonzero(final[0].test)
    holdout_start, holdout_end = data.index[test[0]], data.index[test[-1]]
    if pd.Timestamp(meta["holdout_start"]) != holdout_start:
        raise SystemExit(
            f"The hold-out of the reference moved ({meta['holdout_start']} -> "
            f"{holdout_start}): rebuild the diagnostic data first"
        )
    start = pd.Timestamp(cfg.start, tz="UTC")
    step = pd.Timedelta(minutes=scfg.resolution_min)
    grid = pd.date_range(start, holdout_end, freq=step)
    xema_root = project / cfg.source.xema_root
    report = {}
    for name in networks:
        if name not in meta["networks"]:
            raise SystemExit(f"Network {name} is not in the last build ({list(meta['networks'])})")
        net = cfg.networks[name]
        codes = meta["networks"][name]["gauges"]
        g = _gauges_of(name, net.kind, codes, data, xema_root, grid, scfg)
        sb = subbasin_means(g, scfg.rain.subbasins)
        sb = sb[meta["networks"][name]["subbasins"]]
        hold = sb.index >= holdout_start
        cov = {c: round(coverage(sb.loc[hold, c]), 3) for c in sb.columns}
        low = {c: v for c, v in cov.items() if v < min_coverage}
        if low:
            raise SystemExit(
                f"{name}: sub-basins with little rain data in the hold-out {low} (needed "
                f"{min_coverage:.0%}). Download the readings up to {holdout_end:%Y-%m-%d} "
                "in the reference project first (see README, 'Hold-out of the hybrid model')."
            )
        # The part before the hold-out must be the series of the cross-validation
        old_f = d / f"rain_{name}_subbasins.parquet"
        old = pd.read_parquet(old_f)
        old.columns = [c.removeprefix(SB_PREFIX) for c in old.columns]
        new = sb.reindex(old.index)[old.columns]
        both = old.notna() & new.notna()
        diff = (old - new).abs().where(both)
        changed = float((diff > 1e-6).to_numpy().sum() / max(int(both.to_numpy().sum()), 1))
        only_one = float((old.notna() ^ new.notna()).to_numpy().mean())
        if changed > 0 or only_one > 0:
            log.warning(
                "%s before the hold-out differs from the build: %.4f%% of values changed, "
                "%.4f%% present in only one (readings revised since the build?)",
                name,
                100 * changed,
                100 * only_one,
            )
        out_f = holdout_file(d, name)
        sb.add_prefix(SB_PREFIX).to_parquet(out_f)
        report[name] = {
            "file": out_f,
            "gauges": len(codes),
            "from": sb.index.min(),
            "to": sb.index.max(),
            "holdout_start": holdout_start,
            "holdout_coverage": cov,
            "changed_before_holdout": changed,
            "only_one_before_holdout": only_one,
        }
    return report
