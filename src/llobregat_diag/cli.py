"""Command line: llobregat-diag <command> [--config configs/diagnostic.yaml]

build       data of the diagnostic from the reference project (2009 to the hold-out)
episodes    list the selected floods and their groups (check them before `run`)
run         every arm on the floods (resumable; --arms and --horizons to run a part)
evaluate    scores per flood, paired comparisons and the answers (summary.md)
figures     peak ratio per arm and the hydrograph of each flood
demo        the whole diagnostic on a synthetic basin (no data needed, a few minutes)

export-holdout  sub-basin rain of a network including the hold-out, for the single hold-out
                run of llobregat-hybrid-forecasting (--networks, default xema). A separate
                file: the diagnostic itself never reads the hold-out.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from llobregat_diag.config import DiagConfig, load_config

DEFAULT_CONFIG = "configs/diagnostic.yaml"


def _setup_logging(out: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(out / "diagnostic.log", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    for noisy in ("matplotlib", "numba", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _load_data(cfg: DiagConfig):
    from llobregat_diag.data import DiagData

    return DiagData.load(cfg.data_path)


def cmd_build(cfg: DiagConfig, args) -> None:
    from llobregat_diag.data import build_from_project

    data = build_from_project(cfg)
    data.save(cfg.data_path)
    print(f"Data written to {cfg.data_path}")
    print(f"  rows {len(data.base):,} from {data.index.min()} to {data.index.max()}")
    print(f"  hold-out from {data.holdout_start} (not read)")
    for name, r in data.rain.items():
        print(f"  {name}: {len(r.gauges)} gauges, sub-basins {r.subbasins}")


def cmd_episodes(cfg: DiagConfig, args) -> None:
    from llobregat_diag.experiment import folds_for, select_episodes

    data = _load_data(cfg)
    ep = select_episodes(cfg, data)
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(
            ep[["episode", "peak_m3s", "rise_h", "hydro_year", "group", "complete"]].to_string(
                index=False
            )
        )
    for f in folds_for(cfg, data, ep):
        print(f"{f.name}: test years {f.test_years}, training rows {int(f.train.sum()):,}")


def cmd_run(cfg: DiagConfig, args) -> None:
    from llobregat_diag import experiment

    data = _load_data(cfg)
    pred = experiment.run(cfg, data, cfg.out_path, args.arms, args.horizons, args.force)
    print(f"{len(pred):,} predictions in {cfg.out_path / 'predictions.parquet'}")


def cmd_evaluate(cfg: DiagConfig, args) -> None:
    from llobregat_diag import evaluate

    res = evaluate.run(cfg, cfg.out_path)
    print(res["text"])


def cmd_figures(cfg: DiagConfig, args) -> None:
    from llobregat_diag import figures

    files = figures.run(
        cfg.out_path,
        cfg.out_path / "figures",
        cfg.decision.horizons_h,
        cfg.evaluation.figure_horizon_h,
        cfg.decision.peak_tolerance_h,
    )
    print(f"{len(files)} figures in {cfg.out_path / 'figures'}")


def cmd_export_holdout(cfg: DiagConfig, args) -> None:
    from llobregat_diag.data import export_holdout_rain

    rep = export_holdout_rain(cfg, args.networks or ["xema"])
    for name, r in rep.items():
        print(f"{name}: {r['file']}")
        print(f"  {r['gauges']} gauges, {r['from']} to {r['to']}")
        print(f"  hold-out from {r['holdout_start']}")
        print(f"  coverage of the hold-out per sub-basin: {r['holdout_coverage']}")
        if r["changed_before_holdout"] or r["only_one_before_holdout"]:
            print(
                f"  before the hold-out: {r['changed_before_holdout']:.4%} of values changed, "
                f"{r['only_one_before_holdout']:.4%} present in only one series (see the log)"
            )
        else:
            print("  before the hold-out: identical to the series of the build")


def cmd_demo(cfg: DiagConfig | None, args) -> None:
    from llobregat_diag import evaluate, experiment, figures
    from llobregat_diag.synthetic import synthetic_config, synthetic_data

    out = Path(args.out)
    _setup_logging(out)
    scfg = synthetic_config(out.resolve())
    data = synthetic_data(horizons=tuple(scfg.horizons_h))
    data.save(scfg.data_path)
    experiment.run(scfg, data, scfg.out_path)
    res = evaluate.run(scfg, scfg.out_path)
    figures.run(
        scfg.out_path,
        scfg.out_path / "figures",
        scfg.decision.horizons_h,
        scfg.evaluation.figure_horizon_h,
    )
    print(res["text"])
    print(f"Synthetic demo written to {out}")


COMMANDS = {
    "build": cmd_build,
    "episodes": cmd_episodes,
    "run": cmd_run,
    "evaluate": cmd_evaluate,
    "figures": cmd_figures,
    "demo": cmd_demo,
    "export-holdout": cmd_export_holdout,
}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="llobregat-diag",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("command", choices=list(COMMANDS))
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--arms", nargs="+", help="run only these arms (run)")
    p.add_argument("--horizons", nargs="+", type=float, help="run only these horizons (run)")
    p.add_argument("--force", action="store_true", help="recompute pieces already saved (run)")
    p.add_argument("--out", default="outputs/demo", help="output folder (demo)")
    p.add_argument("--networks", nargs="+", help="networks to export (export-holdout)")
    args = p.parse_args(argv)
    if args.command == "demo":
        cmd_demo(None, args)
        return
    cfg = load_config(args.config)
    _setup_logging(cfg.out_path)
    COMMANDS[args.command](cfg, args)


if __name__ == "__main__":
    main()
