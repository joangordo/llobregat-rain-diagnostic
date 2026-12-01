"""Scores per flood, paired comparisons and the answer to the two pre-registered questions.

Per arm, horizon and flood (series by target time inside the flood window):

  peak_on_time         highest forecast for the target times within ±tolerance of the
                       observed peak (each issued h hours before) / observed peak
  abs_log_peak_on_time |log(peak_on_time)|: the decision metric (v2)
  peak_ratio           highest forecast anywhere in the window / observed peak. Not a
                       decision metric: copying the observed peak h hours late scores 1
                       (the mistake of v1)
  peak_timing_h        time of the predicted peak minus time of the observed peak
  nse, rmse            over the window

Comparisons are paired by flood: d = metric(worse arm) − metric(better arm), so d > 0 means
the candidate arm is better. Mean of d with a bootstrap interval over floods (the floods are
the units: 15-20 numbers), share of floods won and a Wilcoxon signed-rank test.

A question is answered YES when, at one of the decision horizons, the interval of the mean
difference excludes zero AND the candidate wins at least `min_win_share` of the floods, and
at the other decision horizons the mean difference is not negative.

A structure question (GR4H against the oracle) is only answered if the pure GR4H simulation
is credible: its median peak_on_time must reach `gr4h_min_sim_peak` at every decision
horizon. Otherwise the answer is NOT ANSWERABLE: a GR4H that does not reproduce the floods
by itself cannot tell whether a model with physics would.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from llobregat_diag.config import DiagConfig

log = logging.getLogger("evaluate")

LOWER_IS_BETTER = {
    "abs_log_peak_on_time": True,
    "abs_log_peak_ratio": True,
    "rmse": True,
    "nse": False,
}
NOT_ANSWERABLE = "NOT ANSWERABLE"


def common_rows(pred: pd.DataFrame) -> pd.DataFrame:
    """Keep only the (issue time, horizon) rows present for every arm."""
    arms = pred["arm"].unique()
    key = pred.reset_index()[["time", "h"]].astype(str).agg("|".join, axis=1)
    counts = key.groupby([key, pred["arm"].to_numpy()]).size().groupby(level=0).size()
    full = set(counts[counts == len(arms)].index)
    keep = key.isin(full).to_numpy()
    if not keep.all():
        log.warning("%d rows not common to every arm were dropped", int((~keep).sum()))
    return pred[keep]


def _abs_log(r: float) -> float:
    return abs(float(np.log(r))) if np.isfinite(r) and r > 0 else np.nan


def episode_scores(pred: pd.DataFrame, tolerance_h: float = 2) -> pd.DataFrame:
    rows = []
    for (arm, h, ep), g in pred.groupby(["arm", "h", "episode"], sort=True):
        g = g.sort_values("target_time")
        o, p = g["obs"].to_numpy(float), g["pred"].to_numpy(float)
        ok = np.isfinite(o) & np.isfinite(p)
        if ok.sum() < 4:
            continue
        o, p, t = o[ok], p[ok], pd.DatetimeIndex(g["target_time"].to_numpy()[ok])
        po, pp = o.max(), p.max()
        ratio = pp / po if po > 0 else np.nan
        t_peak = t[o.argmax()]
        near = np.abs((t - t_peak) / pd.Timedelta(hours=1)) <= tolerance_h + 1e-9
        on_time = p[near].max() / po if po > 0 else np.nan
        sst = np.sum((o - o.mean()) ** 2)
        rows.append(
            {
                "arm": arm,
                "h": h,
                "episode": ep,
                "n": int(ok.sum()),
                "peak_obs": po,
                "peak_pred": pp,
                "peak_on_time": on_time,
                "abs_log_peak_on_time": _abs_log(on_time),
                "peak_ratio": ratio,
                "abs_log_peak_ratio": _abs_log(ratio),
                "peak_timing_h": (t[p.argmax()] - t[o.argmax()]) / pd.Timedelta(hours=1),
                "nse": 1 - np.sum((p - o) ** 2) / sst if sst > 0 else np.nan,
                "rmse": float(np.sqrt(np.mean((p - o) ** 2))),
            }
        )
    return pd.DataFrame(rows)


def summary_by_arm(sc: pd.DataFrame) -> pd.DataFrame:
    g = sc.groupby(["arm", "h"])
    out = pd.DataFrame(
        {
            "floods": g.size(),
            "mean_abs_log_peak_on_time": g["abs_log_peak_on_time"].mean(),
            "median_peak_on_time": g["peak_on_time"].median(),
            "share_on_time_within_25pct": g["peak_on_time"].apply(
                lambda r: float(((r >= 0.75) & (r <= 1.25)).mean())
            ),
            "median_peak_ratio": g["peak_ratio"].median(),
            "median_peak_timing_h": g["peak_timing_h"].median(),
            "median_nse": g["nse"].median(),
            "median_rmse": g["rmse"].median(),
        }
    ).reset_index()
    return out


def paired(
    sc: pd.DataFrame,
    better: str,
    worse: str,
    h: float,
    metric: str,
    n_boot: int,
    seed: int,
    level: float,
) -> dict:
    from scipy.stats import wilcoxon

    a = sc[(sc["arm"] == better) & (sc["h"] == h)].set_index("episode")[metric]
    b = sc[(sc["arm"] == worse) & (sc["h"] == h)].set_index("episode")[metric]
    both = a.index.intersection(b.index)
    sign = 1.0 if LOWER_IS_BETTER.get(metric, True) else -1.0
    d = (sign * (b[both] - a[both])).dropna().to_numpy()
    out = {"better": better, "worse": worse, "h": h, "metric": metric, "floods": len(d)}
    if len(d) == 0:
        return out
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    try:
        p = float(wilcoxon(d).pvalue) if len(d) >= 6 and np.any(d != 0) else np.nan
    except ValueError:
        p = np.nan
    out.update(
        {
            "mean_diff": float(d.mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "median_diff": float(np.median(d)),
            "win_share": float((d > 0).mean()),
            "wilcoxon_p": p,
        }
    )
    return out


def answer(rows: list[dict], min_win: float) -> str:
    ok = [r for r in rows if "mean_diff" in r]
    if not ok:
        return "no data"
    meets = [r["ci_low"] > 0 and r["win_share"] >= min_win for r in ok]
    not_worse = [r["mean_diff"] >= 0 for r in ok]
    if any(meets) and all(not_worse):
        return "YES"
    if all(r["ci_high"] < 0 for r in ok):
        return "NO (the candidate is worse)"
    return "NO"


def verdict(answers: dict[str, str]) -> tuple[str, str]:
    """(observation, structure). The model is a limit if any `structure*` question is YES;
    the structure is UNKNOWN if no structure question could be answered."""
    obs = "YES" if answers.get("observation") == "YES" else "NO"
    struct = [v for k, v in answers.items() if k.startswith("structure")]
    if "YES" in struct:
        return obs, "YES"
    if struct and all(v.startswith(NOT_ANSWERABLE) for v in struct):
        return obs, "UNKNOWN"
    return obs, "NO"


def gr4h_validity(sc: pd.DataFrame, net: str, horizons: list[float], min_peak: float):
    """Median peak_on_time of the pure GR4H simulation of a network at each horizon, and
    whether it reaches `min_peak` at all of them."""
    arm = f"gr4h_{net}_sim"
    med = {
        h: float(sc[(sc["arm"] == arm) & (sc["h"] == h)]["peak_on_time"].median()) for h in horizons
    }
    ok = all(np.isfinite(v) and v >= min_peak for v in med.values())
    return ok, med


def run(cfg: DiagConfig, out: Path) -> dict:
    f = out / "predictions.parquet"
    if not f.exists():
        raise SystemExit(f"Missing {f}: run `llobregat-diag run` first")
    pred = common_rows(pd.read_parquet(f))
    sc = episode_scores(pred, cfg.decision.peak_tolerance_h)
    sc.to_csv(out / "scores_by_flood.csv", index=False)
    summ = summary_by_arm(sc)
    summ.to_csv(out / "summary_by_arm.csv", index=False)
    ev, dec = cfg.evaluation, cfg.decision
    arms = set(sc["arm"])
    comps, answers = [], {}
    for name, qn in dec.questions.items():
        if not {qn.better, qn.worse} <= arms:
            answers[name] = "not run"
            continue
        rows = []
        for h in sorted(sc["h"].unique()):
            r = paired(sc, qn.better, qn.worse, h, dec.metric, ev.n_boot, ev.seed, ev.level)
            r["question"] = name
            r["decision_horizon"] = h in dec.horizons_h
            comps.append(r)
            if r["decision_horizon"]:
                rows.append(r)
        answers[name] = answer(rows, dec.min_win_share)
        kind_net = qn.better.removeprefix("gr4h_").rsplit("_", 1)[0]
        if name.startswith("structure") and qn.better.startswith("gr4h_"):
            ok, med = gr4h_validity(sc, kind_net, dec.horizons_h, dec.gr4h_min_sim_peak)
            if not ok:
                shown = ", ".join(f"{v:.2f} at +{h:g} h" for h, v in med.items())
                answers[name] = (
                    f"{NOT_ANSWERABLE} (the GR4H simulation reaches a median of {shown} of "
                    f"the peaks; at least {dec.gr4h_min_sim_peak:g} is needed)"
                )
    # Secondary comparisons (not part of the decision)
    extra_pairs = []
    if "persistence" in arms:
        extra_pairs += [
            (a, "persistence")
            for a in sorted(arms)
            if a != "persistence" and (a.endswith("_oracle") or a.endswith("_corrected"))
        ]
    for net in {a.rsplit("_", 1)[0] for a in arms if not a.startswith("gr4h_")}:
        if {f"{net}_oracle", f"{net}_past"} <= arms:
            extra_pairs.append((f"{net}_oracle", f"{net}_past"))
    if {"xema_past", "aca9_past"} <= arms:
        extra_pairs.append(("xema_past", "aca9_past"))
    for net in cfg.gr4h.networks:
        if {f"gr4h_{net}_corrected", f"gr4h_{net}_sim"} <= arms:
            extra_pairs.append((f"gr4h_{net}_corrected", f"gr4h_{net}_sim"))
    for better, worse in extra_pairs:
        for h in sorted(sc["h"].unique()):
            r = paired(sc, better, worse, h, dec.metric, ev.n_boot, ev.seed, ev.level)
            r["question"] = "secondary"
            r["decision_horizon"] = False
            comps.append(r)
    cmp = pd.DataFrame(comps)
    cmp.to_csv(out / "comparisons.csv", index=False)
    info = json.loads((out / "run.json").read_text(encoding="utf-8"))
    ep = pd.read_csv(out / "episodes.csv")
    text = summary_text(cfg, summ, cmp, answers, ep, info)
    (out / "summary.md").write_text(text, encoding="utf-8")
    (out / "answers.json").write_text(json.dumps(answers, indent=2), encoding="utf-8")
    return {"answers": answers, "summary": summ, "comparisons": cmp, "text": text}


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #
def _f(x, nd=2) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


INTERPRETATION = {
    ("YES", "YES"): "Both limit the peaks: a hybrid (GR4H + LightGBM on its error) fed with "
    "the denser network is the next step.",
    ("YES", "NO"): "The rain observation limits the peaks more than the model: densify the "
    "rain (the XEMA variant since 2009, radar) before changing the model.",
    ("NO", "YES"): "The model structure limits the peaks more than the rain gauges: the "
    "hybrid model (GR4H + LightGBM on its error) is the next step.",
    ("NO", "NO"): "Neither the denser network nor GR4H reaches the peaks clearly better: the "
    "limit is elsewhere (few large floods to learn from, the rain forecast itself, or the "
    "question: a calibrated probability of exceeding the warning threshold).",
    ("YES", "UNKNOWN"): "The denser network helps. The lumped GR4H does not reproduce the "
    "floods, so whether a model with physics would help stays open.",
    ("NO", "UNKNOWN"): "The denser network does not help clearly. The lumped GR4H does not "
    "reproduce the floods, so whether a model with physics would help stays open (a "
    "semi-distributed model, or another conceptual model, would be needed to answer it).",
}


def summary_text(cfg, summ, cmp, answers, ep, info) -> str:
    lines = ["# Diagnostic: rain gauges or model?", ""]
    p0, p1 = info.get("period", ["?", "?"])
    lines += [
        f"Period {p0[:10]} – {p1[:10]}"
        f" (hold-out from {str(info.get('holdout_start', '?'))[:10]}, never read). "
        f"{len(ep)} floods above {ep['threshold_m3s'].iloc[0]:.0f} m³/s, peaks "
        f"{ep['peak_m3s'].min():.0f}–{ep['peak_m3s'].max():.0f} m³/s, in "
        f"{ep['group'].nunique()} groups of years.",
        "",
    ]
    nets = info.get("networks", {})
    for n, g in nets.items():
        lines.append(f"- **{n}**: {len(g)} gauges")
    lines += ["", "## Answers (pre-registered rule)", ""]
    for name, qn in cfg.decision.questions.items():
        lines.append(f"- **{name}** ({qn.better} better than {qn.worse}?): **{answers[name]}**")
    lines.append(
        f"\nDecision metric: {cfg.decision.metric} (peak within ±"
        f"{cfg.decision.peak_tolerance_h:g} h of the observed one)."
    )
    key = verdict(answers)
    if all(a not in ("not run", "no data") for a in answers.values()):
        lines += ["", INTERPRETATION[key]]
        nets = [
            k.removeprefix("structure_")
            for k, v in answers.items()
            if k.startswith("structure_") and v == "YES"
        ]
        others = [
            k.removeprefix("structure_")
            for k in answers
            if k.startswith("structure_") and k.removeprefix("structure_") not in nets
        ]
        if key[1] == "YES" and others:
            lines.append(
                f"GR4H beats the oracle only with the rain of {', '.join(nets)} "
                f"(not with {', '.join(others)})."
            )
    lines += [
        "",
        "## Paired comparisons (decision metric; d > 0: first arm better)",
        "",
        "| question | arms | h | floods | mean d [95 % CI] | wins | Wilcoxon p |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in cmp.iterrows():
        mark = " ◆" if r.get("decision_horizon") else ""
        lines.append(
            f"| {r['question']}{mark} | {r['better']} vs {r['worse']} | {r['h']:g} | "
            f"{r['floods']} | {_f(r.get('mean_diff'), 3)} [{_f(r.get('ci_low'), 3)}, "
            f"{_f(r.get('ci_high'), 3)}] | {_f(100 * r.get('win_share', np.nan), 0)} % | "
            f"{_f(r.get('wilcoxon_p'), 3)} |"
        )
    lines += [
        "",
        "◆ decision horizon",
        "",
        "## By arm",
        "",
        "| arm | h | floods | mean abs log peak on time | median peak on time | "
        "on time within ±25 % | median peak anywhere | median timing (h) | median NSE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in summ.sort_values(["h", "arm"]).iterrows():
        lines.append(
            f"| {r['arm']} | {r['h']:g} | {r['floods']} | "
            f"{_f(r['mean_abs_log_peak_on_time'], 3)} | {_f(r['median_peak_on_time'])} | "
            f"{_f(100 * r['share_on_time_within_25pct'], 0)} % | "
            f"{_f(r['median_peak_ratio'])} | {_f(r['median_peak_timing_h'], 1)} | "
            f"{_f(r['median_nse'])} |"
        )
    g4 = {k: v for k, v in info.get("gr4h", {}).items() if isinstance(v, dict)}
    if g4:
        lines += [
            "",
            "## GR4H calibration (training years of each group)",
            "",
            "| network/group | X1 mm | X2 mm/h | X3 mm | X4 h | score |",
            "|---|---|---|---|---|---|",
        ]
        bounds = cfg.gr4h.bounds
        at_bound = []
        for k, v in g4.items():
            hit = [
                p
                for p in ("x1", "x2", "x3", "x4")
                if min(abs(v[p] - bounds[p][0]), abs(v[p] - bounds[p][1]))
                < 0.01 * (bounds[p][1] - bounds[p][0])
            ]
            mark = " ⚠ " + ", ".join(hit) if hit else ""
            at_bound += [f"{k}: {p}" for p in hit]
            lines.append(
                f"| {k} | {v['x1']:.0f} | {v['x2']:.3f} | {v['x3']:.0f} | {v['x4']:.1f} | "
                f"{v['objective']} {v['score_train']:.3f}{mark} |"
            )
        if at_bound:
            lines += [
                "",
                f"⚠ {len(at_bound)} parameters at a bound of the search: the model is pushed "
                "against its limits, a sign that it does not fit this basin well.",
            ]
    lines.append("")
    return "\n".join(lines)
