"""Figures: the peak on time of every flood per arm, and the hydrograph of each flood."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Fixed categorical order (validated palette of the Llobregat projects); colour follows the arm
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
OBS = "#2b2b2b"
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e6"
KEY_ARMS = ["aca9_oracle", "xema_oracle", "gr4h_aca9_corrected", "gr4h_xema_corrected"]
ORDER = [
    "persistence",
    "aca9_past",
    "xema_past",
    "aca9_oracle",
    "xema_oracle",
    "gr4h_aca9_sim",
    "gr4h_xema_sim",
    "gr4h_aca9_corrected",
    "gr4h_xema_corrected",
]
LABELS = {
    "persistence": "Persistence (flow at t)",
    "aca9_past": "LightGBM, 9 ACA, rain up to t",
    "xema_past": "LightGBM, XEMA, rain up to t",
    "aca9_oracle": "LightGBM oracle, 9 ACA",
    "xema_oracle": "LightGBM oracle, XEMA",
    "gr4h_aca9_sim": "GR4H simulation, 9 ACA",
    "gr4h_xema_sim": "GR4H simulation, XEMA",
    "gr4h_aca9_corrected": "GR4H corrected at t, 9 ACA",
    "gr4h_xema_corrected": "GR4H corrected at t, XEMA",
}


def _colour(arm: str) -> str:
    return PALETTE[KEY_ARMS.index(arm)] if arm in KEY_ARMS else MUTED


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _label(arm: str) -> str:
    return LABELS.get(arm, arm)


def peak_on_time(
    scores: pd.DataFrame, horizons: list[float], out: Path, tolerance_h: float = 2
) -> Path:
    arms = [a for a in ORDER if a in set(scores["arm"])] + sorted(set(scores["arm"]) - set(ORDER))
    fig, axes = plt.subplots(
        1, len(horizons), figsize=(5.2 * len(horizons), 0.45 * len(arms) + 1.6), sharey=True
    )
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, h in zip(axes, horizons, strict=True):
        _style(ax)
        ax.axvline(1, color=INK, linewidth=1)
        ax.axvspan(0.75, 1.25, color="#f2f2f2", zorder=0)
        for i, arm in enumerate(arms):
            r = scores[(scores["arm"] == arm) & (scores["h"] == h)]["peak_on_time"].dropna()
            if r.empty:
                continue
            y = i + rng.uniform(-0.15, 0.15, len(r))
            c = _colour(arm)
            ax.scatter(r, y, s=22, color=c, alpha=0.75, edgecolor="white", linewidth=0.6)
            ax.plot([r.median()] * 2, [i - 0.32, i + 0.32], color=INK, linewidth=2)
        ax.set_xscale("log")
        ax.set_xlim(0.15, 4)
        ax.set_xticks([0.25, 0.5, 1, 2])
        ax.set_xticklabels(["0.25", "0.5", "1", "2"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"+{h:g} h", fontsize=11, color=INK, loc="left")
        ax.set_xlabel(
            f"forecast within ±{tolerance_h:g} h of the peak / observed peak",
            fontsize=9,
            color=MUTED,
        )
    axes[0].set_yticks(range(len(arms)))
    axes[0].set_yticklabels([_label(a) for a in arms], fontsize=9, color=INK)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Peak of each flood, on time: dots = floods, bar = median, band = ±25 %",
        fontsize=11,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    f = out / "peak_on_time.png"
    fig.savefig(f, dpi=150)
    plt.close(fig)
    return f


def episode(pred: pd.DataFrame, ep: pd.Series, h: float, threshold: float, out: Path) -> Path:
    sub = pred[(pred["episode"] == ep["episode"]) & (pred["h"] == h)]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    _style(ax)
    obs = sub[sub["arm"] == sub["arm"].iloc[0]].sort_values("target_time")
    ax.plot(obs["target_time"], obs["obs"], color=OBS, linewidth=2.4, label="Observed")
    per = sub[sub["arm"] == "persistence"].sort_values("target_time")
    if not per.empty:
        ax.plot(
            per["target_time"],
            per["pred"],
            color=MUTED,
            linewidth=1.4,
            linestyle=(0, (3, 2)),
            label=_label("persistence"),
        )
    ends = []
    for arm in KEY_ARMS:
        a = sub[sub["arm"] == arm].sort_values("target_time")
        if a.empty:
            continue
        ax.plot(a["target_time"], a["pred"], color=_colour(arm), linewidth=2, label=_label(arm))
        ends.append(arm)
    ax.axhline(threshold, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(
        obs["target_time"].iloc[0],
        threshold,
        " warning threshold",
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    ax.set_ylabel("flow at Sant Joan Despí (m³/s)", fontsize=9, color=MUTED)
    ax.set_title(
        f"Flood of {ep['episode']} (peak {ep['peak_m3s']:.0f} m³/s): forecasts issued {h:g} h "
        "before each time",
        fontsize=10,
        color=INK,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    f = out / f"flood_{ep['episode']}_h{h:g}.png"
    fig.savefig(f, dpi=150)
    plt.close(fig)
    return f


def run(
    out_dir: Path,
    fig_dir: Path,
    decision_h: list[float],
    episode_h: float,
    tolerance_h: float = 2,
) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    sc = pd.read_csv(out_dir / "scores_by_flood.csv")
    pred = pd.read_parquet(out_dir / "predictions.parquet")
    ep = pd.read_csv(out_dir / "episodes.csv", parse_dates=["peak_time"])
    hs = [h for h in decision_h if h in set(sc["h"])] or sorted(sc["h"].unique())[:2]
    files = [peak_on_time(sc, hs, fig_dir, tolerance_h)]
    thr = float(ep["threshold_m3s"].iloc[0])
    if episode_h in set(pred["h"]):
        for _, e in ep.iterrows():
            if (pred["episode"] == e["episode"]).any():
                files.append(episode(pred, e, episode_h, thr, fig_dir))
    return files
