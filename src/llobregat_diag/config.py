"""Settings of the diagnostic (configs/diagnostic.yaml), validated with Pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

MODES = ("past", "oracle")
PERSISTENCE = "persistence"
GR4H_OUTPUTS = ("sim", "corrected")


class SourceConfig(BaseModel):
    """Where the reference project (llobregat-flood-forecasting) and its data are."""

    project_dir: str = "../llobregat-flood-forecasting"
    station_config: str = "configs/stations/sant_joan_despi.yaml"
    variant: str = "long"
    processed: str = "data/processed"
    xema_root: str = "data/raw/xema"


class Network(BaseModel):
    label: str
    kind: Literal["aca_long", "xema", "union"]  # aca_long: the gauges of the reference dataset
    min_coverage: float = Field(0.85, gt=0, le=1)
    of: list[str] = Field(default_factory=list)  # for kind = union


class GR4HConfig(BaseModel):
    networks: list[str] = Field(default_factory=lambda: ["aca9", "xema"])
    area_km2: float = Field(3900, gt=0)
    add_reservoir_outflow: bool = True
    latitude: float = 41.9
    monthly_temperature_c: list[float] = Field(
        default_factory=lambda: [5.0, 6.5, 9.5, 12, 16, 20.5, 23.5, 23, 19, 14.5, 9, 5.5]
    )
    objective: Literal["nse", "kge", "nse_sqrt"] = "kge"
    warmup_days: int = Field(365, ge=0)
    bounds: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "x1": (10, 3000),
            "x2": (-3, 3),
            "x3": (5, 1500),
            "x4": (1, 96),
        }
    )
    maxiter: int = Field(40, ge=1)
    popsize: int = Field(12, ge=4)
    seed: int = 0
    tau_grid_h: list[float] = Field(default_factory=lambda: [1, 2, 3, 6, 12, 24, 48, 96])

    @field_validator("monthly_temperature_c")
    @classmethod
    def _twelve(cls, v: list[float]) -> list[float]:
        if len(v) != 12:
            raise ValueError("monthly_temperature_c needs 12 values")
        return v

    @field_validator("bounds")
    @classmethod
    def _bounds(cls, v: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        if set(v) != {"x1", "x2", "x3", "x4"}:
            raise ValueError("bounds needs x1, x2, x3 and x4")
        for k, (lo, hi) in v.items():
            if lo >= hi:
                raise ValueError(f"bounds.{k}: lower >= upper")
        if v["x1"][0] <= 0 or v["x3"][0] <= 0 or v["x4"][0] < 0.5:
            raise ValueError("x1 and x3 must be positive and x4 at least 0.5 h")
        return v


class EpisodeConfig(BaseModel):
    n: int = Field(20, ge=2)
    threshold_m3s: float | None = None
    min_separation_h: float = Field(24, ge=0)
    window_before_h: float = Field(48, gt=0)
    window_after_h: float = Field(48, gt=0)
    min_complete: float = Field(0.9, gt=0, le=1)
    n_groups: int = Field(5, ge=2)
    gap_days: int = Field(7, ge=0)
    inner_val_years: int = Field(2, ge=1)


class Question(BaseModel):
    better: str
    worse: str


class DecisionConfig(BaseModel):
    horizons_h: list[float] = Field(default_factory=lambda: [6, 12])
    metric: Literal["abs_log_peak_on_time", "abs_log_peak_ratio"] = "abs_log_peak_on_time"
    peak_tolerance_h: float = Field(2, ge=0)
    min_win_share: float = Field(0.6, gt=0.5, le=1)
    # A structure question is answered only if the pure GR4H simulation reaches, as a
    # median, at least this share of the observed peaks (on time)
    gr4h_min_sim_peak: float = Field(0.5, gt=0, le=1)
    questions: dict[str, Question] = Field(default_factory=dict)


class EvaluationConfig(BaseModel):
    n_boot: int = Field(2000, ge=10)
    seed: int = 0
    level: float = Field(0.95, gt=0, lt=1)
    figure_horizon_h: float = 6


class DiagConfig(BaseModel):
    source: SourceConfig = Field(default_factory=SourceConfig)
    outputs: str = "outputs"
    start: str = "2009-10-01"
    networks: dict[str, Network]
    subbasin_areas_km2: dict[str, float]
    horizons_h: list[float] = Field(default_factory=lambda: [3, 6, 12, 24])
    lgbm_arms: list[str] = Field(default_factory=list)
    future_windows_h: list[float] = Field(default_factory=lambda: [1, 3, 6, 12, 24])
    max_rounds: int = Field(3000, ge=10)
    keep_future_rain: bool = True
    persistence: bool = True  # reference arm: the flow at t as the forecast
    gr4h: GR4HConfig = Field(default_factory=GR4HConfig)
    episodes: EpisodeConfig = Field(default_factory=EpisodeConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    root: Path = Field(default=Path("."), exclude=True)

    @model_validator(mode="after")
    def _check(self) -> DiagConfig:
        for arm in self.lgbm_arms:
            net, _, mode = arm.rpartition("_")
            if net not in self.networks or mode not in MODES:
                raise ValueError(f"LightGBM arm {arm!r}: expected <network>_<past|oracle>")
        for net in self.gr4h.networks:
            if net not in self.networks:
                raise ValueError(f"gr4h.networks: unknown network {net!r}")
        for name, n in self.networks.items():
            if n.kind == "union":
                bad = [x for x in n.of if x not in self.networks or x == name]
                if not n.of or bad:
                    raise ValueError(f"Network {name}: 'of' must list other networks")
        if max(self.future_windows_h) < max(self.horizons_h):
            raise ValueError("The longest future window must cover the longest horizon")
        known = set(self.arm_names)
        for q, spec in self.decision.questions.items():
            for a in (spec.better, spec.worse):
                if a not in known:
                    raise ValueError(f"decision.questions.{q}: unknown arm {a!r}")
        for h in self.decision.horizons_h:
            if h not in self.horizons_h:
                raise ValueError(f"decision horizon {h} is not in horizons_h")
        return self

    # ------------------------------------------------------------------ #
    @property
    def gr4h_arms(self) -> list[str]:
        return [f"gr4h_{n}_{o}" for n in self.gr4h.networks for o in GR4H_OUTPUTS]

    @property
    def arm_names(self) -> list[str]:
        ref = [PERSISTENCE] if self.persistence else []
        return ref + list(self.lgbm_arms) + self.gr4h_arms

    @property
    def max_horizon_h(self) -> float:
        return max(max(self.horizons_h), max(self.future_windows_h))

    def path(self, *parts: str) -> Path:
        return (self.root / Path(*parts)).resolve()

    @property
    def out_path(self) -> Path:
        return self.path(self.outputs)

    @property
    def data_path(self) -> Path:
        return self.out_path / "data"

    @property
    def project_path(self) -> Path:
        return self.path(self.source.project_dir)


def split_arm(arm: str) -> tuple[str, str, str]:
    """'aca9_oracle' -> ('lgbm', 'aca9', 'oracle'); 'gr4h_xema_sim' -> ('gr4h', 'xema', 'sim');
    'persistence' -> ('persistence', '', '')."""
    if arm == PERSISTENCE:
        return PERSISTENCE, "", ""
    if arm.startswith("gr4h_"):
        net, _, out = arm[len("gr4h_") :].rpartition("_")
        return "gr4h", net, out
    net, _, mode = arm.rpartition("_")
    return "lgbm", net, mode


def load_config(path: str | Path) -> DiagConfig:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = DiagConfig.model_validate(data)
    # Relative paths are relative to the repository root (the parent of configs/)
    cfg.root = path.resolve().parent.parent if path.parent.name == "configs" else path.parent
    return cfg
