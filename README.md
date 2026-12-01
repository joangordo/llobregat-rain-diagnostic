# What limits flood-peak forecasts on the Llobregat: the rain gauges or the model?

[Català](README.ca.md)

A small diagnostic experiment for the streamflow forecasts of the Llobregat River at Sant
Joan Despí. In [llobregat-nwp-forecasting](https://github.com/joangordo/llobregat-nwp-forecasting),
even the **oracle** (the model given the *observed* future rain, a perfect rainfall forecast)
reached only half of the largest flood peaks or less. Two explanations are possible, and they
call for different next steps:

1. **Observation:** 9 ACA rain gauges for 4,900 km² miss the storm. A denser network would help.
2. **Model structure:** gradient-boosted trees cannot extrapolate above what they saw while
   training, whatever the rain. A model with physics would help.

This repository answers that question on the **15–20 largest floods** of 2009–2024, with three
comparisons:

- **Oracle with XEMA vs oracle with the 9 ACA gauges.** Same model, same rows, only the rain
  network changes.
- **GR4H with observed rain vs the LightGBM oracle.** A conceptual rainfall-runoff model with
  the same rain against the trees.
- **Without future rain** (control): each network, with the rain known at the issue time only.

## Design

**Data and period.** The non-rain features (own flow, upstream gauges, reservoirs, calendar),
the LightGBM parameters and the fitting procedure (LightGBM + Ridge, source selection) are
those of the published model of
[llobregat-flood-forecasting](https://github.com/joangordo/llobregat-flood-forecasting)
(`long` variant), read with its own code. The period starts on 1 October 2009, because the XEMA
history in the open data portal starts in 2009. It ends before the reference hold-out
(October 2024), which is **never read**: the build checks it and refuses any row on or after
its first day.

**Rain networks.** `aca9` is the 9 ACA gauges of the published model. `xema` is every XEMA
station of the basin with at least 85 % of data in the period (the reference rule). To compare
the 9 gauges with a much denser network on equal terms, the rain features are per sub-basin
and for the basin, never per gauge.

**Arms.**

| arm | model | rain |
|---|---|---|
| `aca9_past`, `xema_past` | LightGBM + Ridge (reference procedure) | observed up to the issue time *t* |
| `aca9_oracle`, `xema_oracle` | same | + observed rain in (*t*, *t* + *w*], *w* ≤ *h* |
| `gr4h_<net>_sim` | GR4H, lumped, hourly | observed basin rain up to the target time |
| `gr4h_<net>_corrected` | GR4H × (obs/sim at *t*)^exp(−*h*/τ) | same, plus the flow observed at *t* |

GR4H is the hourly GR4J (airGR's `RunModel_GR4H`), written in NumPy/Numba. It simulates the
basin downstream of la Baells and Llosa del Cavall–Sant Ponç (about 3,900 km²) and adds their
observed releases. PET comes from Oudin's formula with a monthly temperature climatology. It
is calibrated by differential evolution on the training years of each fold (NSE). The
`corrected` output applies the observed/simulated ratio at the issue time and lets it fade
with the lead time; τ is chosen per horizon on the training years.

**Floods and folds.** Floods are runs of flow above the warning threshold (the q99 of the
period), merged unless the flow stays 24 h below it. The 20 with the highest peak are kept,
each scored on a window of ±48 h around its peak, *by target time*. The hydrological years with
floods are split into 5 consecutive groups; the floods of a group are predicted by models
trained on every other year, with a 7-day gap. Every arm is scored on exactly the same rows.

**Metric.** Per flood: |log(predicted peak / observed peak)|. Also the peak ratio, the timing
of the peak, NSE and RMSE in the window.

### Decision rule (pre-registered, before any result on real data)

Paired by flood, at the decision horizons +6 h and +12 h, a candidate arm is **better** if the
95 % bootstrap interval (over floods) of the mean improvement excludes zero, **and** it wins at
least 60 % of the floods, **and** it is not worse on average at the other decision horizon.

| question | candidate | against |
|---|---|---|
| observation | `xema_oracle` | `aca9_oracle` |
| structure (9 ACA) | `gr4h_aca9_corrected` | `aca9_oracle` |
| structure (XEMA) | `gr4h_xema_corrected` | `xema_oracle` |

The model is a limit if either structure question is answered yes.

| observation | structure | next step |
|---|---|---|
| yes | no | densify the rain (a variant since 2009 with XEMA, radar) before changing the model |
| no | yes | hybrid model: GR4H + LightGBM on its error |
| yes | yes | hybrid model fed with the denser network |
| no | no | the limit is elsewhere: few large floods, the rain forecast itself, or the question (a calibrated probability of exceeding the threshold) |

## Quick start

```bash
uv sync
uv run pytest
uv run llobregat-diag demo     # the whole diagnostic on a synthetic basin (~3 min)
```

With the reference project next to this one, with its `long` dataset and feature analysis built
and the XEMA history downloaded (`uv run llobregat xema data`, also needed for its `full`
variant):

```bash
uv run llobregat-diag build      # data 2009-2024 for both networks (checks the hold-out)
uv run llobregat-diag episodes   # check the floods and groups before the long run
uv run llobregat-diag run        # resumable; --arms / --horizons to run a part
uv run llobregat-diag evaluate   # outputs/summary.md
uv run llobregat-diag figures
```

Or `scripts/run_all.sh` (`scripts\run_all.bat` on Windows). The run fits 80 LightGBM models
(4 arms × 4 horizons × 5 groups) and calibrates GR4H 10 times. Expect a few hours on a laptop;
each piece is saved as it finishes, so it can be stopped and resumed.

## Outputs (`outputs/`)

| file | content |
|---|---|
| `episodes.csv` | floods: peak, rise time, hydrological year, group |
| `predictions.parquet` | every arm, horizon and flood row: issue time, target time, observed, forecast |
| `scores_by_flood.csv` | peak ratio, timing, NSE and RMSE per arm, horizon and flood |
| `comparisons.csv`, `answers.json` | paired comparisons and the answers to the questions |
| `summary.md` | all of it in one page, with the GR4H parameters per group |
| `figures/` | peak ratio per arm, and the hydrograph of each flood at +6 h |

## Limitations (known before the results)

- **15–20 floods are few.** The rule needs a clear, consistent effect; a small one will read
  "no".
- **Leave-groups-out, not operational.** Models also train on years after the flood. That is
  fine to compare arms (they all see the same years) but these are not operational scores.
- **GR4H is lumped.** One store for 3,900 km² with a single unit hydrograph, and an approximate
  area and PET. If it fails, a semi-distributed model could still succeed; if it succeeds, the
  structure question is answered.
- **The XEMA network is not available in real time through the ACA.** This experiment measures
  what density is worth, not whether it can be operated (the Meteocat API can give it).
- **Point forecasts only.**

## Data and credits

Code: MIT. Flows, reservoirs and ACA rain gauges: [Agència Catalana de l'Aigua](https://aca.gencat.cat).
XEMA: [Servei Meteorològic de Catalunya](https://www.meteo.cat), open data portal of the
Generalitat de Catalunya. Read through the reference project; not redistributed here. GR4H:
Perrin, Michel & Andréassian (2003), *J. Hydrol.* 279; Mathevet (2005), PhD thesis; airGR
(Coron et al., 2017). PET: Oudin et al. (2005), *J. Hydrol.* 303.

Not an official warning system. For official information, see the ACA and Protecció Civil de
Catalunya.
