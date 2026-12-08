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

## Results (v2, 1 December 2026)

![Peak on time of each flood per arm at +6 h and +12 h](docs/figures/peak_on_time_v2.png)

20 floods of 2009–2024 (peaks 292–1,467 m³/s). 9 ACA gauges against 24 XEMA stations (8 more
left out for less than 85 % of data since 2009).

| median peak on time | persistence | LightGBM, 9 ACA | LightGBM, XEMA | oracle, 9 ACA | oracle, XEMA | GR4H sim, 9 ACA | GR4H sim, XEMA |
|---|---|---|---|---|---|---|---|
| +6 h | 0.54 | 0.44 | 0.59 | 0.68 | 0.70 | 0.25 | 0.29 |
| +12 h | 0.08 | 0.19 | 0.22 | 0.46 | 0.56 | 0.25 | 0.29 |

**Observation: yes, the XEMA network helps, mainly at +12 h.** With the same perfect rain, the
oracle with XEMA gets closer to the peak in 19 of the 20 floods at +12 h (mean improvement of
|log| 0.124, 95 % interval [0.052, 0.195], Wilcoxon p = 0.001). At +6 h the two networks tie
(0.020 [−0.111, 0.156]). Without future rain, XEMA is also better at both horizons. The gain
is modest but very consistent; density and coverage cannot be told apart (XEMA also covers
the middle Llobregat, which has no ACA gauge in the published model).

**Structure: not answerable with a lumped GR4H.** The pure simulation reaches a median of a
quarter of the peaks on time, about 20 h late. With KGE, X3 sits at its lower bound (5 mm) in
all 10 fits and X4 stretches to 28–41 h: one store and one unit hydrograph cannot represent
at once the fast rises of the Anoia and the lower Llobregat, the slow response of the upper
basin and the reservoirs. Not a bug: the limit of a lumped model in this basin.

**What it means**

1. **Rain density is a limit, but a small one.** Even with perfect rain and XEMA, LightGBM
   reaches 70 % of the peak on time at +6 h and 56 % at +12 h. Most of the gap is still
   unexplained.
2. **Future rain matters for the peak on time.** The oracle beats the same model without
   future rain in 75–90 % of the floods: the quality of the rain forecast is still the key.
3. **Whether the model structure is the limit stays open.**

**Next steps**

- A variant since 2009 with the XEMA stations in
  [llobregat-flood-forecasting](https://github.com/joangordo/llobregat-flood-forecasting)
  (in real time, XEMA comes from the Meteocat API).
- Answer the structure question with models without the ceiling of trees: the oracle rain
  (XEMA) given to the TCN and LSTM of `llobregat-model-benchmark`, scored with the same peak on
  time. If they do not pass ~60 % either, the limit is not the LightGBM structure. A
  semi-distributed GR4H (one per sub-basin, upstream gauges as inputs) is the more physical,
  more costly alternative.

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
| `persistence` | the flow at *t* (reference) | none |
| `aca9_past`, `xema_past` | LightGBM + Ridge (reference procedure) | observed up to the issue time *t* |
| `aca9_oracle`, `xema_oracle` | same | + observed rain in (*t*, *t* + *w*], *w* ≤ *h* |
| `gr4h_<net>_sim` | GR4H, lumped, hourly | observed basin rain up to the target time |
| `gr4h_<net>_corrected` | GR4H × (obs/sim at *t*)^exp(−*h*/τ) | same, plus the flow observed at *t* |

GR4H is the hourly GR4J (airGR's `RunModel_GR4H`), written in NumPy/Numba. It simulates the
basin downstream of la Baells and Llosa del Cavall–Sant Ponç (about 3,900 km²) and adds their
observed releases. PET comes from Oudin's formula with a monthly temperature climatology. It
is calibrated by differential evolution on the training years of each fold, with KGE as the
objective (NSE lets the calibration trade the peaks for the low flows). The
`corrected` output applies the observed/simulated ratio at the issue time and lets it fade
with the lead time; τ is chosen per horizon on the training years.

**Floods and folds.** Floods are runs of flow above the warning threshold (the q99 of the
period), merged unless the flow stays 24 h below it. The 20 with the highest peak are kept,
each scored on a window of ±48 h around its peak, *by target time*. The hydrological years with
floods are split into 5 consecutive groups; the floods of a group are predicted by models
trained on every other year, with a 7-day gap. Every arm is scored on exactly the same rows.

**Metric.** Per flood, the **peak on time**: the highest forecast for the target times within
±2 h of the observed peak (each issued *h* hours before), divided by the observed peak; the
decision metric is its |log|. A forecast that copies the observed peak *h* hours late scores
badly, as it should. Also reported: the peak anywhere in the window, the timing of the peak,
NSE and RMSE. Persistence is the reference: an arm that does not beat it on a metric says
nothing on that metric.

### Decision rule (pre-registered for v2, before running it)

Paired by flood, with the peak on time, at the decision horizons +6 h and +12 h, a candidate arm is **better** if the
95 % bootstrap interval (over floods) of the mean improvement excludes zero, **and** it wins at
least 60 % of the floods, **and** it is not worse on average at the other decision horizon.

| question | candidate | against |
|---|---|---|
| observation | `xema_oracle` | `aca9_oracle` |
| structure (9 ACA) | `gr4h_aca9_corrected` | `aca9_oracle` |
| structure (XEMA) | `gr4h_xema_corrected` | `xema_oracle` |

The structure questions are only answered if the pure GR4H simulation is credible: its median
peak on time must reach 0.5 at both decision horizons. Otherwise the answer is *not
answerable*: a GR4H that does not reproduce the floods by itself cannot tell whether a model
with physics would help. The model is a limit if either structure question is answered yes.

| observation | structure | next step |
|---|---|---|
| yes | no | densify the rain (a variant since 2009 with XEMA, radar) before changing the model |
| no | yes | hybrid model: GR4H + LightGBM on its error |
| yes | yes | hybrid model fed with the denser network |
| no | no | the limit is elsewhere: few large floods, the rain forecast itself, or the question (a calibrated probability of exceeding the threshold) |
| either | not answerable | the lumped GR4H cannot answer: a semi-distributed or another conceptual model is needed |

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
each piece is saved as it finishes, so it can be stopped and resumed. Each kind of model
(persistence, LightGBM, GR4H) has its own fingerprint: changing the GR4H settings recomputes
only GR4H.

### Hold-out of the hybrid model

The diagnostic never reads the hold-out. The hybrid model (llobregat-hybrid-forecasting) runs
GR4H on the XEMA rain and needs that rain in its hold-out too, so one command writes it to a
separate file that the diagnostic does not read:

```bash
# in the reference project: readings up to the end of the hold-out (the years already on disk
# are not refreshed unless --overwrite)
uv run llobregat xema data --stations-file data/raw/xema/stations_candidates.csv --start 2024-01-01 --overwrite
# here
uv run llobregat-diag export-holdout --networks xema
```

It writes `outputs/data/rain_xema_subbasins_with_holdout.parquet` with the gauges of the last
`build`, checks that the part before the hold-out is the series the cross-validation used, and
stops if a sub-basin has less than 85 % of the hold-out.

## Outputs (`outputs/`)

| file | content |
|---|---|
| `episodes.csv` | floods: peak, rise time, hydrological year, group |
| `predictions.parquet` | every arm, horizon and flood row: issue time, target time, observed, forecast |
| `scores_by_flood.csv` | peak on time, peak anywhere, timing, NSE and RMSE per arm, horizon and flood |
| `comparisons.csv`, `answers.json` | paired comparisons and the answers to the questions |
| `summary.md` | all of it in one page, with the GR4H parameters per group |
| `figures/` | peak on time per arm, and the hydrograph of each flood at +6 h |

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

## Lessons from the first run (v1, discarded)

A first run on the real data was discarded because of two design errors, fixed in v2:

- **The metric ignored timing.** v1 compared the highest forecast anywhere in a ±48 h window
  with the observed peak. A forecast that copies the observed flow reaches the right peak *h*
  hours late and scored perfectly: GR4H with the error correction "won" that way (median peak
  delay ≈ *h*, NSE 0.1–0.2). Hence the peak on time and the persistence reference.
- **GR4H calibrated with NSE did not reproduce the floods.** The pure simulation reached about
  a quarter of the peaks, with calibration NSE 0.5–0.66 and the exchange parameter X2 at its
  lower bound (−3 mm/h) in almost every fold: a lumped model that does not fit this regulated
  basin. Hence KGE, the flag for parameters at a bound, and the validity check before the
  structure questions are answered.

v1 already hinted that XEMA helped at +12 h and not at +6 h; v2 confirmed it with the
right metric (see Results).

## Data and credits

Code: MIT. Flows, reservoirs and ACA rain gauges: [Agència Catalana de l'Aigua](https://aca.gencat.cat).
XEMA: [Servei Meteorològic de Catalunya](https://www.meteo.cat), open data portal of the
Generalitat de Catalunya. Read through the reference project; not redistributed here. GR4H:
Perrin, Michel & Andréassian (2003), *J. Hydrol.* 279; Mathevet (2005), PhD thesis; airGR
(Coron et al., 2017). PET: Oudin et al. (2005), *J. Hydrol.* 303.

Not an official warning system. For official information, see the ACA and Protecció Civil de
Catalunya.
