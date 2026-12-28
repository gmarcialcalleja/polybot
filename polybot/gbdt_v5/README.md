# Phase 7 minutes and roles

Run from the repository root with the GBDT requirements installed and the frozen
Phase 5 and Phase 6 caches in place. Both commands use the existing local data.
Training stops at the August 1, 2025 boundary. Evaluation loads the saved models
before opening the frozen prices and outcomes.

```powershell
.venv/Scripts/python.exe -m polybot.gbdt_v5.model
.venv/Scripts/python.exe -m polybot.gbdt_v5.evaluate
.venv/Scripts/python.exe -m unittest discover -s tests
```

The research artifacts live in `.cache/gbdt_v5/`. The trainer reads the training
slice of the Phase 6 inputs, the NBA player statistics CSV, the reconciled
historical tables and the verified injury overlay. Evaluation checks the sample
sizes, baseline scores and estimated paper results against Phase 6. The saved
`evaluation.json` includes the selected parameters, coverage, trial losses and
whole-day intervals. The model can be loaded with `Scorer()` from
`polybot.gbdt_v5.model`. Pass the pregame matrix in `minutes.NAMES` order to
`predict` for conditional score distributions and participation probabilities.

## Feature timing

- A completed box score must be available strictly before T−60. Position uses
  the latest prior starting position, grouped into G, F or C. A player without
  a prior start has unknown position. Team games since the last appearance
  include tonight. The missed streak excludes tonight. A gap of at least three
  missed games flags the next two appearances. This is an absence proxy and
  can include rest or coach decisions. Streaks reset at team or season changes.
- The latest complete team report must have a publication time at or before its
  observation time, with both strictly before T−60. Missing reports and explicit
  non-submissions leave the absence buckets missing. The player's own status
  is unknown when omitted. Only an explicit Available maps to active.
- OUT teammates are deduplicated and the subject is excluded. The same-position
  bucket overlaps the two minutes buckets. High minutes means at least 28
  minutes averaged over the last ten appearances. The bench bucket covers
  lower averages. For each bucket, the model receives the count and sums of
  each player's average minutes, points and shot usage (FGA + 0.44 FTA + turnovers).
  Separate counts track absent players with unknown position or minutes.

## Fit and evaluation

- Stage A uses only appearances. The first season uses trailing 20-game minutes
  and standard deviation. Each later training fold learns from earlier seasons
  only. The final fit ends July 31, 2021. Three LightGBM heads estimate mean
  minutes and the 16th and 84th percentiles. Half the interval width measures
  uncertainty. Validation MAE was 4.85 minutes versus 5.44 for the trailing mean.
- Stage B retains the v3 historical scoring rates and shot volume, adding the
  two forecasts and predicted minutes multiplied by prior scoring and usage
  rates. The model uses the v3 threshold transforms, monotone constraints and
  positive-slope logit calibration. The single-stage ablation and v5 share a
  participation model with the original season-based participation split.
- The scoring fit ends July 31, 2021. Calibration runs through July 31, 2022.
  The three candidate settings were ranked by log loss on the 2022–23 through
  2024–25 validation practice lines. The selected model used 32 leaves, 130
  rounds, 200 minimum observations per leaf and L2 of 6. The holdout starts
  August 1, 2025. Its market prices first appear on November 18, 2025, which
  leaves zero earlier rows for a market blend.
- Probability metrics weight each player-game equally, with 2,000 paired
  whole-day bootstrap draws. The exchange replay uses conditional scoring for
  Kalshi and includes participation for Polymarket. The estimated orders use
  Phase 5 Kalshi asks, fees, exposure limits and T−5 closing midpoints.
  Each strategy selects its own orders. Historical depth is missing.

## Results

| Model | Validation loss | Holdout loss | Holdout Brier | Holdout calibration error | Estimated CLV | Net ROI |
|---|---:|---:|---:|---:|---:|---:|
| v3 | .560138 | .526850 | .176180 | .031185 | −0.84 pp | −12.31% |
| v4 strict | .555381 | .521616 | .173984 | .032659 | −0.17 pp | −17.42% |
| v4 strict + roles | .554693 | .521532 | .173787 | .024364 | −0.27 pp | −11.16% |
| v5 | .552904 | .522441 | .173998 | .023967 | −0.71 pp | −14.37% |
| Market | — | .509237 | .169320 | .017291 | — | — |

The validation sample covers 81,956 player-games on 623 days. The holdout
covers 909 player-games across 1,599 contracts on 217 days. v5 improved
validation loss by 0.00248 versus v4 strict. On the holdout the difference
was +0.00082 with a 95% interval of [−0.00281, +0.00468]. The market gap
widened to +0.01320 [ +0.00082, +0.02599 ]. Estimated CLV fell by 0.54
percentage points versus v4 strict. The experiment remains paper-only.
