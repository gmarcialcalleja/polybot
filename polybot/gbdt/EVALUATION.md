# Phase 5 evaluation

Run from the repository root with the Phase 3 model, historical Parquet data and
GBDT requirements installed. The holdout is frozen once. The reporting command
reads saved predictions and results without retraining.

```powershell
.venv/Scripts/python.exe -m polybot.gbdt.price_sample
.venv/Scripts/python.exe -m polybot.gbdt.holdout
.venv/Scripts/python.exe -m polybot.gbdt.phase5
```

The price collection is resumable. The holdout command refuses to overwrite an
existing run. The report lives at `.cache/gbdt_v3/evaluation.json`. Its manifest
records the frozen model hashes, limits, time range and resampling seed. Local
forecasts and outcomes live in separate compressed files under
`.cache/gbdt_v3/holdout`. The market sample uses a deterministic ordering by
market ID hash and one contract per venue and game day. For recent Kalshi dates
it requests up to 40 markets sharing a tipoff. Price coverage depends on archive
availability and the choice of sample. The original historical pilot is included.

## Scoring and execution

The model uses the prior team and games visible at T−60. The replay drops
ambiguous contract rules, missing identities, late listings and insufficient
history. It averages losses over lines within each player-game and then over
player-games. Conditional points comparisons require a player appearance.
The settlement comparison uses binary outcomes, with Polymarket DNPs included
and Kalshi DNPs excluded. Midpoints and price-history observations have separate
breakdowns. The uncertainty intervals use 2,000 whole Eastern game-day resamples.

The historical estimate assumes the standard Kalshi quadratic fee with multiplier
one, sufficient depth at the best ask and timely availability evidence. It uses
the same edge and exposure limits as the paper runner. The scenario ignores the
missing injury and game-line timestamps, so the results are a sensitivity
estimate. An observation without a usable ask cannot support a paper fill.
Missing prices and unsupported fills have null ROI. Estimated closing-line value
uses the latest midpoint at or before T−5, less the entry ask, on the chosen side.
The 30-minute freshness limit applies at each cutoff. CLV is measured in
probability points, with entry fees reflected separately in net ROI.

## Live evidence and promotion

Use `--quotes PATH` for a local directory of recorder JSONL files from the
quotes branch. The live replay requires a matching contract and game, pregame
timing, confirmed roster and line context, a usable ask and sufficient depth.
The closing midpoint comes from the T−5 snapshot. Newer games with matching
historical data are reported separately from the frozen holdout. The historical
dataset must include these games and contracts before they can be evaluated.

Use `--ops-log PATH` for independent operational checks. Each JSONL row needs
`venue`, `market_id`, `side`, and boolean `stale_data` and `bad_fill` flags.
Every verified pick requires a record. Missing audit evidence blocks promotion.
The gate uses 500 distinct verified player-games, positive CLV and fee-inclusive
expected return, lower holdout log loss than the market, and zero documented
incidents. It produces a paper-only evaluation result.
