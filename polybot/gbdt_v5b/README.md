# Phase 7b expected minutes ablation

Run from the repository root with the original historical data, frozen v3
holdout and Phase 6 strict cache in place. The commands use local data and
write the new experiment under `.cache/gbdt_v5b/`.

```powershell
.venv/Scripts/python.exe -m polybot.gbdt_v5b.model
.venv/Scripts/python.exe -m polybot.gbdt_v5b.evaluate
.venv/Scripts/python.exe -m unittest discover -s tests
```

The conditional minutes regressor uses the 42 strict inputs on appearances
only. For the first season, the forecast is the pregame trailing 20-game
mean. Later training folds start on August 1 and use only earlier appearances.
Their final box scores must be available strictly before the first forecast
cutoff in the fold. A single model trained through July 31, 2021 supplies
calibration, validation and holdout forecasts.

The scorer appends `expected_minutes` to the original 42 columns before the
three monotone threshold transforms. Both fits use 24 leaves, 100 rounds,
a 150-row minimum leaf size and L2 of 4. The scoring calibration uses the
original positive-slope logit fit on the 2021–22 calibration set. The
participation model is an exact copy of the strict model. Load `Scorer()`
from `polybot.gbdt_v5b.model` and provide the 42 strict columns to `predict`.

The evaluation checks the original sample sizes, baseline scores and estimated
paper results. Each player-game has equal weight. Paired intervals use 2,000
whole-day resamples. Portfolio differences use common calendar days and each
strategy's own selections. Validation has practice thresholds without market
quotes. The holdout uses the original exchange settlement conventions and the
Phase 5 Kalshi fee, exposure and closing price assumptions. Historical depth
is unavailable. The market midpoint generates zero qualifying orders.

The model metadata and full unrounded intervals are in `evaluation.json`.
On validation, log loss fell from 0.555381 to 0.554965. On the frozen holdout
it moved from 0.521616 to 0.521573. The paired holdout difference was −0.000043
with a 95% interval of [−0.001332, +0.001431]. Estimated CLV fell by 0.247
percentage points. The model remains paper-only.
