# gbdt_v3.0

The model runs offline. Training and validation use the local historical Parquet
data. The daily bot has no dependency on the model or its packages.

```powershell
.venv/Scripts/python.exe -m pip install -r polybot/gbdt/requirements.txt
.venv/Scripts/python.exe -m polybot.gbdt
.venv/Scripts/python.exe -m polybot.gbdt --validate-only
.venv/Scripts/python.exe -m unittest discover -s tests
```

The default directory `.cache/gbdt_v3` contains two LightGBM text models, a
manifest with calibration coefficients and a validation report. Supply `--data`
and `--output` for other directories. Train after historical writes have finished.

## Forecasting

Pass candidate NBA player IDs and their teams as known before tipoff. No target
box score is required. This example uses a hypothetical matchup.

```python
from datetime import date, datetime, timezone
from polybot.gbdt.features import Fixture
from polybot.gbdt_model import Model, forecast_fixture
from polybot.historical.__main__ import open_dataset

game = Fixture("example", date(2025, 2, 1), datetime(2025, 2, 2, 0, tzinfo=timezone.utc),
               2025, False, "DEN", "BOS")
with open_dataset() as db:
    forecasts = forecast_fixture(db, Model.load(), game, {"203999": "DEN"})
player = forecasts["203999"]
print(player.p_plays, player.over(25), player.under(25))
```

A forecast requires five earlier appearances. An integer milestone of 25 means
over 24.5. The probabilities of over and under are conditional on playing.
The output contains masses for 0–60 points and one 61+ bucket. Larger milestones
use geometric extrapolation from the pooled training tail starting at 45 points.
These extreme-line estimates have limited data. Availability is a separate
estimate for a nominated player. Exchange settlement is outside this model.

## Training boundaries

- Scores use 2016–17 through 2020–21 for fitting and 2021–22 for calibration.
  LightGBM learns the probability of clearing a milestone with binary log loss.
  Monotonic constraints on the milestone and its two transformations preserve
  the ordering of probabilities. One increasing logit calibration preserves it too.
- Participation uses 2016–17 through 2019–20 for fitting and 2020–21 for calibration.
  Unknown labels and the incomplete 2021–22 DNP records are excluded.
- Validation spans 2022–23 through 2024–25. The code blocks observations from
  August 1, 2025 onward in fitting and validation. A new data refresh can change
  historical completion times, so keep the manifest and report with each run.
- The cutoff is 60 minutes before tipoff. Results enter history after the final
  buzzer or the next Eastern day if the completion timestamp is missing.
  Opponent volume approximates pace using shot attempts, free throws and turnovers.
  Team changes use the supplied team and prior appearances.
- Verified game-line timestamps only exist in the reserved era. There are no
  verified pregame injury reports in the training seasons. Both inputs are deferred.

## Validation

The three practice milestones use the most recent 20-game scoring average rounded
to an integer and offsets of −5, 0 and +5, with a minimum of 1. Each player-game
has equal weight. The shared subset applies the frozen challenger's history,
recency and projected-minutes filters. Its no-defense forecast uses regular-season
logs. This compares prediction quality on synthetic lines. The report includes
paired log-loss differences and a 95% interval from 2,000 whole-day resamples.
Availability metrics apply to known roster outcomes, where retrospective roster
coverage can differ from live candidate selection.
