# Phase 6 context evaluation

This experiment reads the Phase 5 predictions and the original local v3 example
cache. It uses the same fit, calibration and validation splits. The v3 model
and its holdout are read-only inputs. Run from the repo root after installing
the GBDT requirements and preparing the historical dataset and v3 model.

```powershell
.venv/Scripts/python.exe -m polybot.historical.context
.venv/Scripts/python.exe -m polybot.gbdt_v4.prepare
.venv/Scripts/python.exe -m polybot.gbdt_v4.model
.venv/Scripts/python.exe -m polybot.gbdt_v4.evaluate
.venv/Scripts/python.exe -m polybot.gbdt_v4.discrepancy
```

The context importer adds `game_lines` and `availability` under
`.cache/gbdt_v4`. Use `polybot.historical.context.open_context()` to query them
together with the original historical tables. This avoids a collision with
the ongoing historical refresh. The preparation command uses the original
`training.pkl` created locally during Phase 3. Use only the trusted original
cache. It checks the model hashes, fit counts and every frozen conditional
probability before writing the new inputs. If the historical data changes
the inputs, the command stops. Models, coverage and results are local artifacts.

## Source and timing rules

- [Kaggle NBA Betting Data](https://www.kaggle.com/datasets/cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024)
  supplies the closing-line proxy. The importer matches season, Eastern date,
  home and away with explicit team aliases. It signs the home spread using
  the listed favorite and calculates implied points as (total − home spread)/2
  for the home team and (total + home spread)/2 for the away team. Missing
  lines remain null. The file has no publication timestamp.
- [SportsDataverse consensus snapshots](https://github.com/sportsdataverse/hoopR-nba-data/tree/main/nba/betting_lines)
  provide additional time-stamped observations. The strict feature path only
  accepts observations before T−60. The existing timestamped Polymarket game
  lines also qualify. There are no such lines in the original fit seasons.
- [SportsDataverse official NBA report archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nba_stats_injury_report)
  supplies the complete report versions parsed from NBA PDFs. Its
  [data dictionary](https://github.com/sportsdataverse/hoopR-nba-stats-data/blob/main/docs/datasets/injury_report.md)
  specifies Eastern wall time. The input starts December 17, 2018. The 2026–27
  reports are used for the later holdout games only.
- The latest eligible team report replaces earlier versions. A team that has
  yet to submit has missing features. Count OUT teammates excluding the player,
  and sum their mean minutes, points and shot usage over their last ten known
  appearances. Usage is FGA + 0.44 × FTA + turnovers per appearance. A separate
  count indicates missing history. A submitted report with no OUT teammates
  gives a real zero. Postgame DNPs are excluded from availability features.

## Evaluation

The model in `strict/` is `gbdt_v4.0`. Its training columns include the five
game environment fields, but the fitted trees use only prior history and
injury features because the time-stamped game lines were missing during fit.
The injury-only run is an independent check. The lines and combined runs
train with closing proxies. Their validation and closing-proxy holdout
scores are retrospective sensitivity results. The timed holdout substitutes
only eligible pregame lines at inference. A model trained on closing proxies
may behave differently when given earlier prices.

The validation sample uses the same three practice thresholds on 81,956
appearances. The frozen market comparison uses 1,599 binary outcomes over
909 player-games. Each player-game has equal weight. The report includes
log loss, Brier score and ten-bin absolute calibration error, with paired
differences and 95% intervals from 2,000 whole-day resamples. Lower scores
are better. The corresponding estimated CLV uses the same priced subset
for all models and the Phase 5 fee and exposure assumptions. The market
midpoint has no qualifying picks under the ask and fee hurdle. CLV is
undefined for it. The synthetic validation thresholds lack closing prices.

The discrepancy command reads `tracking/quotes/*.jsonl` or a local directory
passed with `--quotes`. It checks matched opposite outcomes with quotes
within one minute, available size on both legs and actual fee parameters.
The frequency is the share of executable pairs with positive net price gaps.
Time between successive positive observations measures observed span.
Continuous duration requires a continuous feed. The calculation is a price
comparison. DNP and cancellation terms create different payoffs across venues.
