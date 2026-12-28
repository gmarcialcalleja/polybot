# Historical NBA data

The offline builder writes Zstandard Parquet under `.cache/historical` by default.
Season numbers use the ending year. For example, `season=2017` covers 2016–17.
Raw downloads, Parquet and the generated `coverage.json` are ignored by Git.

```powershell
.venv/Scripts/python.exe -m pip install -r polybot/historical/requirements.txt
.venv/Scripts/python.exe -m polybot.historical --seasons 2017 2026 --prices pilot
.venv/Scripts/python.exe -m polybot.historical --prices pilot
.venv/Scripts/python.exe -m unittest discover -s tests
```

The first run downloads the public [NBA game and player CSVs](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores).
The builder reuses cached sources. Use `--refresh` to refresh the CSVs and selected
market and schedule indexes. Use `--espn` to download missing ESPN summaries.
A full ESPN download takes time and can be resumed. A plain build consumes cached
summaries. `--skip-espn` bypasses this enrichment.

Use `--markets` for settled Kalshi and closed Polymarket contracts. `--prices pilot`
includes the two original sample contracts. `--prices all` requests historical pregame
observations per market, with a separate request per Polymarket token. This can
require many hours. `--confirm-settlements` checks missing UMA results using the
existing CLOB winner validation. Include the same source options on subsequent
builds to retain those tables. `--quotes PATH` imports recorder JSONL from a local
copy of the quotes branch. Run a single writer per output root.

## Tables and cutoff rules

- `games` uses NBA IDs, Eastern game dates and UTC tipoffs. Regular season and
  playoffs include overtime. NBA Cup games count only when their ID is a regular-season
  ID. The builder excludes preseason, All-Star, play-in and standalone Cup finals.
- `player_games` retains the roster row. A true `played` with zero points is a
  scoring observation. False denotes an explicit non-participant. Null means
  participation is unknown. A missing minutes value stays null.
- `availability` distinguishes postgame non-participation from observed ESPN roster
  snapshots. Historical ESPN injury lists can reflect later roster updates.
- `game_lines` stores signed home spreads, totals and implied team points.
  Retrospective ESPN lines lack trustworthy publication times. The Polymarket
  listing timestamp is the latest listing used in the median of each set of distinct
  pre-tip strikes. These are indicative thresholds, not executable prices.
- `exchange_markets` stores integer scoring milestones, market-specific rules
  and verified payouts. A missing player ID or payout stays null. `exchange_prices`
  keeps historical observations and live quotes separately. Candle prices do not
  establish depth. Polymarket settlement points and intervals reaching tipoff are excluded.

```python
from polybot.historical.__main__ import open_dataset
from polybot.historical import cutoffs

db = open_dataset()
game_id = "0022500001"
previous_games = cutoffs.history(db, game_id, "203999", minutes=60)
context = cutoffs.context(db, game_id, minutes=60)
```

The as-of functions only use observations strictly earlier than the cutoff.
Unknown completion times require an earlier Eastern game date. Scoring history and
date splits exclude games that failed reconciliation. Train any scalers and
calibrators on the training split only. Never use settlement fields as features.
