# Phase 4 paper betting

Run from the repo root after installing the GBDT requirements, building the
historical dataset and training the model. The commands use public endpoints.

```powershell
.venv/Scripts/python.exe -m polybot.gbdt.paper
.venv/Scripts/python.exe -m polybot.gbdt.paper --record
.venv/Scripts/python.exe -m polybot.gbdt.paper --settle
```

The first command previews today's Eastern slate. The second checks pending
settlements and records qualifying paper picks. The third checks settlements
alone. A lock serializes updates to the v3 ledger. The performance file is
recomputed from that ledger on each write. These commands run on demand.

The default paper budget is $10 per pick, including fees. The model uses the
published ask and requires sufficient visible size at that price. Exposure is
actual spend across both sides, all thresholds and both exchanges, including
settled bets. The default limits are $10 per player-game, $20 per game and $50
per Eastern day. Use `--player-game`, `--game` and `--day` to set them.

- Polymarket pays No on a DNP. Over probability is the chance of playing
  multiplied by the conditional scoring probability. Under is its complement.
  The paper layer checks the outcome token, game time, fees, DNP rules and
  every points threshold in the resolution text.
- Kalshi uses the conditional scoring probability and reports the conservative
  payout bound for entry decisions. A DNP may settle at a fair price between
  zero and one. The lower bound uses zero for that uncertain component.
  The actual paper settlement uses the exchange's reported payout.
- The minimum net edge defaults to 0.03 per dollar of payout. The raw
  probability gap above the ask must be at most 0.15. Both are configurable
  with `--min-edge` and `--max-edge`.
- A quote, roster observation, reported injury and game line must be fresh at
  the decision time. The default age limit is 30 minutes. Kalshi uses REST
  retrieval time when its book lacks a timestamp. Polymarket requires the
  book timestamp. Missing timestamps, stale values, unresolved player matches
  and unavailable players cause a skip.
- The model uses history through the earlier of the decision time and 60
  minutes before tipoff. The paper layer verifies the player's recent team
  and name against the NBA dataset. A player with no unique match is skipped.

The v3 files are `tracking/gbdt_v3_ledger.json` and
`tracking/gbdt_v3_performance.json`. Pending bets stay pending until a
verified result arrives. Profit uses the official payout less the entry spend
including fees. Partial settlements count toward ROI.
