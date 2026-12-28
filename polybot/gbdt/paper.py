"""Standalone paper-only NBA points decisions. Default mode is a live preview."""

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from filelock import FileLock

from .. import kalshi, ledger, markets, recorder, safety
from ..gbdt_model import MODEL_ID, Model, forecast_fixture
from ..historical.__main__ import open_dataset
from ..historical.games import ALIASES, ET, utc
from ..http import Http, SourceError
from ..stats import normalize
from .features import Fixture

LEDGER = Path("tracking/gbdt_v3_ledger.json")
PERFORMANCE = Path("tracking/gbdt_v3_performance.json")


def verify_poly(row, market):
    """Verify both the token and the rules, including any early-resolution threshold."""
    if str(market["id"]) != str(row["market_id"]) or not market.get("acceptingOrders"):
        raise ValueError("inactive or mismatched market")
    labels = [x.lower() for x in markets.array(market["outcomes"])]
    tokens = markets.array(market["clobTokenIds"])
    wanted = {"yes", "over"} if row["side"] == "over" else {"no", "under"}
    if set(labels) not in ({"yes", "no"}, {"over", "under"}) or len(tokens) != 2 or len(set(tokens)) != 2:
        raise ValueError("unsupported outcome tokens")
    if [t for t, label in zip(tokens, labels) if label in wanted] != [row["token_id"]]:
        raise ValueError("wrong outcome token")
    rules = market["description"]
    strike = Decimal(row["threshold"]) - Decimal(".5")
    points = {Decimal(n) for n in re.findall(r"\b(\d+(?:\.\d+)?)\s+points\b", rules, re.I)}
    if points != {strike} or Decimal(str(market["line"])) != strike:
        raise ValueError("conflicting Polymarket points thresholds")
    if not re.search(r'does not take the court at any point,\s+the market will resolve "No"', rules, re.I):
        raise ValueError("unverified Polymarket DNP rules")
    if utc(market["gameStartTime"]) != utc(row["game_start_utc"]):
        raise ValueError("market tipoff mismatch")
    if market.get("feesEnabled") != row["fees"]["enabled"] or market.get("feeSchedule") != row["fees"]["schedule"]:
        raise ValueError("fee schedule changed")


def match_players(db, game, rows, at):
    """Require a unique recent NBA ID for the player's current team and name."""
    cutoff = min(game.cutoff, at)
    history = db.execute("""
        SELECT DISTINCT p.player_id, p.player, p.team
        FROM player_games p JOIN games g USING (game_id)
        WHERE p.team IN (?, ?) AND g.score_reconciled AND g.tipoff_utc < ?
          AND g.game_date >= ? AND (g.completed_at < ? OR
              (g.completed_at IS NULL AND g.game_date < ?))
    """, [game.home, game.away, cutoff, game.day - timedelta(days=90),
          cutoff, cutoff.astimezone(ET).date()]).fetchall()
    names = defaultdict(set)
    for pid, name, team in history:
        names[normalize(name), team].add(pid)
        for alias, alias_id in ALIASES.items():
            if alias_id == pid:
                names[alias, team].add(pid)
    for row in rows:
        matches = names[normalize(row["player"]), row["team"]]
        if len(matches) == 1:
            yield {**row, "player_id": next(iter(matches)), "date": game.day.isoformat()}


def forecasts_for(db, model, slate, rows, at):
    grouped, forecasts, matched = defaultdict(list), {}, []
    for row in rows:
        grouped[row["game_id"]].append(row)
    for game_id, batch in grouped.items():
        event = slate[game_id]
        home, away = (side["team"] for side in event["teams"])
        day = event["start"].astimezone(ET).date()
        game = Fixture(game_id, day, event["start"], day.year + (day.month >= 10),
                       event["playoffs"], home, away)
        eligible = list(match_players(db, game, batch, at))
        matched.extend(eligible)
        candidates = {r["player_id"]: r["team"] for r in eligible}
        if candidates:
            result = forecast_fixture(db, model, game, candidates, as_of=at)
            forecasts.update({(game_id, pid): prediction for pid, prediction in result.items()})
    return matched, forecasts


def screen(http, day, limits):
    """Use the public recorder and verify live market identities before paper sizing."""
    slate = recorder.scoreboard(http, day)
    if not slate:
        return [], {}, Counter({"no pregame games": 1})
    events, contracts, errors = recorder.discover(http, day)
    rejected = Counter(errors)
    raw = {str(m["id"]): m for event in events for m in event.get("markets", [])}
    if not contracts:
        return [], {}, rejected + Counter({"no listed points markets": 1})
    # Use the same discovery response for the book and rules.
    rows, failures = recorder.capture(http, day, list(slate.values()), "manual", recorder.now(),
                                      discovery=(events, contracts, []))
    rejected.update(failures)
    valid = []
    at = recorder.now()
    for row in rows:
        try:
            if row["venue"] == "Polymarket":
                verify_poly(row, raw[str(row["market_id"])])
            if not row.get("espn_player_id") or not row.get("team"):
                raise ValueError("unmatched ESPN player")
            safety.check_snapshot(row, at, limits)
            valid.append(row)
        except (KeyError, ValueError, TypeError, ArithmeticError, SourceError) as exc:
            rejected[str(exc)] += 1
    if not valid:
        return [], {}, rejected
    with open_dataset() as db:
        matched, forecasts = forecasts_for(db, Model.load(), slate, valid, at)
    if len(valid) > len(matched):
        rejected["ambiguous or missing NBA identity"] += len(valid) - len(matched)
    return matched, forecasts, rejected


class SettlementHttp(Http):
    def json(self, url, *args, **kwargs):
        try:
            return super().json(url, *args, **kwargs)
        except SourceError as exc:
            prefix = kalshi.BASE + "/markets/"
            if not url.startswith(prefix) or "(404)" not in str(exc):
                raise
            return super().json(url.replace(prefix, kalshi.BASE + "/historical/markets/"), *args, **kwargs)


def paper_run(*, record=False, settle_only=False, limits=safety.Limits()):
    http = SettlementHttp()
    day = recorder.now().astimezone(ET).date()
    rows, forecasts, rejected = ([], {}, Counter()) if settle_only else screen(http, day, limits)
    lock = Path(".cache/gbdt_v3/paper.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock), timeout=10):
        data = ledger.load(LEDGER)
        if LEDGER.exists() and data.get("model_id") != MODEL_ID:
            raise ValueError("Unexpected model in v3 paper ledger")
        data["model_id"] = MODEL_ID
        if record or settle_only:
            ledger.settle(data, http)
        selected, skips = safety.select(rows, forecasts, data["bets"], recorder.now(), limits)
        rejected.update(skips)
        if record or settle_only:
            data["bets"].extend(selected)
            ledger.save(data, LEDGER, PERFORMANCE)
        return {"mode": "settle" if settle_only else "paper" if record else "preview",
                "picks": selected, "skipped": dict(rejected),
                "performance": ledger.summary(data)["overall"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true", help="Save paper picks and settle pending bets")
    mode.add_argument("--settle", action="store_true", help="Check pending paper bets only")
    defaults = safety.Limits()
    for key in ("min_edge", "max_edge", "player_game", "game", "day"):
        parser.add_argument("--" + key.replace("_", "-"), type=Decimal, default=getattr(defaults, key))
    parser.add_argument("--max-age-minutes", type=int, default=30)
    args = parser.parse_args()
    limits = safety.Limits(args.min_edge, args.max_edge, timedelta(minutes=args.max_age_minutes),
                           args.player_game, args.game, args.day)
    print(json.dumps(paper_run(record=args.record, settle_only=args.settle, limits=limits), indent=2))


if __name__ == "__main__":
    main()
