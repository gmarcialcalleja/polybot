"""Historical market metadata and pregame observations. No trading endpoints."""

import json
import logging
import tempfile
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from statistics import median

from .. import kalshi, markets, settlement
from ..http import SourceError
from ..stats import normalize, team
from .games import ET, game_line, matchup, unique_player, utc

LOG = logging.getLogger(__name__)
POLY_HISTORY = "https://data-api.polymarket.com/v2/prices-history"


def kalshi_pages(archive, *, refresh=False):
    """Read both sides of Kalshi's archive cutoff with separate cursor chains."""
    for endpoint in ("historical/markets", "markets"):
        params = {"series_ticker": kalshi.SERIES, "limit": 1000}
        if endpoint == "markets":
            params["status"] = "settled"
        seen = set()
        for page in range(200):
            path = f"kalshi/{endpoint}/{page}"
            data = archive.fetch(path, f"{kalshi.BASE}/{endpoint}", params, refresh=refresh)
            for market in data["markets"]:
                yield {**market, "archived": endpoint == "historical/markets"}
            cursor = data.get("cursor")
            if not cursor:
                break
            if cursor in seen:
                raise SourceError("Repeated Kalshi cursor")
            seen.add(cursor)
            params["cursor"] = cursor
        else:
            raise SourceError("Incomplete Kalshi pagination")


def poly_events(archive, end, *, refresh=False):
    start = date(2025, 12, 1)
    while start < end:
        stop = min(start + timedelta(days=7), end)
        for offset in range(0, 2000, 100):
            params = {
                "tag_id": "745", "closed": "true",
                "end_date_min": datetime.combine(start, datetime.min.time(), ET).isoformat(),
                "end_date_max": datetime.combine(stop, datetime.min.time(), ET).isoformat(),
                "limit": 100, "offset": offset,
            }
            key = f"poly/{start}-{stop}-{offset}"
            page = archive.fetch(key, markets.GAMMA + "/events", params, refresh=refresh)
            yield from page
            if len(page) < 100:
                break
        else:
            raise SourceError("Incomplete Polymarket pagination")
        start = stop


@lru_cache(maxsize=3000)
def event_teams(event, day):
    return kalshi.event_teams(event, day)


def kalshi_contract(m):
    event = m["event_ticker"]
    match = re.fullmatch(r"KXNBAPTS-(\d\d[A-Z]{3}\d\d)[A-Z]+", event)
    if not match or m.get("status") != "finalized" or m.get("mve_selected_legs"):
        return None
    day = datetime.strptime(match[1], "%y%b%d").date()
    teams = event_teams(event, day)
    title = re.fullmatch(r"(.+?)(?::| records) (\d+)\+ points", m["title"], re.I)
    if not title or Decimal(str(m.get("floor_strike"))) != int(title[2]) - Decimal(".5"):
        return None
    if not m.get("rules_primary", "").startswith(("If " + title[1] + " records ",
                                                "If " + title[1] + " enters the game and records ")):
        return None
    payout = m.get("settlement_value_dollars")
    return {
        "day": day, "teams": teams, "player": title[1], "threshold": int(title[2]),
        "archived": m.get("archived", True),
        "venue": "Kalshi", "market_id": m["ticker"], "over_token": None, "under_token": None,
        "opened_at": utc(m["open_time"]), "settled_at": utc(m["settlement_ts"]) if m.get("settlement_ts") else None,
        "result": m.get("result"), "yes_payout": float(payout) if payout is not None else None,
        "rules": " ".join([m["rules_primary"], m.get("rules_secondary", "")]),
    }


def poly_contract(event, m):
    if m.get("sportsMarketType") != "points" or not m.get("closed"):
        return None
    slug = re.match(r"^nba-([a-z]+)-([a-z]+)-(\d{4}-\d\d-\d\d)", event["slug"])
    match = re.fullmatch(r"(.+?):\s*Points (?:Over|O/U) (\d+)\.5", m["question"], re.I)
    if not slug or not match:
        return None
    outcomes = [x.lower() for x in markets.array(m.get("outcomes"))]
    tokens = markets.array(m.get("clobTokenIds"))
    if len(tokens) != 2 or set(outcomes) not in ({"yes", "no"}, {"over", "under"}):
        return None
    over = outcomes.index("yes" if "yes" in outcomes else "over")
    prices = markets.array(m.get("outcomePrices"))
    payout = None
    if m.get("umaResolutionStatus") == "resolved" and len(prices) == 2:
        if sum(map(Decimal, prices)) == 1:
            payout = float(prices[over])
    result = {0: "no", 1: "yes", 0.5: "split"}.get(payout)
    return {
        "day": date.fromisoformat(slug[3]), "teams": {team(slug[1]), team(slug[2])},
        "player": match[1], "threshold": int(match[2]) + 1,
        "venue": "Polymarket", "market_id": m["id"], "over_token": tokens[over],
        "under_token": tokens[1 - over], "opened_at": utc(m["startDate"]) if m.get("startDate") else None,
        "settled_at": utc(m["closedTime"]) if m.get("closedTime") else None,
        "result": result, "yes_payout": payout, "rules": m.get("description"),
    }


def observations(archive, market, start):
    """Use only completed pre-tip intervals. Prices are observations, never fills."""
    end = int(start.timestamp()) - 1
    begin = end - 12 * 3600
    venue, market_id = market["venue"], market["market_id"]
    if venue == "Kalshi":
        prefix = "historical/" if market.get("archived") else ""
        url = f"{kalshi.BASE}/{prefix}markets/{market_id}/candlesticks"
        data = archive.fetch(f"prices/kalshi/{market_id}", url,
                             {"start_ts": begin, "end_ts": end, "period_interval": 1})
        for candle in data["candlesticks"]:
            stamp = candle["end_period_ts"]
            if not begin <= stamp <= end:
                continue
            bid, ask = candle["yes_bid"].get("close"), candle["yes_ask"].get("close")
            if bid is not None or ask is not None:
                yield (datetime.fromtimestamp(stamp, timezone.utc), 60, "over",
                       float(bid) if bid is not None else None, float(ask) if ask is not None else None,
                       None, "Kalshi candle")
    else:
        for side in ("over", "under"):
            token = market[side + "_token"]
            data = archive.fetch(f"prices/poly/{token}", POLY_HISTORY,
                                 {"token_id": token, "start": begin, "end": end})
            for point in data["data"]:
                stamp, width = point["timestamp"], point["resolution_seconds"]
                if width > 0 and begin <= stamp and stamp + width <= end:
                    yield (datetime.fromtimestamp(stamp + width, timezone.utc), width, side,
                           None, None, float(point["price"]), "Polymarket history")


def listed_lines(event, games):
    """Summarize available line ladders without using eventual volume or settlement."""
    slug = re.fullmatch(r"nba-([a-z]+)-([a-z]+)-(\d{4}-\d\d-\d\d)", event["slug"])
    if not slug:
        return None
    away, home = team(slug[1]), team(slug[2])
    game = games.get(matchup(date.fromisoformat(slug[3]), (home, away)))
    if not game or game[3:] != (home, away):
        return None
    labels = event.get("title", "").split(" vs. ")
    if len(labels) != 2:
        return None
    spreads, totals, times = set(), set(), []
    for market in event["markets"]:
        kind = market.get("sportsMarketType")
        if kind not in ("spreads", "totals") or market.get("line") is None or not market.get("startDate"):
            continue
        stamp = utc(market["startDate"])
        if stamp >= game[2]:
            continue
        value = float(market["line"])
        if kind == "spreads":
            teams = markets.array(market.get("outcomes"))
            if len(teams) != 2 or set(teams) != set(labels):
                continue
            spreads.add(value if teams[0] == labels[1] else -value)
        else:
            totals.add(value)
        times.append(stamp)
    if not spreads or not totals:
        return None
    return game_line(game[0], game[1], "Polymarket", "Gamma", "listed_median",
                     median(spreads), median(totals), max(times))


class SettlementArchive:
    def __init__(self, archive):
        self.archive = archive

    def json(self, url):
        return self.archive.fetch("settlements/" + url.rsplit("/", 1)[-1], url)


def contracts(archive, end, refresh, *, games=None, lines=None, confirm=False):
    for m in kalshi_pages(archive, refresh=refresh):
        yield kalshi_contract(m)
    for event in poly_events(archive, end, refresh=refresh):
        if games is not None:
            line = listed_lines(event, games)
            if line:
                lines.add(line)
        for m in event["markets"]:
            if m.get("sportsMarketType") != "points":
                continue
            contract = poly_contract(event, m)
            if contract and confirm and m.get("umaResolutionStatus") in (None, ""):
                try:
                    resolved, _ = settlement.polymarket_settlement(
                        SettlementArchive(archive), m, markets.GAMMA + "/markets/" + m["id"])
                    payout = resolved.get("_confirmed_token_payouts", {}).get(contract["over_token"])
                    if payout is not None:
                        contract.update(yes_payout=payout, result="yes" if payout == 1 else "no")
                except (SourceError, ValueError, KeyError, TypeError) as exc:
                    LOG.warning("Unconfirmed Polymarket %s: %s", m["id"], exc)
            yield contract


def load(db, archive, games, players, *, refresh=False, prices="none", confirm=False):
    """Leave ambiguous player matches null and count every unmatched game."""
    counts = Counter()
    rows, samples = {}, {}
    end = datetime.now(ET).date() + timedelta(days=1)
    lines = set()
    for contract in contracts(archive, end, refresh, games=games, lines=lines, confirm=confirm):
        if not contract:
            counts["unsupported"] += 1
            continue
        venue, market_id = contract["venue"], contract["market_id"]
        key = venue, market_id
        if key in rows:
            continue
        game = games.get(matchup(contract["day"], contract["teams"]))
        if game is None:
            counts[venue + " unmatched game"] += 1
            continue
        season, game_id, start, _, _ = game
        player_id = unique_player(players, game_id, contract["player"])
        if not player_id:
            counts[venue + " unmatched player"] += 1
        if contract["opened_at"] is not None and contract["opened_at"] >= start:
            counts[venue + " in-play listing"] += 1
        rows[key] = (season, game_id, player_id, contract["player"], venue, market_id,
                     contract["over_token"], contract["under_token"], contract["threshold"],
                     contract["opened_at"], contract["settled_at"], contract["result"],
                     contract["yes_payout"], contract["rules"])
        if prices == "all" or (prices == "pilot" and market_id in {
                "KXNBAPTS-25NOV18GSWORL-GSWDGREENC-10", "890206"}):
            samples[key] = (season, contract, start)
    if lines:
        db.executemany("INSERT INTO game_lines VALUES (?,?,?,?,?,?,?,?,?,?)", list(lines))
    if rows:
        schema = {c[0]: c[1] for c in db.execute("DESCRIBE exchange_markets").fetchall()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contracts.jsonl"
            with path.open("w", encoding="utf-8") as out:
                for row in rows.values():
                    out.write(json.dumps(dict(zip(schema, row)), default=str) + "\n")
            db.execute("""INSERT INTO exchange_markets BY NAME
                          SELECT * FROM read_json(?, format='newline_delimited', columns=?)""",
                       [str(path), schema])
    LOG.info("Mapped %d markets and %d price targets", len(rows), len(samples))
    for (venue, market_id), (season, contract, start) in samples.items():
        if contract["opened_at"] and contract["opened_at"] >= start:
            continue
        try:
            records = [(season, venue, market_id, *point[:6], None, point[6])
                       for point in observations(archive, contract, start)]
            if records:
                db.executemany("INSERT INTO exchange_prices VALUES (?,?,?,?,?,?,?,?,?,?,?)", records)
            else:
                counts[venue + " empty history"] += 1
        except (SourceError, ValueError, KeyError, TypeError) as exc:
            counts[venue + " price error"] += 1
            LOG.warning("%s: %s", market_id, exc)
    return dict(counts)
