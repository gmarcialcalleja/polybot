"""Historical price observations and Phase 1 recorder snapshots for replay."""

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..historical.games import utc

AGE = timedelta(minutes=30)


def candles(data):
    for bar in data["candlesticks"]:
        bid = bar.get("yes_bid") or {}
        ask = bar.get("yes_ask") or {}
        lo = bid.get("close", bid.get("close_dollars"))
        hi = ask.get("close", ask.get("close_dollars"))
        if lo is None or hi is None or not 0 < float(lo) <= float(hi) < 1:
            continue
        yield datetime.fromtimestamp(bar["end_period_ts"], timezone.utc), float(lo), float(hi)


def historic_prices(db, archive):
    """Only completed intervals enter the historical price stream."""
    prices = defaultdict(list)
    for venue, mid, at, bid, ask, value in db.execute("""
        SELECT venue, market_id, observed_at, bid, ask, price FROM exchange_prices
        WHERE side='over' AND source <> 'live book'
    """).fetchall():
        if bid is not None and ask is not None and 0 < bid <= ask < 1:
            prices[venue, mid].append((at, bid, ask))
        elif value is not None and 0 < value < 1:
            prices[venue, mid].append((at, value, None))
    for folder in ("kalshi", "poly", "batch"):
        for file in sorted((archive.root / "raw/evaluation" / folder).glob("*.json.gz")):
            key = file.name.removesuffix(".json.gz")
            data = archive.fetch(f"evaluation/{folder}/{key}", "")
            if folder == "poly":
                for point in data["data"]:
                    width = point["resolution_seconds"]
                    if width > 0 and 0 < point["price"] < 1:
                        stamp = datetime.fromtimestamp(point["timestamp"] + width, timezone.utc)
                        prices["Polymarket", key].append((stamp, point["price"], None))
            elif folder == "kalshi":
                prices["Kalshi", key].extend(candles(data))
            else:
                for market in data["markets"]:
                    prices["Kalshi", market["market_ticker"]].extend(candles(market))
    return prices


def latest(points, at):
    eligible = [p for p in points if at - AGE <= p[0] <= at]
    return max(eligible, key=lambda p: p[0], default=None)


def attach_prices(rows, prices):
    for row in rows:
        points = [p for p in prices.get((row["venue"], row["market_id"]), [])
                  if p[0] >= row["opened_at"]]
        start = row["tipoff_utc"]
        entry = latest(points, start - timedelta(minutes=60))
        close = latest(points, start - timedelta(minutes=5))
        row.update(market=None, market_source=None, entry_ask=None, close_mid=None)
        if entry is not None:
            stamp, bid, ask = entry
            row["market"] = (bid + ask) / 2 if ask is not None else bid
            row["market_source"] = "midpoint" if ask is not None else "price_history"
            row["entry_ask"] = ask
            row["entry_at"] = stamp
        if close is not None and close[2] is not None:
            row["close_mid"] = (close[1] + close[2]) / 2


def snapshots(path):
    """Keep only observations made during the named window before actual tipoff."""
    entries, closes, incidents = {}, {}, 0
    for file in sorted(Path(path).glob("*.jsonl")):
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["snapshot"] not in ("t_minus_60", "t_minus_5"):
                    continue
                at, tip = utc(row["captured_at"]), utc(row["game_start_utc"])
                target = tip - timedelta(minutes=60 if row["snapshot"] == "t_minus_60" else 5)
                if (row.get("book_error") or row.get("late") or row.get("stale")
                        or not target <= at <= target + timedelta(seconds=60)
                        or (row.get("book_at") and not at - AGE <= utc(row["book_at"]) <= at)):
                    incidents += 1
                    continue
                key = (row["venue"], str(row["market_id"]), row["side"])
                table = entries if row["snapshot"] == "t_minus_60" else closes
                if key not in table or at < utc(table[key]["captured_at"]):
                    table[key] = row
    return entries, closes, incidents
