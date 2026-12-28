"""Read-only NBA points snapshots. Run with python -m polybot.recorder.

The default is a manual preview. Scheduled runs target 09:00 Eastern and
60 and 5 minutes before ESPN tipoff. The daily file uses the Eastern date.
Thresholds are integer milestones (25 means over 24.5). Depth is the gross
USD value at the best ask. A missing book timestamp or size stays null.
"""

import argparse
import json
import logging
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from . import kalshi, markets
from .http import Http, SourceError
from .stats import normalize, team

ET = ZoneInfo("America/New_York")
WINDOW = timedelta(minutes=3)
PREP = timedelta(seconds=35)
OUTPUT = Path("tracking/quotes")
LOG = logging.getLogger(__name__)


def now():
    return datetime.now(timezone.utc)


def targets(day, start):
    morning = datetime(day.year, day.month, day.day, 9, tzinfo=ET)
    return {
        "morning": morning.astimezone(timezone.utc),
        "t_minus_60": start - timedelta(minutes=60),
        "t_minus_5": start - timedelta(minutes=5),
    }


def levels(entries, *, complement=False):
    """Aggregate best three price levels. Unknown size poisons that level's depth."""
    by_price = {}
    for price, size in entries:
        price = kalshi.number(price)
        if not 0 < price < 1:
            continue
        if complement:
            price = 1 - price
        quantity = kalshi.number(size) if size is not None else None
        if quantity is not None and quantity <= 0:
            continue
        previous = by_price.get(price, Decimal(0))
        by_price[price] = None if None in (previous, quantity) else previous + quantity
    return by_price


def top(prices, *, bids):
    result = []
    for price in sorted(prices, reverse=bids)[:3]:
        size = prices[price]
        result.append({"price": float(price), "size": float(size) if size is not None else None})
    return result


def book_fields(bids, asks):
    bid_levels = top(bids, bids=True)
    ask_levels = top(asks, bids=False)
    best = ask_levels[0] if ask_levels else {}
    price, size = best.get("price"), best.get("size")
    return {
        "best_bid": bid_levels[0]["price"] if bid_levels else None,
        "best_ask": price,
        "depth_usd": round(price * size, 8) if size is not None else None,
        "bids": bid_levels, "asks": ask_levels,
    }


def kalshi_book(data):
    """A YES bid is a NO ask at 1-price, with the same contract count."""
    book = data["orderbook_fp"]
    yes, no = book["yes_dollars"], book["no_dollars"]
    return {
        "over": book_fields(levels(yes), levels(no, complement=True)),
        "under": book_fields(levels(no), levels(yes, complement=True)),
    }


def poly_book(data, token):
    if str(data["asset_id"]) != str(token):
        raise SourceError("Polymarket: unexpected book token")
    bids = levels((entry["price"], entry.get("size")) for entry in data["bids"])
    asks = levels((entry["price"], entry.get("size")) for entry in data["asks"])
    stamp = data.get("timestamp")
    return {
        **book_fields(bids, asks),
        "book_at": datetime.fromtimestamp(int(stamp) / 1000, timezone.utc).isoformat() if stamp else None,
        "min_order_size": float(data["min_order_size"]) if data.get("min_order_size") is not None else None,
    }


def scoreboard(http, day):
    """Keep the provider's signed spread and total alongside the ESPN matchup."""
    data = http.json(markets.ESPN + "/scoreboard", {"dates": day.strftime("%Y%m%d"), "limit": 100})
    observed = now().isoformat()
    games = {}
    for event in data["events"]:
        start = datetime.fromisoformat(event["date"])
        if start.astimezone(ET).date() != day or event["status"]["type"]["state"] != "pre":
            continue
        competition = event["competitions"][0]
        sides = [{"id": c["team"]["id"], "team": team(c["team"]["abbreviation"])}
                 for c in competition["competitors"]]
        odds = next(iter(competition.get("odds", [])), {})
        games[event["id"]] = {
            "id": event["id"], "start": start, "teams": sides,
            "playoffs": event.get("season", {}).get("type") == 3,
            "espn": {"observed_at": observed, "provider": odds.get("provider", {}).get("name"),
                     "spread": odds.get("spread"), "spread_label": odds.get("details"),
                     "total": odds.get("overUnder")},
        }
    return games


def matching_events(events, game):
    codes = {side["team"] for side in game["teams"]}
    for event in events:
        parts = event["slug"].split("-")
        if len(parts) >= 3 and parts[0] == "nba" and {team(s) for s in parts[1:3]} == codes:
            yield event


def game_lines(events, game):
    """Use the highest-volume open line of each kind, preserving its team label."""
    lines = {}
    for event in matching_events(events, game):
        for market in event.get("markets", []):
            kind = market.get("sportsMarketType")
            if (kind not in ("spreads", "totals") or market.get("line") is None
                    or market.get("closed") or not market.get("acceptingOrders")):
                continue
            volume = float(market.get("volumeNum") or 0)
            if kind not in lines or volume > lines[kind]["volume"]:
                lines[kind] = {"line": market["line"], "label": market["question"],
                               "market_id": market["id"], "volume": volume,
                               "updated_at": market.get("updatedAt")}
    return lines


def roster(http, game):
    players = defaultdict(list)
    for side in game["teams"]:
        code = side["team"]
        opponent = next(s["team"] for s in game["teams"] if s != side)
        try:
            data = http.json(markets.ESPN + f"/teams/{side['id']}/roster")
            observed = now().isoformat()
            for athlete in data["athletes"]:
                injuries = [{"status": i.get("status"), "source_at": i.get("date")}
                            for i in athlete.get("injuries", [])]
                players[normalize(athlete["displayName"])].append({
                    "team": code, "opponent": opponent, "espn_player_id": athlete["id"],
                    "availability": {"status": athlete.get("status", {}).get("type"),
                                     "observed_at": observed, "injuries": injuries},
                })
        except (SourceError, KeyError, ValueError, TypeError) as exc:
            LOG.warning("ESPN roster %s: %s", code, exc)
    return players


def discover(http, day):
    """Keep the other venue operational if discovery fails for one exchange."""
    events, contracts, errors = [], [], []
    try:
        events = markets.nba_events(http, day, ET)
        contracts.extend(markets.contracts(events))
    except (SourceError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"Polymarket discovery: {exc}")
    try:
        contracts.extend(kalshi.contracts(http, day))
    except (SourceError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"Kalshi discovery: {exc}")
    return events, contracts, errors


def contract_fields(contract):
    if contract["venue"] == "Kalshi":
        fees = {"type": contract.get("fee_type"), "multiplier": contract.get("fee_multiplier"),
                "quadratic_rate": 0.07}
    else:
        fees = {"type": contract.get("fee_type"), "enabled": contract.get("fee_enabled"),
                "schedule": contract.get("fee_schedule")}
    return {
        "venue": contract["venue"], "market_id": contract["id"], "token_id": contract.get("token"),
        "player": contract["player"], "threshold": contract["threshold"], "side": contract["side"],
        "fees": fees, "min_order_size": None, "book_at": None,
    }


def capture_book(http, contracts, context, target):
    """Fetch a Kalshi book once for both outcomes, a CLOB book per token."""
    first = contracts[0]
    if now() >= context["start"]:
        return [], ["tipoff reached before book retrieval"]
    error = None
    try:
        if first["venue"] == "Kalshi":
            data = http.json(kalshi.BASE + f"/markets/{first['id']}/orderbook")
            captured = now()
            books = kalshi_book(data)
        else:
            token = first["token"]
            data = http.json(markets.CLOB + "/book", {"token_id": token})
            captured = now()
            books = {first["side"]: poly_book(data, token)}
    except (SourceError, KeyError, TypeError, ValueError, OverflowError) as exc:
        captured = now()
        error = f"{first['id']} {first['side']}: {exc}"
        books = {}
    if captured >= context["start"]:
        return [], ["book returned after tipoff"]
    rows = []
    for contract in contracts:
        matches = context["players"].get(normalize(contract["player"]), [])
        player = matches[0] if len(matches) == 1 else {}
        fields = books[contract["side"]] if books else book_fields({}, {})
        book_time = fields.get("book_at")
        age = (captured - datetime.fromisoformat(book_time)).total_seconds() if book_time else None
        delay = (captured - target).total_seconds()
        rows.append({
            **contract_fields(contract), **fields,
            "captured_at": captured.isoformat(), "target_at": target.isoformat(),
            "delay_seconds": round(delay, 3), "late": delay > 60,
            "book_age_seconds": age, "book_error": error,
            "stale": age is not None and (age < -60 or age > 900),
            "snapshot": context["snapshot"], "game_id": context["id"],
            "game_start_utc": context["start"].astimezone(timezone.utc).isoformat(),
            "team": player.get("team"), "opponent": player.get("opponent"),
            "espn_player_id": player.get("espn_player_id"), "availability": player.get("availability"),
            "espn": context["espn"], "polymarket_lines": context["polymarket_lines"],
        })
    return rows, [error] if error else []


def capture(http, day, games, snapshot, target, *, discovery=None):
    events, contracts, errors = discovery if discovery is not None else discover(http, day)
    jobs = []
    for game in games:
        codes = {s["team"] for s in game["teams"]}
        groups = defaultdict(list)
        for contract in contracts:
            if {team(s) for s in contract["teams"]} == codes:
                groups[contract.get("token") or contract["id"]].append(contract)
        LOG.info("%s %s: %d books", snapshot, game["id"], len(groups))
        if not groups:
            continue
        context = {**game, "snapshot": snapshot, "players": roster(http, game),
                   "polymarket_lines": game_lines(events, game)}
        jobs.extend((group, context) for group in groups.values())
    if jobs:
        time.sleep(max(0, (target - now()).total_seconds()))
    rows = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(capture_book, http, group, context, target) for group, context in jobs]
        for future in futures:
            batch, failures = future.result()
            rows.extend(batch)
            errors.extend(failures)
    return rows, errors


def append(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def new_snapshots(path, rows):
    """Overlapping runners may see the same window. Preserve the first usable book."""
    if not path.exists():
        return rows

    def key(row):
        return (row["target_at"], row["venue"], row["market_id"], row["side"])

    with path.open(encoding="utf-8") as existing:
        saved = {key(row) for row in map(json.loads, existing)
                 if not row["book_error"] and not row["late"] and not row["stale"]}
    return [row for row in rows if key(row) not in saved]


def publish(worktree, relative, rows):
    """Append to the isolated quotes branch. Retry concurrent fast-forward races."""
    def git(*args, check=True):
        return subprocess.run(["git", *args], cwd=worktree, check=check, capture_output=True, text=True)

    for _ in range(3):
        remote = git("ls-remote", "--heads", "origin", "refs/heads/quotes").stdout
        if remote:
            git("fetch", "origin", "refs/heads/quotes")
            git("switch", "--detach", "FETCH_HEAD")
        pending = new_snapshots(worktree / relative, rows) if remote else rows
        if not pending:
            LOG.info("Snapshots already saved by another recorder")
            return
        append(worktree / relative, pending)
        git("add", "--", str(relative))
        git("commit", "-m", f"Record {len(pending)} NBA quotes for {relative.stem} [skip ci]")
        result = git("push", "origin", "HEAD:refs/heads/quotes", check=False)
        if result.returncode == 0:
            return
        LOG.warning("Quote push failed: %s", result.stderr)
    raise RuntimeError("Quote persistence failed. Recover the run artifact.")


def run(http, watch_minutes, worktree=None):
    deadline = now() + timedelta(minutes=watch_minutes)
    completed = set()
    failed = False
    while True:
        current = now()
        day = current.astimezone(ET).date()
        games = scoreboard(http, day)
        if not games:
            LOG.info("No pregame NBA games on the %s Eastern slate", day)
            break
        current = now()
        due = defaultdict(list)
        upcoming = []
        for game in games.values():
            if game["start"] <= current:
                continue
            schedule = targets(day, game["start"]) if watch_minutes else {"manual": current}
            for label, target in schedule.items():
                key = (game["id"], label, target)
                if key in completed or (watch_minutes and target > deadline):
                    continue
                if current > target + WINDOW:
                    LOG.warning("Missed %s for game %s at %s", label, game["id"], target)
                    completed.add(key)
                    continue
                if current < target - PREP:
                    upcoming.append(target)
                else:
                    due[label, target].append(game)
                    completed.add(key)
        for (label, target), batch in sorted(due.items(), key=lambda item: item[0][1]):
            rows, errors = capture(http, day, batch, label, target)
            for error in errors:
                LOG.error("%s", error)
            failed |= bool(errors)
            LOG.info("%s %s: %d rows, %d errors", label, target, len(rows), len(errors))
            if rows:
                path = OUTPUT / f"{day}.jsonl"
                append(path, rows)
                if worktree:
                    publish(worktree, path, rows)
        if not watch_minutes or now() >= deadline or not upcoming:
            break
        wake = min(upcoming) - PREP
        time.sleep(max(0, min(300, (wake - now()).total_seconds())))
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch-minutes", type=int, default=0,
                        help="Watch scheduled windows for this long. Default: one manual snapshot.")
    parser.add_argument("--publish-worktree", type=Path, help="Separate Git worktree for the quotes branch.")
    args = parser.parse_args()
    if args.watch_minutes < 0:
        parser.error("--watch-minutes must be nonnegative")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(Http(), args.watch_minutes, args.publish_worktree)


if __name__ == "__main__":
    raise SystemExit(main())
