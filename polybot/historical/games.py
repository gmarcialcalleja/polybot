"""Join optional ESPN context and recorder snapshots to canonical NBA game IDs."""

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from ..stats import normalize, team

# The two feeds use alternate forms of these names. Require the NBA ID on this game roster.
ALIASES = {"alexandresarr": "1642259", "nicolasclaxton": "1629651", "ggjacksonii": "1641713",
           "bobbyportis": "1626171", "bobbyportisjr": "1626171"}

ET = ZoneInfo("America/New_York")


def utc(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("timestamp missing timezone")
    return stamp.astimezone(timezone.utc)


def matchup(day, codes):
    return day, frozenset(codes)


def game_index(db):
    games = {}
    for row in db.execute("SELECT season, game_id, game_date, tipoff_utc, home, away FROM games").fetchall():
        season, game_id, day, start, home, away = row
        key = matchup(day, (home, away))
        if key in games:
            raise ValueError(f"Ambiguous matchup: {key}")
        games[key] = (season, game_id, start, home, away)
    return games


def game_line(season, game_id, source, provider, stage, home_spread, total, observed_at=None):
    home_total = away_total = None
    if home_spread is not None and total is not None:
        home_total = (total - home_spread) / 2
        away_total = (total + home_spread) / 2
    return (season, game_id, source, provider, stage, home_spread, total,
            home_total, away_total, observed_at)


def lines(season, game_id, odds):
    """Open/close labels alone cannot establish a pregame observation time."""
    for provider in odds:
        for stage in ("open", "close"):
            spread = provider.get("pointSpread", {}).get("home", {}).get(stage, {}).get("line")
            total = provider.get("total", {}).get("over", {}).get(stage, {}).get("line")
            if spread is None and total is None:
                continue
            try:
                home_spread = float(spread) if spread is not None else None
                game_total = float(str(total).lstrip("oO")) if total is not None else None
            except ValueError:
                continue
            yield game_line(season, game_id, "ESPN", provider.get("provider", {}).get("name"),
                            stage, home_spread, game_total)


def espn_match(data, games):
    competition = data["header"]["competitions"][0]
    if competition["status"]["type"]["name"] != "STATUS_FINAL":
        return None
    start = utc(competition["date"])
    aliases = {"WSH": "WAS", "UTAH": "UTA"}
    sides = {c["homeAway"]: team(c["team"]["abbreviation"]) for c in competition["competitors"]}
    sides = {side: aliases.get(code, code) for side, code in sides.items()}
    game = games.get(matchup(start.astimezone(ET).date(), sides.values()))
    if game is None or (sides["home"], sides["away"]) != game[3:]:
        return None
    last = (data.get("plays") or [{}])[-1]
    completed = None
    if last.get("wallclock") and last.get("type", {}).get("text") in ("End Game", "End Period"):
        final = utc(last["wallclock"])
        if game[2] < final < game[2] + timedelta(hours=8):
            completed = final
    return game, completed


def enrich(db, archive, seasons, games):
    """Consume cached finals only. Current ESPN injury lists are deliberately ignored."""
    updates, odds = {}, []
    for season in seasons:
        for kind in (2, 3):
            if not (archive.root / "raw/schedule" / f"{season}-{kind}-1.json.gz").exists():
                continue
            for espn_id in archive.schedule(season, kind):
                if not (archive.root / "raw/espn" / f"{espn_id}.json.gz").exists():
                    continue
                data = archive.summary(espn_id)
                match = espn_match(data, games)
                if match is None:
                    continue
                (year, game_id, _, _, _), completed = match
                if game_id in updates:
                    raise ValueError(f"Duplicate ESPN mapping: {game_id}")
                updates[game_id] = (espn_id, completed, game_id)
                odds.extend(lines(year, game_id, data.get("pickcenter", [])))
    if updates:
        db.executemany("UPDATE games SET espn_game_id=?, completed_at=? WHERE game_id=?", list(updates.values()))
    if odds:
        db.executemany("INSERT INTO game_lines VALUES (?,?,?,?,?,?,?,?,?,?)", odds)


def players_by_game(db):
    players = defaultdict(list)
    for game_id, player_id, name, code in db.execute(
            "SELECT game_id, player_id, player, team FROM player_games").fetchall():
        keys = {normalize(name)} | {alias for alias, pid in ALIASES.items() if pid == player_id}
        for key in keys:
            players[game_id, key].append((player_id, code))
    return players


def unique_player(players, game_id, name, code=None):
    matches = [pid for pid, side in players[game_id, normalize(name)] if not code or side == code]
    return matches[0] if len(matches) == 1 else None


def snapshots(db, path, games, players):
    """Import timestamped observations from a local copy of the quotes branch."""
    lines_seen, availability, prices = set(), set(), set()
    for file in sorted(path.glob("*.jsonl")):
        with file.open(encoding="utf-8") as stream:
            for raw in stream:
                row = json.loads(raw)
                stamp = utc(row["captured_at"])
                day = utc(row["game_start_utc"]).astimezone(ET).date()
                game = games.get(matchup(day, (row.get("team"), row.get("opponent"))))
                if game is None or stamp >= game[2]:
                    continue
                year, game_id, start, home, _ = game
                player_id = unique_player(players, game_id, row["player"], row["team"])
                if player_id and row.get("availability"):
                    source = row["availability"]
                    observed = utc(source["observed_at"])
                    if observed <= stamp:
                        for injury in source.get("injuries") or [source]:
                            published = utc(injury["source_at"]) if injury.get("source_at") else None
                            if published is None or published <= observed:
                                availability.add((year, game_id, player_id, row["team"], injury["status"],
                                                  None, "ESPN roster", published, observed, False))
                odds = row.get("espn", {})
                if odds.get("observed_at") and utc(odds["observed_at"]) <= stamp:
                    label = odds.get("spread_label") or ""
                    spread = odds.get("spread")
                    if spread is not None and label.split() and team(label.split()[0]) in game[3:]:
                        spread = -abs(spread) if team(label.split()[0]) == home else abs(spread)
                    else:
                        spread = None
                    lines_seen.add(game_line(year, game_id, "ESPN", odds.get("provider"),
                                             row["snapshot"], spread, odds.get("total"), utc(odds["observed_at"])))
                if not row.get("book_error") and not row.get("stale"):
                    prices.add((year, row["venue"], row["market_id"], stamp, None, row["side"],
                                row.get("best_bid"), row.get("best_ask"), None, row.get("depth_usd"), "live book"))
    if availability:
        db.executemany("INSERT INTO availability VALUES (?,?,?,?,?,?,?,?,?)", list(availability))
    if lines_seen:
        db.executemany("INSERT INTO game_lines VALUES (?,?,?,?,?,?,?,?,?,?)", list(lines_seen))
    if prices:
        db.executemany("INSERT INTO exchange_prices VALUES (?,?,?,?,?,?,?,?,?,?,?)", list(prices))
