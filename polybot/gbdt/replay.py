"""Frozen exchange-era forecasts. Results enter only after the modeled cutoff."""

import re
from collections import Counter, defaultdict
from datetime import timedelta

from .. import challenger
from .features import HOLDOUT_START, History, benchmark, fixtures


def rule_error(venue, rules, threshold):
    if not rules:
        return "missing rules"
    if venue == "Kalshi":
        if "fair price" not in rules.lower() and "fair market price" not in rules.lower():
            return "unconfirmed DNP rule"
    elif venue == "Polymarket":
        values = {float(x) for x in re.findall(r"\b(\d+(?:\.\d+)?)\s+points\b", rules, re.I)}
        if values != {threshold - .5}:
            return "conflicting thresholds"
        if not re.search(r'does not take the court at any point,\s+the market will resolve "No"', rules, re.I):
            return "unconfirmed DNP rule"
    else:
        return "unsupported exchange"
    return None


def markets(db, end, start=HOLDOUT_START):
    columns = db.execute("""
        SELECT m.venue, m.market_id, m.game_id, m.player_id, m.player, m.threshold, m.opened_at,
               m.rules, g.game_date, g.tipoff_utc, g.espn_game_id, g.home, g.away, m.over_token, m.under_token
        FROM exchange_markets m JOIN games g USING (game_id)
        WHERE g.game_date >= ? AND g.game_date <= ? AND g.score_reconciled
        ORDER BY g.tipoff_utc, m.game_id, m.player_id, m.venue, m.market_id
    """, [start, end])
    names = [c[0] for c in columns.description]
    return [dict(zip(names, row)) for row in columns.fetchall()]


def forecast_markets(db, model, end, *, start=HOLDOUT_START, keys=None):
    """Use only prior appearances to establish team. Never feed target roster or results to the model."""
    rejected = Counter()
    by_game = defaultdict(list)
    for market in markets(db, end, start):
        if keys is not None and (market["venue"], market["market_id"]) not in keys:
            continue
        error = rule_error(market["venue"], market["rules"], market["threshold"])
        if not market["opened_at"] or market["opened_at"] >= market["tipoff_utc"] - timedelta(hours=1):
            rejected["not open at cutoff"] += 1
        elif not market["player_id"]:
            rejected["unmatched player"] += 1
        elif error:
            rejected[error] += 1
        else:
            by_game[market["game_id"]].append(market)

    schedule = fixtures(db, end + timedelta(days=1))
    finals = iter(sorted(schedule, key=lambda item: item[0].available_at))
    next_final = next(finals, None)
    history = History()
    targets, vectors, challengers = [], [], []
    for game, _ in schedule:
        if game.game_id not in by_game:
            continue
        while next_final and next_final[0].available_at < game.cutoff:
            history.add(*next_final)
            next_final = next(finals, None)
        grouped = defaultdict(list)
        for row in by_game[game.game_id]:
            grouped[row["player_id"]].append(row)
        for pid, lines in grouped.items():
            prior = history.players[pid].appearances
            if not prior or prior[-1][1].team not in (game.home, game.away):
                rejected["no prior team match"] += len(lines)
                continue
            team = prior[-1][1].team
            vector = history.features(game, pid, team)
            if vector is None:
                rejected["insufficient history"] += len(lines)
                continue
            targets.append((team, lines))
            vectors.append(vector)
            challengers.append(benchmark(prior, game.day))
    predictions = []
    for start in range(0, len(vectors), 1024):
        predictions.extend(model.predict(vectors[start:start + 1024]))
    rows = []
    for (team, lines), forecast, old in zip(targets, predictions, challengers):
        for row in lines:
            k = row["threshold"]
            conditional = forecast.over(k)
            rows.append({**row, "team": team, "p_plays": forecast.p_plays,
                         "conditional": conditional,
                         "probability": conditional * forecast.p_plays if row["venue"] == "Polymarket" else conditional,
                         "challenger": challenger.over_probability(old, k) if old else None})
    return rows, dict(rejected)


def outcomes(db):
    return {(venue, mid): (played, points, payout) for venue, mid, played, points, payout in db.execute("""
        SELECT m.venue, m.market_id, p.played, p.pts, m.yes_payout
        FROM exchange_markets m LEFT JOIN player_games p USING (game_id, player_id)
    """).fetchall()}
