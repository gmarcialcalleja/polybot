"""Paper entry rules for gbdt_v3.0. All edge thresholds are per $1 of payout."""

from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal

from . import ledger, markets
from .historical.games import utc
from .http import SourceError


@dataclass(frozen=True)
class Limits:
    min_edge: Decimal = Decimal("0.03")
    max_edge: Decimal = Decimal("0.15")
    max_age: timedelta = timedelta(minutes=30)
    player_game: Decimal = Decimal("10")
    game: Decimal = Decimal("20")
    day: Decimal = Decimal("50")

    def __post_init__(self):
        if not 0 <= self.min_edge < self.max_edge <= 1 or self.max_age <= timedelta(0):
            raise ValueError("Invalid edge or freshness limits")
        if min(self.player_game, self.game, self.day) < 0:
            raise ValueError("Negative exposure limit")


def fresh(value, at, limits, source):
    if not value:
        raise ValueError(f"missing {source} timestamp")
    age = at - utc(value)
    if age < timedelta(0) or age > limits.max_age:
        raise ValueError(f"stale or future {source}")


def check_snapshot(row, at, limits):
    """The ESPN roster observation covers a healthy player with an empty injury list."""
    if at >= utc(row["game_start_utc"]):
        raise ValueError("tipoff reached")
    if row.get("book_error") or row.get("stale") or row.get("late"):
        raise ValueError("invalid, stale or late book")
    fresh(row.get("captured_at"), at, limits, "quote")
    if row["venue"] == "Polymarket" or row.get("book_at"):
        fresh(row.get("book_at"), at, limits, "book")
    roster = row.get("availability") or {}
    fresh(roster.get("observed_at"), at, limits, "roster")
    if not markets.available({"status": roster.get("status") or "", "injuries": roster["injuries"]}):
        raise ValueError("unconfirmed availability")
    for injury in roster["injuries"]:
        fresh(injury.get("source_at"), at, limits, "injury")
        if utc(injury["source_at"]) > utc(roster["observed_at"]):
            raise ValueError("injury update after roster observation")
    odds = row.get("espn") or {}
    if odds.get("spread") is not None or odds.get("total") is not None:
        fresh(odds.get("observed_at"), at, limits, "game line")
    else:
        lines = row.get("polymarket_lines") or {}
        if not lines:
            raise ValueError("missing game line")
        for line in lines.values():
            fresh(line.get("updated_at"), at, limits, "game line")
    bid, ask = ledger.number(row["best_bid"]), ledger.number(row["best_ask"])
    if not 0 <= bid <= ask < 1 or ask == 0:
        raise ValueError("invalid or crossed book")
    if row.get("depth_usd") is None:
        raise ValueError("missing depth")
    if row["venue"] == "Polymarket" and (not row.get("token_id") or not row.get("min_order_size")):
        raise ValueError("missing token or order minimum")


def probabilities(forecast, venue, side, threshold):
    """Return the scoring probability and conservative expected payout per share."""
    if side not in ("over", "under") or type(threshold) is not int or threshold <= 0:
        raise ValueError("invalid points contract")
    plays = ledger.number(forecast.p_plays)
    over = ledger.number(forecast.over(threshold))
    if not 0 <= plays <= 1 or not 0 <= over <= 1:
        raise ValueError("invalid forecast")
    conditional = over if side == "over" else 1 - over
    if venue == "Polymarket":
        payout = plays * over if side == "over" else 1 - plays * over
        return payout, payout
    if venue == "Kalshi":
        # DNP settlement is a fair price. Use the lower bound for the entry decision.
        return conditional, plays * conditional
    raise ValueError("unsupported exchange")


def price(row, forecast, at, limits):
    check_snapshot(row, at, limits)
    return price_order(row, forecast, limits)


def price_order(row, forecast, limits, *, estimate=False):
    """Price a validated live order or a historical sensitivity scenario."""
    venue, side = row["venue"], row["side"]
    probability, payout = probabilities(forecast, venue, side, row["threshold"])
    fees = row["fees"]
    order = ledger.size_bet({
        "venue": venue, "price": row["best_ask"], "depth_usd": row["depth_usd"],
        "minimum_shares": row.get("min_order_size") or 0, "fee_type": fees.get("type"),
        "fee_multiplier": fees.get("multiplier"), "fee_enabled": fees.get("enabled"),
        "fee_schedule": fees.get("schedule"),
    }, require_depth=not estimate)
    ask = ledger.number(order["entry_price"])
    cost = ledger.number(order["spent_usd"]) / ledger.number(order["shares"])
    edge = payout - cost
    if probability - ask > limits.max_edge:
        raise ValueError("edge exceeds cap")
    if edge <= limits.min_edge:
        raise ValueError("insufficient net edge")
    return {**order, "model_probability": float(probability), "p_plays": forecast.p_plays,
            "p_over_if_played": forecast.over(row["threshold"]), "net_edge": float(edge),
            "expected_roi": float(edge / cost), "expected_payout_floor": float(payout),
            "dnp_policy": "fair_price_lower_bound" if venue == "Kalshi" else "no_wins"}


def select(rows, forecasts, existing, at, limits=Limits()):
    """Rank across both venues. Settled and pending stakes both count toward daily limits."""
    candidates, rejected = [], Counter()
    for row in rows:
        try:
            game, player = row["game_id"], row["player_id"]
            quote = price(row, forecasts[game, player], at, limits)
            key = f"{row['venue']}:{row['market_id']}:{row['side']}"
            candidates.append((key, row, quote))
        except (KeyError, ValueError, TypeError, ArithmeticError, SourceError) as exc:
            rejected[str(exc)] += 1
    return allocate(candidates, existing, at, limits, rejected)


def allocate(candidates, existing, at, limits, rejected):
    exposure = Counter()
    keys = set()
    for bet in existing:
        keys.add(bet["key"])
        spend = ledger.number(bet["spent_usd"])
        for key in (bet["date"], bet["game_id"], (bet["game_id"], bet["player_id"])):
            exposure[key] += spend
    selected = []
    for key, row, quote in sorted(candidates, key=lambda x: (-x[2]["net_edge"], x[0])):
        game, player = row["game_id"], row["player_id"]
        day = row["date"]
        spend = ledger.number(quote["spent_usd"])
        caps = ((day, limits.day), (game, limits.game), ((game, player), limits.player_game))
        if key in keys:
            rejected["already recorded"] += 1
        elif any(exposure[k] + spend > cap for k, cap in caps):
            rejected["exposure cap"] += 1
        else:
            for k, _ in caps:
                exposure[k] += spend
            keys.add(key)
            selected.append({**quote, "key": key, "date": day, "game_id": game, "player_id": player,
                             "market_id": row["market_id"], "venue": row["venue"], "side": row["side"],
                             "player": row["player"], "threshold": row["threshold"],
                             "token": row.get("token_id"), "quote_at": row["captured_at"],
                             "recorded_at": at.isoformat() if at is not None else None,
                             "quote_snapshot": row, "status": "pending",
                             "result": None, "payout_usd": None, "net_profit_usd": None})
    return selected, rejected
