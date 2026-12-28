"""Measure simultaneous complementary asks across venues using recorder snapshots."""

import argparse
import json
from collections import defaultdict
from datetime import timedelta
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path

from .. import kalshi, ledger, markets
from ..historical.context import ROOT
from ..historical.games import utc
from ..stats import normalize


def net_gap(kal, poly):
    """Match equal quantities within both best asks and the $10 per-leg paper budget."""
    k, p = (ledger.number(r["best_ask"]) for r in (kal, poly))
    if not (0 < k < 1 and 0 < p < 1):
        raise ValueError("invalid ask")
    if kal["fees"]["type"] not in ("quadratic", "quadratic_with_maker_fees"):
        raise ValueError("unknown Kalshi schedule")
    mult = ledger.number(kal["fees"]["multiplier"])
    if mult < 0:
        raise ValueError("negative multiplier")
    rate = markets.fee_rate({"fee_enabled": poly["fees"]["enabled"], "fee_schedule": poly["fees"]["schedule"]})
    minimum = ledger.number(poly["min_order_size"])
    if minimum <= 0:
        raise ValueError("minimum missing")
    size = min(ledger.number(kal["depth_usd"]) / k, ledger.number(poly["depth_usd"]) / p,
               ledger.BUDGET / k, ledger.BUDGET / p)
    shares = int(size.to_integral_value(rounding=ROUND_FLOOR))
    while shares >= max(1, minimum):
        k_cost = k * shares + kalshi.fee_for_order(shares, k, mult)
        p_cost = p * shares + markets.fee_for_order(shares, p, rate)
        if max(k_cost, p_cost) <= ledger.BUDGET:
            return float(1 - (k_cost + p_cost) / shares)
        shares -= 1
    raise ValueError("insufficient depth")


def scan(path):
    groups = defaultdict(list)
    files = sorted(Path(path).glob("*.jsonl"))
    for file in files:
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("book_error") or row.get("late") or row.get("stale"):
                    continue
                if not row.get("team") or not row.get("espn_player_id"):
                    continue
                if row.get("venue") not in ("Kalshi", "Polymarket") or row.get("side") not in ("over", "under"):
                    continue
                at = utc(row["captured_at"])
                if at >= utc(row["game_start_utc"]):
                    continue
                if row["venue"] == "Polymarket" and not row.get("book_at"):
                    continue
                if row.get("book_at") and not timedelta(0) <= at - utc(row["book_at"]) <= timedelta(minutes=15):
                    continue
                key = (row["game_id"], row["espn_player_id"], normalize(row["player"]), row["team"], row["threshold"])
                groups[key, row["target_at"]].append(row)
    gaps, checked, positive, rejected = defaultdict(list), 0, 0, 0
    for (contract, _), rows in groups.items():
        for side in ("over", "under"):
            kal = [x for x in rows if x["venue"] == "Kalshi" and x["side"] == side]
            poly = [x for x in rows if x["venue"] == "Polymarket" and x["side"] != side]
            if len(kal) != 1 or len(poly) != 1:
                continue
            a, b = utc(kal[0]["captured_at"]), utc(poly[0]["captured_at"])
            if abs(a - b) > timedelta(seconds=60):
                continue
            try:
                gap = net_gap(kal[0], poly[0])
            except (ValueError, TypeError, KeyError, ArithmeticError, ledger.SourceError):
                rejected += 1
                continue
            checked += 1
            positive += int(gap > 0)
            gaps[contract, side].append((max(a, b), gap))
    # A span between snapshots is evidence of recurrence, not uninterrupted availability.
    spans = []
    for points in gaps.values():
        first = None
        for at, gap in sorted(points):
            if gap <= 0:
                first = None
            elif first is None:
                first = at
            else:
                spans.append((at - first).total_seconds())
    return {"files": len(files), "matched_sides": checked, "insufficient_quotes": rejected,
            "positive_after_fees": positive, "frequency": positive / checked if checked else None,
            "longest_observed_span_seconds": max(spans, default=None),
            "continuous_duration": None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quotes", type=Path, default=Path("tracking/quotes"))
    args = parser.parse_args()
    report = scan(args.quotes)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "discrepancy.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
