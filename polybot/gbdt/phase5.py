"""Evaluate frozen forecasts and paper evidence. No orders, model fitting or promotion."""

import argparse
import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from .. import safety
from ..gbdt_model import Model
from ..historical.__main__ import open_dataset
from ..historical.games import utc
from ..historical.sources import Archive
from ..http import SourceError
from . import holdout, metrics, observations, price_sample, replay


class FrozenForecast:
    def __init__(self, row):
        self.p_plays = row["p_plays"]
        self.conditional = row["conditional"]
        self.threshold = row["threshold"]

    def over(self, threshold):
        if threshold != self.threshold:
            raise ValueError("forecast threshold mismatch")
        return self.conditional


def closing_value(pick, close):
    if close is None:
        return None
    return (close if pick["side"] == "over" else 1 - close) - float(pick["entry_price"])


def finish(picks, lookup, closes, estimated):
    for pick in picks:
        key = pick["venue"], pick["market_id"]
        row = lookup[key]
        result = row["payout"]
        pick["payout"] = None if result is None else result if pick["side"] == "over" else 1 - result
        if estimated:
            pick["clv"] = closing_value(pick, row["close_mid"])
        else:
            book = closes.get((*key, pick["side"]))
            pick["clv"] = None
            if book and utc(book["game_start_utc"]) == row["tipoff_utc"]:
                bid, ask = book.get("best_bid"), book.get("best_ask")
                if bid is not None and ask is not None and 0 <= bid <= ask <= 1:
                    pick["clv"] = (bid + ask) / 2 - float(pick["entry_price"])
        edge = pick["net_edge"]
        pick["bucket"] = "3–5%" if edge < .05 else "5–10%" if edge < .10 else "10–15%"
    return metrics.breakdown(picks)


def estimated_orders(rows):
    """Historical sensitivity only. The archive lacks depth and timely roster evidence."""
    limits = safety.Limits()
    candidates, skips = [], Counter()
    for row in rows:
        if row["venue"] != "Kalshi" or row["entry_ask"] is None:
            continue
        bid = 2 * row["market"] - row["entry_ask"]
        for side, ask in (("over", row["entry_ask"]), ("under", 1 - bid)):
            candidate = {
                "venue": row["venue"], "side": side, "market_id": row["market_id"],
                "game_id": row["game_id"], "player_id": row["player_id"], "player": row["player"],
                "date": row["game_date"].isoformat(), "threshold": row["threshold"],
                "captured_at": row["entry_at"].isoformat(), "best_ask": round(ask, 6),
                "depth_usd": None, "fees": {"type": "quadratic", "multiplier": 1},
            }
            try:
                quote = safety.price_order(candidate, FrozenForecast(row), limits, estimate=True)
                key = f"Kalshi:{row['market_id']}:{side}"
                candidates.append((key, candidate, quote))
            except (ValueError, SourceError, ArithmeticError) as exc:
                skips[str(exc)] += 1
    # The archive has no cross-day exposure limits. Apply all caps within the Eastern day.
    selected, skips = safety.allocate(candidates, [], None, limits, skips)
    return selected, dict(skips)


def verified_orders(rows, entries):
    """Replay visible books with all Phase 4 checks. Match the market and game first."""
    forecasts, selected, rejected = {}, [], Counter()
    by_time = {}
    for row in rows:
        for side in ("over", "under"):
            book = entries.get((row["venue"], row["market_id"], side))
            if not book:
                continue
            if (row["venue"] == "Polymarket" and
                    (not row.get(side + "_token") or book.get("token_id") != row[side + "_token"])):
                rejected["outcome token mismatch"] += 1
                continue
            if (utc(book["game_start_utc"]) != row["tipoff_utc"] or book["threshold"] != row["threshold"]
                    or book["team"] != row["team"] or book["player"] != row["player"]
                    or (row["espn_game_id"] and row["espn_game_id"] != book["game_id"])):
                rejected["identity mismatch"] += 1
                continue
            quote = {**book, "date": row["game_date"].isoformat(), "game_id": row["game_id"],
                     "player_id": row["player_id"]}
            at = utc(book["captured_at"])
            by_time.setdefault(at, []).append(quote)
            forecasts[row["game_id"], row["player_id"], row["threshold"]] = FrozenForecast(row)
    for at, batch in sorted(by_time.items()):
        candidates = []
        for quote in batch:
            key = (quote["game_id"], quote["player_id"], quote["threshold"])
            try:
                priced = safety.price(quote, forecasts[key], at, safety.Limits())
                candidates.append((f"{quote['venue']}:{quote['market_id']}:{quote['side']}", quote, priced))
            except (KeyError, TypeError, ValueError, SourceError, ArithmeticError) as exc:
                rejected[str(exc)] += 1
        picks, rejected = safety.allocate(candidates, selected, at, safety.Limits(), rejected)
        selected.extend(picks)
    return selected, dict(rejected)


def promotion(verified, comparison, incidents, has_logs):
    totals = verified["overall"]
    difference = comparison.get("log_loss_difference", {}).get("value")
    checks = {
        "500_verified_player_games": totals["player_games"] >= 500,
        "positive_clv": (totals["clv"]["value"] or 0) > 0,
        "positive_fee_inclusive_ev": (totals["expected_roi"]["value"] or 0) > 0,
        "beats_market_log_loss": difference is not None and difference < 0,
        "zero_documented_incidents": has_logs and incidents == 0,
    }
    return {"passed": all(checks.values()), "checks": checks, "paper_only": True}


def evaluate(rows, entries, closes, incidents, has_logs=False):
    lookup = {(row["venue"], row["market_id"]): row for row in rows}
    verified, live_skips = verified_orders(rows, entries)
    estimated, estimate_skips = estimated_orders(rows)
    live = finish(verified, lookup, closes, False)
    history = finish(estimated, lookup, closes, True)
    paired = metrics.compare(rows, ["conditional", "challenger"])
    market = metrics.compare(rows, ["probability", "market"], settlement=True)
    joint = metrics.compare(rows, ["conditional", "challenger", "market"])
    coverage = Counter()
    for row in rows:
        source = row["market_source"] or "unpriceable"
        coverage[row["venue"], source] += 1
    return {
        "forecasts": len(rows), "player_games": len({(r["game_id"], r["player_id"]) for r in rows}),
        "price_coverage": {f"{venue} {source}": n for (venue, source), n in coverage.items()},
        "scoring": metrics.compare(rows, ["conditional"]), "paired_challenger": paired,
        "paired_market_settlement": market, "common_scoring_sample": joint,
        "market_by_source": {source: metrics.compare([r for r in rows if r["market_source"] == source],
                               ["probability", "market"], settlement=True)
                             for source in ("midpoint", "price_history")},
        "verified": live, "estimated": history,
        "unpriceable": {"contracts": sum(r["market"] is None for r in rows), "net_roi": None},
        "estimated_assumptions": "Kalshi candles, quadratic multiplier 1, sufficient depth and timely availability assumed. Historical sensitivity only.",
        "live_skips": live_skips, "estimated_skips": estimate_skips,
        "live_incidents": incidents if has_logs else None,
        "promotion": promotion(live, market, incidents, has_logs),
    }


def live_extension(db, manifest, entries):
    """Supply later recorder slates without reopening the fixed historical test."""
    start = date.fromisoformat(manifest["through"]) + timedelta(days=1)
    keys = {(venue, mid) for venue, mid, _ in entries}
    end = db.execute("SELECT max(game_date) FROM games").fetchone()[0]
    if not keys or end is None or end < start:
        return []
    hashes = holdout.fingerprint(holdout.ROOT)
    if any(hashes[name] != manifest["model_hashes"][name]
           for name in ("model.json", "scoring.txt", "availability.txt", "features.py")):
        raise ValueError("Live replay requires the frozen model and features")
    rows, _ = replay.forecast_markets(db, Model.load(), end, start=start, keys=keys)
    results = replay.outcomes(db)
    for row in rows:
        row["played"], row["points"], row["payout"] = results[row["venue"], row["market_id"]]
    return rows


def audit(path, picks):
    """Require explicit operational results for every verified paper pick."""
    if path is None:
        return None, False
    observed, incidents = set(), 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if any(type(row[key]) is not bool for key in ("stale_data", "bad_fill")):
                raise ValueError("Audit flags must be booleans")
            observed.add((row["venue"], str(row["market_id"]), row["side"]))
            incidents += int(row["stale_data"] or row["bad_fill"])
    required = {(p["venue"], str(p["market_id"]), p["side"]) for p in picks}
    return incidents, bool(required) and required <= observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quotes", type=Path, default=Path("tracking/quotes"))
    parser.add_argument("--ops-log", type=Path, help="JSONL incident audit for verified picks")
    args = parser.parse_args()
    manifest, skipped, rows = holdout.read()
    entries, closes, incidents = observations.snapshots(args.quotes)
    with open_dataset() as db:
        sample = list(price_sample.plan(db))
        observations.attach_prices(rows, observations.historic_prices(db, Archive()))
        extension = live_extension(db, manifest, entries)
        if entries:
            tokens = db.execute("SELECT market_id, over_token, under_token FROM exchange_markets WHERE venue='Polymarket'").fetchall()
            by_id = {mid: (over, under) for mid, over, under in tokens}
            for row in rows:
                if row["venue"] == "Polymarket" and row["market_id"] in by_id:
                    row["over_token"], row["under_token"] = by_id[row["market_id"]]
    report = evaluate(rows, entries, closes, incidents)
    if entries:
        verified, skips = verified_orders(rows + extension, entries)
        lookup = {(r["venue"], r["market_id"]): r for r in rows + extension}
        report["verified"] = finish(verified, lookup, closes, False)
        report["live_skips"] = skips
        audit_count, complete = audit(args.ops_log, verified)
        report["live_incidents"] = audit_count
        report["promotion"] = promotion(report["verified"], report["paired_market_settlement"],
                                        incidents + (audit_count or 0), complete)
    report["live_extension_forecasts"] = len(extension)
    report["live_extension_scoring"] = metrics.compare(extension, ["conditional", "challenger"])
    report["price_sample"] = {
        "requested": len(sample), "retrieved": sum((Archive().root / "raw/evaluation" / (item[0] + ".json.gz")).exists() for item in sample),
        "source": "one contract per venue and game day, with recent Kalshi batches up to 40 markets",
    }
    report["live_entry_snapshots"] = len(entries)
    report["live_closing_snapshots"] = len(closes)
    report["recorder_incidents"] = incidents if entries or closes or incidents else None
    report.update(manifest=manifest, skipped_contracts=skipped)
    output = holdout.ROOT / "evaluation.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"forecasts": report["forecasts"], "price_coverage": report["price_coverage"],
                      "promotion": report["promotion"], "report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
