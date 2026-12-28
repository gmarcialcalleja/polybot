import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

from polybot import ledger, safety

try:
    from polybot.gbdt import paper
except ImportError:
    paper = None


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.at = datetime(2026, 12, 28, 18, tzinfo=timezone.utc)
        now = self.at.isoformat()
        self.row = {
            "venue": "Kalshi", "market_id": "K", "threshold": 25, "side": "over",
            "game_id": "g", "player_id": "1", "player": "Player", "date": "2026-12-28",
            "captured_at": now, "game_start_utc": (self.at + timedelta(hours=1)).isoformat(),
            "best_bid": .46, "best_ask": .5, "depth_usd": 40,
            "fees": {"type": "quadratic", "multiplier": 1},
            "availability": {"observed_at": now, "status": "active", "injuries": []},
            "espn": {"observed_at": now, "spread": -3.5, "total": 218.5},
        }
        self.pred = Mock(p_plays=.98)
        self.pred.over.return_value = .6
        self.limits = safety.Limits()

    def poly(self):
        return {**self.row, "venue": "Polymarket", "market_id": "P", "token_id": "yes",
                "min_order_size": 5, "book_at": self.at.isoformat(),
                "fees": {"enabled": True, "schedule": {"rate": .05, "exponent": 1}}}

    def test_fee_inclusive_cost_and_spread(self):
        pick = safety.price(self.row, self.pred, self.at, self.limits)
        self.assertEqual(pick["shares"], "19")
        self.assertEqual(Decimal(pick["entry_fee_usd"]), Decimal(".3325"))
        self.assertAlmostEqual(pick["net_edge"], .588 - .5175)
        poly = safety.price(self.poly(), self.pred, self.at, self.limits)
        self.assertAlmostEqual(poly["net_edge"], .588 - .5125, places=5)
        self.assertLessEqual(Decimal(poly["spent_usd"]), 10)
        self.pred.over.return_value = .55
        with self.assertRaisesRegex(ValueError, "net edge"):
            safety.price(self.row, self.pred, self.at, self.limits)
        self.pred.over.return_value = .8
        with self.assertRaisesRegex(ValueError, "exceeds cap"):
            safety.price(self.row, self.pred, self.at, self.limits)

    def test_missing_depth_fees_and_minimum(self):
        for row in [{**self.row, "depth_usd": None}, {**self.row, "depth_usd": 2},
                    {**self.poly(), "min_order_size": 40}, {**self.poly(), "fees": {}},
                    {**self.row, "best_bid": .7}]:
            self.assertRaises((ValueError, safety.SourceError), safety.price, row, self.pred, self.at, self.limits)

    def test_time_and_availability_guards(self):
        stale = (self.at - timedelta(minutes=31)).isoformat()
        future = (self.at + timedelta(seconds=1)).isoformat()
        for row in [{**self.row, "captured_at": stale}, {**self.poly(), "book_at": future},
                    {**self.row, "espn": {**self.row["espn"], "observed_at": stale}},
                    {**self.row, "availability": {**self.row["availability"], "observed_at": stale}},
                    {**self.row, "availability": {**self.row["availability"], "injuries": [
                        {"status": "probable", "source_at": stale}]}},
                    {**self.row, "availability": {**self.row["availability"], "status": "out"}},
                    {**self.row, "game_start_utc": self.at.isoformat()}]:
            with self.assertRaises(ValueError):
                safety.price(row, self.pred, self.at, self.limits)

    def test_cross_venue_and_day_caps_include_prior_settlements(self):
        rows = [self.row, self.poly()]
        for index in range(2, 10):
            rows.append({**self.row, "game_id": str(index // 3), "player_id": str(index),
                         "market_id": str(index)})
        forecasts = {(r["game_id"], r["player_id"]): self.pred for r in rows}
        selected, _ = safety.select(rows, forecasts, [], self.at)
        self.assertEqual(len(selected), 5)
        self.assertEqual(sum(r["player_id"] == "1" for r in selected), 1)
        self.assertTrue(all(sum(r["game_id"] == g for r in selected) <= 2 for g in ("g", "0", "1", "2", "3")))
        for row in selected:
            row["status"] = "settled"
        self.assertEqual(safety.select(rows, forecasts, selected, self.at)[0], [])

    @unittest.skipUnless(paper, "Install polybot/gbdt/requirements.txt")
    def test_conflicting_resolution_threshold_and_token(self):
        row = self.poly()
        market = {"id": "P", "acceptingOrders": True, "outcomes": ["No", "Yes"],
                  "clobTokenIds": ["no", "yes"], "line": 24.5, "gameStartTime": row["game_start_utc"],
                  "feesEnabled": True, "feeSchedule": row["fees"]["schedule"],
                  "description": 'Scores more than 24.5 points. If the player does not take the court at any point, the market will resolve "No".'}
        paper.verify_poly(row, market)
        with self.assertRaisesRegex(ValueError, "thresholds"):
            paper.verify_poly(row, {**market, "description": market["description"] + " More than 27.5 points."})
        with self.assertRaisesRegex(ValueError, "token"):
            paper.verify_poly({**row, "token_id": "no"}, market)

    @unittest.skipUnless(paper, "Install polybot/gbdt/requirements.txt")
    def test_record_replay_and_settle_isolated_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            performance = Path(tmp) / "performance.json"
            rows = [self.row]
            forecasts = {("g", "1"): self.pred}
            with patch.object(paper, "LEDGER", path), patch.object(paper, "PERFORMANCE", performance), \
                    patch.object(paper.recorder, "now", return_value=self.at), \
                    patch.object(paper, "screen", return_value=(rows, forecasts, {})), \
                    patch.object(paper, "SettlementHttp") as http:
                http.return_value.json.return_value = {"market": {"ticker": "K", "status": "open"}}
                self.assertEqual(len(paper.paper_run()["picks"]), 1)
                self.assertFalse(path.exists())
                self.assertEqual(len(paper.paper_run(record=True)["picks"]), 1)
                self.assertEqual(len(paper.paper_run(record=True)["picks"]), 0)
                self.assertEqual(ledger.load(path)["bets"][0]["status"], "pending")
                http.return_value.json.return_value = {"market": {"ticker": "K", "status": "finalized",
                                                            "result": "scalar", "settlement_value_dollars": ".4"}}
                summary = paper.paper_run(settle_only=True)["performance"]
                self.assertEqual(summary["partial_settlements"], 1)
                self.assertAlmostEqual(summary["net_profit_usd"], 19 * .4 - 9.8325)
                self.assertTrue(performance.exists())
