import unittest
from datetime import date, datetime, timedelta, timezone

try:
    from polybot.gbdt import metrics, observations, phase5, replay
except ImportError:
    phase5 = None


@unittest.skipUnless(phase5, "Install polybot/gbdt/requirements.txt")
class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 1, 2, 1, tzinfo=timezone.utc)
        self.row = {"game_id": "g", "player_id": "p", "market_id": "m", "venue": "Kalshi",
                    "game_date": date(2026, 1, 1), "tipoff_utc": self.start,
                    "opened_at": self.start - timedelta(hours=5), "espn_game_id": "e",
                    "threshold": 25, "team": "BOS", "player": "Player",
                    "played": True, "points": 27, "payout": 1, "conditional": .60,
                    "p_plays": .98, "probability": .60, "challenger": .50}

    def test_player_games_equal_weight_even_with_repeated_lines(self):
        a = {**self.row, "conditional": .75}
        b = {**self.row, "game_id": "g2", "conditional": .25}
        result = metrics.compare([a, a, a, b], ["conditional", "challenger"])
        self.assertEqual(result["player_games"], 2)
        self.assertEqual(result["contracts"], 4)
        self.assertAlmostEqual(result["conditional"]["brier"]["value"], (.25**2 + .75**2) / 2)
        self.assertIsNone(result["conditional"]["brier"]["ci_95"])

    def test_snapshot_asof_and_no_trade_price_as_ask(self):
        entry = self.start - timedelta(hours=1)
        prices = {("Kalshi", "m"): [(entry, .46, .50), (entry + timedelta(seconds=1), .9, .95),
                                      (self.start - timedelta(minutes=5), .55, .57),
                                      (self.start - timedelta(minutes=4), .92, .95)]}
        observations.attach_prices([self.row], prices)
        self.assertEqual(self.row["entry_ask"], .50)
        self.assertAlmostEqual(self.row["close_mid"], .56)
        prices["Kalshi", "m"] = [(entry, .50, None)]
        observations.attach_prices([self.row], prices)
        self.assertIsNone(self.row["entry_ask"])
        self.assertEqual(phase5.estimated_orders([self.row])[0], [])

    def test_estimates_do_not_pass_gate_and_no_data_is_null(self):
        entry = self.start - timedelta(hours=1)
        observations.attach_prices([self.row], {("Kalshi", "m"): [(entry, .46, .5),
                                    (self.start - timedelta(minutes=5), .60, .62)]})
        report = phase5.evaluate([self.row], {}, {}, 0)
        self.assertEqual(report["estimated"]["overall"]["picks"], 1)
        self.assertAlmostEqual(report["estimated"]["overall"]["clv"]["value"], .11)
        self.assertIsNone(report["verified"]["overall"]["net_roi"]["value"])
        self.assertFalse(report["promotion"]["passed"])

    def test_verified_depth_and_stale_book(self):
        at = self.start - timedelta(hours=1)
        book = {"game_id": "e", "venue": "Kalshi", "market_id": "m", "side": "over",
                "player": "Player", "team": "BOS", "threshold": 25, "captured_at": at.isoformat(),
                "game_start_utc": self.start.isoformat(), "best_bid": .46, "best_ask": .5,
                "depth_usd": 20, "fees": {"type": "quadratic", "multiplier": 1},
                "availability": {"observed_at": at.isoformat(), "injuries": [], "status": "active"},
                "espn": {"observed_at": at.isoformat(), "spread": -3}}
        key = ("Kalshi", "m", "over")
        picks, _ = phase5.verified_orders([self.row], {key: book})
        self.assertEqual(len(picks), 1)
        self.assertEqual(phase5.verified_orders([self.row], {key: {**book, "depth_usd": None}})[0], [])
        self.assertEqual(phase5.verified_orders([self.row], {key: {**book, "stale": True}})[0], [])

    def test_conflicting_contract_text_excluded(self):
        rules = 'Scores 24.5 points or fewer. Scores more than 27.5 points.'
        self.assertEqual(replay.rule_error("Polymarket", rules, 25), "conflicting thresholds")

    def test_gate_requires_all_evidence(self):
        report = {"overall": {"player_games": 500, "clv": {"value": .02}, "expected_roi": {"value": .03}}}
        comparison = {"log_loss_difference": {"value": -.01}}
        self.assertTrue(phase5.promotion(report, comparison, 0, True)["passed"])
        self.assertFalse(phase5.promotion(report, comparison, 1, True)["passed"])
        self.assertFalse(phase5.promotion(report, comparison, 0, False)["passed"])
        self.assertFalse(phase5.promotion(report, {}, 0, True)["passed"])
