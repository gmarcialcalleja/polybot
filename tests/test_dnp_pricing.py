import unittest
from decimal import Decimal
from unittest.mock import Mock

from polybot import ledger, safety


class PricingTests(unittest.TestCase):
    def test_exchange_specific_no_play_math(self):
        prediction = Mock(p_plays=.8)
        prediction.over.return_value = .6
        self.assertEqual(safety.probabilities(prediction, "Polymarket", "over", 25),
                         (Decimal(".48"), Decimal(".48")))
        self.assertEqual(safety.probabilities(prediction, "Polymarket", "under", 25),
                         (Decimal(".52"), Decimal(".52")))
        self.assertEqual(safety.probabilities(prediction, "Kalshi", "over", 25),
                         (Decimal(".6"), Decimal(".48")))
        self.assertEqual(safety.probabilities(prediction, "Kalshi", "under", 25),
                         (Decimal(".4"), Decimal(".32")))

    def test_no_play_extremes(self):
        prediction = Mock(p_plays=0)
        prediction.over.return_value = .7
        self.assertEqual(safety.probabilities(prediction, "Polymarket", "under", 20)[0], 1)
        self.assertEqual(safety.probabilities(prediction, "Kalshi", "under", 20)[1], 0)

    def test_partial_and_unresolved_settlements(self):
        bet = {"venue": "Kalshi", "market_id": "K", "side": "under"}
        result = {"ticker": "K", "status": "finalized", "result": "scalar",
                  "settlement_value_dollars": ".375"}
        self.assertEqual(ledger.payout_for(bet, result), Decimal(".625"))
        result["status"] = "open"
        self.assertIsNone(ledger.payout_for(bet, result))
        bet.update(venue="Polymarket", market_id="P", token="no")
        result = {"id": "P", "closed": True, "umaResolutionStatus": "resolved",
                  "outcomes": ["Yes", "No"], "clobTokenIds": ["yes", "no"],
                  "outcomePrices": ["0.5", "0.5"]}
        self.assertEqual(ledger.payout_for(bet, result), Decimal(".5"))
        result["umaResolutionStatus"] = "disputed"
        self.assertIsNone(ledger.payout_for(bet, result))
