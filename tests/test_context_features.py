import math
import unittest
from datetime import date, datetime, timedelta, timezone

from polybot.gbdt.features import Fixture, History, Result
from polybot.gbdt_v4.features import environment, latest_team_report, teammate_features
from polybot.gbdt_v4.discrepancy import net_gap
from polybot.historical.context import closing_line


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 2, 21, 1, tzinfo=timezone.utc)
        self.cutoff = self.start - timedelta(hours=1)

    def test_signed_lines_and_missingness(self):
        row = {"date": "2026-02-20", "season": "2026", "home": "wsh", "away": "utah",
               "whos_favored": "home", "spread": "4.5", "total": "221.5"}
        index = {(2026, "2026-02-20", "WAS", "UTA"): "game"}
        line = closing_line(row, index)
        self.assertEqual(environment(line[5:9], True), (-4.5, 4.5, 221.5, 113, 108.5))
        self.assertEqual(environment(line[5:9], False), (4.5, 4.5, 221.5, 108.5, 113))
        self.assertIsNone(line[-1])
        self.assertIsNone(closing_line({**row, "home": "utah", "away": "wsh"}, index))
        self.assertIsNone(closing_line({**row, "total": ""}, index))
        self.assertTrue(all(math.isnan(x) for x in environment(None, True)))

    def test_report_strict_cutoff_and_whole_team_replacement(self):
        early = self.cutoff - timedelta(seconds=1)
        records = [(early - timedelta(hours=1), "1", "Out", "Old"),
                   (early, "2", "Out", "New"), (early, "3", "Questionable", "Other"),
                   (self.cutoff, "2", "Available", "New"),
                   (self.cutoff + timedelta(seconds=1), "3", "Out", "Future"),
                   (None, "4", "Out", "Unknown")]
        self.assertEqual(latest_team_report(records, self.cutoff), (("2", "New"),))
        self.assertIsNone(latest_team_report(records + [(early, None, "NOT SUBMITTED", None)], self.cutoff))
        self.assertIsNone(latest_team_report(records[-2:], self.cutoff))

    def test_teammate_role_sum_excludes_self_and_uses_only_past_games(self):
        history = History()
        for n in [2, 1]:
            game = Fixture(str(n), date(2026, 2, 20 - n), self.start - timedelta(days=n),
                           2026, False, "BOS", "CLE")
            history.add(game, [Result("1", "BOS", True, 50, 40, 30, 6, 5, 3),
                               Result("2", "BOS", True, 10 * n, 20 * n, 10, 3, 4, 2)])
        values = teammate_features([("1", "Self"), ("2", "Other"), ("2", "Other"), (None, "Unknown")],
                                   history, "BOS", "1")
        self.assertEqual(values, (2, 30, 15, 13.76, 1))
        self.assertEqual(teammate_features([], history, "BOS", "1"), (0, 0, 0, 0, 0))
        self.assertTrue(math.isnan(teammate_features(None, history, "BOS", "1")[0]))

    def test_cross_exchange_fees_and_depth(self):
        kal = {"best_ask": .49, "depth_usd": 20, "fees": {"type": "quadratic", "multiplier": 1}}
        poly = {"best_ask": .49, "depth_usd": 20, "min_order_size": 5,
                "fees": {"enabled": True, "schedule": {"rate": .05, "exponent": 1}}}
        self.assertLess(net_gap(kal, poly), 0)
        self.assertGreater(net_gap(kal, {**poly, "best_ask": .40}), 0)
        with self.assertRaises(ValueError):
            net_gap(kal, {**poly, "depth_usd": 1})
