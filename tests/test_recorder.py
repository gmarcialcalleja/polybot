import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from polybot import recorder
from polybot.http import SourceError


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 12, 29, 1, tzinfo=timezone.utc)
        self.day = self.start.astimezone(recorder.ET).date()
        self.game = {
            "id": "game", "start": self.start, "espn": {"total": 227.5},
            "teams": [{"id": "1", "team": "CLE"}, {"id": "2", "team": "BOS"}],
        }
        self.contract = {"id": "a", "venue": "Kalshi", "player": "Donovan Mitchell",
                         "threshold": 25, "side": "over", "teams": {"CLE", "BOS"},
                         "fee_type": "quadratic", "fee_multiplier": 1.5}
        self.book = {"orderbook_fp": {
            "yes_dollars": [[".41", "10"], [".40", "4"], [".34", "7"], [".35", "8"]],
            "no_dollars": [[".51", "3"], [".52", "4"], [".52", "6"]],
        }}

    def test_kalshi_outcomes_and_thin_depth(self):
        result = recorder.kalshi_book(self.book)
        over, under = result["over"], result["under"]
        self.assertEqual([b["price"] for b in over["bids"]], [.41, .40, .35])
        self.assertEqual(over["asks"][0], {"price": .48, "size": 10})
        self.assertEqual(over["depth_usd"], 4.8)
        self.assertEqual(under["best_bid"], .52)
        self.assertEqual(under["best_ask"], .59)
        self.assertEqual(under["depth_usd"], 5.9)

    def test_polymarket_missing_depth_and_empty_book(self):
        data = {"asset_id": "token", "timestamp": "1798502400000", "min_order_size": "5",
                "asks": [{"price": ".8", "size": "6"}, {"price": ".5"}], "bids": []}
        result = recorder.poly_book(data, "token")
        self.assertEqual(result["best_ask"], .5)
        self.assertIsNone(result["depth_usd"])
        self.assertIsNone(result["best_bid"])
        self.assertEqual(result["min_order_size"], 5)
        self.assertEqual(result["book_at"], "2026-12-29T00:00:00+00:00")
        with self.assertRaises(SourceError):
            recorder.poly_book(data, "other")
        data["asks"] = []
        self.assertIsNone(recorder.poly_book(data, "token")["depth_usd"])

    def test_time_windows_use_eastern_game_day_and_dst(self):
        times = recorder.targets(self.day, self.start)
        self.assertEqual(times["morning"].hour, 14)
        self.assertEqual(times["t_minus_60"], self.start - timedelta(hours=1))
        self.assertEqual(times["t_minus_5"], self.start - timedelta(minutes=5))
        summer = self.day.replace(month=7)
        self.assertEqual(recorder.targets(summer, self.start)["morning"].hour, 13)

    def test_capture_one_kalshi_request_per_market_and_espn_context(self):
        http = Mock()
        http.json.side_effect = [
            {"athletes": [{"displayName": "Donovan Mitchell", "id": "33",
                           "status": {"type": "active"},
                           "injuries": [{"status": "Questionable", "date": "2026-12-28T17:00Z"}]}]},
            {"athletes": []}, self.book,
        ]
        event = {"slug": "nba-cle-bos-2026-12-28", "markets": [
            {"id": "line", "question": "Cavs vs. Celtics O/U 225.5", "sportsMarketType": "totals",
             "line": 225.5, "acceptingOrders": True, "volumeNum": 10},
        ]}
        contracts = [self.contract, {**self.contract, "side": "under"}]
        target = self.start - timedelta(minutes=5)
        with patch.object(recorder, "now", return_value=target), \
                patch.object(recorder, "discover", return_value=([event], contracts, [])):
            rows, errors = recorder.capture(http, self.day, [self.game], "t_minus_5", target)
        self.assertEqual(errors, [])
        self.assertEqual(http.json.call_count, 3)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["team"], "CLE")
        self.assertEqual(rows[0]["opponent"], "BOS")
        self.assertEqual(rows[0]["availability"]["injuries"][0]["source_at"], "2026-12-28T17:00Z")
        self.assertEqual(rows[0]["polymarket_lines"]["totals"]["line"], 225.5)
        self.assertEqual(rows[0]["fees"]["multiplier"], 1.5)
        self.assertEqual(rows[0]["captured_at"], rows[1]["captured_at"])
        self.assertFalse(rows[0]["late"])

    def test_book_failures_are_visible_and_post_tipoff_is_excluded(self):
        http = Mock()
        http.json.side_effect = SourceError("unavailable")
        context = {**self.game, "snapshot": "t_minus_5", "players": {}, "polymarket_lines": {}}
        target = self.start - timedelta(minutes=5)
        with patch.object(recorder, "now", return_value=target + timedelta(seconds=90)):
            rows, errors = recorder.capture_book(http, [self.contract], context, target)
        self.assertTrue(errors)
        self.assertTrue(rows[0]["late"])
        self.assertIsNone(rows[0]["depth_usd"])
        self.assertIsNone(rows[0]["availability"])
        with patch.object(recorder, "now", side_effect=[target, self.start]):
            rows, errors = recorder.capture_book(http, [self.contract], context, target)
        self.assertEqual(rows, [])
        self.assertTrue(errors)

    def test_one_venue_down_keeps_other_quotes(self):
        with patch.object(recorder.markets, "nba_events", side_effect=SourceError("unavailable")), \
                patch.object(recorder.kalshi, "contracts", return_value=[self.contract]):
            _, contracts, errors = recorder.discover(Mock(), self.day)
        self.assertEqual(contracts, [self.contract])
        self.assertTrue(errors)

    def test_append_preserves_existing_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracking/quotes/2026-12-28.jsonl"
            recorder.append(path, [{"snapshot": "morning"}])
            recorder.append(path, [{"snapshot": "t_minus_60"}, {"snapshot": "t_minus_5"}])
            self.assertEqual([json.loads(s)["snapshot"] for s in path.read_text().splitlines()],
                             ["morning", "t_minus_60", "t_minus_5"])

    def test_watch_waits_for_target_and_skips_missed_windows(self):
        clock = [self.start - timedelta(minutes=6)]

        def sleep(seconds):
            clock[0] += timedelta(seconds=seconds)

        with patch.object(recorder, "now", side_effect=lambda: clock[0]), \
                patch.object(recorder.time, "sleep", side_effect=sleep), \
                patch.object(recorder, "scoreboard", return_value={"game": self.game}), \
                patch.object(recorder, "capture", return_value=([], [])) as capture:
            recorder.run(Mock(), 10)
        capture.assert_called_once()
        self.assertEqual(capture.call_args.args[3], "t_minus_5")
        self.assertEqual(capture.call_args.args[4], self.start - timedelta(minutes=5))

    def test_overlapping_runs_preserve_original_and_allow_recovery(self):
        row = {"target_at": "2026-12-29T00:55:00Z", "venue": "Kalshi",
               "market_id": "a", "side": "over", "late": False, "stale": False, "book_error": None}
        other = {**row, "side": "under"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quotes.jsonl"
            recorder.append(path, [row, {**other, "book_error": "unavailable"}])
            self.assertEqual(recorder.new_snapshots(path, [row, other]), [other])
            self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_manual_capture_preserves_both_tokens_and_flags_stale_book(self):
        target = self.start - timedelta(hours=3)
        context = {**self.game, "snapshot": "manual", "players": {}, "polymarket_lines": {}}
        contract = {**self.contract, "venue": "Polymarket", "token": "token",
                    "fee_enabled": True, "fee_schedule": {"rate": 0.05}}
        data = {"asset_id": "token", "timestamp": str(int((target.timestamp() - 1000) * 1000)),
                "asks": [{"price": ".64", "size": "2"}], "bids": []}
        http = Mock()
        http.json.return_value = data
        with patch.object(recorder, "now", return_value=target):
            rows, errors = recorder.capture_book(http, [contract], context, target)
        self.assertFalse(errors)
        self.assertTrue(rows[0]["stale"])
        self.assertEqual(rows[0]["fees"]["schedule"]["rate"], 0.05)
        self.assertEqual(rows[0]["token_id"], "token")
        self.assertEqual(rows[0]["depth_usd"], 1.28)
