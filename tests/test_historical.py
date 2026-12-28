import csv
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

try:
    import duckdb
except ImportError:
    duckdb = None

from polybot.historical import cutoffs, exchanges, games, nba


@unittest.skipUnless(duckdb, "Install polybot/historical/requirements.txt for offline tests")
class HistoricalTests(unittest.TestCase):
    def setUp(self):
        from polybot.historical.__main__ import database
        self.db = database()
        self.addCleanup(self.db.close)
        self.tip = datetime(2026, 3, 9, 0, 30, tzinfo=timezone.utc)

    def game(self, game_id, start, end=None, reconciled=True):
        self.db.execute("""
            INSERT INTO games (season,game_id,game_date,tipoff_utc,completed_at,season_type,
                               home_id,away_id,home,away,home_pts,away_pts,score_reconciled)
            VALUES (2026,?,?,?,?, 'regular', '1','2','BOS','CLE',90,80,?)
        """, [game_id, start.astimezone(games.ET).date(), start, end, reconciled])
        self.db.execute("""
            INSERT INTO player_games (season,game_id,player_id,player,team_id,team,opponent,home,played,pts)
            VALUES (2026,?, '11','Player','1','BOS','CLE',true,true,24)
        """, [game_id])

    def test_history_requires_a_completed_game_before_cutoff(self):
        at = self.tip - timedelta(hours=1)
        self.game("target", self.tip)
        self.game("prior", self.tip - timedelta(days=1))
        self.game("early", self.tip - timedelta(hours=5), at - timedelta(seconds=1))
        self.game("at-cutoff", self.tip - timedelta(hours=4), at)
        self.game("unknown-end", self.tip - timedelta(hours=3))
        self.game("bad-score", self.tip - timedelta(days=3), reconciled=False)
        self.game("future", self.tip + timedelta(days=1))
        rows = cutoffs.history(self.db, "target", "11")
        self.assertEqual([r[0] for r in rows], ["prior", "early"])
        self.assertEqual(cutoffs.cutoff(self.db, "target"), at)

    def test_pregame_joins_exclude_future_and_postgame_information(self):
        self.game("target", self.tip)
        at = self.tip - timedelta(hours=1)
        early = at - timedelta(minutes=1)
        for stamp in (None, early, at, self.tip):
            line = games.game_line(2026, "target", "ESPN", "book", "close", -4, 220, stamp)
            self.db.execute("INSERT INTO game_lines VALUES (?,?,?,?,?,?,?,?,?,?)", line)
        for reported, observed, postgame in [(early, early, False), (at, early, False),
                                             (early, at, False), (early, early, True), (None, None, False)]:
            self.db.execute("""
                INSERT INTO availability VALUES (2026,'target','11','BOS','out',NULL,'ESPN',?,?,?)
            """, [reported, observed, postgame])
        self.db.execute("""
            INSERT INTO exchange_markets (season,game_id,player,venue,market_id,threshold,opened_at)
            VALUES (2026,'target','Player','Kalshi','m',25,?)
        """, [early])
        for stamp in (early, at, self.tip):
            self.db.execute("""
                INSERT INTO exchange_prices VALUES (2026,'Kalshi','m',?,60,'over',.40,.42,NULL,NULL,'candle')
            """, [stamp])
        context = cutoffs.context(self.db, "target")
        self.assertEqual(context["lines"], [(-4, 220, 112, 108, early)])
        self.assertEqual(len(context["availability"]), 1)
        self.assertEqual(len(context["prices"]), 1)

    def test_calendar_splits_hold_whole_eastern_days(self):
        self.game("one", self.tip)
        self.game("two", self.tip - timedelta(hours=1))
        self.game("three", self.tip + timedelta(days=1))
        splits = dict(cutoffs.date_splits(self.db, date(2026, 3, 8), date(2026, 3, 9)))
        self.assertEqual(splits, {"one": "validation", "two": "validation", "three": "test"})

    def test_nba_import_dnp_zero_unknown_and_exhibition(self):
        from polybot.historical.__main__ import coverage, export, open_dataset
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            with (directory / "Games.csv").open("w", newline="") as out:
                writer = csv.writer(out)
                writer.writerow("gameId gameDateTimeEst gameType hometeamId awayteamId hometeamName awayteamName homeScore awayScore arenaName gameLabel seriesGameNumber".split())
                writer.writerow(["42500001", "2026-05-01 20:00:00", "Playoffs", 1610612738,
                                 1610612739, "Celtics", "Cavaliers", 10, 8, "Arena", "Round 1", "Game 1"])
                writer.writerow(["32500001", "2026-02-15 20:00:00", "All-Star Game", 0, 0, "A", "B", 1, 2, "", "", ""])
            with (directory / "PlayerStatistics.csv").open("w", newline="") as out:
                writer = csv.writer(out)
                writer.writerow("gameId personId firstName lastName playerteamName playerteamId home numMinutes comment points fieldGoalsAttempted threePointersAttempted freeThrowsAttempted turnovers reboundsTotal assists steals blocks foulsPersonal".split())
                for pid, name, mins, note, points in [(1, "Celtics", 20, "", 10),
                        (2, "Cavaliers", 24, "", 8), (3, "Celtics", 3, "", 0),
                        (4, "Celtics", None, "DNP - Coach", 0), (5, "Celtics", None, "", 0)]:
                    writer.writerow([42500001, pid, "Test", pid, name, None, int(name == "Celtics"),
                                     mins, note, points] + [0] * 9)
            nba.load(self.db, directory, [2026])
            report = coverage(self.db, {})
            self.assertEqual(report["seasons"][2026]["playoffs"], 1)
            self.assertEqual(report["seasons"][2026]["mismatches"], 0)
            export(self.db, directory, report)
            with open_dataset(directory) as db:
                self.assertEqual(db.execute("SELECT played,pts FROM player_games ORDER BY player_id").fetchall(),
                                 [(True, 10), (True, 8), (True, 0), (False, None), (None, None)])
                self.assertEqual(db.execute("SELECT count(*) FROM availability WHERE postgame").fetchone()[0], 2)


class ExchangeTests(unittest.TestCase):
    def test_polymarket_settlement_uses_outcome_labels(self):
        market = {"sportsMarketType": "points", "closed": True, "id": "1",
                  "question": "Nikola Jokić: Points Over 29.5", "outcomes": '["No","Yes"]',
                  "clobTokenIds": '["n","y"]', "outcomePrices": '["1","0"]', "umaResolutionStatus": "resolved"}
        event = {"slug": "nba-den-cha-2025-12-07"}
        result = exchanges.poly_contract(event, market)
        self.assertEqual((result["threshold"], result["over_token"], result["yes_payout"]), (30, "y", 0))
        market["umaResolutionStatus"] = "pending"
        self.assertIsNone(exchanges.poly_contract(event, market)["yes_payout"])

    def test_price_intervals_must_finish_before_tip(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        t = int(start.timestamp())
        archive = Mock()
        archive.fetch.return_value = {"data": [
            {"timestamp": t-120, "resolution_seconds": 60, "price": .4},
            {"timestamp": t-60, "resolution_seconds": 60, "price": .5},
            {"timestamp": t-10, "resolution_seconds": 0, "price": 1},
        ]}
        market = {"venue": "Polymarket", "market_id": "1", "over_token": "y", "under_token": "n"}
        results = list(exchanges.observations(archive, market, start))
        self.assertEqual(len(results), 2)
        self.assertTrue(all(p[0] == start - timedelta(minutes=1) for p in results))

    def test_ambiguous_names_stay_unmatched(self):
        players = {("game", "sam"): [("1", "CLE"), ("2", "BOS")]}
        self.assertIsNone(games.unique_player(players, "game", "Sam"))
        self.assertEqual(games.unique_player(players, "game", "Sam", "CLE"), "1")

    def test_primary_polymarket_lines_require_both_listings_before_tip(self):
        day = date(2026, 1, 1)
        tip = datetime(2026, 1, 2, 0, tzinfo=timezone.utc)
        index = {games.matchup(day, ("BOS", "CLE")): (2026, "id", tip, "BOS", "CLE")}
        event = {"title": "Cavaliers vs. Celtics", "slug": "nba-cle-bos-2026-01-01", "markets": [
            {"sportsMarketType": "spreads", "groupItemThreshold": "1", "line": -4.5,
             "startDate": "2026-01-01T14:00:00Z", "outcomes": '["Cavaliers", "Celtics"]'},
            {"sportsMarketType": "totals", "groupItemThreshold": "2", "line": 225.5,
             "startDate": "2026-01-01T15:00:00Z"},
        ]}
        line = exchanges.listed_lines(event, index)
        self.assertEqual(line[5:9], (4.5, 225.5, 110.5, 115.0))
        self.assertEqual(line[-1], datetime(2026, 1, 1, 15, tzinfo=timezone.utc))
        event["markets"][1]["startDate"] = tip.isoformat()
        self.assertIsNone(exchanges.listed_lines(event, index))

    def test_kalshi_historical_structured_strike_and_fractional_payout(self):
        market = {"event_ticker": "KXNBAPTS-25NOV18GSWORL", "status": "finalized",
                  "title": "Draymond Green records 10+ points", "floor_strike": 9.5,
                  "rules_primary": "If Draymond Green enters the game and records 10+ points in a game",
                  "ticker": "test", "open_time": "2025-11-18T07:59:00Z", "result": "scalar",
                  "settlement_value_dollars": ".42"}
        result = exchanges.kalshi_contract(market)
        self.assertEqual((result["teams"], result["threshold"], result["yes_payout"]),
                         ({"GSW", "ORL"}, 10, .42))
        market["floor_strike"] = 10
        self.assertIsNone(exchanges.kalshi_contract(market))
