import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from polybot.gbdt.features import COLUMNS as BASE, Fixture, Result
from polybot.gbdt_v5 import minutes
from polybot.gbdt_v5.prepare import replay
from polybot.gbdt_v5.roles import COLUMNS, rust


def game(number):
    tip = datetime(2024, 1, 1, 23, tzinfo=timezone.utc) + timedelta(days=number)
    return Fixture(str(number), tip.date(), tip, 2024, False, "BOS", "CLE")


def player(pid, minutes=20, points=12):
    return Result(pid, "BOS", True, points, minutes, 10, 3, 5, 2)


def features(schedule, starts, rows):
    target = schedule[-1][0]
    x = replay(schedule, starts, {(target.game_id, "BOS"): rows}, {target.game_id: [(0, "a", "BOS")]}, 1)
    return dict(zip(COLUMNS, x[0]))


class RoleTests(unittest.TestCase):
    def test_position_and_minutes_buckets(self):
        past = [(game(1), [player("a"), player("b", 30, 14), player("c", 12), player("d", 31)]),
                (game(2), [player("b", 26, 10)])]
        target = game(3)
        starts = {("1", "a"): "G", ("1", "b"): "G", ("1", "c"): "G", ("1", "d"): "F"}
        rows = [(target.cutoff - timedelta(seconds=1), pid, "Out", pid) for pid in "abcde"]
        x = features(past + [(target, [])], starts, rows + [rows[1]])
        self.assertEqual(x["same_position_out_count"], 2)
        self.assertEqual(x["same_position_out_minutes"], 40)
        self.assertEqual(x["same_position_out_points"], 24)
        self.assertAlmostEqual(x["same_position_out_usage"], 28.4, places=5)
        self.assertEqual(x["high_minutes_out_count"], 2)
        self.assertEqual(x["high_minutes_out_minutes"], 59)
        self.assertEqual(x["bench_out_minutes"], 12)
        self.assertEqual(x["out_unknown_position"], 1)
        self.assertEqual(x["out_unknown_minutes"], 1)

    def test_rust_streak_and_return(self):
        self.assertEqual(rust(5, [1]), (4, 3, 1))
        self.assertEqual(rust(6, [1, 5]), (1, 0, 1))
        self.assertEqual(rust(7, [5, 6]), (1, 0, 0))
        self.assertEqual(rust(4, [1]), (3, 2, 0))
        self.assertEqual(rust(7, [1, 5]), (2, 1, 0))
        self.assertTrue(np.isnan(rust(1, [])[0]))
        schedule = [(game(1), [player("a")])] + [(game(i), []) for i in range(2, 6)]
        self.assertEqual(features(schedule, {}, [])["missed_streak"], 3)
        schedule[-1][1].append(player("a"))
        self.assertEqual(features(schedule + [(game(6), [])], {}, [])["return_game_1_or_2"], 1)

    def test_cutoff_for_every_feature(self):
        target = game(3)
        old = game(1)
        late = game(2)
        late = Fixture(**{**vars(late), "end": target.cutoff})
        past = [(old, [player("a"), player("b")])]
        starts = {("1", "a"): "G", ("1", "b"): "G", ("2", "a"): "F", ("3", "b"): "C"}
        before = target.cutoff - timedelta(seconds=1)
        rows = [(before, "a", "Probable", "a"), (before, "b", "Out", "b")]
        expected = features(past + [(target, [])], starts, rows)
        for stamp in (target.cutoff, target.tip, None, before.replace(tzinfo=None)):
            reports = rows + [(stamp, "a", "Questionable", "a"), (stamp, "b", "Available", "b")]
            actual = features(past + [(late, [player("a", 42)]), (target, [player("b", 54)])], starts, reports)
            np.testing.assert_equal(list(actual.values()), list(expected.values()))
        self.assertEqual(expected["own_probable"], 1)
        self.assertEqual(expected["same_position_out_count"], 1)
        self.assertEqual(expected["same_position_out_minutes"], 20)

    def test_latest_submission_replaces_earlier_list(self):
        target = game(3)
        schedule = [(game(1), [player("a"), player("b")]), (target, [])]
        early = target.cutoff - timedelta(minutes=30)
        late = target.cutoff - timedelta(seconds=1)
        reports = [(early, "b", "Out", "b"), (late, "a", "Available", "a")]
        x = features(schedule, {("1", "a"): "G", ("1", "b"): "G"}, reports)
        self.assertEqual(x["same_position_out_count"], 0)
        self.assertEqual(x["own_active"], 1)
        x = features(schedule, {}, reports + [(late, None, "NOT SUBMITTED", "")])
        self.assertTrue(np.isnan(x["bench_out_count"]))
        self.assertEqual(x["own_unknown"], 1)

    def test_explicit_status_and_missing_team_report(self):
        target = game(3)
        schedule = [(game(1), [player("a")]), (target, [])]
        stamp = target.cutoff - timedelta(minutes=5)
        for status, expected in (("Available", "active"), ("Questionable", "questionable"),
                                 ("NOT SUBMITTED", "unknown")):
            x = features(schedule, {}, [(stamp, "a", status, "a")])
            self.assertEqual(x["own_" + expected], 1)
            self.assertTrue(np.isnan(x["same_position_out_count"]))
        x = features(schedule, {}, [(stamp, "b", "Probable", "b")])
        self.assertEqual(x["own_unknown"], 1)
        self.assertEqual(x["own_active"], 0)


class MinutesTests(unittest.TestCase):
    def test_target_minutes_cannot_change_stage_b_inputs(self):
        dates = np.array([f"{year}-01-01" for year in range(2017, 2024)], dtype="datetime64[D]")
        x = np.full((len(dates), len(minutes.NAMES)), 10., dtype=np.float32)
        x[:, BASE.index("points_per_minute")] = .5
        data = {"day": dates, "x": x, "played": np.ones(len(dates), bool),
                "minutes": np.arange(15., 22.)}

        class Head:
            def __init__(self, value):
                self.value = value

            def predict(self, x, **kwargs):
                return np.full(len(x), self.value)

            def save_model(self, path):
                pass

        def fit(x, y):
            return {name: Head(y.mean() + shift) for name, shift in zip(minutes.HEADS, (0, -4, 4))}

        with TemporaryDirectory() as tmp, patch.object(minutes, "fit", fit), patch("builtins.print"):
            first, _ = minutes.forward(data, Path(tmp))
            for i in range(len(dates)):
                changed = {**data, "minutes": data["minutes"].copy()}
                changed["minutes"][i] = 60
                other, _ = minutes.forward(changed, Path(tmp))
                np.testing.assert_equal(minutes.stage_b(x, first)[:i+1], minutes.stage_b(x, other)[:i+1])
        self.assertEqual(first[1, 0], 15)
        self.assertEqual(first[1, 1], 4)
        self.assertEqual(minutes.stage_b(x, first)[1, -2], 7.5)

    def test_holdout_rejected_before_fitting(self):
        data = {"day": np.array(["2025-08-01"], dtype="datetime64[D]"), "x": None,
                "played": None, "minutes": None}
        with self.assertRaisesRegex(ValueError, "Holdout"):
            minutes.forward(data)
