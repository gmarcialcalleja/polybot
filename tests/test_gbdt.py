import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

try:
    import lightgbm
    import numpy as np
except ImportError:
    lightgbm = None

from polybot.gbdt import features


def fixture(day, key="game", end=None):
    start = datetime.combine(day, datetime.min.time(), timezone.utc) + timedelta(hours=22)
    return features.Fixture(key, day, start, day.year, False, "BOS", "CLE", end)


def player(points, team="BOS"):
    return features.Result("1", team, True, points, 25, 8, 3, 4, 2)


class FeatureTests(unittest.TestCase):
    def test_target_outcome_never_enters_features(self):
        day = date(2024, 3, 20)
        past = [(fixture(day - timedelta(days=i), str(i)), [player(10)]) for i in range(5, 0, -1)]
        target = fixture(day)
        with patch.object(features, "fixtures", return_value=past + [(target, [player(9)])]):
            first = list(features.examples(None))[-1]
        with patch.object(features, "fixtures", return_value=past + [(target, [player(72)])]):
            second = list(features.examples(None))[-1]
        self.assertEqual(first.features, second.features)
        self.assertEqual(first.features[features.COLUMNS.index("pts_20")], 10)
        self.assertNotEqual(first.points, second.points)

    def test_unfinished_games_and_exact_cutoff_are_excluded(self):
        day = date(2024, 3, 20)
        target = fixture(day)
        past = [(fixture(day - timedelta(days=i), str(i)), [player(12)]) for i in range(5, 0, -1)]
        early = features.Fixture("early", day, target.tip - timedelta(hours=5), 2024, False,
                                 "BOS", "CLE", target.cutoff)
        with patch.object(features, "fixtures", return_value=past + [(early, [player(70)]), (target, [player(30)])]):
            latest = list(features.examples(None))[-1]
        self.assertEqual(latest.features[features.COLUMNS.index("pts_3")], 12)
        self.assertEqual(latest.features[features.COLUMNS.index("opponent_allowed_10")], 12)

    def test_participation_excludes_unknowns_and_the_incomplete_season(self):
        history = features.History()
        for year in (2021, 2022, 2023):
            game = fixture(date(year, 1, 1))
            history.add(game, [player(0)])
            history.add(game, [features.Result("1", "BOS", None, None, None, None, None, None, None)])
        self.assertEqual(list(history.players["1"].participation), [True, True])
        self.assertEqual(len(history.players["1"].appearances), 3)

    def test_holdout_protected(self):
        with self.assertRaises(ValueError):
            list(features.examples(None, before=date(2026, 1, 1)))


@unittest.skipUnless(lightgbm, "Install polybot/gbdt/requirements.txt")
class ModelTests(unittest.TestCase):
    def test_probability_mass_and_thresholds(self):
        from polybot.gbdt_model import Model, TAIL
        scoring, availability = Mock(), Mock()
        scoring.predict.side_effect = lambda x, **kw: -x[:, -1]
        availability.predict.return_value = np.array([0.0])
        model = Model(scoring, availability, [1, 0], [1, 0], .8)
        row = np.ones(len(features.COLUMNS))
        row[features.COLUMNS.index("pts_20")] = 20
        forecast = model.predict([row])[0]
        self.assertEqual(forecast.p_plays, .5)
        self.assertAlmostEqual(sum(forecast.points), 1)
        self.assertTrue(all(v >= 0 for v in forecast.points))
        self.assertEqual(forecast.over(0), 1)
        self.assertAlmostEqual(forecast.over(25) + forecast.under(25), 1)
        self.assertEqual(forecast.over(TAIL + 1), .8 * forecast.over(TAIL))
        self.assertGreater(forecast.over(25), forecast.over(30))
        with self.assertRaises(ValueError):
            forecast.over(24.5)

    def test_calibration_preserves_threshold_order(self):
        from polybot.gbdt.train import calibrate
        slope, intercept = calibrate([-2, -1, 0, 1, 2], [0, 0, 1, 0, 1])
        self.assertGreater(slope, 0)
        self.assertTrue(np.isfinite(intercept))

    def test_save_reload_and_holdout_guard(self):
        from polybot.gbdt.train import fit, matrix
        from polybot.gbdt_model import Model
        rows = []
        for year in [2019, 2021, 2022]:
            game = fixture(date(year, 1, 1))
            for index in range(400):
                values = [float(index % 23)] * len(features.COLUMNS)
                values[features.COLUMNS.index("pts_sd_20")] = 4
                played = index % 4 != 0
                rows.append(features.Example(game, str(index), tuple(values), played, index % 24 if played else None))
        with tempfile.TemporaryDirectory() as folder:
            model = fit(rows, Path(folder))
            values = matrix(rows[:4])
            before = model.predict(values)
            self.assertEqual(before, Model.load(folder).predict(values))
            rows.append(features.Example(fixture(date(2025, 10, 20)), "1", tuple(values[0]), True, 20))
            with self.assertRaises(ValueError):
                fit(rows, folder)

    def test_bootstrap_is_paired_by_game_day(self):
        from polybot.gbdt.evaluate import paired_uncertainty
        days = [date(2024, 1, 2), date(2024, 1, 2), date(2024, 1, 3)]
        hits = np.array([[True], [False], [True]])
        predicted = np.array([[.7], [.3], [.5]])
        result = paired_uncertainty(days, hits, predicted, predicted)
        self.assertEqual(result["days"], 2)
        self.assertEqual(result["ci_95"], [0, 0])
