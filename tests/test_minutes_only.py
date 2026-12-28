import unittest

import numpy as np

from polybot.gbdt.features import COLUMNS
from polybot.gbdt_v4.model import MODES, ordinal
from polybot.gbdt_v5b import model


class MinutesOnlyTests(unittest.TestCase):
    def test_exactly_one_added_feature(self):
        strict = COLUMNS + MODES["strict"][0]
        self.assertEqual(model.STRICT, strict)
        self.assertEqual(model.FEATURES, strict + ("expected_minutes",))
        x = np.arange(2 * len(strict), dtype=np.float32).reshape(2, -1)
        forecast = np.array([21.5, 30.25])
        augmented = model.stage_b(x, forecast)
        np.testing.assert_array_equal(augmented[:, :-1], x)
        np.testing.assert_array_equal(augmented[:, -1], forecast)
        k = np.array([[10, 15], [20, 25]])
        original = ordinal(x, k)
        expanded = ordinal(augmented, k)
        np.testing.assert_array_equal(np.delete(expanded, len(strict), axis=1), original)
        np.testing.assert_array_equal(expanded[:, len(strict)], np.repeat(forecast, 2))
        with self.assertRaises(ValueError):
            model.stage_b(x, np.column_stack((forecast, forecast)))

    def test_changing_target_minutes_cannot_change_own_or_earlier_inputs(self):
        # Use real LightGBM fits with enough observations to split at the Phase 6 leaf minimum.
        n = 400
        days = np.repeat(np.array(["2017-01-01", "2018-01-01", "2019-01-01"], dtype="datetime64[D]"), n)
        x = np.zeros((len(days), len(model.STRICT)), dtype=np.float32)
        x[:, model.STRICT.index("minutes_20")] = np.tile(np.linspace(10, 35, n), 3)
        labels = np.tile(np.linspace(12, 38, n), 3)
        available = days + np.timedelta64(1, "D")
        original, _ = model.forward(x, days, labels, available, days)
        inputs = model.stage_b(x, original)
        for fold in range(3):
            altered = labels.copy()
            stop = (fold + 1) * n
            altered[fold * n:stop] = 48
            forecast, _ = model.forward(x, days, altered, available, days)
            np.testing.assert_array_equal(model.stage_b(x, forecast)[:stop], inputs[:stop])
            if stop < len(days):
                self.assertFalse(np.array_equal(forecast[stop:], original[stop:]))

    def test_prior_label_at_cutoff_is_rejected(self):
        days = np.array(["2017-01-01", "2018-01-01"], dtype="datetime64[D]")
        x = np.zeros((2, len(model.STRICT)), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            model.forward(x, days, np.array([25, 30]), np.array([days[1], days[1]]), days)
