"""Paper-only LightGBM scoring and availability predictions. No exchange decisions."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit

from .gbdt.features import COLUMNS

MODEL_ID = "gbdt_v3.0"
ROOT = Path(".cache/gbdt_v3")
TAIL = 61
SCORE_COLUMNS = COLUMNS + ("threshold", "above_mean", "standardized_threshold")


def score_inputs(features, thresholds):
    """Expand rows against a grid of integer milestones. All three transforms increase in k."""
    rows = np.asarray(features, dtype=np.float32)
    k = np.asarray(thresholds, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != len(COLUMNS) or k.ndim != 2 or len(k) != len(rows):
        raise ValueError("Expected one threshold grid per feature row")
    delta = k - 0.5 - rows[:, COLUMNS.index("pts_20"), None]
    scale = np.maximum(3, rows[:, COLUMNS.index("pts_sd_20"), None])
    out = np.empty((len(rows), k.shape[1], len(SCORE_COLUMNS)), dtype=np.float32)
    out[:, :, :len(COLUMNS)] = rows[:, None, :]
    out[:, :, -3] = k
    out[:, :, -2] = delta
    out[:, :, -1] = delta / scale
    return out.reshape(-1, len(SCORE_COLUMNS))


@dataclass(frozen=True)
class Forecast:
    """Mass at 0..60 and a pooled 61+ outcome, conditional on appearing."""

    p_plays: float
    points: tuple
    tail_ratio: float

    def over(self, threshold):
        if not isinstance(threshold, int) or threshold < 0:
            raise ValueError("Use an integer milestone, e.g. 25 for over 24.5")
        if threshold > TAIL:
            return self.points[-1] * self.tail_ratio ** (threshold - TAIL)
        return math.fsum(self.points[threshold:])

    def under(self, threshold):
        return 1 - self.over(threshold)


class Model:
    def __init__(self, scoring, availability, score_calibration, play_calibration, tail_ratio):
        self.scoring = scoring
        self.availability = availability
        self.score_calibration = score_calibration
        self.play_calibration = play_calibration
        self.tail_ratio = tail_ratio

    @classmethod
    def load(cls, root=ROOT):
        root = Path(root)
        meta = json.loads((root / "model.json").read_text(encoding="utf-8"))
        if meta["version"] != MODEL_ID or meta["columns"] != list(COLUMNS) or meta["tail"] != TAIL:
            raise ValueError("Incompatible model manifest")
        return cls(lgb.Booster(model_file=str(root / "scoring.txt")),
                   lgb.Booster(model_file=str(root / "availability.txt")),
                   meta["score_calibration"], meta["play_calibration"], meta["tail_ratio"])

    def survival(self, features, thresholds):
        raw = self.scoring.predict(score_inputs(features, thresholds), raw_score=True, num_threads=6)
        slope, intercept = self.score_calibration
        return expit(slope * raw + intercept).reshape(np.shape(thresholds))

    def plays(self, features):
        raw = self.availability.predict(features, raw_score=True, num_threads=6)
        slope, intercept = self.play_calibration
        return expit(slope * raw + intercept)

    def predict(self, features):
        rows = np.asarray(features, dtype=np.float32)
        thresholds = np.broadcast_to(np.arange(1, TAIL + 1), (len(rows), TAIL))
        survival = self.survival(rows, thresholds)
        if np.any(np.diff(survival, axis=1) > 1e-10):
            raise ValueError("Non-monotonic score distribution")
        mass = -np.diff(np.column_stack((np.ones(len(rows)), survival, np.zeros(len(rows)))), axis=1)
        return [Forecast(float(p), tuple(float(x) for x in row), self.tail_ratio)
                for p, row in zip(self.plays(rows), mass)]


def forecast_fixture(db, model, fixture, candidates, *, as_of=None):
    """Forecast known pregame candidates (NBA player ID -> team) without target box scores.

    The caller supplies the matchup, the scheduled tip and the roster as known at
    the cutoff. Players with fewer than five prior appearances have no forecast.
    """
    from datetime import timedelta
    from .gbdt.features import History, fixtures
    from .historical.games import ET

    if fixture.tip.tzinfo is None or fixture.day != fixture.tip.astimezone(ET).date():
        raise ValueError("Expected a timezone-aware tipoff and matching Eastern date")
    history = History()
    cutoff = min(fixture.cutoff, as_of) if as_of is not None else fixture.cutoff
    past = fixtures(db, fixture.day + timedelta(days=1), cutoff=cutoff)
    for game, roster in sorted(past, key=lambda pair: pair[0].available_at):
        if game.available_at < cutoff and game.game_id != fixture.game_id:
            history.add(game, roster)
    inputs = {pid: history.features(fixture, pid, team) for pid, team in candidates.items()}
    eligible = {pid: values for pid, values in inputs.items() if values is not None}
    if not eligible:
        return {}
    return dict(zip(eligible, model.predict(list(eligible.values()))))
