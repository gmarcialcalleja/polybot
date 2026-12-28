"""Fit the Phase 6 scorer with one extra pregame forecast."""

import json
from datetime import timezone
from shutil import copyfile

import lightgbm as lgb
import numpy as np

from ..gbdt import train
from ..gbdt.features import COLUMNS, HOLDOUT_START, TRAIN_END, VALIDATION_START, fixtures
from ..gbdt_model import SCORE_COLUMNS
from ..gbdt_v4.model import MODES, ContextModel, inputs, ordinal
from ..historical.__main__ import open_dataset
from ..historical.context import ROOT as V4
from . import ROOT

STRICT = COLUMNS + MODES["strict"][0]
FEATURES = STRICT + ("expected_minutes",)
THRESHOLDS = SCORE_COLUMNS[-3:]
ROUNDS = 100


def training_data():
    """Read only the pre-holdout portion of the frozen feature cache."""
    with np.load(V4 / "inputs.npz") as archive:
        data = {key: archive[key] for key in ("day", "played", "points", "game", "player")}
        base = archive["train"]
        data["x"] = inputs(base, archive["context"][:len(base)], "strict")
    if np.any(data["day"] >= np.datetime64(HOLDOUT_START)):
        raise ValueError("Holdout in training data")
    return data


def minute_labels(data, fit):
    """Join completed appearances by the original game and player IDs, only for the fit period."""
    with open_dataset() as db:
        games = fixtures(db, TRAIN_END)
    results = {(game.game_id, row.player_id): (game, row)
               for game, roster in games for row in roster if row.played}
    minutes = np.full(len(fit), np.nan, dtype=np.float32)
    available = np.full(len(fit), np.datetime64("NaT", "us"))
    cutoff = available.copy()
    for i in np.flatnonzero(fit):
        game, row = results[data["game"][i], data["player"][i]]
        if row.points != data["points"][i] or game.day != data["day"][i]:
            raise ValueError("Minutes join differs from the frozen sample")
        minutes[i] = row.minutes
        available[i] = np.datetime64(game.available_at.astimezone(timezone.utc).replace(tzinfo=None))
        cutoff[i] = np.datetime64(game.cutoff.astimezone(timezone.utc).replace(tzinfo=None))
    if not np.isfinite(minutes[fit]).all():
        raise ValueError("Missing minutes for an appearance")
    return minutes, available, cutoff


def fit_minutes(x, minutes):
    dataset = lgb.Dataset(x, label=minutes, feature_name=list(STRICT))
    return lgb.train({**train.PARAMETERS, "objective": "regression"}, dataset, num_boost_round=ROUNDS)


def expected_minutes(model, x):
    return np.clip(model.predict(x, num_threads=6), 0, 65).astype(np.float32)


def forward(x, days, minutes, available, cutoff):
    """Use expanding August folds. The first season has only lagged minutes available."""
    if np.any(days >= np.datetime64(TRAIN_END)):
        raise ValueError("Minutes fit must end before calibration")
    forecasts = np.empty(len(x), dtype=np.float32)
    warmup = days < np.datetime64("2017-08-01")
    forecasts[warmup] = x[warmup, STRICT.index("minutes_20")]
    folds = []
    for year in range(2017, TRAIN_END.year):
        start, end = np.datetime64(f"{year}-08-01"), np.datetime64(f"{year+1}-08-01")
        past = days < start
        future = (days >= start) & (days < end)
        if not future.any():
            continue
        if not past.any() or not np.all(available[past] < cutoff[future].min()):
            raise ValueError("Minutes labels unavailable before the forecast fold")
        model = fit_minutes(x[past], minutes[past])
        forecasts[future] = expected_minutes(model, x[future])
        folds.append({"start": str(start), "end_exclusive": str(end), "trained": int(past.sum()),
                      "predicted": int(future.sum())})
    if not np.isfinite(forecasts).all():
        raise ValueError("Missing forward minutes forecast")
    return forecasts, {"warmup_minutes_20": int(warmup.sum()), "folds": folds}


def stage_b(x, forecasts):
    """Append one pregame number. The scoring input has no target-minutes argument."""
    if x.shape != (len(forecasts), len(STRICT)) or forecasts.ndim != 1:
        raise ValueError("Expected the strict matrix and one forecast per row")
    return np.column_stack((x, forecasts)).astype(np.float32)


def fit(root=ROOT):
    data = training_data()
    baseline = ContextModel("strict")
    if (baseline.score.current_iteration() != ROUNDS
            or any(baseline.score.params[key] != value for key, value in train.PARAMETERS.items())
            or baseline.score.params["monotone_constraints"] != [0] * len(STRICT) + [-1, -1, -1]):
        raise ValueError("Phase 6 scoring settings changed")
    x, day, played, points = (data[key] for key in ("x", "day", "played", "points"))
    train_mask = played & (day < np.datetime64(TRAIN_END))
    cal = played & (day >= np.datetime64(TRAIN_END)) & (day < np.datetime64(VALIDATION_START))
    if (train_mask.sum(), cal.sum()) != (baseline.meta["score_train_n"], baseline.meta["score_calibration_n"]):
        raise ValueError("Changed Phase 6 splits")
    labels, available, cutoff = minute_labels(data, train_mask)
    x_fit = x[train_mask]
    forecasts, folds = forward(x_fit, day[train_mask], labels[train_mask],
                               available[train_mask], cutoff[train_mask])
    if not np.all(available[train_mask] < np.datetime64(TRAIN_END)):
        raise ValueError("Minutes labels cross the end of training")
    mean = fit_minutes(x_fit, labels[train_mask])
    print("Forward forecasts", folds, flush=True)

    k = train.training_lines(x_fit)
    y = points[train_mask, None] >= k
    dataset = lgb.Dataset(ordinal(stage_b(x_fit, forecasts), k), label=y.ravel(),
                          feature_name=list(FEATURES + THRESHOLDS))
    params = {**train.PARAMETERS, "monotone_constraints": [0] * len(FEATURES) + [-1, -1, -1]}
    score = lgb.train(params, dataset, num_boost_round=ROUNDS)
    k = train.practice_lines(x[cal])
    cal_x = stage_b(x[cal], expected_minutes(mean, x[cal]))
    raw = score.predict(ordinal(cal_x, k), raw_score=True, num_threads=6)
    calibration = train.calibrate(raw, points[cal, None] >= k)
    meta = {**baseline.meta, "version": "gbdt_v5b", "features": list(FEATURES),
            "score_calibration": calibration, "minutes_features": list(STRICT),
            "minutes_oof": folds, "score_parameters": params, "rounds": ROUNDS}
    root.mkdir(parents=True, exist_ok=True)
    mean.save_model(str(root / "minutes_mean.txt"))
    score.save_model(str(root / "scoring.txt"))
    copyfile(V4 / "strict/availability.txt", root / "availability.txt")
    (root / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class Scorer(ContextModel):
    """Phase 6 distribution and participation API, accepting the original strict matrix."""

    def __init__(self, root=ROOT):
        self.mode = "v5b"
        self.meta = json.loads((root / "model.json").read_text(encoding="utf-8"))
        self.mean = lgb.Booster(model_file=str(root / "minutes_mean.txt"))
        self.score = lgb.Booster(model_file=str(root / "scoring.txt"))
        self.play = lgb.Booster(model_file=str(root / "availability.txt"))
        if (self.meta["features"] != list(FEATURES) or self.score.feature_name() != list(FEATURES + THRESHOLDS)
                or self.mean.feature_name() != list(STRICT) or self.play.feature_name() != list(STRICT)):
            raise ValueError("Unexpected feature order")

    def over(self, x, k):
        return super().over(stage_b(x, expected_minutes(self.mean, x)), k)


if __name__ == "__main__":
    fit()
