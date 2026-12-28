"""Conditional minutes, with strictly forward predictions for the scoring fit."""

import lightgbm as lgb
import numpy as np

from ..gbdt import train
from ..gbdt.features import COLUMNS as BASE, HOLDOUT_START, TRAIN_END, VALIDATION_START
from ..gbdt_v4.features import INJURY, LINES
from . import ROOT
from .roles import COLUMNS

STRICT = BASE + LINES + INJURY
NAMES = STRICT + COLUMNS
EXTRA = ("expected_minutes", "minutes_uncertainty", "expected_minutes_x_prior_ppm",
         "expected_minutes_x_prior_usage_rate")
HEADS = ("mean", "lower", "upper")


def fit(x, minutes):
    models = {}
    for name, alpha in zip(HEADS, (None, .16, .84)):
        params = {**train.PARAMETERS, "objective": "regression"}
        if alpha is not None:
            params.update(objective="quantile", alpha=alpha)
        data = lgb.Dataset(x, label=minutes, feature_name=list(NAMES))
        models[name] = lgb.train(params, data, num_boost_round=75 if alpha is None else 55)
    return models


def predict(models, x):
    mean, lo, hi = (models[name].predict(x, num_threads=6) for name in HEADS)
    # The central 68% half-width is a spread proxy. Guard against quantile crossings.
    return np.column_stack((np.clip(mean, 0, 65), np.maximum(0, (hi - lo) / 2)))


def stage_b(x, forecasts):
    """Only pregame features and forecasts enter this interface."""
    if x.shape[1] != len(NAMES) or forecasts.shape != (len(x), 2):
        raise ValueError("Expected two pregame minutes forecasts per row")
    rates = x[:, [BASE.index("points_per_minute"), BASE.index("usage_per_minute")]]
    return np.column_stack((x, forecasts, rates * forecasts[:, :1])).astype(np.float32)


def forward(data, root=ROOT):
    day, x, played, minutes = (data[key] for key in ("day", "x", "played", "minutes"))
    if np.any(day >= np.datetime64(HOLDOUT_START)):
        raise ValueError("Holdout in minutes fit")
    result = np.full((len(day), 2), np.nan, dtype=np.float32)
    warmup = day < np.datetime64("2017-08-01")
    result[warmup] = x[warmup][:, [BASE.index("minutes_20"), BASE.index("minutes_sd_20")]]
    folds = []
    for year in range(2017, TRAIN_END.year + 1):
        start = np.datetime64(f"{year}-08-01")
        end = np.datetime64(f"{year+1}-08-01") if year < TRAIN_END.year else np.datetime64(HOLDOUT_START)
        past = played & (day < start)
        future = (day >= start) & (day < end)
        models = fit(x[past], minutes[past])
        result[future] = predict(models, x[future])
        folds.append({"start": str(start), "end_exclusive": str(end), "trained": int(past.sum()),
                      "predicted": int(future.sum())})
        print("Minutes fold", folds[-1], flush=True)
    if not np.isfinite(result[played]).all():
        raise ValueError("Missing pregame minutes forecast")
    for name, model in models.items():
        model.save_model(str(root / f"minutes_{name}.txt"))
    valid = played & (day >= np.datetime64(VALIDATION_START))
    errors = result[valid, 0] - minutes[valid]
    info = {"folds": folds, "warmup": int(warmup.sum()), "validation_mae": float(np.abs(errors).mean()),
            "validation_rmse": float(np.sqrt(np.mean(errors**2))),
            "validation_mean_half_width": float(result[valid, 1].mean()),
            "validation_trailing_mae": float(np.abs(x[valid, BASE.index("minutes_20")] - minutes[valid]).mean())}
    return result, info


def load(root=ROOT):
    return {name: lgb.Booster(model_file=str(root / f"minutes_{name}.txt")) for name in HEADS}
