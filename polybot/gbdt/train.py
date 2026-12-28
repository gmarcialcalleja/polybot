"""Fit separate ordinal score and participation models on chronological training folds."""

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..gbdt_model import MODEL_ID, ROOT, SCORE_COLUMNS, TAIL, Model, score_inputs
from .features import COLUMNS, HOLDOUT_START, TRAIN_END, VALIDATION_START

LOG = logging.getLogger(__name__)
# The delayed 2019–20 postseason ended in October. Use season IDs for this split.
PARAMETERS = {
    "objective": "binary", "learning_rate": 0.075, "num_leaves": 24, "min_data_in_leaf": 150,
    "lambda_l2": 4, "max_bin": 63, "feature_fraction": 0.9, "verbosity": -1,
    "deterministic": True, "force_col_wise": True, "seed": 42, "num_threads": 6,
}


def matrix(rows):
    return np.asarray([row.features for row in rows], dtype=np.float32)


def practice_lines(x):
    """Three evenly weighted, pregame-defined lines per appearance."""
    center = np.rint(x[:, COLUMNS.index("pts_20")]).astype(int)
    return np.maximum(1, center[:, None] + np.array([-5, 0, 5]))


def training_lines(x):
    """Sample milestones across the distribution, independently of the target score."""
    center = x[:, COLUMNS.index("pts_20")]
    scale = np.maximum(3, x[:, COLUMNS.index("pts_sd_20")])
    offsets = np.array([-1.75, -1, -.5, 0, .5, 1, 1.75])
    k = np.rint(center[:, None] + scale[:, None] * offsets + .5).astype(int)
    random = np.random.default_rng(42).integers(1, TAIL + 1, size=(len(x), 1))
    return np.clip(np.column_stack((k, random)), 1, TAIL)


def calibrate(logits, labels):
    """One increasing logit transform preserves the order of every threshold."""
    logits = np.asarray(logits, dtype=float).ravel()
    labels = np.asarray(labels, dtype=float).ravel()
    if len(labels) == 0 or len(np.unique(labels)) != 2:
        raise ValueError("Calibration needs both outcomes")

    def loss(params):
        z = logits * params[0] + params[1]
        residual = expit(z) - labels
        return (np.mean(np.logaddexp(0, z) - labels * z),
                np.array([np.mean(residual * logits), residual.mean()]))

    result = minimize(loss, [1., 0.], jac=True, bounds=[(.01, 10), (-10, 10)], method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x.tolist()


def fit_score(rows):
    fit = [r for r in rows if r.played and r.game.day < TRAIN_END]
    calibration = [r for r in rows if r.played and TRAIN_END <= r.game.day < VALIDATION_START]
    x = matrix(fit)
    k = training_lines(x)
    y = np.asarray([r.points for r in fit])[:, None] >= k
    params = {**PARAMETERS, "monotone_constraints": [0] * len(COLUMNS) + [-1, -1, -1]}
    LOG.info("Fitting ordinal scores on %d appearances", len(fit))
    dataset = lgb.Dataset(score_inputs(x, k), label=y.ravel(), feature_name=list(SCORE_COLUMNS))
    model = lgb.train(params, dataset, num_boost_round=100)
    x = matrix(calibration)
    k = practice_lines(x)
    y = np.asarray([r.points for r in calibration])[:, None] >= k
    raw = model.predict(score_inputs(x, k), raw_score=True, num_threads=6)
    return model, calibrate(raw, y), len(fit), len(calibration)


def fit_play(rows):
    # Explicit DNPs are almost entirely absent in 2021–22.
    fit = [r for r in rows if r.game.season < 2021]
    calibration = [r for r in rows if r.game.season == 2021]
    LOG.info("Fitting participation on %d roster observations", len(fit))
    dataset = lgb.Dataset(matrix(fit), label=[int(r.played) for r in fit], feature_name=list(COLUMNS))
    model = lgb.train(PARAMETERS, dataset, num_boost_round=75)
    raw = model.predict(matrix(calibration), raw_score=True, num_threads=6)
    return model, calibrate(raw, [r.played for r in calibration]), len(fit), len(calibration)


def fit(rows, root=ROOT):
    if any(r.game.day >= HOLDOUT_START for r in rows):
        raise ValueError("Unexpected holdout observations")
    score, sc, score_n, score_cal_n = fit_score(rows)
    play, pc, play_n, play_cal_n = fit_play(rows)
    # Fit a pooled geometric continuation above the last bin. Only training scores enter.
    excess = np.asarray([r.points - 45 for r in rows
                         if r.game.day < TRAIN_END and r.played and r.points >= 45])
    tail_ratio = float(excess.sum() / (excess.sum() + len(excess))) if len(excess) else 0.0
    manifest = {
        "version": MODEL_ID, "columns": list(COLUMNS), "tail": TAIL, "tail_ratio": tail_ratio,
        "score_calibration": sc, "play_calibration": pc,
        "score_train_n": score_n, "score_calibration_n": score_cal_n,
        "play_train_n": play_n, "play_calibration_n": play_cal_n,
        "score_train_through": 2021, "score_calibration_season": 2022,
        "play_train_through": 2020, "play_calibration_season": 2021,
        "validation_seasons": [2023, 2024, 2025], "holdout_start": HOLDOUT_START.isoformat(),
    }
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        score.save_model(str(stage / "scoring.txt"))
        play.save_model(str(stage / "availability.txt"))
        (stage / "model.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for name in ("scoring.txt", "availability.txt", "model.json"):
            (stage / name).replace(root / name)
    return Model.load(root)
