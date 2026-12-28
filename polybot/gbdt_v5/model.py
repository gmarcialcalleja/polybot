"""Train a single-stage ablation and select a two-stage scorer on validation only."""

import json

import lightgbm as lgb
import numpy as np
from scipy.special import expit

from ..gbdt import train
from ..gbdt.features import HOLDOUT_START, TRAIN_END, VALIDATION_START
from ..gbdt_v4.model import ContextModel, ordinal
from . import ROOT, minutes
from .prepare import training

# (leaves, boosting rounds, minimum observations per leaf, L2)
GRID = ((24, 100, 150, 4), (16, 80, 300, 8), (32, 130, 200, 6))


def train_score(data, x, names, grid, folder):
    day, played, points = (data[k] for k in ("day", "played", "points"))
    if np.any(day >= np.datetime64(HOLDOUT_START)):
        raise ValueError("Holdout in ordinal fit")
    fit = played & (day < np.datetime64(TRAIN_END))
    cal = played & (day >= np.datetime64(TRAIN_END)) & (day < np.datetime64(VALIDATION_START))
    valid = played & (day >= np.datetime64(VALIDATION_START))
    k = train.training_lines(x[fit])
    features = list(names) + ["threshold", "above_mean", "standardized_threshold"]
    dataset = lgb.Dataset(ordinal(x[fit], k), label=(points[fit, None] >= k).ravel(), feature_name=features)
    kc, kv = train.practice_lines(x[cal]), train.practice_lines(x[valid])
    xc, xv = ordinal(x[cal], kc), ordinal(x[valid], kv)
    yc, yv = points[cal, None] >= kc, (points[valid, None] >= kv).ravel()
    params = {**train.PARAMETERS, "monotone_constraints": [0] * len(names) + [-1, -1, -1]}
    best = float("inf")
    trials = []
    for leaves, rounds, minimum, l2 in grid:
        settings = dict(num_leaves=leaves, min_data_in_leaf=minimum, lambda_l2=l2)
        model = lgb.train({**params, **settings}, dataset, num_boost_round=rounds)
        slope, intercept = train.calibrate(model.predict(xc, raw_score=True, num_threads=6), yc)
        logits = slope * model.predict(xv, raw_score=True, num_threads=6) + intercept
        loss = float(np.mean(np.logaddexp(0, logits) - yv * logits))
        trials.append({**settings, "rounds": rounds, "validation_log_loss": loss})
        print(folder.name, trials[-1], flush=True)
        if loss < best:
            best = loss
            chosen = len(trials) - 1
            calibration = [slope, intercept]
            model.save_model(str(folder / "scoring.txt"))
    return {"features": list(names), "trials": trials, "chosen": chosen, "score_calibration": calibration,
            "score_train_n": int(fit.sum()), "score_calibration_n": int(cal.sum()), "validation_n": int(valid.sum())}


def fit_play(data, root):
    """Share the same pregame participation forecast across both ablations."""
    x, played, season = (data[k] for k in ("x", "played", "season"))
    fit, cal = season < 2021, season == 2021
    dataset = lgb.Dataset(x[fit], label=played[fit].astype(int), feature_name=list(minutes.NAMES))
    model = lgb.train(train.PARAMETERS, dataset, num_boost_round=75)
    raw = model.predict(x[cal], raw_score=True, num_threads=6)
    model.save_model(str(root / "availability.txt"))
    return train.calibrate(raw, played[cal])


def fit(data, forecasts, info, root=ROOT):
    if np.any(data["day"] >= np.datetime64(HOLDOUT_START)):
        raise ValueError("Holdout in model fit")
    play = fit_play(data, root)
    tail = ContextModel("strict").meta["tail_ratio"]
    for name, grid in (("roles", GRID[:1]), ("v5", GRID)):
        folder = root / name
        folder.mkdir(exist_ok=True)
        x, names = data["x"], minutes.NAMES
        if name == "v5":
            x, names = minutes.stage_b(x, forecasts), names + minutes.EXTRA
        meta = train_score(data, x, names, grid, folder)
        meta.update(version="gbdt_v5.0" if name == "v5" else "gbdt_v4_strict_roles",
                    tail_ratio=tail, play_calibration=play, holdout_start=HOLDOUT_START.isoformat())
        if name == "v5":
            meta["minutes"] = info
        (folder / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class Scorer(ContextModel):
    """Reuse the v4 monotone survival and tail calculation with the new feature contract."""

    def __init__(self, name="v5", root=ROOT):
        self.mode = name
        folder = root / name
        self.meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        names = minutes.NAMES + (minutes.EXTRA if name == "v5" else ())
        if self.meta["features"] != list(names):
            raise ValueError("Unexpected scorer inputs")
        self.score = lgb.Booster(model_file=str(folder / "scoring.txt"))
        self.play = lgb.Booster(model_file=str(root / "availability.txt"))
        self.heads = minutes.load(root) if name == "v5" else None

    def over(self, x, k):
        if self.heads:
            x = minutes.stage_b(x, minutes.predict(self.heads, x))
        return super().over(x, k)


def main():
    training()
    with np.load(ROOT / "training.npz") as archive:
        data = dict(archive)
    forecasts, info = minutes.forward(data)
    fit(data, forecasts, info)


if __name__ == "__main__":
    main()
