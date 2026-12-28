"""v4 input modes and LightGBM fit using the frozen v3 splits and loss."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit

from ..gbdt import train
from ..gbdt.features import COLUMNS, HOLDOUT_START, TRAIN_END, VALIDATION_START
from ..gbdt_model import Forecast, TAIL
from ..historical.context import ROOT
from .features import INJURY, LINES

# Feature order is fixed. Closing data and pre-cutoff observations occupy distinct slots.
CLOSE = slice(0, 5)
TIMED = slice(5, 10)
ABSENCES = slice(10, 15)
MODES = {
    "lines": (LINES, CLOSE),
    "injury": (INJURY, ABSENCES),
    "combined": (LINES + INJURY, (CLOSE, ABSENCES)),
    "strict": (LINES + INJURY, (TIMED, ABSENCES)),
}


def inputs(base, context, mode, *, use_timed=False):
    columns, blocks = MODES[mode]
    if isinstance(blocks, slice):
        blocks = (blocks,)
    if use_timed:
        blocks = tuple(TIMED if b == CLOSE else b for b in blocks)
    result = np.column_stack([base, *(context[:, b] for b in blocks)]).astype(np.float32)
    if result.shape[1] != len(COLUMNS) + len(columns):
        raise ValueError("Feature shape mismatch")
    return result


def ordinal(x, thresholds):
    """Use the v3 threshold transforms and append extra features before the three monotone columns."""
    base = train.score_inputs(x[:, :len(COLUMNS)], thresholds)
    extras = np.repeat(x[:, len(COLUMNS):], thresholds.shape[1], axis=0)
    return np.column_stack((base[:, :-3], extras, base[:, -3:]))


def fit(data, mode, root=ROOT):
    n = len(data["train"])
    x = inputs(data["train"], data["context"][:n], mode)
    day, season, played, points = (data[k] for k in ("day", "season", "played", "points"))
    if np.any(day >= np.datetime64(HOLDOUT_START)):
        raise ValueError("Holdout in fit")
    fit_mask = played & (day < np.datetime64(TRAIN_END))
    cal_mask = played & (day >= np.datetime64(TRAIN_END)) & (day < np.datetime64(VALIDATION_START))
    play_fit, play_cal = season < 2021, season == 2021
    names = list(COLUMNS + MODES[mode][0])
    params = {**train.PARAMETERS, "monotone_constraints": [0] * len(names) + [-1, -1, -1]}
    k = train.training_lines(x[fit_mask])
    y = points[fit_mask, None] >= k
    dataset = lgb.Dataset(ordinal(x[fit_mask], k), label=y.ravel(),
                          feature_name=names + ["threshold", "above_mean", "standardized_threshold"])
    score = lgb.train(params, dataset, num_boost_round=100)
    k = train.practice_lines(x[cal_mask])
    raw = score.predict(ordinal(x[cal_mask], k), raw_score=True, num_threads=6)
    score_calibration = train.calibrate(raw, points[cal_mask, None] >= k)
    play = lgb.train(train.PARAMETERS, lgb.Dataset(x[play_fit], label=played[play_fit].astype(int),
                                                    feature_name=names), num_boost_round=75)
    raw = play.predict(x[play_cal], raw_score=True, num_threads=6)
    play_calibration = train.calibrate(raw, played[play_cal])
    folder = Path(root) / mode
    folder.mkdir(parents=True, exist_ok=True)
    score.save_model(str(folder / "scoring.txt"))
    play.save_model(str(folder / "availability.txt"))
    meta = {"version": "gbdt_v4.0" if mode == "strict" else f"ablation_{mode}",
            "features": names, "score_calibration": score_calibration, "play_calibration": play_calibration,
            "score_train_n": int(fit_mask.sum()), "score_calibration_n": int(cal_mask.sum()),
            "play_train_n": int(play_fit.sum()), "play_calibration_n": int(play_cal.sum()),
            "line_source": "verified pre-cutoff" if mode == "strict" else "untimed close proxy" if mode != "injury" else None,
            "holdout_start": HOLDOUT_START.isoformat(),
            "tail_ratio": json.loads((train.ROOT / "model.json").read_text(encoding="utf-8"))["tail_ratio"]}
    (folder / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class ContextModel:
    def __init__(self, mode, root=ROOT):
        path = Path(root) / mode
        self.mode = mode
        self.meta = json.loads((path / "model.json").read_text(encoding="utf-8"))
        if self.meta["features"] != list(COLUMNS + MODES[mode][0]):
            raise ValueError("Incompatible context model")
        self.score = lgb.Booster(model_file=str(path / "scoring.txt"))
        self.play = lgb.Booster(model_file=str(path / "availability.txt"))

    def over(self, x, k):
        slope, intercept = self.meta["score_calibration"]
        raw = self.score.predict(ordinal(x, np.minimum(k, TAIL)), raw_score=True, num_threads=6)
        survival = expit(slope * raw + intercept).reshape(k.shape)
        if np.any(k > TAIL):
            ratio = self.meta["tail_ratio"]
            survival *= ratio ** np.maximum(0, k - TAIL)
        return survival

    def predict(self, x):
        """Return the same scoring distribution and participation API used by v3."""
        x = np.asarray(x, dtype=np.float32)
        k = np.broadcast_to(np.arange(1, TAIL + 1), (len(x), TAIL))
        survival = self.over(x, k)
        if np.any(np.diff(survival, axis=1) > 1e-10):
            raise ValueError("Non-monotonic v4 probabilities")
        mass = -np.diff(np.column_stack((np.ones(len(x)), survival, np.zeros(len(x)))), axis=1)
        return [Forecast(float(p), tuple(map(float, m)), self.meta["tail_ratio"])
                for p, m in zip(self.plays(x), mass)]

    def plays(self, x):
        slope, intercept = self.meta["play_calibration"]
        return expit(slope * self.play.predict(x, raw_score=True, num_threads=6) + intercept)


def main():
    with np.load(ROOT / "inputs.npz") as archive:
        data = dict(archive)
    for mode in MODES:
        meta = fit(data, mode)
        print(mode, meta["score_train_n"], meta["score_calibration_n"], flush=True)


if __name__ == "__main__":
    main()
