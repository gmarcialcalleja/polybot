"""Compare on common, pregame-defined milestones; no market or settlement labels."""

import numpy as np
from scipy.special import ndtr

from .. import challenger
from ..gbdt_model import TAIL
from .features import COLUMNS, HOLDOUT_START, VALIDATION_START
from .train import matrix, practice_lines


def metrics(labels, probabilities):
    """Each player-game gets equal weight because the grid has a fixed width."""
    y = np.asarray(labels, dtype=float)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-8, 1 - 1e-8)
    bins = np.minimum((p * 10).astype(int), 9)
    calibration = []
    for index in range(10):
        subset = bins == index
        if subset.any():
            calibration.append({"n": int(subset.sum()), "forecast": float(p[subset].mean()),
                                "observed": float(y[subset].mean())})
    return {
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
        "brier": float(np.mean((p - y) ** 2)),
        "calibration_error": sum(b["n"] * abs(b["forecast"] - b["observed"])
                                 for b in calibration) / y.size,
        "calibration": calibration,
    }


def baseline(x, k):
    """Gaussian recent-scoring benchmark with a minimum scale for small samples."""
    center = x[:, COLUMNS.index("pts_20"), None]
    sd = np.maximum(x[:, COLUMNS.index("pts_sd_20"), None], 3)
    return ndtr((center - k + .5) / sd)


def paired_uncertainty(days, hits, predicted, old):
    """Resample entire Eastern game days, with all of their player-games together."""
    def loss(p):
        p = np.clip(p, 1e-8, 1 - 1e-8)
        return -np.mean(np.where(hits, np.log(p), np.log1p(-p)), axis=1)

    difference = loss(predicted) - loss(old)
    unique, groups = np.unique(days, return_inverse=True)
    totals = np.bincount(groups, weights=difference)
    counts = np.bincount(groups)
    draws = np.random.default_rng(42).integers(0, len(unique), (2000, len(unique)))
    replicates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"days": len(unique), "delta": float(difference.mean()),
            "ci_95": np.quantile(replicates, [.025, .975]).tolist()}


def score_validation(model, rows):
    x = matrix(rows)
    points = np.asarray([r.points for r in rows])
    k = practice_lines(x)
    hits = points[:, None] >= k
    predicted = model.survival(x, k)
    simple = baseline(x, k)
    paired = np.asarray([r.challenger_dist is not None for r in rows])
    old = np.array([[challenger.over_probability(r.challenger_dist, int(line)) for line in grid]
                    for r, grid in zip(rows, k) if r.challenger_dist is not None])
    result = {
        "player_games": len(rows), "matched_player_games": int(paired.sum()),
        "all": {"gbdt_v3.0": metrics(hits, predicted), "recent_normal": metrics(hits, simple)},
        "matched": {
            "gbdt_v3.0": metrics(hits[paired], predicted[paired]),
            "recent_normal": metrics(hits[paired], simple[paired]),
            "challenger_v2.0": metrics(hits[paired], old),
        },
    }
    days = np.asarray([r.game.day for r in rows])
    result["matched_log_loss_difference"] = paired_uncertainty(
        days[paired], hits[paired], predicted[paired], old)
    result["matched_by_season"] = {}
    seasons = np.asarray([r.game.season for r in rows])[paired]
    for season in np.unique(seasons):
        mask = seasons == season
        result["matched_by_season"][int(season)] = {
            "player_games": int(mask.sum()),
            "gbdt_v3.0": metrics(hits[paired][mask], predicted[paired][mask]),
            "challenger_v2.0": metrics(hits[paired][mask], old[mask]),
        }
    # Proper distributional score on the capped integer scale, computed in bounded batches.
    errors, crps = [], []
    for start in range(0, len(rows), 2048):
        batch = x[start:start + 2048]
        y = points[start:start + 2048]
        grid = np.broadcast_to(np.arange(1, TAIL + 1), (len(batch), TAIL))
        survival = model.survival(batch, grid)
        if np.any(np.diff(survival, axis=1) > 1e-10):
            raise ValueError("Invalid cumulative distribution")
        errors.extend(abs(survival.sum(axis=1) - np.minimum(y, TAIL)))
        crps.extend(((survival - (y[:, None] >= grid)) ** 2).sum(axis=1))
    result["capped_mae"] = float(np.mean(errors))
    result["capped_crps"] = float(np.mean(crps))
    return result


def evaluate(model, rows):
    if any(r.game.day >= HOLDOUT_START for r in rows):
        raise ValueError("Holdout rows are reserved for final evaluation")
    validation = [r for r in rows if r.game.day >= VALIDATION_START]
    played = [r for r in validation if r.played]
    result = score_validation(model, played)
    labels = np.array([r.played for r in validation])
    rate = matrix(validation)[:, COLUMNS.index("recent_play_rate")]
    result["participation"] = {
        "roster_rows": len(validation), "observed_rate": float(labels.mean()),
        "gbdt_v3.0": metrics(labels, model.plays(matrix(validation))),
        "recent_rate": metrics(labels, np.nan_to_num(rate, nan=.8)),
    }
    result["by_season"] = {}
    for season in sorted({r.game.season for r in played}):
        subset = [r for r in played if r.game.season == season]
        x = matrix(subset)
        k = practice_lines(x)
        hits = np.array([r.points for r in subset])[:, None] >= k
        result["by_season"][season] = {"player_games": len(subset),
                                       "gbdt_v3.0": metrics(hits, model.survival(x, k)),
                                       "recent_normal": metrics(hits, baseline(x, k))}
    return result
