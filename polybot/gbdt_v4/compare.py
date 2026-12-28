"""Paired log loss, Brier and calibration intervals on common player-games."""

import numpy as np


def interval(value, draws):
    return {"value": float(value), "ci_95": np.quantile(draws, [.025, .975]).tolist()}


def score(days, games, outcomes, predictions, *, references=("v3", "market")):
    """Aggregate per player-game, then resample entire Eastern game days."""
    days = np.asarray(days)
    y = np.asarray(outcomes, dtype=float)
    _, group, counts = np.unique(games, return_inverse=True, return_counts=True)
    weight = 1 / counts[group]
    unique, day = np.unique(days, return_inverse=True)
    n_days = len(unique)
    if n_days < 2:
        raise ValueError("Need at least two game days")
    if any(len(v) != len(y) or not np.isfinite(v).all() for v in predictions.values()):
        raise ValueError("Comparison requires finite predictions on identical rows")
    draws = np.random.default_rng(42).integers(0, n_days, size=(2000, n_days))
    daily_weights = np.bincount(day, weights=weight)
    total_weight = daily_weights.sum()
    draw_weight = daily_weights[draws].sum(axis=1)
    estimates = {}
    for name, prediction in predictions.items():
        p = np.clip(prediction, 1e-8, 1 - 1e-8)
        loss = -np.where(y == 1, np.log(p), np.log1p(-p))
        brier = (p - y) ** 2
        bins = np.minimum((p * 10).astype(int), 9)
        gaps = np.zeros((n_days, 10))
        np.add.at(gaps, (day, bins), weight * (p - y))
        estimates[name] = {}
        for key, values in (("log_loss", loss), ("brier", brier)):
            daily = np.bincount(day, weights=weight * values)
            estimates[name][key] = (daily.sum() / total_weight, daily[draws].sum(axis=1) / draw_weight)
        estimates[name]["calibration_error"] = (
            np.abs(gaps.sum(axis=0)).sum() / total_weight,
            np.abs(gaps[draws].sum(axis=1)).sum(axis=1) / draw_weight,
        )
    results = {}
    for name, scores in estimates.items():
        item = {k: interval(*v) for k, v in scores.items()}
        for ref in references:
            if ref in estimates and name != ref:
                item["vs_" + ref] = {
                    key: interval(value - estimates[ref][key][0], runs - estimates[ref][key][1])
                    for key, (value, runs) in scores.items()
                }
        results[name] = item
    return {"days": n_days, "player_games": len(counts), "lines": len(y), "scores": results}


def clv_difference(picks, reference):
    """Resample common calendar days, retaining model-specific picks and counts."""
    if not picks or not reference:
        return None
    days = sorted({p["date"] for p in picks + reference})
    by_day = {d: i for i, d in enumerate(days)}
    draws = np.random.default_rng(42).integers(0, len(days), size=(2000, len(days)))

    def values(rows):
        totals, counts = np.zeros(len(days)), np.zeros(len(days))
        for row in rows:
            if row["clv"] is not None:
                index = by_day[row["date"]]
                totals[index] += row["clv"]
                counts[index] += 1
        if not counts.sum():
            raise ValueError("No closing observations")
        den = counts[draws].sum(axis=1)
        return totals.sum() / counts.sum(), np.divide(totals[draws].sum(axis=1), den,
                                                       out=np.full(len(den), np.nan), where=den > 0)

    a, x = values(picks)
    b, y = values(reference)
    return interval(a - b, (x - y)[np.isfinite(x - y)])
