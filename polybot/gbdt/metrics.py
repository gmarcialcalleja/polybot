"""Paired player-game metrics and whole-day uncertainty intervals."""

from collections import defaultdict

import numpy as np


def ratio(days, numerator, denominator):
    """Day blocks resample totals, retaining the original denominator for each metric."""
    if not days:
        return {"value": None, "ci_95": None, "days": 0}
    unique, indices = np.unique(days, return_inverse=True)
    top = np.bincount(indices, weights=numerator)
    bottom = np.bincount(indices, weights=denominator)
    draws = np.random.default_rng(42).integers(0, len(unique), (2000, len(unique)))
    samples = top[draws].sum(axis=1) / bottom[draws].sum(axis=1)
    return {"value": float(top.sum() / bottom.sum()), "days": len(unique),
            "ci_95": np.quantile(samples, [.025, .975]).tolist() if len(unique) > 1 else None}


def compare(rows, fields, *, settlement=False):
    """Normalize each metric within a player-game before pooling across days."""
    grouped = defaultdict(list)
    for row in rows:
        if any(row.get(k) is None for k in fields):
            continue
        if settlement:
            if row["payout"] not in (0, 1) or (row["venue"] == "Kalshi" and not row["played"]):
                continue
            y = row["payout"]
        else:
            if not row["played"] or row["points"] is None:
                continue
            y = int(row["points"] >= row["threshold"])
        grouped[row["game_id"], row["player_id"]].append((row["game_date"], y, *(row[k] for k in fields)))
    days, values = [], []
    for lines in grouped.values():
        days.append(lines[0][0])
        data = np.asarray([line[1:] for line in lines], dtype=float)
        y, p = data[:, :1], np.clip(data[:, 1:], 1e-8, 1 - 1e-8)
        loss = -np.where(y == 1, np.log(p), np.log1p(-p))
        values.append(np.column_stack((loss, (p - y) ** 2)).mean(axis=0))
    output = {"player_games": len(grouped), "contracts": sum(map(len, grouped.values()))}
    if not values:
        return output
    metrics = np.asarray(values)
    weights = np.ones(len(days))
    for i, field in enumerate(fields):
        output[field] = {"log_loss": ratio(days, metrics[:, i], weights),
                         "brier": ratio(days, metrics[:, i + len(fields)], weights)}
    if len(fields) > 1:
        output["log_loss_difference"] = ratio(days, metrics[:, 0] - metrics[:, 1], weights)
    return output


def performance(picks):
    settled = [p for p in picks if p["payout"] is not None]
    spend = [float(p["spent_usd"]) for p in settled]
    profit = [float(p["shares"]) * p["payout"] - float(p["spent_usd"]) for p in settled]
    closed = [p for p in picks if p["clv"] is not None]
    days = [p["date"] for p in picks]
    return {
        "picks": len(picks), "player_games": len({(p["game_id"], p["player_id"]) for p in picks}),
        "settled": len(settled), "pending": len(picks) - len(settled),
        "spent_usd": round(sum(spend), 6), "net_profit_usd": round(sum(profit), 6),
        "net_roi": ratio([p["date"] for p in settled], profit, spend),
        "expected_roi": ratio(days, [p["expected_roi"] * float(p["spent_usd"]) for p in picks],
                              [float(p["spent_usd"]) for p in picks]),
        "closing_quotes": len(closed),
        "clv": ratio([p["date"] for p in closed], [p["clv"] for p in closed], [1] * len(closed)),
    }


def breakdown(picks):
    out = {"overall": performance(picks)}
    for name, key in (("exchange", "venue"), ("side", "side"), ("edge_bucket", "bucket")):
        groups = defaultdict(list)
        for pick in picks:
            groups[pick[key]].append(pick)
        out[name] = {k: performance(v) for k, v in sorted(groups.items())}
    return out
