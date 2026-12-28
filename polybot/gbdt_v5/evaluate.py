"""Paired Phase 7 evaluation. Run only after fitting and locking the models."""

import json

import numpy as np

from ..gbdt import metrics, phase5, train
from ..gbdt.features import HOLDOUT_START, VALIDATION_START
from ..gbdt_model import Model
from ..gbdt_v4 import compare
from ..gbdt_v4.evaluate import priced_rows
from ..gbdt_v4.model import ContextModel
from ..historical.__main__ import open_dataset
from ..historical.context import ROOT as V4
from . import ROOT, minutes
from .model import Scorer
from .prepare import held_features


def paired(days, ids, y, predictions):
    report = compare.score(days, ids, y, predictions)
    # Phase 6 already pairs against v3 and the market. Also compare directly to strict v4.
    _, group, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1 / counts[group]
    losses = {}
    for name, p in predictions.items():
        p = np.clip(p, 1e-8, 1 - 1e-8)
        losses[name] = -np.where(y, np.log(p), np.log1p(-p))
    for name in ("roles", "v5"):
        delta = losses[name] - losses["strict"]
        report["scores"][name]["log_loss_delta_vs_strict"] = metrics.ratio(list(days), delta * weights, weights)
    return report


def coverage(x):
    def column(name):
        return x[:, minutes.NAMES.index(name)]
    return {"known_position": int(column("position_known").sum()),
            "verified_team_report": int(np.isfinite(column("teammates_out")).sum()),
            "position_matched_out": int((column("same_position_out_count") > 0).sum()),
            "own_status_unknown": int(column("own_unknown").sum()),
            "return_game_1_or_2": int((column("return_game_1_or_2") == 1).sum())}


def validation(data, models):
    valid = data["played"] & (data["day"] >= np.datetime64(VALIDATION_START))
    x = data["x"][valid]
    base = x[:, :len(train.COLUMNS)]
    k = train.practice_lines(base)
    y = (data["points"][valid, None] >= k).ravel()
    predictions = {"v3": Model.load().survival(base, k).ravel()}
    for name, model in models.items():
        features = x[:, :len(minutes.STRICT)] if name == "strict" else x
        predictions[name] = model.over(features, k).ravel()
    ids = np.char.add(np.char.add(data["game"][valid], "/"), data["player"][valid])
    report = paired(np.repeat(data["day"][valid], k.shape[1]), np.repeat(ids, k.shape[1]), y, predictions)
    report["coverage"] = coverage(x)
    report["market"] = report["estimated_fills"] = None
    return report


def roi_difference(picks, reference, days):
    """Resample the same calendar for both strategies, including days without orders."""
    if not picks or not reference:
        return None
    calendar = sorted(set(days))
    index = {day: i for i, day in enumerate(calendar)}
    draws = np.random.default_rng(42).integers(0, len(calendar), size=(2000, len(calendar)))

    def returns(rows):
        profit, spend = np.zeros(len(calendar)), np.zeros(len(calendar))
        for row in rows:
            if row["payout"] is not None:
                i = index[row["date"]]
                cost = float(row["spent_usd"])
                spend[i] += cost
                profit[i] += float(row["shares"]) * row["payout"] - cost
        denom = spend[draws].sum(axis=1)
        return profit.sum() / spend.sum(), np.divide(profit[draws].sum(axis=1), denom,
                                                     out=np.full(len(denom), np.nan), where=denom > 0)

    a, x = returns(picks)
    b, y = returns(reference)
    return compare.interval(a - b, (x - y)[np.isfinite(x - y)])


def estimated(scenarios):
    picks, fills = {}, {}
    for name, rows in scenarios.items():
        picks[name], _ = phase5.estimated_orders(rows)
        lookup = {(r["venue"], r["market_id"]): r for r in rows}
        fills[name] = phase5.finish(picks[name], lookup, {}, True)["overall"]
    days = [r["game_date"].isoformat() for r in scenarios["v3"]]
    for name in ("strict", "roles", "v5"):
        for ref in ("v3", "strict"):
            if name == ref:
                continue
            fills[name]["clv_delta_vs_" + ref] = compare.clv_difference(picks[name], picks[ref])
            fills[name]["net_roi_delta_vs_" + ref] = roi_difference(picks[name], picks[ref], days)
    # A midpoint forecast has no positive edge after crossing the spread and paying fees.
    fills["market"] = {"picks": 0, "clv": None, "net_roi": None}
    return fills


def holdout(models):
    held, mapping = held_features()
    sample, indexes, _ = priced_rows()
    selected = mapping[indexes]
    x = held[selected]
    k = np.asarray([r["threshold"] for r in sample])[:, None]
    poly = np.array([r["venue"] == "Polymarket" for r in sample])
    y = np.asarray([r["payout"] for r in sample])
    days = [r["game_date"] for r in sample]
    ids = [r["game_id"] + "/" + r["player_id"] for r in sample]
    predictions = {"v3": np.asarray([r["probability"] for r in sample]),
                   "market": np.asarray([r["market"] for r in sample])}
    scenarios = {"v3": sample}
    for name, model in models.items():
        features = x[:, :len(minutes.STRICT)] if name == "strict" else x
        over = model.over(features, k).ravel()
        plays = model.plays(features)
        predictions[name] = np.where(poly, over * plays, over)
        scenarios[name] = [{**row, "conditional": float(p), "p_plays": float(a)}
                           for row, p, a in zip(sample, over, plays)]
    report = paired(days, ids, y, predictions)
    report["coverage"] = coverage(held[np.unique(selected)])
    report["estimated_fills"] = estimated(scenarios)
    report["verified_fills"] = 0
    return report


def check_frozen(report, reference):
    for key in ("player_games", "lines", "days"):
        if report[key] != reference[key]:
            raise ValueError(f"Changed frozen sample: {key}")
    for name in ("v3", "strict", "market"):
        if name in reference["scores"] and report["scores"][name] != reference["scores"][name]:
            raise ValueError(f"Changed frozen metrics: {name}")
    if "estimated_fills" in reference:
        for name in ("v3", "strict"):
            actual = report["estimated_fills"][name]
            if any(actual.get(key) != value for key, value in reference["estimated_fills"][name].items()):
                raise ValueError(f"Changed frozen paper results: {name}")


def main():
    with np.load(ROOT / "training.npz") as archive:
        data = dict(archive)
    models = {"strict": ContextModel("strict"), "roles": Scorer("roles"), "v5": Scorer()}
    frozen = json.loads((V4 / "evaluation.json").read_text(encoding="utf-8"))
    valid = validation(data, models)
    check_frozen(valid, frozen["validation"])
    with open_dataset() as db:
        n = db.execute("SELECT count(*) FROM exchange_prices WHERE observed_at < ?", [HOLDOUT_START]).fetchone()[0]
    results = {"validation": valid, "model": models["v5"].meta,
               "blend": {"pre_holdout_price_rows": n, "fitted": False}}
    print("Locked validation", valid["player_games"], flush=True)
    results["holdout"] = holdout(models)
    check_frozen(results["holdout"], frozen["holdout"]["timed"])
    (ROOT / "evaluation.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    for name in ("validation", "holdout"):
        print(name, {model: round(s["log_loss"]["value"], 6) for model, s in results[name]["scores"].items()})


if __name__ == "__main__":
    main()
