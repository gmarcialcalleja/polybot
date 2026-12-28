"""Evaluate the locked minutes ablation on the two original Phase 6 cohorts."""

import json

import numpy as np

from ..gbdt import phase5, train
from ..gbdt.features import VALIDATION_START
from ..gbdt_v4 import compare
from ..gbdt_v4.evaluate import priced_rows
from ..gbdt_v4.model import ContextModel, inputs
from ..historical.context import ROOT as V4
from . import ROOT
from .model import Scorer, training_data


def validation(models):
    data = training_data()
    valid = data["played"] & (data["day"] >= np.datetime64(VALIDATION_START))
    x = data["x"][valid]
    k = train.practice_lines(x)
    y = data["points"][valid, None] >= k
    predictions = {name: model.over(x, k).ravel() for name, model in models.items()}
    ids = np.char.add(np.char.add(data["game"][valid], "/"), data["player"][valid])
    report = compare.score(np.repeat(data["day"][valid], k.shape[1]), np.repeat(ids, k.shape[1]),
                           y.ravel(), predictions, references=("strict",))
    report["market"] = report["estimated_fills"] = None
    return report


def roi_difference(picks, reference):
    """Pair the same day blocks for both portfolios, including days with only one model trading."""
    days = sorted({row["date"] for row in picks + reference})
    index = {day: i for i, day in enumerate(days)}
    draws = np.random.default_rng(42).integers(0, len(days), size=(2000, len(days)))

    def returns(rows):
        profit, spend = np.zeros(len(days)), np.zeros(len(days))
        for row in rows:
            if row["payout"] is None:
                continue
            i = index[row["date"]]
            cost = float(row["spent_usd"])
            spend[i] += cost
            profit[i] += float(row["shares"]) * row["payout"] - cost
        denom = spend[draws].sum(axis=1)
        samples = np.divide(profit[draws].sum(axis=1), denom, out=np.full(len(denom), np.nan), where=denom > 0)
        return profit.sum() / spend.sum(), samples

    a, x = returns(picks)
    b, y = returns(reference)
    return compare.interval(a - b, (x - y)[np.isfinite(x - y)])


def estimated_fills(sample, over, plays):
    picks, fills = {}, {}
    for name, forecasts in over.items():
        rows = [{**row, "conditional": float(p), "p_plays": float(a)}
                for row, p, a in zip(sample, forecasts, plays)]
        picks[name], _ = phase5.estimated_orders(rows)
        lookup = {(r["venue"], r["market_id"]): r for r in rows}
        fills[name] = phase5.finish(picks[name], lookup, {}, True)["overall"]
    fills["v5b"]["vs_strict"] = {
        "clv": compare.clv_difference(picks["v5b"], picks["strict"]),
        "net_roi": roi_difference(picks["v5b"], picks["strict"]),
    }
    fills["market"] = {"picks": 0, "clv": None, "net_roi": None}
    return fills


def holdout(models):
    sample, indexes, _ = priced_rows()
    with np.load(V4 / "inputs.npz") as archive:
        mapping = archive["mapping"][indexes]
        base = archive["holdout"][mapping]
        context = archive["context"][len(archive["train"]) + mapping]
    x = inputs(base, context, "strict")
    k = np.asarray([row["threshold"] for row in sample])[:, None]
    poly = np.array([row["venue"] == "Polymarket" for row in sample])
    plays = models["strict"].plays(x)
    if not np.array_equal(plays, models["v5b"].plays(x)):
        raise ValueError("Participation probabilities changed")
    over = {name: model.over(x, k).ravel() for name, model in models.items()}
    predictions = {name: np.where(poly, p * plays, p) for name, p in over.items()}
    predictions["market"] = np.asarray([row["market"] for row in sample])
    report = compare.score([row["game_date"] for row in sample],
                           [row["game_id"] + "/" + row["player_id"] for row in sample],
                           [row["payout"] for row in sample], predictions, references=("strict", "market"))
    report["estimated_fills"] = estimated_fills(sample, over, plays)
    report["verified_fills"] = 0
    return report


def check_frozen(report, frozen):
    for key in ("days", "lines", "player_games"):
        if report[key] != frozen[key]:
            raise ValueError(f"Different Phase 6 sample: {key}")
    for name in ("strict", "market"):
        if name not in report["scores"]:
            continue
        for key in ("log_loss", "brier", "calibration_error"):
            if report["scores"][name][key] != frozen["scores"][name][key]:
                raise ValueError(f"Changed Phase 6 {name} {key}")
    if report["estimated_fills"]:
        for key in ("picks", "clv", "net_roi"):
            if report["estimated_fills"]["strict"][key] != frozen["estimated_fills"]["strict"][key]:
                raise ValueError(f"Changed Phase 6 strict {key}")


def main():
    models = {"strict": ContextModel("strict"), "v5b": Scorer()}
    frozen = json.loads((V4 / "evaluation.json").read_text(encoding="utf-8"))
    valid = validation(models)
    check_frozen(valid, frozen["validation"])
    held = holdout(models)
    check_frozen(held, frozen["holdout"]["timed"])
    results = {"model": models["v5b"].meta, "validation": valid, "holdout": held}
    (ROOT / "evaluation.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    for name, report in (("validation", valid), ("holdout", held)):
        print(name, report["player_games"], report["days"],
              {key: round(value["log_loss"]["value"], 6) for key, value in report["scores"].items()})


if __name__ == "__main__":
    main()
