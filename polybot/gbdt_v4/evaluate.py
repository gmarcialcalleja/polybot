"""Compare v4 variants against v3 on the same validation and frozen market samples."""

import json

import numpy as np

from ..gbdt import holdout, observations, phase5, train
from ..gbdt.features import VALIDATION_START
from ..gbdt_model import Model
from ..historical.__main__ import open_dataset
from ..historical.context import ROOT
from ..historical.sources import Archive
from . import compare
from .model import MODES, ContextModel, inputs


def validation(data, models):
    valid = data["played"] & (data["day"] >= np.datetime64(VALIDATION_START))
    x = data["train"][valid]
    context = data["context"][:len(valid)][valid]
    k = train.practice_lines(x)
    y = data["points"][valid, None] >= k
    predictions = {"v3": Model.load().survival(x, k).ravel()}
    for mode, model in models.items():
        features = inputs(x, context, mode)
        predictions[mode] = model.over(features, k).ravel()
    ids = np.char.add(np.char.add(data["game"][valid], "/"), data["player"][valid])
    result = compare.score(np.repeat(data["day"][valid], k.shape[1]), np.repeat(ids, k.shape[1]),
                           y.ravel(), predictions)
    baseline = json.loads((holdout.ROOT / "validation.json").read_text(encoding="utf-8"))
    if result["player_games"] != baseline["player_games"]:
        raise ValueError("Different v3 validation cohort")
    if abs(result["scores"]["v3"]["log_loss"]["value"] - baseline["all"]["gbdt_v3.0"]["log_loss"]) > 1e-9:
        raise ValueError("v3 validation predictions changed")
    return result


def priced_rows():
    _, _, rows = holdout.read()
    with open_dataset() as db:
        observations.attach_prices(rows, observations.historic_prices(db, Archive()))
    indexes = [i for i, r in enumerate(rows) if r["market"] is not None and r["payout"] in (0, 1)
               and (r["venue"] != "Kalshi" or r["played"])]
    sample = [rows[i] for i in indexes]
    baseline = json.loads((holdout.ROOT / "evaluation.json").read_text(encoding="utf-8"))
    paired = baseline["paired_market_settlement"]
    if len(sample) != paired["contracts"] or len({(r["game_id"], r["player_id"]) for r in sample}) != paired["player_games"]:
        raise ValueError("Original market sample unavailable")
    return sample, indexes, paired


def holdout_scores(data, models):
    sample, indexes, paired = priced_rows()
    mapping = data["mapping"][indexes]
    x = data["holdout"][mapping]
    context = data["context"][len(data["train"]) + mapping]
    k = np.asarray([r["threshold"] for r in sample])[:, None]
    poly = np.array([r["venue"] == "Polymarket" for r in sample])
    outcomes = np.array([r["payout"] for r in sample])
    days = [r["game_date"] for r in sample]
    ids = [r["game_id"] + "/" + r["player_id"] for r in sample]
    initial = {"v3": np.asarray([r["probability"] for r in sample]), "market": np.asarray([r["market"] for r in sample])}
    results = {}
    for scenario in ("timed", "closing_proxy"):
        predictions = dict(initial)
        scenarios = {"v3": sample}
        for mode, model in models.items():
            features = inputs(x, context, mode, use_timed=scenario == "timed")
            over = model.over(features, k).ravel()
            plays = model.plays(features)
            predictions[mode] = np.where(poly, over * plays, over)
            scenarios[mode] = [{**r, "conditional": float(p), "p_plays": float(a)}
                               for r, p, a in zip(sample, over, plays)]
        report = compare.score(days, ids, outcomes, predictions)
        if abs(report["scores"]["v3"]["log_loss"]["value"] - paired["probability"]["log_loss"]["value"]) > 1e-9:
            raise ValueError("v3 holdout baseline differs")
        report["estimated_fills"] = {}
        reference = None
        for name, rows in scenarios.items():
            picks, _ = phase5.estimated_orders(rows)
            lookup = {(r["venue"], r["market_id"]): r for r in rows}
            perf = phase5.finish(picks, lookup, {}, True)["overall"]
            if name == "v3":
                reference = picks
            elif picks and reference:
                perf["clv_delta_vs_v3"] = compare.clv_difference(picks, reference)
            report["estimated_fills"][name] = perf
        # The market midpoint cannot clear an ask plus a positive fee.
        report["estimated_fills"]["market"] = {"picks": 0, "clv": None, "clv_delta_vs_v3": None}
        results[scenario] = report
    results["coverage"] = {
        "timed_lines": int(np.isfinite(context[:, 5]).sum()),
        "closing_lines": int(np.isfinite(context[:, 0]).sum()),
        "injury_reports": int(np.isfinite(context[:, 10]).sum()),
        "contracts": len(sample), "verified_fills": 0,
    }
    return results


def main():
    with np.load(ROOT / "inputs.npz") as archive:
        data = dict(archive)
    models = {mode: ContextModel(mode) for mode in MODES}
    results = {"validation": validation(data, models), "holdout": holdout_scores(data, models)}
    (ROOT / "evaluation.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    for name, report in (("validation", results["validation"]), *[(k, results["holdout"][k])
                         for k in ("timed", "closing_proxy")]):
        print(name, report["player_games"], {mode: round(s["log_loss"]["value"], 6)
                                             for mode, s in report["scores"].items()})


if __name__ == "__main__":
    main()
