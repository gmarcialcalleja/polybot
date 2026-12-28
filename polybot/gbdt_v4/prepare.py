"""Build context for the exact v3 sample without fitting on exchange-era labels."""

import json
import pickle
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from ..gbdt import holdout, train
from ..gbdt.features import COLUMNS, HOLDOUT_START, TRAIN_END, VALIDATION_START
from ..gbdt_model import ROOT as V3, Model
from ..historical.__main__ import open_dataset
from ..historical.context import ROOT
from .features import Context, chronological


def v3_rows(root=V3):
    """Read the locally generated v3 example cache, with its original training splits."""
    with (Path(root) / "training.pkl").open("rb") as stream:
        rows = pickle.load(stream)
    if any(r.game.day >= HOLDOUT_START for r in rows):
        raise ValueError("Unexpected exchange-era training example")
    manifest = json.loads((Path(root) / "model.json").read_text(encoding="utf-8"))
    counts = (sum(r.played and r.game.day < TRAIN_END for r in rows),
              sum(r.played and TRAIN_END <= r.game.day < VALIDATION_START for r in rows))
    if counts != (manifest["score_train_n"], manifest["score_calibration_n"]):
        raise ValueError("The cached sample differs from v3 training")
    return rows


def make():
    rows = v3_rows()
    manifest, _, held = holdout.read()
    frozen = manifest["model_hashes"]
    current = holdout.fingerprint(V3)
    if any(frozen[k] != current[k] for k in ("model.json", "scoring.txt", "availability.txt", "features.py")):
        raise ValueError("v3 model or features differ from the frozen holdout")
    by_game = defaultdict(list)
    home_index = COLUMNS.index("home")
    for index, row in enumerate(rows):
        team = row.game.home if row.features[home_index] else row.game.away
        by_game[row.game.game_id].append((index, row.player_id, team))
    # One feature vector per player-game, then expand it over the exact frozen contracts.
    keys = {}
    for row in held:
        key = row["game_id"], row["player_id"]
        if key not in keys:
            keys[key] = len(keys)
            by_game[key[0]].append((len(rows) + keys[key], key[1], row["team"]))
    values = np.full((len(rows) + len(keys), 15), np.nan, dtype=np.float32)
    base = np.full((len(keys), len(COLUMNS)), np.nan, dtype=np.float32)
    with open_dataset() as db:
        context = Context.load(db)
        for game, history in chronological(db, date.fromisoformat(manifest["through"])):
            for i, player_id, team in by_game.pop(game.game_id, ()):
                closing, timed, injury = context.for_game(game, history, player_id, team)
                values[i] = (*closing, *timed, *injury)
                if i >= len(rows):
                    base[i - len(rows)] = history.features(game, player_id, team)
    if by_game:
        raise ValueError("Missing games in the base calendar")
    mapping = np.array([keys[r["game_id"], r["player_id"]] for r in held])
    # Detect a changed history, even if the refreshed database has new completion times.
    model = Model.load()
    forecasts = []
    for i in range(0, len(base), 1024):
        forecasts.extend(model.predict(base[i:i+1024]))
    error = max(abs(forecasts[i].over(r["threshold"]) - r["conditional"]) for i, r in zip(mapping, held))
    if error > 1e-8:
        raise ValueError(f"Replayed v3 inputs disagree with frozen forecasts: {error}")
    if np.isfinite(values[:len(rows), 5:10]).any():
        raise ValueError("Unexpected pre-holdout timed lines. Review coverage before training.")
    np.savez_compressed(ROOT / "inputs.npz", train=train.matrix(rows), context=values,
                        holdout=base, mapping=mapping, day=np.array([r.game.day for r in rows], dtype="datetime64[D]"),
                        season=np.array([r.game.season for r in rows]), played=np.array([r.played for r in rows]),
                        points=np.array([r.points if r.played else -1 for r in rows]),
                        game=np.array([r.game.game_id for r in rows]), player=np.array([r.player_id for r in rows]))
    print(f"Prepared {len(rows)} original examples and {len(keys)} holdout player-games. Max v3 error {error:.3g}")


if __name__ == "__main__":
    make()
