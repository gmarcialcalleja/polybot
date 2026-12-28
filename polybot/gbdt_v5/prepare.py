"""Join Phase 6 inputs to strictly lagged box scores and official injury submissions."""

import gzip
import json
from collections import defaultdict
from datetime import date

import numpy as np

from ..gbdt.features import COLUMNS as BASE, HOLDOUT_START, fixtures
from ..gbdt.holdout import FROZEN
from ..gbdt_v4.model import inputs
from ..historical.__main__ import open_dataset
from ..historical.context import ROOT as V4
from ..historical.sources import ROOT as HISTORICAL
from . import ROOT
from .roles import COLUMNS, Roles

GROUP = {"PG": "G", "SG": "G", "G": "G", "SF": "F", "PF": "F", "F": "F", "C": "C"}


def sources(db, before):
    """Starter labels belong to the completed box score, never the upcoming lineup."""
    starts = {}
    csv = HISTORICAL / "raw/nba/PlayerStatistics.csv"
    for gid, pid, pos in db.execute("""
        SELECT lpad(gameId, 10, '0'), personId, startingPosition
        FROM read_csv(?, all_varchar=true)
        WHERE gameDate < ? AND startingPosition IS NOT NULL
    """, [str(csv), before.isoformat()]).fetchall():
        if pos in GROUP:
            starts[gid, pid] = GROUP[pos]
    reports = defaultdict(list)
    for gid, team, at, pid, status, name in db.execute("""
        SELECT a.game_id, a.team, a.source_at, a.player_id, a.status, a.player_name
        FROM read_parquet(?) a JOIN games g USING (game_id)
        WHERE g.game_date < ? AND NOT postgame AND a.source_at <= a.observed_at
          AND a.observed_at < g.tipoff_utc - INTERVAL '60 minutes'
        QUALIFY source_at = max(source_at) OVER (PARTITION BY a.game_id, a.team)
    """, [str(V4 / "availability.parquet"), before]).fetchall():
        reports[gid, team].append((at, pid, status, name))
    return starts, reports


def replay(schedule, starts, reports, targets, size):
    history = Roles(starts)
    finals = iter(sorted(schedule, key=lambda pair: pair[0].available_at))
    pending = next(finals, None)
    result = np.full((size, len(COLUMNS)), np.nan, dtype=np.float32)
    for game, _ in schedule:
        while pending and pending[0].available_at < game.cutoff:
            history.add(*pending)
            pending = next(finals, None)
        for idx, pid, team in targets.get(game.game_id, ()):
            side = team or game.away
            if side not in (game.home, game.away):
                raise ValueError("Invalid matchup")
            result[idx] = history.features_at(game, pid, side, reports.get((game.game_id, side), ()))
    if np.isnan(result[:, COLUMNS.index("own_unknown")]).any():
        raise ValueError("Missing games from frozen cohort")
    return result


def training():
    with np.load(V4 / "inputs.npz") as archive:
        data = {name: archive[name] for name in ("day", "season", "game", "player", "played", "points")}
        base = archive["train"]
        strict = inputs(base, archive["context"][:len(base)], "strict")
    if np.any(data["day"] >= np.datetime64(HOLDOUT_START)):
        raise ValueError("Holdout in training data")
    targets = defaultdict(list)
    with open_dataset() as db:
        schedule = fixtures(db, HOLDOUT_START)
        home = {g.game_id: g.home for g, _ in schedule}
        for i, (gid, pid) in enumerate(zip(data["game"], data["player"])):
            team = home[gid] if base[i, BASE.index("home")] else None
            targets[gid].append((i, pid, team))
        roles = replay(schedule, *sources(db, HOLDOUT_START), targets, len(base))
    # Labels are stored separately and never used to construct the feature matrix.
    minutes = {(g.game_id, r.player_id): r.minutes for g, roster in schedule for r in roster if r.played}
    data["minutes"] = np.array([minutes.get(key, np.nan) for key in zip(data["game"], data["player"])],
                               dtype=np.float32)
    if np.any(data["played"] & ~np.isfinite(data["minutes"])):
        raise ValueError("Missing minutes on an original appearance")
    data["x"] = np.column_stack((strict, roles))
    ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "training.npz", **data)
    print("Training inputs", data["x"].shape, "position known", roles[:, 3].mean(), flush=True)


def held_features():
    """Only called after tuning. Read the frozen forecast keys without loading outcomes."""
    manifest = json.loads((FROZEN / "manifest.json").read_text(encoding="utf-8"))
    before = date.fromisoformat(manifest["through"]) + date.resolution
    with np.load(V4 / "inputs.npz") as archive:
        base = archive["holdout"]
        strict = inputs(base, archive["context"][len(archive["train"]):], "strict")
        mapping = archive["mapping"]
    targets = defaultdict(list)
    keys = {}
    with gzip.open(FROZEN / "predictions.jsonl.gz", "rt", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            key = row["game_id"], row["player_id"]
            if key not in keys:
                keys[key] = len(keys)
                targets[key[0]].append((keys[key], key[1], row["team"]))
            if keys[key] != mapping[index]:
                raise ValueError("Frozen mapping changed")
    with open_dataset() as db:
        roles = replay(fixtures(db, before), *sources(db, before), targets, len(base))
    return np.column_stack((strict, roles)), mapping


if __name__ == "__main__":
    training()
