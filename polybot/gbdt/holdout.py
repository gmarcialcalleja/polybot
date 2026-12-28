"""One frozen exchange-era run. Pricing and live observations can be added later."""

import gzip
import hashlib
import json
import os
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from .. import safety
from ..gbdt_model import ROOT, Model
from ..historical.__main__ import open_dataset
from .features import HOLDOUT_START
from .replay import forecast_markets, outcomes

FROZEN = ROOT / "holdout"


def fingerprint(root):
    files = [Path(root) / name for name in ("model.json", "scoring.txt", "availability.txt")]
    files += [Path(__file__).with_name(name) for name in ("features.py", "replay.py")]
    files += [Path(safety.__file__)]
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}


def freeze(db, root=ROOT, target=FROZEN):
    """Persist the predictions and labels once, before computing any evaluation metrics."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock", timeout=10):
        if target.exists():
            raise ValueError("Holdout already frozen. Use the existing forecasts.")
        end = db.execute("SELECT max(game_date) FROM games").fetchone()[0]
        if end is None or end < HOLDOUT_START:
            raise ValueError("No exchange-era data")
        manifest = {"model_hashes": fingerprint(root), "holdout_start": HOLDOUT_START.isoformat(),
                    "through": end.isoformat(), "cutoff_minutes": 60, "min_edge": 0.03,
                    "max_edge": 0.15, "max_age_minutes": 30, "caps_usd": [10, 20, 50],
                    "promotion_player_games": 500, "bootstrap_draws": 2000, "seed": 42}
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "frozen"
            stage.mkdir()
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            rows, skipped = forecast_markets(db, Model.load(root), end)
            with gzip.open(stage / "predictions.jsonl.gz", "wt", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, default=str, allow_nan=False) + "\n")
            results = outcomes(db)
            with gzip.open(stage / "results.jsonl.gz", "wt", encoding="utf-8") as stream:
                for row in rows:
                    key = row["venue"], row["market_id"]
                    stream.write(json.dumps([*key, *results[key]], allow_nan=False) + "\n")
            (stage / "skipped.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
            os.replace(stage, target)
    return len(rows)


def read(target=FROZEN):
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    skipped = json.loads((target / "skipped.json").read_text(encoding="utf-8"))
    with gzip.open(target / "results.jsonl.gz", "rt", encoding="utf-8") as stream:
        labels = {(venue, mid): result for venue, mid, *result in map(json.loads, stream)}
    with gzip.open(target / "predictions.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = []
        for line in stream:
            row = json.loads(line)
            row["game_date"] = date.fromisoformat(row["game_date"])
            for name in ("opened_at", "tipoff_utc"):
                row[name] = datetime.fromisoformat(row[name])
            row["played"], row["points"], row["payout"] = labels[row["venue"], row["market_id"]]
            rows.append(row)
    return manifest, skipped, rows


if __name__ == "__main__":
    with open_dataset() as db:
        print(f"Frozen {freeze(db)} contract forecasts")
