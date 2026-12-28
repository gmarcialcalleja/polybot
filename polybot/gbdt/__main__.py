"""Train and validate gbdt_v3.0 offline. The exchange era is reserved."""

import argparse
import json
import logging
from pathlib import Path

from ..gbdt_model import ROOT, Model
from ..historical.__main__ import open_dataset
from ..historical.sources import ROOT as HISTORICAL_ROOT
from .evaluate import evaluate
from .features import examples
from .train import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HISTORICAL_ROOT)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with open_dataset(args.data) as db:
        rows = list(examples(db))
    model = Model.load(args.output) if args.validate_only else fit(rows, args.output)
    results = evaluate(model, rows)
    path = args.output / "validation.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, metrics in results["matched"].items():
        print(f"{name}: log loss {metrics['log_loss']:.5f}, Brier {metrics['brier']:.5f}")
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
