"""Refresh existing paper results only. Never generate picks, post or place orders."""

import argparse
import copy
import json

from . import ledger, comparison
from .http import Http, SourceError


SETTLEMENT_FIELDS = {'status', 'result', 'payout_per_share', 'payout_usd', 'net_profit_usd',
                     'settled_at', 'settlement_source', 'settlement_evidence',
                     'last_checked_at', 'settlement_error'}


def verify_preserved(before, after):
    for collection in ('bets', 'observations'):
        old, new = before.get(collection, []), after.get(collection, [])
        if len(old) != len(new):
            raise SourceError('Reconciliation cannot add or delete forecasts/bets')
        for a, b in zip(old, new):
            if {k: v for k, v in a.items() if k not in SETTLEMENT_FIELDS} != {
                    k: v for k, v in b.items() if k not in SETTLEMENT_FIELDS}:
                raise SourceError('Reconciliation cannot change saved entries or model forecasts')
            if a['status'] == 'settled' and a != b:
                raise SourceError('Reconciliation cannot rewrite already settled results')
    if {k: v for k, v in before.items() if k not in ('bets', 'observations')} != {
            k: v for k, v in after.items() if k not in ('bets', 'observations')}:
        raise SourceError('Reconciliation cannot change model configuration or protocol')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Persist confirmed settlement updates; otherwise preview only')
    args = parser.parse_args()
    if not ledger.LEDGER.exists() or not comparison.PATH.exists():
        raise SourceError('Existing baseline and challenger ledgers are required; refusing to initialize history')
    baseline, shadow = ledger.load(), comparison.load()
    before = copy.deepcopy((baseline, shadow))
    http = Http()
    ledger.settle(baseline, http)
    comparison.settle(shadow, http)
    verify_preserved(before[0], baseline)
    verify_preserved(before[1], shadow)
    if args.write:
        ledger.save(baseline)
        comparison.save(shadow)
    output = {'saved': args.write, 'new_recommendations': 0, 'trades_placed': 0}
    for label, old, new in (('baseline', before[0], baseline), ('challenger', before[1], shadow)):
        output[label] = {'newly_settled_bets': sum(a['status'] == 'pending' and b['status'] == 'settled'
                                  for a, b in zip(old['bets'], new['bets'])),
                         'newly_settled_observations': sum(a['status'] == 'pending' and b['status'] == 'settled'
                                  for a, b in zip(old.get('observations', []), new.get('observations', []))),
                         'totals': {k: v for k, v in ledger.totals(new['bets']).items() if k != 'calibration'}}
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
