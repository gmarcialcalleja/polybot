"""Prospective-only challenger portfolio and matched probability/defense experiment."""

import hashlib
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from . import ledger, challenger
from .challenger import MODEL_ID, PARAMETERS
from .evaluation import calibration
from .http import SourceError
from .report import bet_label

PATH = Path('tracking/challenger_v2_ledger.json')
PERFORMANCE = Path('tracking/challenger_v2_performance.json')


def load():
    data = ledger.load(PATH)
    if (data.get('bets') or data.get('observations')) and 'model_id' not in data:
        raise SourceError('Unversioned nonempty experiment history; refusing to mix model results')
    if data.get('model_id', MODEL_ID) != MODEL_ID:
        raise SourceError('Challenger model version mismatch; refusing to mix experiments')
    data.setdefault('model_id', MODEL_ID)
    implementation = hashlib.sha256(Path(challenger.__file__).read_text(encoding='utf-8').encode()).hexdigest()
    if data.get('implementation_sha256', implementation) != implementation:
        raise SourceError('Challenger implementation changed without a new experiment version')
    data.setdefault('implementation_sha256', implementation)
    data.setdefault('start_date', datetime.fromisoformat(data['started_at']).astimezone(
        ZoneInfo('America/New_York')).date().isoformat())
    data.setdefault('parameters', dict(PARAMETERS))
    if data['parameters'] != PARAMETERS:
        raise SourceError('Challenger parameters changed without a new experiment version')
    data.setdefault('observations', [])
    data.setdefault('protocol', {'development_days': 14, 'minimum_validation_days': 14,
                                'minimum_validation_player_days': 200,
                                'automatic_promotion': False,
                                'defense_active': False,
                                'rules': 'Frozen configuration. No fitting to legacy ledger outcomes. '
                                         'First 14 calendar days are development monitoring; '
                                         'subsequent dates are untouched prospective validation. '
                                         'Changes require a new version/ledger, never rewrite old forecasts.'})
    return data


def settle(data, http):
    fetched = {}
    ledger.settle(data, http, fetched)
    ledger.settle({'bets': data['observations']}, http, fetched)


def record(data, report):
    if date.fromisoformat(report['date']) < date.fromisoformat(data['start_date']):
        raise SourceError('Refusing retrospective challenger records before experiment launch')
    experiment = report.get('challenger', {})
    ledger.record(data, {'picks': experiment.get('picks', [])}, report, delivery='paper_comparison_snapshot')
    existing = {r['key'] for r in data['observations']}
    # Prefer OVER for consistent scoring; use UNDER only if its opposite had no executable quote.
    candidates = sorted(experiment.get('candidates', []), key=lambda c: c['side'] == 'under')
    for c in candidates:
        key = f"{report['date']}:{c['venue']}:{c['id']}"
        if key in existing:
            continue
        data['observations'].append({'key': key, 'date': report['date'], 'recorded_at': ledger.now(),
            'quote_at': report.get('generated_at'), 'model_id': MODEL_ID, 'observation_only': True,
            'venue': c['venue'], 'market_id': c['id'], 'side': c['side'], 'player': c['player'],
            'token': c.get('token'), 'status': 'pending', 'result': None,
            'model_probability': c['estimate']['probability'],
            'baseline_probability': c.get('baseline_probability'),
            'no_defense_probability': c['no_defense_probability'],
            'defense_trial_probability': c['defense_trial_probability'],
            'defense_rank': c['defense_rank'], 'defense_snapshot': report.get('sources', {}).get('defense'),
            'price': c['price'], 'threshold': c['threshold'],
            'distribution_evidence': {k: v for k, v in c['distribution'].items() if k not in ('weights', 'centers')}})
        existing.add(key)


def summary(data):
    result = ledger.summary(data)
    observations = data['observations']
    start = date.fromisoformat(data['start_date'])
    cutoff = start+timedelta(days=data['protocol']['development_days'])
    paired = [r for r in observations if r.get('baseline_probability') is not None]
    holdout = [r for r in paired if date.fromisoformat(r['date']) >= cutoff]
    test_defense = [r for r in observations if date.fromisoformat(r['date']) >= cutoff]
    unique_days = {(r['date'], r['player']) for r in test_defense if r['status'] == 'settled'}
    dates = {r['date'] for r in test_defense if r['status'] == 'settled'}
    ready = (len(unique_days) >= data['protocol']['minimum_validation_player_days']
             and len(dates) >= data['protocol']['minimum_validation_days'])
    result.update(protocol=data['protocol'], validation_start=str(cutoff),
                  frozen_parameters=data['parameters'], observation_count=len(observations),
                  prospective_all=calibration(observations),
                  matched_all={'baseline': calibration(paired, 'baseline_probability'),
                               'challenger': calibration(paired)},
                  matched_holdout={'baseline': calibration(holdout, 'baseline_probability'),
                                   'challenger': calibration(holdout)},
                  defense_holdout={'no_adjustment': calibration(test_defense, 'no_defense_probability'),
                                   'trial_adjustment': calibration(test_defense, 'defense_trial_probability')},
                  validation_player_days=len(unique_days), validation_dates=len(dates),
                  evidence_status='ready_for_manual_review_not_proven' if ready else 'insufficient_future_evidence')
    return result


def save(data):
    ledger.save_json(PATH, data)
    ledger.save_json(PERFORMANCE, summary(data))


def message(data, report, preview=False):
    experiment = report.get('challenger', {})
    s = summary(data)
    t, c = s['overall'], s['overall']['calibration']
    rate = 'N/A' if t['accuracy'] is None else f"{t['accuracy']:.1%}"
    roi = 'N/A' if t['net_roi'] is None else f"{t['net_roi']:+.1%}"
    content = (f"{MODEL_ID} — PAPER-ONLY COMPARISON"+(' — PREVIEW NOT SAVED' if preview else '')+'\n'
        + f"Status: {experiment.get('status', 'unavailable')}. "
        + f"{len(experiment.get('candidates', []))} options valued; {len(experiment.get('picks', []))} paper picks.\n"
        + f"Separate record: {t['wins']}W/{t['losses']}L; win rate {rate}; "
        + f"net profit ${t['net_profit_usd']:+.2f}; net ROI {roi}; {t['pending']} pending; {t['unpriced']} unpriced.\n")
    if c['count']:
        content += f"Pick calibration n={c['count']}: Brier {c['brier_score']:.3f}; predicted {c['mean_predicted']:.1%}, observed {c['observed_win_rate']:.1%}.\n"
    else:
        content += 'Pick calibration: waiting for future settlements.\n'
    matched = s['matched_holdout']
    n = matched['baseline']['count']
    content += f"Matched holdout n={n}; validation starts {s['validation_start']}. "
    if n:
        content += f"Brier baseline {matched['baseline']['brier_score']:.3f} / challenger {matched['challenger']['brier_score']:.3f}. "
    content += '\nDefense adjustment remains OFF; trial scored separately. No automatic promotion.\n'
    for p in experiment.get('picks', []):
        line = f"{p['venue']}: {p['player']} {bet_label(p)} | model {p['estimate']['probability']:.0%}, estimated ROI {p['expected_roi']:+.0%}\n"
        if len(content)+len(line) < 1750:
            content += line
    if experiment.get('errors'):
        content += 'Challenger errors recorded in artifact; baseline continues separately.\n'
    content += 'Fixed $10 paper budgets with entry fees. All picks/evidence in artifact. Unvalidated model; no trades placed.'
    return {'content': content[:2000], 'embeds': [], 'allowed_mentions': {'parse': []}}
