"""Read-only probability scoring, never a fit to observed betting outcomes."""

import math


def calibration(rows, field='model_probability'):
    pairs = [(float(r[field]), int(r['result'] == 'win')) for r in rows
             if r.get('status') == 'settled' and r.get('result') in ('win', 'loss')
             and r.get(field) is not None]
    bins = []
    for i in range(5):
        group = [(p, y) for p, y in pairs if min(4, int(p*5)) == i]
        bins.append({'lower': i/5, 'upper': (i+1)/5, 'count': len(group),
                     'mean_predicted': sum(p for p, _ in group)/len(group) if group else None,
                     'observed_win_rate': sum(y for _, y in group)/len(group) if group else None})
    return {'count': len(pairs),
            'mean_predicted': sum(p for p, _ in pairs)/len(pairs) if pairs else None,
            'observed_win_rate': sum(y for _, y in pairs)/len(pairs) if pairs else None,
            'brier_score': sum((p-y)**2 for p, y in pairs)/len(pairs) if pairs else None,
            'log_loss': sum(-math.log(max(1e-6, min(1-1e-6, p)) if y else
                                     1-max(1e-6, min(1-1e-6, p))) for p, y in pairs)/len(pairs) if pairs else None,
            'bins': bins, 'note': 'Binary final outcomes only; partial/unresolved excluded. '
                     'Brier/log loss measure overall probability quality, not calibration alone.'}
