"""Frozen prospective challenger. Never reads the betting ledger to fit a model."""

import math
from datetime import date, datetime, timezone
from statistics import mean, pstdev

from . import kalshi, markets
from .http import SourceError
from .model import value
from .stats import normalize

MODEL_ID = 'challenger_v2.0'
# Prespecified design assumptions, NOT fitted to the existing W/L record.
PARAMETERS = {'recent_games': 20, 'history_games': 82, 'min_history': 30,
              'recent_prior_strength': 20, 'recent_half_life': 10,
              'older_half_life': 40, 'minimum_projected_minutes': 20,
              'minute_scale_min': .5, 'minute_scale_max': 1.5,
              'kernel_floor_points': 3, 'kernel_sd_factor': .4,
              'role_change_limit': .25, 'selection_se_multiplier': 1.64,
              'selection_error_floor': .03, 'probability_floor': .01,
              'defense_trial_max_mean_change': .03, 'active_defense_coefficient': 0}


def distribution(stats, as_of, defense_rank):
    """One smoothed, weighted score distribution shared across all thresholds/sides."""
    games = sorted({(g.date, g.opponent): g for g in stats.games
                    if g.date < as_of and g.minutes > 0}.values(), key=lambda g: g.date, reverse=True)[:82]
    if any(not all(math.isfinite(x) and x >= 0 for x in (g.minutes, g.points)) for g in games):
        raise SourceError('Challenger: invalid game values')
    if len(games) < PARAMETERS['min_history']:
        raise SourceError('Challenger: fewer than 30 completed appearances')
    season_end = as_of.year + (as_of.month >= 10)
    if sum(g.date >= date(season_end-1, 10, 1) for g in games) < 5:
        raise SourceError('Challenger: fewer than 5 current-season appearances')
    if (as_of-games[0].date).days > 14:
        raise SourceError('Challenger: no appearance in last 14 days; role proxy stale')
    recent, older = games[:20], games[20:]
    avg3, avg10, avg20 = (mean(g.minutes for g in games[:n]) for n in (3, 10, 20))
    projected = min(48, .5*avg3+.3*avg10+.2*avg20)
    if projected < PARAMETERS['minimum_projected_minutes']:
        raise SourceError('Challenger: minutes projection proxy below 20')
    role_change = abs(avg3/avg10-1) > PARAMETERS['role_change_limit']
    recent_weight = len(recent)/(len(recent)+PARAMETERS['recent_prior_strength'])
    weights = []
    for group, half_life, mass in ((recent, 10, recent_weight), (older, 40, 1-recent_weight)):
        raw = [2**(-i/half_life) for i in range(len(group))]
        weights.extend(mass*w/sum(raw) for w in raw)
    # Minutes are observed, not invented starters/teammate-absence projections.
    centers = [g.points*min(1.5, max(.5, projected/g.minutes)) for g in games]
    center = sum(w*x for w, x in zip(weights, centers))
    variance = sum(w*(x-center)**2 for w, x in zip(weights, centers))
    effective_n = 1/sum(w*w for w in weights)
    minutes_sd = pstdev(g.minutes for g in recent)
    points_per_minute = sum(g.points for g in recent)/sum(g.minutes for g in recent)
    bandwidth = math.sqrt(max(3, .4*math.sqrt(variance))**2
                          + (minutes_sd*points_per_minute)**2 + variance/effective_n)
    return {'centers': centers, 'weights': weights, 'bandwidth': bandwidth,
            'effective_n': effective_n, 'projected_minutes': projected,
            'minutes_last3': avg3, 'minutes_last10': avg10, 'minutes_last20': avg20,
            'role_change_flag': role_change, 'history_games': len(games),
            'recent_weight': recent_weight, 'history_last_date': games[0].date.isoformat(),
            'defense_rank': defense_rank}


def over_probability(dist, threshold, trial=False):
    # Continuity correction: >=25 points has boundary 24.5.
    # KDE retains the empirical distribution instead of assuming points are Poisson.
    shift = ((dist['defense_rank']-15.5)/14.5 * PARAMETERS['defense_trial_max_mean_change']
             if trial else 0)
    p = sum(w*.5*(1+math.erf((center*(1+shift)-threshold+.5)/
                             (dist['bandwidth']*math.sqrt(2))))
            for w, center in zip(dist['weights'], dist['centers']))
    floor = PARAMETERS['probability_floor']
    return min(1-floor, max(floor, p))


def forecast(dist, threshold, side):
    over = over_probability(dist, threshold)
    trial_over = over_probability(dist, threshold, trial=True)
    p = 1-over if side == 'under' else over
    trial = 1-trial_over if side == 'under' else trial_over
    # Conservative screening heuristic, not a validated confidence interval.
    error = math.sqrt(p*(1-p)/dist['effective_n'] + PARAMETERS['selection_error_floor']**2)
    lower = max(0, p-PARAMETERS['selection_se_multiplier']*error)
    return p, trial, lower


def select(candidates):
    eligible = [c for c in candidates if c['conservative_edge'] > 0
                and not c['distribution']['role_change_flag']]
    # Highest conservative edge decides the side for each player across exchanges.
    side_for = {}
    for c in sorted(eligible, key=lambda c: c['conservative_edge'], reverse=True):
        side_for.setdefault(normalize(c['player']), c['side'])
    picks = []
    for venue in ('Polymarket', 'Kalshi'):
        for side in ('over', 'under'):
            seen = set()
            for c in sorted(eligible, key=lambda c: c['conservative_edge'], reverse=True):
                key = normalize(c['player'])
                if (c['venue'] == venue and c['side'] == side and side_for[key] == side
                        and key not in seen and len(seen) < 3):
                    picks.append(c)
                    seen.add(key)
    return picks


def analyze(http, inputs, provider, stats_cache, baseline, day, quote_functions=None):
    """Independent eligibility and picks; baseline candidates are never mutated."""
    quote_functions = quote_functions or {'Polymarket': markets.quote, 'Kalshi': kalshi.quote}
    result = {'model_id': MODEL_ID, 'status': 'ok', 'parameters': PARAMETERS,
              'candidates': [], 'picks': [], 'skipped': [], 'errors': []}
    distributions, failures = {}, {}
    baseline_probs = {(p['venue'], p['id']):
                      (1-p['estimate']['probability'] if p['side'] == 'under' else p['estimate']['probability'])
                      for p in baseline.get('candidates', [])}
    for item in inputs:
        contract, player = item['contract'], item['player']
        key = normalize(player['name'])
        try:
            if player['game']['start'] <= datetime.now(timezone.utc) or player['game']['state'] != 'pre':
                raise SourceError('Challenger: game no longer in pregame state')
            if key in failures:
                raise SourceError(failures[key])
            if key not in distributions:
                try:
                    if key not in stats_cache:
                        stats_cache[key] = provider.player(player['name'], day, player.get('id'))
                    distributions[key] = distribution(stats_cache[key], day, item['rank'])
                except SourceError as exc:
                    failures[key] = str(exc)
                    raise
            dist = distributions[key]
            side = contract.get('side', 'over')
            p, trial, lower = forecast(dist, contract['threshold'], side)
            q = quote_functions[contract['venue']](http, contract, 10)
            metrics = value(p, q['price'], fee_per_share=q.get('fee_per_share', 0))
            bp = baseline_probs.get((contract['venue'], contract['id']))
            if bp is not None and side == 'under':
                bp = 1-bp
            notes = ['CHALLENGER PAPER ONLY; frozen parameters, no fitted calibration yet.',
                     'Shared scoring distribution: under probability = 1 - over probability.',
                     'Minutes proxy uses observed last 3/10/20 games; starter assignments unavailable.',
                     'Defense adjustment disabled pending prospective ablation evidence.']
            if dist['role_change_flag']:
                notes.append('Recent minutes role unstable; prediction recorded, bet withheld.')
            estimate = {'probability': p, 'history_games': dist['history_games'],
                        'effective_sample_size': dist['effective_n'],
                        'recent_weight': dist['recent_weight'],
                        'projected_minutes_proxy': dist['projected_minutes'], 'notes': notes}
            candidate = {**contract, **q, **metrics, 'side': side, 'model_id': MODEL_ID,
                         'player': player['name'], 'team': player['team'], 'opponent': player['opponent'],
                         'position': item['position'], 'defense_rank': item['rank'],
                         'distribution': dist, 'estimate': estimate,
                         'baseline_probability': bp, 'no_defense_probability': p,
                         'defense_trial_probability': trial, 'selection_probability': lower,
                         'conservative_edge': lower-metrics['cost_per_share'],
                         'stats_provider': 'ESPN', 'game_log_sources': stats_cache[key].log_sources}
            candidate.pop('teams', None)
            result['candidates'].append(candidate)
        except SourceError as exc:
            if any(text in str(exc) for text in ('request failed', 'invalid JSON', 'unexpected')):
                result['status'] = 'degraded'
            result['skipped'].append({'venue': contract['venue'], 'market': contract['id'],
                                       'player': player['name'], 'reason': str(exc)})
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            result['errors'].append({'market': contract.get('id'), 'reason': type(exc).__name__})
            result['status'] = 'degraded'
    result['picks'] = select(result['candidates'])
    return result
