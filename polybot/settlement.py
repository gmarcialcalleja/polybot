"""Narrow official CLOB settlement fallback for missing Gamma UMA metadata."""

import re
from decimal import Decimal

from . import markets
from .http import SourceError


def polymarket_settlement(http, market, gamma_url):
    # Never override explicit nonfinal/disputed states, or an open Gamma market.
    if market.get('closed') is not True or market.get('umaResolutionStatus') not in (None, ''):
        return market, gamma_url
    condition = market.get('conditionId')
    if not isinstance(condition, str) or not re.fullmatch(r'0x[0-9a-fA-F]{64}', condition):
        raise SourceError('Polymarket: closed market lacks a valid settlement condition ID')
    url = markets.CLOB + '/markets/' + condition
    clob = http.json(url)
    if not isinstance(clob, dict):
        raise SourceError('Polymarket: unsupported CLOB settlement response')
    if clob.get('condition_id') != condition:
        raise SourceError('Polymarket: CLOB settlement condition mismatch')
    if clob.get('closed') is not True:
        return market, gamma_url
    tokens = clob.get('tokens')
    if not isinstance(tokens, list) or len(tokens) != 2 or any(not isinstance(t, dict) for t in tokens):
        raise SourceError('Polymarket: unsupported CLOB settlement token schema')
    ids = [t.get('token_id') for t in tokens]
    gamma_ids = markets.array(market.get('clobTokenIds'))
    labels = markets.array(market.get('outcomes'))
    if (any(not isinstance(t, str) or not t for t in ids) or len(set(ids)) != 2
            or len(gamma_ids) != 2 or set(gamma_ids) != set(ids) or len(labels) != 2):
        raise SourceError('Polymarket: Gamma/CLOB settlement tokens mismatch')

    def label(value):
        return ({'yes': 'yes', 'over': 'yes', 'no': 'no', 'under': 'no'}.get(value.lower())
                if isinstance(value, str) else None)

    gamma_labels = {token: label(name) for token, name in zip(gamma_ids, labels)}
    if (set(gamma_labels.values()) != {'yes', 'no'}
            or any(label(t.get('outcome')) != gamma_labels[t['token_id']] for t in tokens)):
        raise SourceError('Polymarket: conflicting settlement outcome labels')
    flags = [t.get('winner') for t in tokens]
    if any(type(flag) is not bool for flag in flags):
        raise SourceError('Polymarket: missing or invalid final winner flags')
    if not any(flags):
        return market, gamma_url  # Closing a book alone is not a final result.
    if sum(flags) != 1:
        raise SourceError('Polymarket: conflicting final winner flags')
    payouts = {t['token_id']: int(t['winner']) for t in tokens}
    # Prices never establish a result, but contradictory final-looking Gamma
    # values warrant attention instead of silently preferring one source.
    prices = [Decimal(str(p)) for p in markets.array(market.get('outcomePrices'))]
    if any(not p.is_finite() for p in prices):
        raise SourceError('Polymarket: invalid settlement outcome prices')
    if len(prices) == 2 and set(prices) == {0, 1}:
        if any(prices[i] != payouts[token] for i, token in enumerate(gamma_ids)):
            raise SourceError('Polymarket: conflicting Gamma prices and confirmed winner')
    enriched = {**market, '_confirmed_token_payouts': payouts,
                'settlement_adapter': 'clob_confirmed_winner_v1',
                'settlement_sources': {'gamma': gamma_url, 'clob': url},
                'clob_resolution': {'condition_id': condition, 'closed': True,
                                    'tokens': [{k: t[k] for k in ('token_id', 'outcome', 'winner')}
                                               for t in tokens]}}
    return enriched, url
