"""Persistent, fee-inclusive paper bets. No orders, account keys or guessed results."""

import copy
import json
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path

from . import kalshi, markets
from .http import SourceError
from .evaluation import calibration
from .report import recommendations
from .settlement import polymarket_settlement

LEDGER = Path('tracking/ledger.json')
PERFORMANCE = Path('tracking/performance.json')
BUDGET = Decimal('10')


def now():
    return datetime.now(timezone.utc).isoformat()


def number(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError('Non-finite ledger value')
    return result


def load(path=LEDGER):
    if not path.exists():
        return {'schema_version': 1, 'started_at': now(), 'budget_per_bet_usd': 10, 'bets': []}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if data['schema_version'] != 1 or not isinstance(data['bets'], list):
            raise ValueError
        keys = [b['key'] for b in data['bets']]
        if len(keys) != len(set(keys)):
            raise ValueError
        return data
    except (ValueError, KeyError, TypeError):
        raise SourceError('Paper ledger is invalid; refusing to reset or overwrite history') from None


def size_bet(pick, *, require_depth=True):
    """Re-size the saved executable quote to $10, independent of UNIT_USD."""
    price = number(pick['price'])
    if not 0 < price < 1:
        raise ValueError('Invalid paper entry price')
    if pick['venue'] == 'Polymarket':
        rate = markets.fee_rate(pick)
        unit_cost = price + rate*price*(1-price)
        step = Decimal('.01')
        fee = lambda count: markets.fee_for_order(count, price, rate)
    elif pick['venue'] == 'Kalshi':
        if pick.get('fee_type') not in ('quadratic', 'quadratic_with_maker_fees'):
            raise SourceError('Cannot paper-size unknown Kalshi fee type')
        multiplier = number(pick['fee_multiplier'])
        if multiplier < 0:
            raise ValueError('Invalid fee multiplier')
        unit_cost = price + Decimal('.07')*multiplier*price*(1-price)
        step = Decimal(1)
        fee = lambda count: kalshi.fee_for_order(int(count), price, multiplier)
    else:
        raise ValueError('Unsupported paper venue')
    count = (BUDGET/unit_cost).quantize(step, rounding=ROUND_FLOOR)
    while count > 0 and count*price + fee(count) > BUDGET:
        count -= step
    if count <= 0:
        raise SourceError('Paper budget too small for this quote')
    fees = fee(count)
    spent = count*price+fees
    # Quotes must support the $10 paper order, not just a smaller UNIT_USD.
    if (require_depth or pick.get('depth_usd') is not None) and number(pick['depth_usd']) < count*price:
        raise SourceError('Insufficient saved depth for $10 paper budget')
    minimum = number(pick.get('minimum_shares', 0))
    if count < minimum:
        raise SourceError('Paper quantity below market minimum')
    return {'budget_usd': '10.00', 'shares': str(count), 'entry_price': str(price),
            'entry_fee_usd': str(fees), 'spent_usd': str(spent),
            'unspent_usd': str(BUDGET-spent)}


def record(data, section, report, delivery='discord_acknowledged'):
    """First quote per date/venue/market/side wins; later reruns never rewrite it."""
    existing = {b['key'] for b in data['bets']}
    for pick in recommendations(section):
        side = pick.get('side', 'over')
        key = f"{report['date']}:{pick['venue']}:{pick['id']}:{side}"
        if key in existing:
            continue
        bet = {'key': key, 'date': report['date'], 'recorded_at': now(),
               'quote_at': report.get('generated_at'), 'delivery': delivery,
               'run_id': report.get('run_id'), 'venue': pick['venue'], 'market_id': pick['id'],
               'token': pick.get('token'), 'side': side, 'player': pick['player'],
               'threshold': pick['threshold'], 'url': pick['url'],
               'model_probability': pick['estimate']['probability'],
               'estimated_roi': pick['expected_roi'], 'quote_snapshot': copy.deepcopy(pick),
               'status': 'pending', 'result': None, 'payout_usd': None, 'net_profit_usd': None}
        try:
            bet.update(size_bet(pick))
        except (SourceError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
            # Still retain every delivered recommendation; never silently lose one.
            bet.update(status='unpriced', sizing_error=str(exc))
        data['bets'].append(bet)
        existing.add(key)


def payout_for(bet, market):
    """Return final per-share payout, or None while open/disputed/unsupported."""
    if bet['venue'] == 'Polymarket':
        if market.get('closed') is not True or str(market.get('id')) != str(bet['market_id']):
            return None
        status = market.get('umaResolutionStatus')
        if status in (None, '') and market.get('_confirmed_token_payouts') is not None:
            token = bet.get('token')
            if token not in market['_confirmed_token_payouts']:
                raise ValueError('Saved token not matched to confirmed CLOB settlement')
            return number(market['_confirmed_token_payouts'][token])
        if status != 'resolved':
            return None
        labels = markets.array(market.get('outcomes'))
        prices = [number(p) for p in markets.array(market.get('outcomePrices'))]
        tokens = markets.array(market.get('clobTokenIds'))
        if len(labels) != 2 or len(prices) != 2 or sum(prices) != 1 or any(not 0 <= p <= 1 for p in prices):
            raise ValueError('Unsupported final outcome prices')
        if bet.get('token') and len(tokens) == 2:
            index = tokens.index(bet['token'])
        else:
            wanted = ('no', 'under') if bet['side'] == 'under' else ('yes', 'over')
            index = next(i for i, label in enumerate(labels) if label.lower() in wanted)
        return prices[index]
    if market.get('ticker') != bet['market_id'] or market.get('status') not in ('settled', 'finalized'):
        return None
    result = market.get('result')
    if result in ('yes', 'no'):
        yes = Decimal(result == 'yes')
    elif result == 'scalar' and market.get('settlement_value_dollars') is not None:
        yes = number(market['settlement_value_dollars'])
    else:
        return None
    if not 0 <= yes <= 1:
        raise ValueError('Invalid final payout')
    return 1-yes if bet['side'] == 'under' else yes


def settle(data, http, fetched=None):
    """Pending outcomes are retried daily. Missing responses never become losses."""
    if fetched is None:
        fetched = {}
    for bet in data['bets']:
        if bet['status'] != 'pending':
            continue
        key = bet['venue'], bet['market_id']
        try:
            if key not in fetched:
                url = (markets.GAMMA + f"/markets/{bet['market_id']}" if bet['venue'] == 'Polymarket'
                       else kalshi.BASE + f"/markets/{bet['market_id']}")
                try:
                    response = http.json(url)
                    if bet['venue'] == 'Polymarket':
                        if str(response.get('id')) != str(bet['market_id']):
                            raise SourceError('Polymarket: settlement market ID mismatch')
                        fetched[key] = polymarket_settlement(http, response, url)
                    else:
                        fetched[key] = (response['market'], url)
                except SourceError as exc:
                    fetched[key] = exc
            if isinstance(fetched[key], Exception):
                raise fetched[key]
            market, url = fetched[key]
            payout = payout_for(bet, market)
            bet['last_checked_at'] = now()
            bet.pop('settlement_error', None)
            if payout is None:
                continue
            money = {}
            if not bet.get('observation_only'):
                returned = number(bet['shares'])*payout
                money = {'payout_usd': str(returned),
                         'net_profit_usd': str(returned-number(bet['spent_usd']))}
            bet.update(status='settled', result='win' if payout == 1 else 'loss' if payout == 0 else 'partial',
                       payout_per_share=str(payout), **money, settled_at=now(),
                       settlement_source=url,
                       settlement_evidence={k: market.get(k) for k in
                           ('id', 'ticker', 'status', 'result', 'closed', 'umaResolutionStatus',
                            'outcomes', 'outcomePrices', 'settlement_value_dollars', 'settlement_ts',
                            'settlement_adapter', 'settlement_sources', 'clob_resolution')})
        except (SourceError, KeyError, TypeError, ValueError, ArithmeticError, StopIteration) as exc:
            bet['settlement_error'] = str(exc)
            bet['last_checked_at'] = now()


def totals(bets):
    settled = [b for b in bets if b['status'] == 'settled']
    counts = Counter(b['result'] for b in settled)
    spent = sum((number(b['spent_usd']) for b in settled), Decimal(0))
    profit = sum((number(b['net_profit_usd']) for b in settled), Decimal(0))
    decisive = counts['win']+counts['loss']
    return {'calibration': calibration(bets), 'recommendations': len(bets), 'settled': len(settled), 'wins': counts['win'],
            'losses': counts['loss'], 'partial_settlements': counts['partial'],
            'pending': sum(b['status'] == 'pending' for b in bets),
            'unpriced': sum(b['status'] == 'unpriced' for b in bets),
            'settlement_errors': sum('settlement_error' in b for b in bets),
            'accuracy': counts['win']/decisive if decisive else None,
            'settled_spent_usd': float(spent), 'net_profit_usd': float(profit),
            'net_roi': float(profit/spent) if spent else None,
            'settled_budget_usd': 10*len(settled),
            'budget_roi': float(profit/(BUDGET*len(settled))) if settled else None,
            'pending_spent_usd': float(sum((number(b['spent_usd']) for b in bets
                                           if b['status'] == 'pending'), Decimal(0)))}


def summary(data):
    bets = data['bets']
    return {'updated_at': now(), 'started_at': data['started_at'], 'paper_only': True,
            'model_id': data.get('model_id', 'baseline_v1'),
            'overall': totals(bets),
            'by_exchange': {v: totals([b for b in bets if b['venue'] == v]) for v in ('Polymarket', 'Kalshi')},
            'by_side': {v: totals([b for b in bets if b['side'] == v]) for v in ('over', 'under')},
            'by_day': {v: totals([b for b in bets if b['date'] == v]) for v in sorted({b['date'] for b in bets})}}


def save(data, path=LEDGER, performance_path=PERFORMANCE):
    # Atomic replace prevents interrupted writes from silently erasing history.
    for target, content in ((path, data), (performance_path, summary(data))):
        save_json(target, content)


def save_json(target, content):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(target)


def performance_message(data, preview=False):
    s = summary(data)
    def line(label, t):
        accuracy = 'N/A' if t['accuracy'] is None else f"{t['accuracy']:.1%}"
        roi = 'N/A' if t['net_roi'] is None else f"{t['net_roi']:+.1%}"
        return (f"{label}: {t['wins']}W / {t['losses']}L | win rate {accuracy} | "
                f"net profit ${t['net_profit_usd']:+.2f} | net ROI {roi}")
    t = s['overall']
    c = t['calibration']
    calibration_line = (f"Baseline calibration: n={c['count']}; Brier {c['brier_score']:.3f} "
                        f"(lower better); predicted {c['mean_predicted']:.1%} / observed {c['observed_win_rate']:.1%}.\n"
                        if c['count'] else 'Baseline calibration: no settled binary bets yet.\n')
    content = ('NBA bot — $10-per-pick PAPER performance — BASELINE v1' + (' — PREVIEW, NOT SAVED' if preview else '') + '\n'
               + line('Overall', t) + '\n'
               + '\n'.join(line(v, totals_) for v, totals_ in s['by_exchange'].items()) + '\n'
               + f"{t['recommendations']} unique recommendations; {t['pending']} pending; "
               f"{t['partial_settlements']} partial settlements; {t['unpriced']} unpriced.\n"
               + f"Settled spend including entry fees: ${t['settled_spent_usd']:.2f}. "
               f"Pending spend: ${t['pending_spent_usd']:.2f}.\n"
               + f"Settlement checks needing attention: {t['settlement_errors']}.\n"
               + calibration_line
               + 'ROI = settled net profit / settled actual spend. Pending bets are not losses. '
               'Win rate excludes partial settlements. $10 budget per distinct date/exchange/market/side; '
               'unused cash is retained. Simulated fills at reported asks, not actual trading returns. '
               'Tracking starts with this feature; earlier recommendations are not included.')
    return {'content': content, 'embeds': [], 'allowed_mentions': {'parse': []}}


if __name__ == '__main__':
    # Read-only counter inspection; never posts, re-prices or adds recommendations.
    print(performance_message(load())['content'])
