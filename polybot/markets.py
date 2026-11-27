"""Public ESPN slate/rosters and public Polymarket Gamma/CLOB data."""

import json
import math
import re
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, ROUND_HALF_UP

from .http import SourceError
from .stats import normalize, team

GAMMA = 'https://gamma-api.polymarket.com'
CLOB = 'https://clob.polymarket.com'
ESPN = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba'


def array(value):
    return json.loads(value) if isinstance(value, str) else (value or [])


def slate(http, day, tz):
    data = http.json(ESPN + '/scoreboard', {'dates': day.strftime('%Y%m%d'), 'limit': 100})
    games = []
    for event in data.get('events', []):
        start = datetime.fromisoformat(event['date'].replace('Z', '+00:00'))
        if start.astimezone(tz).date() != day:
            continue
        competitors = event['competitions'][0]['competitors']
        if len(competitors) != 2:
            raise SourceError('ESPN: unexpected game competitors')
        sides = [{'id': c['team']['id'], 'team': team(c['team']['abbreviation'])} for c in competitors]
        odds = event['competitions'][0].get('odds', [])
        spread = abs(float(odds[0]['spread'])) if odds and odds[0].get('spread') is not None else None
        games.append({'id': event['id'], 'start': start, 'teams': sides, 'spread': spread,
                      'state': event.get('status', {}).get('type', {}).get('state')})
    return games


def rosters(http, games):
    players = {}
    for game in games:
        for side in game['teams']:
            opponent = next(x['team'] for x in game['teams'] if x != side)
            data = http.json(ESPN + f"/teams/{side['id']}/roster", ttl=1800)
            if not data.get('athletes'):
                raise SourceError(f"ESPN: empty roster for {side['team']}")
            for athlete in data['athletes']:
                name = athlete.get('displayName', '')
                players[normalize(name)] = {
                    'id': athlete['id'], 'name': name, 'team': side['team'], 'opponent': opponent,
                    'position': athlete.get('position', {}).get('abbreviation', ''),
                    'injuries': athlete.get('injuries', []),
                    'status': athlete.get('status', {}).get('type', ''), 'game': game,
                }
    return players


def available(player):
    if player['status'].lower() not in ('active',):
        return False
    for injury in player['injuries']:
        status = injury.get('status', '').lower()
        # Questionable players are withheld until their availability is confirmed.
        if status not in ('active', 'probable'):
            return False
        note = json.dumps(injury).lower()
        if any(word in note for word in ('minutes restriction', 'minute restriction',
                                         'minutes limit', 'limited minutes')):
            return False
    return True


def nba_events(http, day, tz):
    sports = http.json(GAMMA + '/sports', ttl=86400)
    sport = next((s for s in sports if s.get('sport') == 'nba'), None)
    if not sport:
        raise SourceError('Polymarket: NBA sports metadata missing')
    start = datetime.combine(day, time.min, tz).astimezone(timezone.utc)
    end = datetime.combine(day + timedelta(days=1), time.min, tz).astimezone(timezone.utc)
    results = []
    # Tags cover NBA events including props; series alone can omit child events.
    for offset in range(0, 2000, 100):
        page = http.json(GAMMA + '/events', {
            'tag_id': sport.get('primaryTagId') or '745', 'active': 'true', 'closed': 'false',
            'end_date_min': start.isoformat(), 'end_date_max': end.isoformat(),
            'limit': 100, 'offset': offset,
        })
        if not isinstance(page, list):
            raise SourceError('Polymarket: unexpected events schema')
        results.extend(e for e in page if f'-{day.isoformat()}' in e.get('slug', ''))
        if len(page) < 100:
            return results
    raise SourceError('Polymarket: pagination limit reached; refusing incomplete market scan')


def parse_contract(market, event):
    if (market.get('sportsMarketType') != 'points' or market.get('closed')
            or not market.get('active') or not market.get('acceptingOrders')
            or not market.get('enableOrderBook')):
        return None
    question = market.get('question', '')
    # Full-game points only. No threes, rebounds, combinations or quarters.
    match = re.fullmatch(r'(.+?):\s*Points O/U (\d+(?:\.\d+)?)', question, flags=re.I)
    if match:
        name, line = match.groups()
        line = float(line)
        # Integer O/U contracts can have push/void semantics. Only half-point lines.
        if line % 1 != 0.5:
            return None
        threshold = math.floor(line) + 1
    else:
        match = re.fullmatch(r'(?:Will )?(.+?) (?:score |record )?(\d+)\+ points\??', question, re.I)
        if not match:
            return None
        name, threshold = match.groups()
        threshold = int(threshold)
    outcomes = array(market.get('outcomes'))
    tokens = array(market.get('clobTokenIds'))
    yes = next((i for i, x in enumerate(outcomes) if x.lower() in ('yes', 'over')), None)
    if yes is None or len(tokens) != len(outcomes):
        return None
    no = next((i for i, x in enumerate(outcomes) if x.lower() in ('no', 'under')), None)
    return {'id': market['id'], 'venue': 'Polymarket', 'side': 'over', 'outcome': 'YES',
            'player': name, 'threshold': threshold, 'token': tokens[yes],
            'no_token': tokens[no] if no is not None else None,
            'event': event['slug'], 'question': question,
            'url': f"https://polymarket.com/event/{event['slug']}?tid={market['id']}",
            'fee_enabled': market.get('feesEnabled'), 'fee_schedule': market.get('feeSchedule'),
            'fee_type': market.get('feeType'),
            'teams': set(re.findall(r'^nba-([a-z]+)-([a-z]+)-', event['slug'])[0])
                     if re.match(r'^nba-[a-z]+-[a-z]+-', event['slug']) else set()}


def contracts(events):
    result = {}
    for event in events:
        for market in event.get('markets', []):
            try:
                contract = parse_contract(market, event)
            except (ValueError, TypeError, KeyError, IndexError):
                raise SourceError('Polymarket: malformed points contract') from None
            if contract:
                result[(contract['id'], 'over')] = contract
                if contract.get('no_token'):
                    result[(contract['id'], 'under')] = {
                        **contract, 'side': 'under', 'outcome': 'NO', 'token': contract['no_token'],
                        'settlement_note': 'Model assumes participation and normal settlement; review the market rules for inactivity or cancellation.'}
    return list(result.values())


def event_spread(events, player):
    if player['game']['spread'] is not None:
        return player['game']['spread']
    teams = {t['team'].lower() for t in player['game']['teams']}
    possibilities = []
    for event in events:
        match = re.match(r'^nba-([a-z]+)-([a-z]+)-', event['slug'])
        if not match or set(match.groups()) != teams:
            continue
        for m in event.get('markets', []):
            if m.get('sportsMarketType') == 'spreads' and m.get('line') is not None:
                possibilities.append((float(m.get('volumeNum') or 0), abs(float(m['line']))))
    return max(possibilities, default=(0, None), key=lambda x: x[0])[1]


def fee_rate(contract):
    """Use Gamma's per-market parameters, never legacy CLOB base_fee basis points."""
    enabled = contract.get('fee_enabled')
    if enabled is False:
        return Decimal(0)
    if enabled is not True:
        raise SourceError('Polymarket: fee-enabled status unavailable')
    schedule = contract.get('fee_schedule')
    if not isinstance(schedule, dict):
        raise SourceError('Polymarket: fee schedule unavailable')
    try:
        rate = Decimal(str(schedule['rate']))
        if not rate.is_finite() or not 0 <= rate <= 1:
            raise ValueError
        if rate and (isinstance(schedule.get('exponent'), bool)
                     or Decimal(str(schedule.get('exponent'))) != 1):
            raise SourceError('Polymarket: unsupported fee exponent; expected 1')
    except (KeyError, InvalidOperation, ValueError, TypeError):
        raise SourceError('Polymarket: invalid or incomplete fee schedule') from None
    return rate


def fee_for_order(shares, price, rate):
    """Published USDC taker fee: shares * rate * price * (1-price)."""
    shares, price, rate = (Decimal(str(x)) for x in (shares, price, rate))
    raw = shares*rate*price*(1-price)
    # Published minimum charge and five-decimal fee precision.
    return Decimal(0) if raw < Decimal('.00001') else raw.quantize(Decimal('.00001'), rounding=ROUND_HALF_UP)


def quote(http, contract, stake):
    data = http.json(CLOB + '/book', {'token_id': contract['token']})
    asks = sorted((float(x['price']), float(x['size'])) for x in data.get('asks', []))
    asks = [(p, n) for p, n in asks if 0 < p < 1 and n > 0]
    if not asks:
        raise SourceError('Polymarket: no executable asks')
    price = asks[0][0]
    depth = sum(p*n for p, n in asks if p == price)
    if depth < stake:
        raise SourceError('Polymarket: insufficient depth at best ask')
    stamp = data.get('timestamp')
    if not stamp:
        raise SourceError('Polymarket: quote timestamp missing')
    quoted_at = datetime.fromtimestamp(float(stamp)/1000, timezone.utc)
    if not -60 <= (datetime.now(timezone.utc) - quoted_at).total_seconds() <= 900:
        raise SourceError('Polymarket: stale order book')
    rate = fee_rate(contract)
    p, budget = Decimal(str(price)), Decimal(str(stake))
    cost = p + rate*p*(1-p)
    step = Decimal('.01')
    shares = (budget/cost).quantize(step, rounding=ROUND_FLOOR)
    # Rounding the order fee can put a boundary quantity just over budget.
    while shares > 0 and shares*p + fee_for_order(shares, p, rate) > budget:
        shares -= step
    if shares <= 0 or shares < Decimal(str(data.get('min_order_size') or 0)):
        raise SourceError('Polymarket: unit below minimum order size including fees')
    fee = fee_for_order(shares, p, rate)
    return {'price': price, 'depth_usd': depth, 'timestamp': quoted_at.isoformat(),
            'shares': float(shares), 'fee_usd': float(fee), 'fee_per_share': float(fee/shares),
            'minimum_shares': float(data.get('min_order_size') or 0),
            'fee_rate': float(rate), 'fee_exponent': 1 if rate else None,
            'fee_source': 'Gamma market feesEnabled/feeSchedule',
            'fee_formula': 'shares * rate * price * (1-price); USDC rounded to 5 decimals',
            'fee_assumption': 'General taker entry fee; no rebates, broker charges or exit trade modeled.'}
