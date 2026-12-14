import copy
import unittest

from polybot import ledger, comparison
from polybot.http import SourceError
from polybot.reconcile import verify_preserved

CONDITION = '0x'+'a'*64


class Http:
    def __init__(self):
        self.calls = []
        self.gamma = {'id': '1', 'conditionId': CONDITION, 'closed': True,
                      'umaResolutionStatus': None, 'outcomes': ['Yes', 'No'],
                      'outcomePrices': ['1', '0'], 'clobTokenIds': ['yes-token', 'no-token']}
        self.clob = {'condition_id': CONDITION, 'closed': True, 'tokens': [
            {'token_id': 'no-token', 'outcome': 'No', 'winner': False, 'price': 0},
            {'token_id': 'yes-token', 'outcome': 'Yes', 'winner': True, 'price': 1}]}

    def json(self, url):
        self.calls.append(url)
        if 'gamma-api' in url:
            return copy.deepcopy(self.gamma)
        if isinstance(self.clob, Exception):
            raise self.clob
        return copy.deepcopy(self.clob)


def data():
    return {'bets': [{'key': side, 'venue': 'Polymarket', 'market_id': '1', 'side': side,
                      'token': token, 'status': 'pending', 'result': None, 'shares': '20',
                      'spent_usd': '10', 'entry_price': '.49', 'model_probability': .8,
                      'quote_snapshot': {'immutable': side}}
                     for side, token in (('over', 'yes-token'), ('under', 'no-token'))]}


class SettlementFallbackTests(unittest.TestCase):
    def test_missing_uma_matches_tokens_not_array_order_and_saves_evidence(self):
        d, h = data(), Http()
        snapshots = [copy.deepcopy(b['quote_snapshot']) for b in d['bets']]
        ledger.settle(d, h)
        self.assertEqual([b['result'] for b in d['bets']], ['win', 'loss'])
        self.assertEqual([b['net_profit_usd'] for b in d['bets']], ['10', '-10'])
        self.assertEqual([b['quote_snapshot'] for b in d['bets']], snapshots)
        self.assertEqual(len(h.calls), 2)  # Shared market fetched once for both sides.
        b = d['bets'][0]
        self.assertIn('clob.polymarket.com/markets/', b['settlement_source'])
        self.assertEqual(b['settlement_evidence']['settlement_adapter'], 'clob_confirmed_winner_v1')
        self.assertEqual(b['settlement_evidence']['clob_resolution']['condition_id'], CONDITION)
        ledger.settle(d, h)
        self.assertEqual(len(h.calls), 2)

    def test_absent_or_empty_status_supported_but_explicit_nonfinal_states_not_overridden(self):
        for status in ('disputed', 'proposed', 'pending', 'unknown'):
            d, h = data(), Http()
            h.gamma['umaResolutionStatus'] = status
            ledger.settle(d, h)
            self.assertTrue(all(b['status'] == 'pending' for b in d['bets']))
            self.assertEqual(len(h.calls), 1)
        for status in ('', None):
            d, h = data(), Http()
            h.gamma['umaResolutionStatus'] = status
            if status is None:
                del h.gamma['umaResolutionStatus']
            ledger.settle(d, h)
            self.assertEqual(d['bets'][0]['result'], 'win')

    def test_open_gamma_or_open_clob_stays_pending(self):
        for source in ('gamma', 'clob'):
            d, h = data(), Http()
            getattr(h, source)['closed'] = False
            ledger.settle(d, h)
            self.assertTrue(all(b['status'] == 'pending' for b in d['bets']))

    def test_no_winner_never_uses_prices_as_a_result(self):
        d, h = data(), Http()
        for t in h.clob['tokens']:
            t['winner'] = False
        ledger.settle(d, h)
        self.assertTrue(all(b['status'] == 'pending' for b in d['bets']))
        self.assertIsNone(d['bets'][0]['result'])

    def test_invalid_flags_missing_flags_and_multiple_winners_fail_closed(self):
        for flags in ((True, True), ('false', True), (0, True), (None, True)):
            d, h = data(), Http()
            for t, flag in zip(h.clob['tokens'], flags):
                t['winner'] = flag
            ledger.settle(d, h)
            self.assertTrue(all(b['status'] == 'pending' and 'settlement_error' in b for b in d['bets']))

    def test_malformed_clob_responses_do_not_crash_or_grade_bets(self):
        for malformed in ([], None, {'condition_id': CONDITION, 'closed': True, 'tokens': [None, None]}):
            d, h = data(), Http()
            h.clob = malformed
            ledger.settle(d, h)
            self.assertTrue(all(b['status'] == 'pending' and 'settlement_error' in b for b in d['bets']))

    def test_market_condition_token_and_outcome_conflicts_fail_closed(self):
        cases = [lambda h: h.gamma.update(id='wrong'),
                 lambda h: h.gamma.update(conditionId='bad-path'),
                 lambda h: h.clob.update(condition_id='0x'+'b'*64),
                 lambda h: h.clob['tokens'][0].update(token_id='wrong'),
                 lambda h: h.clob['tokens'][0].update(outcome='Yes'),
                 lambda h: h.gamma.update(outcomePrices=['0', '1'])]
        for mutate in cases:
            d, h = data(), Http()
            mutate(h)
            ledger.settle(d, h)
            self.assertTrue(all(b['status'] == 'pending' and 'settlement_error' in b for b in d['bets']))

    def test_unmatched_saved_token_does_not_guess_by_side(self):
        d, h = data(), Http()
        d['bets'][0]['token'] = 'unknown'
        ledger.settle(d, h)
        self.assertEqual(d['bets'][0]['status'], 'pending')
        self.assertEqual(d['bets'][1]['result'], 'loss')

    def test_failure_is_cached_and_retried_next_cycle_without_counting_losses(self):
        d, h = data(), Http()
        h.clob = SourceError('CLOB unavailable')
        ledger.settle(d, h)
        self.assertEqual(len(h.calls), 2)
        self.assertTrue(all(b['status'] == 'pending' for b in d['bets']))
        self.assertEqual(ledger.totals(d['bets'])['losses'], 0)
        h.clob = Http().clob
        ledger.settle(d, h)
        self.assertEqual(d['bets'][0]['result'], 'win')
        self.assertNotIn('settlement_error', d['bets'][0])

    def test_existing_resolved_partial_path_never_needs_clob(self):
        d, h = data(), Http()
        h.gamma.update(umaResolutionStatus='resolved', outcomePrices=['.5', '.5'])
        ledger.settle(d, h)
        self.assertEqual([b['result'] for b in d['bets']], ['partial', 'partial'])
        self.assertEqual(len(h.calls), 1)

    def test_challenger_observations_share_cache_and_have_no_fake_profit(self):
        d, h = data(), Http()
        observation = copy.deepcopy(d['bets'][0])
        observation['observation_only'] = True
        del observation['shares'], observation['spent_usd']
        d['observations'] = [observation]
        comparison.settle(d, h)
        self.assertEqual(len(h.calls), 2)
        self.assertEqual(observation['result'], 'win')
        self.assertNotIn('net_profit_usd', observation)

    def test_reconciliation_preserves_forecasts_and_refuses_repricing_or_reset(self):
        d, h = data(), Http()
        before = copy.deepcopy(d)
        ledger.settle(d, h)
        verify_preserved(before, d)
        for mutate in (lambda x: x['bets'].clear(),
                       lambda x: x['bets'][0].update(model_probability=.99),
                       lambda x: x['bets'][0].update(entry_price='.01'),
                       lambda x: x.update(model_id='different')):
            wrong = copy.deepcopy(d)
            mutate(wrong)
            with self.assertRaises(SourceError):
                verify_preserved(before, wrong)


if __name__ == '__main__':
    unittest.main()
