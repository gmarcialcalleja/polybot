import copy
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from polybot import ledger
from polybot.http import SourceError


def pick(venue='Polymarket', side='over', ident='1', price=.5):
    return {'id': ident, 'venue': venue, 'side': side, 'price': price,
            'player': 'Example', 'threshold': 25, 'url': 'https://example.com', 'token': side,
            'fee_enabled': True, 'fee_schedule': {'rate': .05, 'exponent': 1},
            'fee_type': 'quadratic', 'fee_multiplier': 1, 'depth_usd': 100,
            'estimate': {'probability': .8}, 'expected_roi': .5}


def fresh(*picks):
    data = {'schema_version': 1, 'started_at': '2026-11-27', 'bets': []}
    report = {'date': '2026-11-27', 'generated_at': '2026-11-27T14:00:00Z'}
    ledger.record(data, {'picks': list(picks)}, report)
    return data


class LedgerTests(unittest.TestCase):
    def test_roi_alert_dedup_rerun_immutability_and_separate_venues_sides(self):
        p = pick()
        data = fresh()
        report = {'date': '2026-11-27'}
        section = {'picks': [p], 'high_roi_picks': [p, pick(ident='roi-only')]}
        ledger.record(data, section, report)
        snapshot = copy.deepcopy(data['bets'])
        p['price'] = .9
        ledger.record(data, section, report)
        self.assertEqual(data['bets'], snapshot)
        self.assertEqual(len(data['bets']), 2)
        ledger.record(data, {'picks': [pick('Kalshi'), pick(side='under')]}, report)
        self.assertEqual(len(data['bets']), 4)
        ledger.record(data, section, {'date': '2026-11-28'})
        self.assertEqual(len(data['bets']), 6)

    def test_budget_fee_sizing_and_whole_kalshi_contracts(self):
        for venue in ('Polymarket', 'Kalshi'):
            b = ledger.size_bet(pick(venue))
            self.assertGreater(Decimal(b['entry_fee_usd']), 0)
            self.assertLessEqual(Decimal(b['spent_usd']), 10)
            self.assertEqual(Decimal(b['spent_usd'])+Decimal(b['unspent_usd']), 10)
            if venue == 'Kalshi':
                self.assertEqual(Decimal(b['shares']) % 1, 0)

    def test_unpriceable_recommendations_are_kept_not_silently_dropped(self):
        p = pick()
        p['fee_schedule'] = None
        data = fresh(p)
        self.assertEqual(len(data['bets']), 1)
        self.assertEqual(data['bets'][0]['status'], 'unpriced')
        self.assertEqual(ledger.totals(data['bets'])['unpriced'], 1)
        p = pick()
        p['depth_usd'] = 1
        self.assertEqual(fresh(p)['bets'][0]['status'], 'unpriced')
        p = pick()
        p['minimum_shares'] = 100
        self.assertEqual(fresh(p)['bets'][0]['status'], 'unpriced')

    def test_polymarket_final_binary_partial_and_disputed(self):
        over, under = fresh(pick(), pick(side='under'))['bets']
        market = {'id': '1', 'closed': True, 'umaResolutionStatus': 'resolved',
                  'outcomes': '["No", "Yes"]', 'outcomePrices': '["0", "1"]',
                  'clobTokenIds': '["under", "over"]'}
        self.assertEqual(ledger.payout_for(over, market), 1)
        self.assertEqual(ledger.payout_for(under, market), 0)
        market['outcomePrices'] = '["0.5", "0.5"]'
        self.assertEqual(ledger.payout_for(under, market), Decimal('.5'))
        market['umaResolutionStatus'] = 'disputed'
        self.assertIsNone(ledger.payout_for(over, market))
        market['umaResolutionStatus'] = 'resolved'
        market['closed'] = False
        self.assertIsNone(ledger.payout_for(over, market))

    def test_kalshi_waits_for_final_and_handles_scalar_under(self):
        over, under = fresh(pick('Kalshi'), pick('Kalshi', 'under'))['bets']
        m = {'ticker': '1', 'status': 'closed', 'result': 'yes'}
        self.assertIsNone(ledger.payout_for(over, m))
        m['status'] = 'finalized'
        self.assertEqual(ledger.payout_for(over, m), 1)
        self.assertEqual(ledger.payout_for(under, m), 0)
        m.update(result='scalar', settlement_value_dollars='.40')
        self.assertEqual(ledger.payout_for(over, m), Decimal('.4'))
        self.assertEqual(ledger.payout_for(under, m), Decimal('.6'))
        m.pop('settlement_value_dollars')
        self.assertIsNone(ledger.payout_for(over, m))

    def test_settlement_cached_once_and_repeat_does_not_double_profit(self):
        data = fresh(pick(), pick(side='under'))
        class Http:
            calls = 0
            def json(self, url):
                self.calls += 1
                return {'id': '1', 'closed': True, 'umaResolutionStatus': 'resolved',
                        'outcomes': ['Yes', 'No'], 'outcomePrices': ['1', '0'],
                        'clobTokenIds': ['over', 'under']}
        h = Http()
        ledger.settle(data, h)
        t = ledger.totals(data['bets'])
        self.assertEqual((t['wins'], t['losses'], t['pending']), (1, 1, 0))
        self.assertEqual(t['accuracy'], .5)
        self.assertLess(t['net_profit_usd'], 0)  # Fees make a 50/50 split at .50 lose.
        self.assertAlmostEqual(t['net_roi'], t['net_profit_usd']/t['settled_spent_usd'])
        ledger.settle(data, h)
        self.assertEqual(h.calls, 1)
        self.assertEqual(ledger.totals(data['bets']), t)

    def test_pending_network_failure_is_not_a_loss_and_retries(self):
        data = fresh(pick())
        class Http:
            def json(self, url):
                raise SourceError('Exchange unavailable')
        ledger.settle(data, Http())
        t = ledger.totals(data['bets'])
        self.assertEqual((t['pending'], t['losses'], t['settlement_errors']), (1, 0, 1))
        self.assertIsNone(t['accuracy'])
        self.assertIsNone(t['net_roi'])
        self.assertEqual(t['net_profit_usd'], 0)

    def test_partial_payout_affects_profit_but_not_win_accuracy(self):
        data = fresh(pick('Kalshi'))
        class Http:
            def json(self, url):
                return {'market': {'ticker': '1', 'status': 'settled', 'result': 'scalar',
                                   'settlement_value_dollars': '.5'}}
        ledger.settle(data, Http())
        t = ledger.totals(data['bets'])
        self.assertEqual(t['partial_settlements'], 1)
        self.assertLess(t['net_profit_usd'], 0)
        self.assertIsNone(t['accuracy'])

    def test_actual_net_profit_uses_payouts_not_predicted_roi_and_excludes_pending(self):
        winner, loser, pending = pick(ident='win', price=.25), pick(ident='lose'), pick(ident='pending')
        for p in (winner, loser, pending):
            p['fee_enabled'] = False
            p['expected_roi'] = 999  # Deliberately bogus model ROI must not affect actual money.
        data = fresh(winner, loser, pending)
        class Http:
            def json(self, url):
                ident = url.rsplit('/', 1)[-1]
                return {'id': ident, 'closed': ident != 'pending', 'umaResolutionStatus': 'resolved',
                        'outcomes': ['Yes', 'No'], 'clobTokenIds': ['over', 'under'],
                        'outcomePrices': ['1', '0'] if ident == 'win' else ['0', '1']}
        ledger.settle(data, Http())
        t = ledger.totals(data['bets'])
        self.assertEqual((t['wins'], t['losses'], t['pending']), (1, 1, 1))
        self.assertEqual(t['net_profit_usd'], 20)  # $30 winner profit minus $10 loss.
        self.assertEqual(t['settled_spent_usd'], 20)
        self.assertEqual(t['net_roi'], 1)
        self.assertEqual(t['accuracy'], .5)
        self.assertEqual(t['pending_spent_usd'], 10)

    def test_wrong_market_and_unresolved_price_never_settle(self):
        b = fresh(pick())['bets'][0]
        m = {'id': 'wrong', 'closed': True, 'umaResolutionStatus': 'resolved',
             'outcomes': ['Yes', 'No'], 'outcomePrices': ['1', '0'], 'clobTokenIds': ['over', 'under']}
        self.assertIsNone(ledger.payout_for(b, m))
        m['id'] = '1'
        m['umaResolutionStatus'] = 'proposed'
        self.assertIsNone(ledger.payout_for(b, m))

    def test_invalid_payout_keeps_pending_with_error(self):
        data = fresh(pick())
        class Http:
            def json(self, url):
                return {'id': '1', 'closed': True, 'umaResolutionStatus': 'resolved',
                        'outcomes': ['Yes', 'No'], 'outcomePrices': ['NaN', '0']}
        ledger.settle(data, Http())
        self.assertEqual(data['bets'][0]['status'], 'pending')
        self.assertIn('settlement_error', data['bets'][0])

    def test_atomic_file_roundtrip_and_refuse_corrupt_history(self):
        with tempfile.TemporaryDirectory() as folder:
            p, stats = Path(folder)/'ledger.json', Path(folder)/'performance.json'
            d = fresh(pick())
            ledger.save(d, p, stats)
            self.assertEqual(ledger.load(p), d)
            self.assertEqual(json.loads(stats.read_text())['overall']['pending'], 1)
            p.write_text('{broken', encoding='utf-8')
            with self.assertRaises(SourceError):
                ledger.load(p)

    def test_summary_has_venue_side_and_day_totals_and_message_fits(self):
        data = fresh(pick(), pick('Kalshi', 'under'))
        s = ledger.summary(data)
        self.assertEqual(s['overall']['recommendations'], 2)
        self.assertEqual(s['by_exchange']['Kalshi']['recommendations'], 1)
        self.assertEqual(s['by_side']['under']['recommendations'], 1)
        self.assertEqual(s['by_day']['2026-11-27']['pending'], 2)
        m = ledger.performance_message(data, preview=True)
        self.assertIn('PREVIEW, NOT SAVED', m['content'])
        self.assertIn('win rate N/A', m['content'])
        self.assertLessEqual(len(m['content']), 2000)


class DeliveryLedgerTests(unittest.TestCase):
    def run_main(self, dry=False, fail_second=False):
        from polybot.__main__ import main
        data = fresh()
        report = {'date': '2026-11-27', 'status': 'ok', 'picks': [], 'venues': {}}
        parts = [{'picks': [pick()]}, {'picks': [pick('Kalshi')]}]
        argv = ['polybot'] + (['--dry-run'] if dry else [])
        sent = [None, SourceError('Discord failed')] if fail_second else None
        with patch('sys.argv', argv), patch.dict('os.environ', {'DISCORD_WEBHOOK_URL': 'not-printed'}), \
             patch('polybot.__main__.analyze', return_value=report), \
             patch('polybot.__main__.sections', return_value=parts), \
             patch('polybot.__main__.payloads', return_value=[{'content': 'a'}, {'content': 'b'}]), \
             patch('polybot.__main__.Http'), patch('polybot.__main__.Path'), \
             patch('polybot.__main__.ledger.load', return_value=data), \
             patch('polybot.__main__.comparison.load', side_effect=SourceError('Separate research lane not under this test')), \
             patch('polybot.__main__.ledger.save') as save, \
             patch('polybot.__main__.send', side_effect=sent) as send, patch('builtins.print'):
            if fail_second:
                with self.assertRaises(SourceError):
                    main()
            else:
                main()
        return data, save, send

    def test_dry_run_never_saves_or_sends_or_modifies_loaded_bets(self):
        data, save, send = self.run_main(dry=True)
        self.assertEqual(data['bets'], [])
        save.assert_not_called()
        send.assert_not_called()

    def test_success_records_acknowledged_sections_and_sends_counters(self):
        data, save, send = self.run_main()
        self.assertEqual(len(data['bets']), 2)
        self.assertEqual(send.call_count, 3)
        self.assertEqual(save.call_count, 3)
        self.assertTrue(all(b['delivery'] == 'discord_acknowledged' for b in data['bets']))

    def test_second_delivery_failure_preserves_only_first_acknowledged_picks(self):
        data, save, send = self.run_main(fail_second=True)
        self.assertEqual(len(data['bets']), 1)
        self.assertEqual(data['bets'][0]['venue'], 'Polymarket')
        self.assertEqual(save.call_count, 2)


if __name__ == '__main__':
    unittest.main()
