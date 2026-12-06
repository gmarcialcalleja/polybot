import copy
import json
import math
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from polybot import challenger as model, comparison, ledger
from polybot.evaluation import calibration
from polybot.http import SourceError
from polybot.stats import GameLog, PlayerStats

DAY = date(2026, 12, 6)


def stats(points=None, count=60):
    points = points or [10, 15, 20, 25, 30, 35]
    games = [GameLog(DAY-timedelta(days=i+1), 'BOS', points[i % len(points)], 32)
             for i in range(count)]
    return PlayerStats('Example', .25, .25, games, 'https://espn.com', ['fixture'])


def candidate(ident='m', venue='Polymarket', side='over', p=.7):
    return {'id': ident, 'venue': venue, 'side': side, 'token': side, 'price': .4,
            'fee_enabled': False, 'fee_type': 'quadratic', 'fee_multiplier': 1,
            'player': 'Example', 'threshold': 25, 'url': 'https://example.com', 'depth_usd': 100,
            'estimate': {'probability': p}, 'expected_roi': p/.4-1,
            'baseline_probability': .9, 'no_defense_probability': p,
            'defense_trial_probability': p+.01, 'defense_rank': 15,
            'distribution': {'effective_n': 40, 'projected_minutes': 32,
                             'role_change_flag': False, 'centers': [20], 'weights': [1]},
            'conservative_edge': .1}


class DistributionTests(unittest.TestCase):
    def test_complement_and_monotonicity_for_every_threshold_and_defense_variant(self):
        d = model.distribution(stats(), DAY, 4)
        previous = 1
        for threshold in range(1, 61):
            over, trial, lower = model.forecast(d, threshold, 'over')
            under, under_trial, _ = model.forecast(d, threshold, 'under')
            self.assertAlmostEqual(over+under, 1)
            self.assertAlmostEqual(trial+under_trial, 1)
            self.assertLessEqual(over, previous)
            self.assertLessEqual(lower, over)
            self.assertGreater(over, 0)
            self.assertLess(over, 1)
            previous = over

    def test_future_games_cannot_change_forecast(self):
        s = stats()
        before = model.distribution(s, DAY, 15)
        s.games += [GameLog(DAY, 'BOS', 100, 48), GameLog(DAY+timedelta(days=1), 'BOS', 0, 1)]
        self.assertEqual(model.distribution(s, DAY, 15), before)

    def test_small_histories_rejected_and_no_baseline_ten_game_switch(self):
        with self.assertRaises(SourceError):
            model.distribution(stats(count=8), DAY, 15)
        d = model.distribution(stats(points=[30], count=30), DAY, 15)
        p, _, _ = model.forecast(d, 30, 'over')
        self.assertLess(p, .8)  # 30/30 at the threshold is not near-certain after smoothing.
        self.assertGreater(d['history_games']-20, 0)
        self.assertAlmostEqual(d['recent_weight'], .5)

    def test_defense_only_changes_trial_not_active_probability(self):
        s = stats()
        strong, weak = model.distribution(s, DAY, 1), model.distribution(s, DAY, 30)
        a, ta, _ = model.forecast(strong, 25, 'over')
        b, tb, _ = model.forecast(weak, 25, 'over')
        self.assertEqual(a, b)
        self.assertLess(ta, tb)
        self.assertEqual(model.PARAMETERS['active_defense_coefficient'], 0)

    def test_observed_minutes_change_proxy_and_unstable_role_withholds_pick(self):
        s = stats()
        normal = model.distribution(s, DAY, 15)
        s.games[:3] = [GameLog(g.date, g.opponent, 10, 20) for g in s.games[:3]]
        changed = model.distribution(s, DAY, 15)
        self.assertLess(changed['projected_minutes'], normal['projected_minutes'])
        self.assertTrue(changed['role_change_flag'])
        c = candidate()
        c['distribution'] = changed
        self.assertEqual(model.select([c]), [])

    def test_missing_recent_role_and_invalid_values_are_not_filled(self):
        s = stats()
        s.games = [GameLog(g.date-timedelta(days=20), g.opponent, g.points, g.minutes) for g in s.games]
        with self.assertRaises(SourceError):
            model.distribution(s, DAY, 15)
        s = stats()
        s.games[0] = GameLog(DAY-timedelta(days=1), 'BOS', math.nan, 32)
        with self.assertRaises(SourceError):
            model.distribution(s, DAY, 15)

    def test_challenger_never_recommends_opposite_sides_for_same_player(self):
        a, b = candidate(), candidate('n', 'Kalshi', 'under')
        b['conservative_edge'] = .2
        self.assertEqual([p['side'] for p in model.select([a, b])], ['under'])

    def test_independent_middle_rank_candidate_and_baseline_immutable(self):
        game = {'start': datetime.now(timezone.utc)+timedelta(hours=1), 'state': 'pre'}
        player = {'name': 'Example', 'id': '123', 'team': 'ATL', 'opponent': 'BOS', 'game': game}
        c = candidate()
        inputs = [{'contract': c, 'player': player, 'position': 'PG', 'rank': 15}]
        baseline = {'candidates': []}
        unchanged = copy.deepcopy(baseline)
        result = model.analyze(None, inputs, None, {'example': stats()}, baseline, DAY,
                               {'Polymarket': lambda *args: {'price': .4, 'depth_usd': 100}})
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(len(result['candidates']), 1)
        self.assertIsNone(result['candidates'][0]['baseline_probability'])
        self.assertEqual(baseline, unchanged)


class EvaluationTests(unittest.TestCase):
    def test_scores_known_probabilities_and_excludes_partial_pending(self):
        rows = [{'status': 'settled', 'result': 'win', 'model_probability': .8},
                {'status': 'settled', 'result': 'loss', 'model_probability': .2},
                {'status': 'settled', 'result': 'partial', 'model_probability': .99},
                {'status': 'pending', 'result': None, 'model_probability': .99}]
        c = calibration(rows)
        self.assertEqual(c['count'], 2)
        self.assertAlmostEqual(c['brier_score'], .04)
        self.assertAlmostEqual(c['log_loss'], -math.log(.8))
        self.assertEqual(sum(b['count'] for b in c['bins']), 2)
        self.assertIsNone(calibration([])['brier_score'])

    def test_baseline_derived_calibration_does_not_rewrite_any_bet(self):
        data = {'started_at': '2026-11-27', 'bets': []}
        unchanged = copy.deepcopy(data)
        s = ledger.summary(data)
        self.assertEqual(s['model_id'], 'baseline_v1')
        self.assertEqual(data, unchanged)


class ComparisonTests(unittest.TestCase):
    def experiment(self):
        with patch.object(ledger, 'load', return_value={'schema_version': 1,
                          'started_at': '2026-12-06T00:00:00+00:00', 'start_date': '2026-12-06', 'bets': []}):
            return comparison.load()

    def test_bets_observations_and_baseline_are_separate_and_reruns_freeze_quotes(self):
        data = self.experiment()
        baseline = {'started_at': '2026-11-27', 'bets': [{'untouched': True}]}
        before = copy.deepcopy(baseline)
        p = candidate()
        r = {'date': str(DAY), 'challenger': {'candidates': [p, candidate(side='under')], 'picks': [p]}}
        comparison.record(data, r)
        first = copy.deepcopy(data)
        p['price'] = .8
        comparison.record(data, r)
        self.assertEqual(first, data)
        self.assertEqual(len(data['bets']), 1)
        self.assertEqual(len(data['observations']), 1)  # Not both mutually complementary sides.
        self.assertEqual(baseline, before)

    def test_only_future_holdout_dates_count_and_parameters_cannot_silently_change(self):
        data = self.experiment()
        p = candidate()
        for day in ('2026-12-06', '2026-12-20'):
            comparison.record(data, {'date': day, 'challenger': {'candidates': [p], 'picks': []}})
        for r in data['observations']:
            r.update(status='settled', result='win')
        s = comparison.summary(data)
        self.assertEqual(s['matched_all']['baseline']['count'], 2)
        self.assertEqual(s['matched_holdout']['baseline']['count'], 1)
        self.assertEqual(s['matched_holdout']['challenger']['count'], 1)
        self.assertEqual(s['defense_holdout']['no_adjustment']['count'], 1)
        self.assertFalse(s['protocol']['automatic_promotion'])
        self.assertEqual(s['evidence_status'], 'insufficient_future_evidence')
        data['parameters']['kernel_floor_points'] = 100
        with patch.object(ledger, 'load', return_value=data), self.assertRaises(SourceError):
            comparison.load()

    def test_reject_retrospective_entries_and_changed_implementation(self):
        data = self.experiment()
        with self.assertRaises(SourceError):
            comparison.record(data, {'date': '2026-12-05', 'challenger': {'picks': []}})
        data['implementation_sha256'] = 'wrong'
        with patch.object(ledger, 'load', return_value=data), self.assertRaises(SourceError):
            comparison.load()

    def test_midnight_utc_launch_uses_eastern_game_date(self):
        with patch.object(ledger, 'load', return_value={'schema_version': 1,
                          'started_at': '2026-12-07T02:00:00+00:00', 'bets': []}):
            data = comparison.load()
        self.assertEqual(data['start_date'], '2026-12-06')

    def test_unmatched_baseline_forecasts_are_not_counted_as_baseline_failures(self):
        data = self.experiment()
        a, b = candidate('a'), candidate('b')
        b['baseline_probability'] = None
        comparison.record(data, {'date': str(DAY), 'challenger': {'picks': [], 'candidates': [a, b]}})
        for r in data['observations']:
            r.update(status='settled', result='win')
        s = comparison.summary(data)
        self.assertEqual(s['prospective_all']['count'], 2)
        self.assertEqual(s['matched_all']['baseline']['count'], 1)
        self.assertEqual(s['matched_all']['challenger']['count'], 1)

    def test_settlement_and_atomic_separate_files(self):
        data = self.experiment()
        p = candidate()
        comparison.record(data, {'date': str(DAY), 'challenger': {'candidates': [p], 'picks': [p]}})
        class Http:
            def json(self, url):
                return {'id': 'm', 'closed': True, 'umaResolutionStatus': 'resolved',
                        'outcomes': ['Yes', 'No'], 'outcomePrices': ['1', '0'],
                        'clobTokenIds': ['over', 'under']}
        comparison.settle(data, Http())
        self.assertEqual(data['bets'][0]['result'], 'win')
        self.assertEqual(data['observations'][0]['result'], 'win')
        self.assertNotIn('net_profit_usd', data['observations'][0])
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(comparison, 'PATH', Path(folder)/'challenger.json'), \
             patch.object(comparison, 'PERFORMANCE', Path(folder)/'scores.json'):
            comparison.save(data)
            s = json.loads(comparison.PERFORMANCE.read_text())
            self.assertEqual(s['overall']['wins'], 1)
            self.assertEqual(s['prospective_all']['count'], 1)
        self.assertLessEqual(len(comparison.message(data, {'challenger': {'picks': [p]}})['content']), 2000)


class MainLaneTests(unittest.TestCase):
    def run_main(self, dry=False, corrupt_shadow=False):
        from polybot.__main__ import main
        baseline = {'schema_version': 1, 'started_at': '2026-11-27', 'bets': []}
        shadow = ComparisonTests().experiment()
        p = candidate()
        report = {'date': str(DAY), 'status': 'ok', 'picks': [], 'venues': {},
                  'challenger': {'status': 'ok', 'picks': [p], 'candidates': [p]}}
        args = ['polybot']+(['--dry-run'] if dry else [])
        with patch('sys.argv', args), patch.dict('os.environ', {'DISCORD_WEBHOOK_URL': 'never-log'}), \
             patch('polybot.__main__.analyze', return_value=report), patch('polybot.__main__.Http'), \
             patch('polybot.__main__.Path'), patch('polybot.__main__.ledger.load', return_value=baseline), \
             patch('polybot.__main__.ledger.save') as baseline_save, \
             patch('polybot.__main__.comparison.load', return_value=shadow,
                   side_effect=SourceError('Corrupt experiment') if corrupt_shadow else None), \
             patch('polybot.__main__.comparison.save') as shadow_save, \
             patch('polybot.__main__.send') as send, patch('builtins.print'):
            code = main()
        return baseline, shadow, baseline_save, shadow_save, send, code

    def test_live_model_picks_go_only_to_challenger_ledger(self):
        baseline, shadow, bs, ss, send, code = self.run_main()
        self.assertEqual(code, 0)
        self.assertEqual(baseline['bets'], [])
        self.assertEqual(len(shadow['bets']), 1)
        self.assertEqual(len(shadow['observations']), 1)
        self.assertEqual(send.call_count, 2)  # Baseline counters + challenger summary.
        self.assertEqual(ss.call_count, 2)

    def test_dry_run_changes_neither_history_and_sends_nothing(self):
        baseline, shadow, bs, ss, send, code = self.run_main(dry=True)
        self.assertEqual(baseline['bets'], [])
        self.assertEqual(shadow['bets'], [])
        self.assertEqual(shadow['observations'], [])
        bs.assert_not_called()
        ss.assert_not_called()
        send.assert_not_called()

    def test_bad_challenger_history_does_not_block_baseline_counters(self):
        baseline, shadow, bs, ss, send, code = self.run_main(corrupt_shadow=True)
        self.assertEqual(code, 0)
        self.assertEqual(send.call_count, 1)
        ss.assert_not_called()
        self.assertEqual(shadow['bets'], [])


if __name__ == '__main__':
    unittest.main()
