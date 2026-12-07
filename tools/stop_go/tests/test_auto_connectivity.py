"""CPU-only graph planning tests: no clouds, CUDA, registration or gate changes."""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auto_connectivity import plan_connectivity_repairs


def nodes(groups):
    result = []
    for session, count in groups:
        base = len(result)
        result.extend(NS(index=base+i, session=session, order_index=i) for i in range(count))
    return result


def row(a, b, accepted=True, reasons=(), shift=0.):
    transform = np.eye(4); transform[0, 3] = shift
    return dict(target=a, source=b, kind='fixture', metrics=dict(
        accepted=accepted, rejection_reasons=list(reasons), transform=transform, score=1.))


def pair_keys(report):
    return {(v['target'], v['source']) for v in report['pairs']}


class AutoConnectivityTests(unittest.TestCase):
    def setUp(self):
        self.args = NS(height_yaw_candidates=24, joint_minimum_cross_pairs=3,
                       joint_minimum_cross_stations=2)

    def singleton(self):
        ns = nodes([('a', 4), ('b', 1)])
        rows = [row(0, 1), row(1, 2), row(2, 3), row(1, 4)]
        return ns, rows

    def test_singleton_needs_three_real_pairs_and_proposes_anchor_neighbors(self):
        ns, rows = self.singleton()
        report = plan_connectivity_repairs(ns, rows, self.args, max_pairs=2)
        self.assertEqual(report['status'], 'planned')
        self.assertEqual(pair_keys(report), {(0, 4), (2, 4)})
        requirement = report['requirements'][0]
        self.assertEqual(requirement['available']['pairs'], 1)
        self.assertEqual(requirement['required'], dict(pairs=3, old_stations=2, new_stations=1))
        self.assertTrue(all(p['action'] == 'add' for p in report['pairs']))
        self.assertTrue(all(p['height_yaw_candidates'] == 96 for p in report['pairs']))
        self.assertFalse(report['proposals_are_measurements'])
        self.assertEqual(report['removed_stations'], 0)

    def test_successful_real_measurements_remove_deficit(self):
        ns, rows = self.singleton()
        rows += [row(0, 4), row(2, 4)]
        report = plan_connectivity_repairs(ns, rows, self.args)
        self.assertEqual(report['status'], 'no_necessary_deficit')
        self.assertEqual(report['pairs'], [])

    def test_failed_attempts_are_retried_with_larger_search_only(self):
        ns, rows = self.singleton()
        rows += [row(0, 4, False, ['fitness'])]
        report = plan_connectivity_repairs(ns, rows, self.args)
        item = next(p for p in report['pairs'] if (p['target'], p['source']) == (0, 4))
        self.assertEqual((item['action'], item['height_yaw_candidates']), ('retry', 96))
        self.assertEqual(item['existing_rejection_reasons'], ['fitness'])
        rows[-1]['metrics']['recovery_attempts'] = [dict(recovery_search=dict(height_yaw_candidates=96))]
        self.assertNotIn((0, 4), pair_keys(plan_connectivity_repairs(ns, rows, self.args)))

    def test_cross_round_attempts_and_budget_are_enforced(self):
        ns, rows = self.singleton()
        first = plan_connectivity_repairs(ns, rows, self.args, max_pairs=1)
        second = plan_connectivity_repairs(ns, rows, self.args, max_pairs=2,
                                           attempted_pairs=pair_keys(first))
        self.assertTrue(pair_keys(first).isdisjoint(pair_keys(second)))
        zero = plan_connectivity_repairs(ns, rows, self.args, max_pairs=0)
        self.assertEqual(zero['status'], 'budget_exhausted')
        self.assertFalse(zero['pairs'])

    def test_automatic_adds_do_not_reduce_original_search_budget(self):
        ns, rows = self.singleton()
        self.args.height_yaw_candidates = 128
        report = plan_connectivity_repairs(ns, rows, self.args)
        self.assertTrue(all(p['height_yaw_candidates'] == 128 for p in report['pairs']))
        self.assertEqual(report['retry_height_yaw_candidates'], 128)
        rows += [row(0, 4, False, ['fitness'])]
        self.assertNotIn((0, 4), pair_keys(plan_connectivity_repairs(ns, rows, self.args)))

    def test_two_deficient_units_receive_round_robin_budget(self):
        ns = nodes([('a', 4), ('b', 1), ('c', 1)])
        rows = [row(0, 1), row(1, 2), row(2, 3), row(1, 4), row(2, 5)]
        report = plan_connectivity_repairs(ns, rows, self.args, max_pairs=2)
        self.assertEqual(len(report['deficient_units']), 2)
        self.assertEqual(len({p['focus_unit'] for p in report['pairs']}), 2)
        self.assertEqual(len(pair_keys(report)), 2)

    def test_ambiguous_anchor_not_promoted_to_trusted_two_hop(self):
        ns, rows = self.singleton()
        rows[-1]['metrics']['_accepted_hypotheses'] = [row(1, 4)['metrics'], row(1, 4, shift=5.)['metrics']]
        report = plan_connectivity_repairs(ns, rows, self.args)
        self.assertEqual(report['requirements'][0]['available']['pairs'], 1)
        self.assertEqual(report['pairs'], [])

    def test_duplicate_alternatives_count_as_one_pair(self):
        ns, rows = self.singleton()
        rows += [copy.deepcopy(rows[-1])]
        report = plan_connectivity_repairs(ns, rows, self.args)
        self.assertEqual(report['requirements'][0]['available']['pairs'], 1)
        self.assertEqual(len(pair_keys(report)), len(report['pairs']))

    def test_missing_new_endpoints_can_use_internal_two_hop(self):
        ns = nodes([('a', 3), ('b', 2)])
        rows = [row(0, 1), row(1, 2), row(3, 4), row(0, 3), row(1, 3), row(2, 3)]
        report = plan_connectivity_repairs(ns, rows, self.args)
        req = report['requirements'][0]
        self.assertEqual(req['available']['pairs'], 3)
        self.assertEqual(req['available']['new_stations'], 1)
        self.assertTrue(req['deficient'])
        self.assertEqual(pair_keys(report), {(0, 4), (1, 4), (2, 4)})

    def test_split_session_uses_original_labels_and_neighbor_fallback(self):
        ns = nodes([('a', 3), ('b', 3)])
        rows = [row(0, 1), row(1, 2), row(3, 4), row(0, 3), row(1, 4), row(2, 3)]
        report = plan_connectivity_repairs(ns, rows, self.args)
        req = next(v for v in report['requirements'] if v['nodes'] == [5])
        self.assertTrue(req['unit'].startswith('local_unit_'))
        self.assertEqual(req['session'], 'b')
        self.assertIn((4, 5), pair_keys(report))
        self.assertIn((3, 5), pair_keys(report))
        self.assertEqual(report['station_count'], 6)

    def test_disconnected_sessions_retry_existing_rejected_cross_pairs(self):
        ns = nodes([('a', 3), ('b', 3)])
        rows = [row(0, 1), row(1, 2), row(3, 4), row(4, 5), row(1, 4, False, ['fitness'])]
        report = plan_connectivity_repairs(ns, rows, self.args)
        self.assertEqual(pair_keys(report), {(1, 4)})
        self.assertEqual(report['pairs'][0]['action'], 'retry')
        self.assertEqual(report['requirements'][0]['available']['pairs'], 0)

    def test_raw_conflict_is_preserved_and_deprioritized(self):
        ns, rows = self.singleton()
        rows += [row(0, 4, False, ['observed_ray_conflict_forward'])]
        report = plan_connectivity_repairs(ns, rows, self.args, max_pairs=1)
        self.assertEqual(pair_keys(report), {(2, 4)})
        full = plan_connectivity_repairs(ns, rows, self.args)
        raw = next(p for p in full['pairs'] if (p['target'], p['source']) == (0, 4))
        self.assertEqual(raw['existing_rejection_reasons'], ['observed_ray_conflict_forward'])

    def test_pair_capacity_cannot_invent_two_pairs_from_two_stations(self):
        ns = nodes([('a', 1), ('b', 1)])
        report = plan_connectivity_repairs(ns, [row(0, 1)], self.args)
        self.assertEqual(report['status'], 'no_eligible_pairs')
        self.assertFalse(report['requirements'][0]['at_least_two_pairs_possible'])

    def test_no_input_mutation_and_determinism(self):
        ns, rows = self.singleton()
        before = copy.deepcopy(rows); args_before = vars(self.args).copy()
        first = plan_connectivity_repairs(ns, rows, self.args)
        second = plan_connectivity_repairs(ns, list(reversed(rows)), self.args)
        self.assertEqual(first, second)
        for old, new in zip(before, rows):
            np.testing.assert_array_equal(old['metrics']['transform'], new['metrics']['transform'])
            self.assertEqual(old.keys(), new.keys())
            self.assertEqual(old['metrics'].keys(), new['metrics'].keys())
        self.assertEqual(args_before, vars(self.args))

    def test_invalid_controls_and_rigid_evidence_fail_closed(self):
        ns, rows = self.singleton()
        for options in [dict(max_pairs=-1), dict(max_pairs=True), dict(neighbor_window=0),
                        dict(retry_height_yaw_candidates=129), dict(neighbor_window=1.5)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan_connectivity_repairs(ns, rows, self.args, **options)
        rows[-1]['metrics']['transform'][0, 0] = 2.
        with self.assertRaisesRegex(ValueError, 'rigid'):
            plan_connectivity_repairs(ns, rows, self.args)


if __name__ == '__main__':
    unittest.main()
