"""Small matrix-only checks of the frozen support bound, no real pairs."""
import itertools
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joint_hypotheses as j


def transform(x=0., y=0.):
    value = np.eye(4); value[:2, 3] = x, y
    return value


def record(a, b, matrix, score=.8):
    return {'target': a, 'source': b, 'kind': 'fixture',
            'metrics': {'accepted': True, 'rejection_reasons': [], 'transform': matrix, 'score': score}}


class BoundContractTests(unittest.TestCase):
    def test_strict_boundary_and_one_vote_per_pair(self):
        poses = {0: np.eye(4), 1: np.eye(4), 2: np.eye(4)}
        rows = [record(0, 1, transform(.3 + delta)) for delta in (-1e-10, 0., 1e-10)]
        rows += [record(0, 2, transform(8.))]
        pairs = j._prepare(rows, 1e-12, 1e-8)
        bound = j._translation_support_upper_bound(poses, j._translation_bound_data(list(poses), pairs), .3)
        matches, _ = j._matching(poses, pairs, .3, 1.5)
        self.assertEqual(bound, 1)
        self.assertGreaterEqual(bound, len(matches))

    def test_overflow_is_possible_not_rejected(self):
        pairs = j._prepare([record(0, 1, transform(1e200))], .01, .1)
        poses = {0: transform(1e200), 1: transform(-1e200)}
        self.assertEqual(j._translation_support_upper_bound(
            poses, j._translation_bound_data(list(poses), pairs), .3), 1)

    def test_small_graphs_retained_beam_exactly_matches_original(self):
        rng = np.random.default_rng(1119)
        for trial in range(10):
            truth = {i: transform(i * .8, rng.normal(0., .1)) for i in range(4)}
            rows = [record(a, b, j._inverse(truth[a]) @ truth[b]) for a, b in itertools.combinations(truth, 2)]
            rows += [record(0, 3, transform(3.5, .8)), record(1, 2, transform(-.8, -.4))]
            pairs = j._prepare(rows, .01, .1)
            plain, old = j._session_models(list(truth), pairs, 512, .3, 1.5)
            bounded, new = j._session_models(list(truth), pairs, 512, .3, 1.5, support_bound=True)
            self.assertEqual(old['status'], 'proposed'); self.assertEqual(new['status'], old['status'])
            self.assertEqual(len(plain), len(bounded))
            for left, right in zip(plain, bounded):
                self.assertEqual(left.keys(), right.keys())
                for node in left: np.testing.assert_array_equal(left[node], right[node])

    def test_full_score_budget_exhaustion_remains_rejection(self):
        rows = [record(a, b, transform(b-a)) for a, b in itertools.combinations(range(4), 2)]
        pairs = j._prepare(rows, .01, .1)
        models, report = j._session_models(list(range(4)), pairs, 1, .3, 1.5, support_bound=True)
        self.assertFalse(models)
        self.assertEqual(report['status'], 'hypothesis_budget_exceeded')
        self.assertEqual(report['evaluated_trees'], 1)
        self.assertEqual(report['limit_kind'], 'full_tree_scores')
        self.assertGreater(report['unresolved_considered_trees'], 0)

    def test_disconnected_graph_stays_rejected(self):
        pairs = j._prepare([record(0, 1, transform(1.))], .01, .1)
        models, report = j._session_models([0, 1, 2], pairs, 512, .3, 1.5, support_bound=True)
        self.assertFalse(models); self.assertEqual(report['status'], 'session_disconnected')

    def test_solve_joint_really_enables_bound_for_every_local_call(self):
        nodes = [SimpleNamespace(index=i, session='a' if i < 3 else 'b',
                    order_index=i % 3, physical_station_id=str(i)) for i in range(6)]
        rows = [record(a, b, transform(b-a)) for a, b in itertools.combinations(range(6), 2)]
        with patch.object(j, '_session_models', wraps=j._session_models) as calls:
            poses, selected, report = j.solve_joint(nodes, rows, SimpleNamespace())
        self.assertEqual(report['status'], 'selected')
        self.assertEqual(len(poses), 6); self.assertEqual(len(selected), 15)
        self.assertEqual([call.args[0] for call in calls.call_args_list], [[0, 1, 2], [3, 4, 5]])
        self.assertTrue(all(call.kwargs.get('support_bound') is True for call in calls.call_args_list))
        self.assertTrue(report['local_translation_support_bound_enabled'])
        for session in report['sessions'].values():
            self.assertEqual(session['maximum_full_tree_scores'], 4096)
            self.assertEqual(session['maximum_total_tree_proposals'], 32 * 4096)
            self.assertEqual(session['total_considered_trees'], session['evaluated_trees'] +
                             session['bounded_trees'] + session['unresolved_considered_trees'])

    def test_split_session_shares_full_score_budget_and_rejects_exhaustion(self):
        nodes = [SimpleNamespace(index=i, session='a' if i < 4 else 'b',
                    order_index=i if i < 4 else i-4, physical_station_id=str(i)) for i in range(6)]
        edges = [(0, 1), (2, 3), (4, 5), (0, 4), (0, 5), (1, 4), (1, 5),
                 (2, 4), (2, 5), (3, 4), (3, 5)]
        rows = [record(a, b, transform(b-a)) for a, b in edges]
        with patch.object(j, '_session_models', wraps=j._session_models) as calls:
            poses, _, report = j.solve_joint(nodes, rows, SimpleNamespace(joint_maximum_models=2))
        self.assertIsNotNone(poses); self.assertEqual(report['status'], 'selected')
        self.assertEqual([call.args[2] for call in calls.call_args_list], [2, 1, 2])
        self.assertTrue(all(call.kwargs.get('support_bound') is True for call in calls.call_args_list))
        self.assertEqual(report['sessions']['a']['evaluated_trees'], 2)
        self.assertLessEqual(report['sessions']['b']['evaluated_trees'], 2)
        for item in report['sessions'].values():
            self.assertLessEqual(item['evaluated_trees'], item['maximum_trees_across_components'])
        with patch.object(j, '_session_models', wraps=j._session_models) as exhausted_calls:
            poses, chosen, report = j.solve_joint(nodes, rows, SimpleNamespace(joint_maximum_models=1))
        self.assertIsNone(poses); self.assertEqual(chosen, [])
        self.assertEqual(report['status'], 'hypothesis_budget_exceeded')
        self.assertEqual(report['failed_session'], 'a')
        self.assertEqual(report['sessions']['a']['evaluated_trees'], 1)
        self.assertEqual(exhausted_calls.call_count, 1)


if __name__ == '__main__': unittest.main()
