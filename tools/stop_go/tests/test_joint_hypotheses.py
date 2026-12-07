import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joint_hypotheses import solve_joint


def pose(x=0., y=0., yaw=0.):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
    matrix[:2, 3] = [x, y]
    return matrix


def nodes(count, sessions=1):
    return [SimpleNamespace(index=i, session=f'run{i // (count // sessions)}',
                            order_index=i % (count // sessions)) for i in range(count)]


def record(target, source, transform, score=1., **extra):
    return {'target': target, 'source': source, 'kind': 'test_geometry',
            'metrics': dict(transform=transform, information=np.eye(6),
                            accepted=True, rejection_reasons=[], score=score, **extra)}


def two_sessions(alternative=False):
    actual = [pose(0), pose(4.3), pose(11.7), pose(21, 8, 180),
              pose(16.7, 8, 180), pose(9.3, 8, 180)]
    records = [record(a, b, np.linalg.inv(actual[a]) @ actual[b])
               for a, b in [(0, 1), (1, 2), (3, 4), (4, 5)]]
    # Deliberately give the wrong first bridge a much better local score.
    records.append(record(0, 3, pose(47, 8, 180), score=100.))
    for a, b in [(0, 3), (1, 4), (2, 5)]:
        records.append(record(a, b, np.linalg.inv(actual[a]) @ actual[b], score=.2))
    if alternative:
        shifted = [value.copy() for value in actual]
        for value in shifted[3:]: value[0, 3] += 26.
        for a, b in [(1, 4), (2, 5)]:
            records.append(record(a, b, np.linalg.inv(shifted[a]) @ shifted[b], score=100.))
    return actual, records


class JointHypothesesTests(unittest.TestCase):
    def test_wrong_first_bridge_loses_to_multiple_consistent_pairs(self):
        actual, records = two_sessions()
        result, selected, diagnostic = solve_joint(nodes(6, 2), records, SimpleNamespace())
        self.assertEqual(diagnostic['status'], 'selected')
        self.assertEqual(len(selected), 7)
        np.testing.assert_allclose(result, actual, atol=1e-12)
        self.assertFalse(any(item['metrics']['score'] == 100. for item in selected))
        self.assertIs(selected[0]['metrics']['information'], records[0]['metrics']['information'])

    def test_two_station_session_and_singleton_use_two_independent_pairs(self):
        stations = [SimpleNamespace(index=0, session='a', order_index=0),
                    SimpleNamespace(index=1, session='a', order_index=1),
                    SimpleNamespace(index=2, session='b', order_index=0)]
        actual = [pose(), pose(4.3), pose(2.1, 3., 17.)]
        records = [record(a, b, np.linalg.inv(actual[a]) @ actual[b])
                   for a, b in [(0, 1), (0, 2), (1, 2)]]
        result, selected, diagnostic = solve_joint(stations, records, SimpleNamespace())
        self.assertEqual(diagnostic['status'], 'selected')
        self.assertEqual(diagnostic['cross_session_requirements'][0]['pairs'], 2)
        self.assertEqual(len(selected), 3)
        np.testing.assert_allclose(result, actual, atol=1e-12)

    def test_equally_supported_distinct_global_alignments_fail_closed(self):
        _, records = two_sessions(alternative=True)
        result, selected, diagnostic = solve_joint(nodes(6, 2), records, SimpleNamespace())
        self.assertIsNone(result); self.assertEqual(selected, [])
        self.assertEqual(diagnostic['status'], 'ambiguous_joint_consensus')
        self.assertEqual(diagnostic['best_support_pairs'], diagnostic['next_distinct_support_pairs'])

    def test_independent_pose_evidence_can_reject_a_competing_mode(self):
        actual, records = two_sessions(alternative=True)
        calls = []
        def validator(poses):
            calls.append(poses)
            return {'accepted': bool(poses[3][0, 3] < 30.), 'measured_geometry_fixture': True}
        result, selected, diagnostic = solve_joint(nodes(6, 2), records, SimpleNamespace(),
                                                   pose_validator=validator)
        self.assertEqual(diagnostic['status'], 'selected')
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(set(call) == set(range(6)) for call in calls))
        self.assertEqual(diagnostic['pose_validation']['rejected_pose_models'], 1)
        np.testing.assert_allclose(result, actual, atol=1e-12)
        self.assertEqual(len(selected), 7)

    def test_pose_validator_accepting_both_modes_preserves_ambiguity(self):
        _, records = two_sessions(alternative=True)
        result, _, diagnostic = solve_joint(nodes(6, 2), records, SimpleNamespace(),
                                             pose_validator=lambda poses: {'accepted': True})
        self.assertIsNone(result)
        self.assertEqual(diagnostic['status'], 'ambiguous_joint_consensus')

    def test_unchecked_competitor_cannot_be_discarded_at_validation_budget(self):
        _, records = two_sessions(alternative=True)
        calls = []
        result, _, diagnostic = solve_joint(nodes(6, 2), records,
            SimpleNamespace(joint_maximum_pose_validations=1),
            pose_validator=lambda poses: calls.append(poses) or {'accepted': True})
        self.assertIsNone(result)
        self.assertEqual(diagnostic['status'], 'pose_validation_budget_exceeded')
        self.assertEqual(calls, [])

    def test_best_mode_geometric_rejection_is_explicit_failure(self):
        _, records = two_sessions()
        result, selected, diagnostic = solve_joint(nodes(6, 2), records, SimpleNamespace(),
            pose_validator=lambda poses: {'accepted': False, 'independent_contradictions': 2})
        self.assertIsNone(result); self.assertEqual(selected, [])
        self.assertEqual(diagnostic['status'], 'best_pose_geometry_rejected')

    def test_invalid_geometric_callback_never_means_acceptance(self):
        _, records = two_sessions()
        result, _, diagnostic = solve_joint(nodes(6, 2), records, SimpleNamespace(),
            pose_validator=lambda poses: {'evidence': 'missing decision'})
        self.assertIsNone(result)
        self.assertEqual(diagnostic['status'], 'pose_validation_failed')

    def test_same_pair_duplicate_proposals_cannot_supply_independent_evidence(self):
        _, records = two_sessions()
        one_cross = records[:5] + [records[5]] * 20
        result, _, diagnostic = solve_joint(nodes(6, 2), one_cross, SimpleNamespace())
        self.assertIsNone(result)
        self.assertEqual(diagnostic['status'], 'insufficient_cross_session_consensus')

    def test_three_cross_pairs_sharing_one_endpoint_are_insufficient(self):
        actual, records = two_sessions()
        records = records[:4] + [record(0, b, np.linalg.inv(actual[0]) @ actual[b]) for b in [3, 4, 5]]
        result, _, diagnostic = solve_joint(nodes(6, 2), records, SimpleNamespace())
        self.assertIsNone(result)
        self.assertEqual(diagnostic['status'], 'insufficient_cross_session_consensus')

    def test_ambiguous_tree_bridge_cannot_self_validate(self):
        records = [record(0, 1, pose(5)), record(0, 1, pose(-1)), record(1, 2, pose(5))]
        result, _, diagnostic = solve_joint(nodes(3), records, SimpleNamespace())
        self.assertIsNone(result)
        self.assertEqual(diagnostic['status'], 'unsupported_ambiguous_bridge')
        self.assertIn((0, 1), diagnostic['unsupported_ambiguous_pairs'])

    def test_local_cycle_resolves_joint_choices_without_station_spacing_prior(self):
        records = [record(0, 1, pose(4.3)), record(0, 1, pose(-.7)),
                   record(1, 2, pose(7.4)), record(1, 2, pose(-.6)), record(0, 2, pose(11.7))]
        result, selected, diagnostic = solve_joint(nodes(3), records, SimpleNamespace())
        self.assertEqual(diagnostic['status'], 'selected')
        np.testing.assert_allclose([value[0, 3] for value in result], [0, 4.3, 11.7])
        self.assertEqual(len(selected), 3)

    def test_hypothesis_budget_exhaustion_cannot_return_partial_graph(self):
        records = [record(a, a+1, pose(step)) for a in range(3) for step in [4., -.5]]
        result, selected, diagnostic = solve_joint(nodes(4), records, SimpleNamespace(joint_maximum_models=4))
        self.assertIsNone(result); self.assertEqual(selected, [])
        self.assertEqual(diagnostic['status'], 'hypothesis_budget_exceeded')

    def test_reversed_input_preserves_metrics_and_orientation(self):
        actual, records = two_sessions()
        for index, entry in enumerate(records):
            if index % 2:
                entry['target'], entry['source'] = entry['source'], entry['target']
                entry['metrics']['transform'] = np.linalg.inv(entry['metrics']['transform'])
        result, selected, diagnostic = solve_joint(nodes(6, 2), records, SimpleNamespace())
        self.assertEqual(diagnostic['status'], 'selected')
        np.testing.assert_allclose(result, actual, atol=1e-12)
        for entry in selected:
            np.testing.assert_allclose(np.linalg.inv(result[entry['target']]) @ result[entry['source']],
                                       entry['metrics']['transform'], atol=1e-12)

    def test_failed_geometric_hypotheses_cannot_reconnect_graph(self):
        records = [record(0, 1, pose(5)), record(1, 2, pose(5))]
        records[1]['metrics'].update(accepted=False, rejection_reasons=['low_fitness'])
        result, _, diagnostic = solve_joint(nodes(3), records, SimpleNamespace())
        self.assertIsNone(result); self.assertEqual(diagnostic['status'], 'session_disconnected')

    def test_missing_station_never_silently_discarded(self):
        result, selected, diagnostic = solve_joint(nodes(3), [record(0, 1, pose(2))], SimpleNamespace())
        self.assertIsNone(result); self.assertEqual(selected, [])
        self.assertEqual(diagnostic['status'], 'session_disconnected')

    def test_three_session_branched_routes_do_not_require_forced_loop_edges(self):
        # Algebraic topology regression only: this does not claim that a real
        # sensor sees each link or that a branched road has been simulated.
        actual = [pose(0), pose(5), pose(10),
                  pose(12, 1, 90), pose(12, 6, 90), pose(12, 12, 90),
                  pose(14), pose(19), pose(25)]
        observed_pairs = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8),
                          (0, 3), (1, 4), (2, 5), (0, 6), (1, 7), (2, 8)]
        records = [record(a, b, np.linalg.inv(actual[a]) @ actual[b])
                   for a, b in observed_pairs]
        result, selected, diagnostic = solve_joint(nodes(9, 3), records, SimpleNamespace())
        self.assertEqual(diagnostic['status'], 'selected')
        np.testing.assert_allclose(result, actual, atol=1e-12)
        self.assertEqual({(item['target'], item['source']) for item in selected}, set(observed_pairs))
        self.assertEqual(len(result), 9)
        self.assertFalse({(0, 2), (3, 5), (6, 8)} & set(observed_pairs))

    def test_valid_single_station_is_identity_without_fabricated_edges(self):
        result, selected, diagnostic = solve_joint(nodes(1), [], SimpleNamespace())
        self.assertEqual(diagnostic['status'], 'selected'); self.assertEqual(selected, [])
        np.testing.assert_array_equal(result[0], np.eye(4))


if __name__ == '__main__':
    unittest.main()
