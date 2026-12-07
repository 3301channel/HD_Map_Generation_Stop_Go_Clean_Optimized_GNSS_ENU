"""A lap may contain disconnected scans that another lap observes together.

Algebraic graph fixtures verify solver topology and unchanged provenance;
they do not claim real point-cloud overlap or metric-map accuracy.
"""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joint_hypotheses as joint
from fusion_support import geometric_fusion


def fixture(singleton=False):
    first_count = 3 if singleton else 4
    nodes = [SimpleNamespace(index=i, session='run01' if i < first_count else 'run02',
                             station_id=f'S{i}', physical_station_id=f'physical{i}',
                             order_index=i if i < first_count else i-first_count)
             for i in range(6)]
    poses = [np.eye(4) for _ in nodes]
    for i, pose in enumerate(poses):
        pose[:3, 3] = [3.7*i, 2.*(i % 2), .1*i]
    if singleton:
        pairs = [(0, 1), (3, 4), (4, 5), (0, 3), (0, 4), (1, 4),
                 (2, 3), (2, 4), (2, 5)]
    else:
        pairs = [(0, 1), (2, 3), (4, 5), (0, 4), (0, 5), (1, 4),
                 (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)]
    records = [{'target': a, 'source': b, 'kind': 'algebraic_fixture',
                'metrics': {'transform': np.linalg.inv(poses[a]) @ poses[b],
                            'information': np.eye(6), 'accepted': True,
                            'rejection_reasons': [], 'score': 1.}}
               for a, b in pairs]
    return nodes, poses, records


def fusion_for(nodes, selected_indices):
    # Identical surfaces with distinct physical viewpoints; only session
    # provenance decides whether the two-lap support requirement is satisfied.
    points = np.array([[x, y, 0.] for x in (0., .04, .08) for y in (0., .04, .08)])
    sessions = {name: code for code, name in enumerate(sorted({n.session for n in nodes}))}
    pieces = [{'points': points.copy(), 'intensity': np.ones(len(points)),
               'observations': np.ones(len(points)), 'node_code': i,
               'session_code': sessions[nodes[i].session], 'physical_code': i,
               'origin': np.array([2.*position, 0., 0.]),
               'normals': np.tile([0., 0., 1.], (len(points), 1))}
              for position, i in enumerate(selected_indices)]
    args = SimpleNamespace(minimum_sessions=2, minimum_physical_stations=2,
                           minimum_viewpoint_baseline=1., maximum_static_spread=.05,
                           support_radius=.12, support_normal_angle_deg=30.,
                           conflict_radius=.30, static_voxel=.10, tile_size=20.)
    return geometric_fusion(pieces, args)


class JointSessionComponentsTests(unittest.TestCase):
    def test_other_lap_connects_two_fragments_without_changing_identity_or_measurements(self):
        nodes, expected, records = fixture()
        before = copy.deepcopy([vars(node) for node in nodes])
        prepared = joint._prepare(records, .5, 5.)
        self.assertEqual(joint._candidate_components(list(range(6)), prepared), [list(range(6))])
        # Every edge has an alternative path: this is stronger than merely
        # connecting the fragments through one unchecked bridge.
        for row in [r for values in prepared.values() for r in values]:
            self.assertTrue(joint._connected_without(
                [r for values in prepared.values() for r in values], *row['_pair'], row['_pair']))
        refined, validated = [], []
        def refine(poses, measurements):
            refined.append((set(poses), len(measurements)))
            return {'accepted': True, 'poses': poses}
        def validate(poses):
            validated.append(set(poses))
            return {'accepted': True}
        actual, chosen, audit = joint.solve_joint(nodes, records, SimpleNamespace(),
                                                  model_refiner=refine, pose_validator=validate)
        self.assertEqual(audit['status'], 'selected')
        np.testing.assert_allclose(actual, expected, atol=1.e-12)
        self.assertEqual(len(chosen), 11)
        self.assertEqual([vars(node) for node in nodes], before)
        self.assertTrue(all(row['metrics'] is records[i]['metrics'] for i, row in enumerate(chosen)))
        self.assertEqual(audit['session_components'], {'run01': [[0, 1], [2, 3]], 'run02': [[4, 5]]})
        self.assertFalse(audit['local_units_supply_independent_session_votes'])
        self.assertEqual(refined, [(set(range(6)), 11)])
        self.assertEqual(validated, [set(range(6))])
        self.assertTrue(all(row['pairs'] == 3 and row['old_stations'] == 2 and row['new_stations'] == 2
                            for row in audit['cross_session_requirements']))

    def test_globally_disconnected_fragment_is_not_dropped(self):
        nodes, _, records = fixture()
        records = [row for row in records if not (row['target'] in (2, 3) and row['source'] >= 4)]
        actual, chosen, audit = joint.solve_joint(nodes, records, SimpleNamespace())
        self.assertIsNone(actual); self.assertEqual(chosen, [])
        self.assertEqual(audit['status'], 'session_disconnected')
        self.assertEqual(sorted(i for component in audit['global_candidate_components'] for i in component), list(range(6)))
        self.assertIn([2, 3], audit['global_candidate_components'])

    def test_failed_cross_hypotheses_cannot_reconnect_fragments(self):
        nodes, _, records = fixture()
        for row in records:
            if row['target'] in (2, 3) and row['source'] >= 4:
                row['metrics'].update(accepted=False, rejection_reasons=['low_fitness'])
        actual, _, audit = joint.solve_joint(nodes, records, SimpleNamespace())
        self.assertIsNone(actual)
        self.assertEqual(audit['status'], 'session_disconnected')

    def test_single_cross_bridge_does_not_gain_independence_from_component_split(self):
        nodes, _, records = fixture()
        records = [row for row in records if not (row['target'] in (2, 3) and row['source'] >= 4)
                   or (row['target'], row['source']) == (2, 4)]
        actual, chosen, audit = joint.solve_joint(nodes, records, SimpleNamespace())
        self.assertIsNone(actual); self.assertEqual(chosen, [])
        self.assertEqual(audit['status'], 'insufficient_cross_session_consensus')
        self.assertEqual(audit['global_candidate_components'], [list(range(6))])

    def test_singleton_is_retained_and_requires_measured_cross_links(self):
        nodes, expected, records = fixture(singleton=True)
        actual, chosen, audit = joint.solve_joint(nodes, records, SimpleNamespace())
        self.assertEqual(audit['status'], 'selected')
        self.assertIn([2], audit['session_components']['run01'])
        self.assertEqual(len(actual), 6); self.assertEqual(len(chosen), 9)
        np.testing.assert_allclose(actual, expected, atol=1.e-12)
        singleton_unit = next(key for key, row in audit['local_units'].items() if row['nodes'] == [2])
        requirement = next(row for row in audit['cross_session_requirements'] if row['local_unit'] == singleton_unit)
        self.assertEqual(requirement['pairs'], 3)
        self.assertEqual(requirement['new_stations'], 1)

    def test_fragments_of_one_lap_cannot_satisfy_two_session_fusion_support(self):
        nodes, _, records = fixture()
        actual, _, audit = joint.solve_joint(nodes, records, SimpleNamespace())
        self.assertIsNotNone(actual); self.assertEqual(audit['status'], 'selected')
        same_lap = fusion_for(nodes, [0, 2])
        different_laps = fusion_for(nodes, [0, 4])
        self.assertEqual(same_lap['kept_voxels'], 0)
        self.assertEqual(same_lap['rejected_sessions'], same_lap['candidate_points'])
        self.assertGreater(different_laps['kept_voxels'], 0)
        self.assertEqual(different_laps['rejected_sessions'], 0)

    def test_already_connected_sessions_keep_original_groups_and_budget(self):
        nodes, expected, records = fixture()
        records.append({'target': 1, 'source': 2, 'kind': 'algebraic_fixture',
                        'metrics': {'transform': np.linalg.inv(expected[1]) @ expected[2],
                                    'information': np.eye(6), 'accepted': True,
                                    'rejection_reasons': [], 'score': 1.}})
        with patch.object(joint, '_session_models', wraps=joint._session_models) as local:
            actual, chosen, audit = joint.solve_joint(nodes, records, SimpleNamespace())
        self.assertEqual(audit['status'], 'selected')
        self.assertEqual([call.args[0] for call in local.call_args_list], [[0, 1, 2, 3], [4, 5]])
        self.assertEqual([call.args[2] for call in local.call_args_list], [4096, 4096])
        self.assertEqual(set(audit['sessions']), {'run01', 'run02'})
        self.assertNotIn('local_units', audit); self.assertNotIn('session_components', audit)
        self.assertEqual(len(chosen), 12)
        np.testing.assert_allclose(actual, expected, atol=1.e-12)

    def test_fragments_share_original_session_tree_budget(self):
        nodes, _, records = fixture()
        actual, chosen, audit = joint.solve_joint(nodes, records, SimpleNamespace(joint_maximum_models=1))
        self.assertIsNone(actual); self.assertEqual(chosen, [])
        self.assertEqual(audit['status'], 'hypothesis_budget_exceeded')
        self.assertEqual(audit['failed_session'], 'run01')
        self.assertEqual(audit['sessions']['run01']['evaluated_trees'], 1)

    def test_refinement_and_visibility_failures_still_block_all_fragments(self):
        nodes, _, records = fixture()
        actual, _, audit = joint.solve_joint(nodes, records, SimpleNamespace(),
            model_refiner=lambda poses, rows: {'accepted': False, 'reason': 'numerical_failure'})
        self.assertIsNone(actual); self.assertEqual(audit['status'], 'model_refinement_failed')
        actual, _, audit = joint.solve_joint(nodes, records, SimpleNamespace(),
            pose_validator=lambda poses: {'accepted': False, 'independent_contradictions': 2})
        self.assertIsNone(actual); self.assertEqual(audit['status'], 'best_pose_geometry_rejected')


if __name__ == '__main__':
    unittest.main()
