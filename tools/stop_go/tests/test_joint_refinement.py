"""Optimize retained modes before comparing support, ambiguity and observed rays."""
import contextlib
import io
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import register_stations as reg
from joint_hypotheses import solve_joint
from joint_registration import make_model_refiner, collect_and_select


def pose(x):
    result = np.eye(4)
    result[0, 3] = x
    return result


def cloud_nodes(count):
    return [reg.Node(index, 'run01', f'S{index:04}', f'run01/S{index:04}',
                     Path(f'/unused/S{index}.pcd'), index) for index in range(count)]


def records_for(positions, pairs):
    return [{'target': a, 'source': b, 'kind': 'fixture', 'metrics': {
                'transform': pose(positions[b] - positions[a]), 'information': np.eye(6),
                'accepted': True, 'rejection_reasons': [], 'score': 1.,
                'fitness': .9, 'rmse': .1, 'reverse_fitness': .9, 'reverse_rmse': .1,
                'reciprocal_translation': .001, 'reciprocal_rotation_deg': .001,
                'information_ratio': .1, 'descriptor_similarity': .9, 'hypothesis': 'fixture'}}
            for a, b in pairs]


def settings(**changes):
    values = dict(maximum_post_translation=.3, maximum_post_rotation=1.5,
                  initialization='overlap', require_cross_session_redundancy=True,
                  level_prior_deg=0., robust_loss_scale=.35)
    values.update(changes)
    return SimpleNamespace(**values)


def run_with_modes(nodes, records, modes, refiner, validator=None, args=None):
    with patch('joint_hypotheses._session_models', return_value=(modes, {'status': 'controlled_modes'})):
        return solve_joint(nodes, records, args or settings(),
                           model_refiner=refiner, pose_validator=validator)


class JointRefinementTests(unittest.TestCase):
    def test_accumulated_tree_noise_is_optimized_per_initial_mode_then_merged(self):
        nodes = cloud_nodes(10)
        observed = records_for(list(range(10)), [(i, i + 1) for i in range(9)] +
                               [(i, i + 2) for i in range(8)])
        modes = [{i: pose(i * scale) for i in range(10)} for scale in [1.04, .96]]
        args = settings()
        validate = Mock(return_value={'accepted': True})
        with patch.object(reg, 'optimize', wraps=reg.optimize) as optimize, \
                contextlib.redirect_stdout(io.StringIO()):
            poses, selected, diagnostic = run_with_modes(
                nodes, observed, modes, make_model_refiner(reg, nodes, args), validate, args)
        self.assertEqual(optimize.call_count, 2)
        self.assertEqual(diagnostic['status'], 'selected')
        self.assertEqual(len(selected), 17)
        self.assertEqual(diagnostic['model_refinement']['equivalent_modes_merged'], 1)
        self.assertEqual(validate.call_count, 1)
        np.testing.assert_allclose([value[0, 3] for value in poses], np.arange(10), atol=1e-4)

    def test_different_refined_poses_with_same_measurements_remain_ambiguous(self):
        nodes = cloud_nodes(10)
        observed = records_for(list(range(10)), [(i, i + 1) for i in range(9)])
        modes = [{i: pose(i * scale) for i in range(10)} for scale in [1.04, .96]]
        calls, ray_calls = [], []
        # Controlled converged outcomes isolate selection behavior: every local
        # residual passes, while the full trajectories are still different.
        def refined(poses, records):
            calls.append(poses)
            return {'accepted': True, 'poses': poses, 'optimizer': {'success': True}}
        result, selected, diagnostic = run_with_modes(nodes, observed, modes, refined,
            lambda poses: ray_calls.append(poses) or {'accepted': True})
        self.assertIsNone(result)
        self.assertEqual(selected, [])
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(ray_calls), 2)
        self.assertEqual(diagnostic['status'], 'ambiguous_joint_consensus')
        self.assertFalse(diagnostic['pose_validation']['same_constraint_sets_reuse_first_result'])
        self.assertEqual(diagnostic['pose_validation']['required_measurement_sets'], 1)
        self.assertEqual(diagnostic['pose_validation']['required_pose_models'], 2)

    def test_support_is_recomputed_and_ranked_after_refinement(self):
        nodes = cloud_nodes(4)
        a, b = [0., 1., 2., 3.], [0., 1., 6., 8.]
        pairs_a = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
        observed = records_for(a, pairs_a) + records_for(b, pairs_a + [(2, 3)])
        modes = [{i: pose(value) for i, value in enumerate(a)},
                 {i: pose(value) for i, value in enumerate([0., 1., 6.35, 8.15])}]
        initial_counts = []
        def refine(poses, records):
            initial_counts.append(len(records))
            values = b if poses[2][0, 3] > 4. else a
            return {'accepted': True, 'poses': {i: pose(v) for i, v in enumerate(values)}}
        result, selected, diagnostic = run_with_modes(nodes, observed, modes, refine,
            args=settings(joint_minimum_support_margin=1))
        self.assertEqual(initial_counts, [5, 4])
        self.assertEqual(diagnostic['status'], 'selected')
        self.assertEqual(diagnostic['best_support_pairs'], 6)
        self.assertEqual(diagnostic['next_distinct_support_pairs'], 5)
        np.testing.assert_allclose([value[0, 3] for value in result], b)

    def test_unconverged_competitor_cannot_be_discarded_to_manufacture_uniqueness(self):
        nodes = cloud_nodes(10)
        observed = records_for(list(range(10)), [(i, i + 1) for i in range(9)])
        modes = [{i: pose(i * scale) for i in range(10)} for scale in [1.04, .96]]
        callback = Mock(side_effect=[{'accepted': True, 'poses': modes[0]},
                                     {'accepted': False, 'geometric_rejection': False,
                                      'status': 'optimizer_failed'}])
        validator = Mock(return_value={'accepted': True})
        result, selected, diagnostic = run_with_modes(nodes, observed, modes, callback, validator)
        self.assertIsNone(result)
        self.assertEqual(selected, [])
        self.assertEqual(callback.call_count, 2)
        self.assertEqual(validator.call_count, 0)
        self.assertEqual(diagnostic['status'], 'model_refinement_failed')

    def test_post_refinement_bad_measurement_cannot_be_pruned_to_rescue_model(self):
        nodes = cloud_nodes(3)
        observed = records_for([0., 1., 2.], [(0, 1), (1, 2), (0, 2)])
        mode = {i: pose(i) for i in range(3)}
        bad = {i: pose(value) for i, value in enumerate([0., 1., 4.])}
        result, selected, diagnostic = run_with_modes(nodes, observed, [mode],
            lambda poses, records: {'accepted': True, 'poses': bad})
        self.assertIsNone(result)
        self.assertEqual(selected, [])
        self.assertEqual(diagnostic['status'], 'model_refinement_rejected')
        self.assertEqual(len(diagnostic['model_refinement']['checked'][0]['violations']), 2)
        self.assertFalse(diagnostic['model_refinement']['measurements_pruned'])

    def test_optimizer_failure_in_real_adapter_is_an_unresolved_failure(self):
        nodes = cloud_nodes(2)
        observed = records_for([0., 1.], [(0, 1)])
        mode = {0: pose(0.), 1: pose(1.)}
        failure = SimpleNamespace(success=False, message='iteration limit', status=0, nfev=100)
        with patch.object(reg, 'optimize', return_value=([mode[0], mode[1]], failure)), \
                contextlib.redirect_stdout(io.StringIO()):
            result, selected, diagnostic = run_with_modes(nodes, observed, [mode],
                make_model_refiner(reg, nodes, settings()))
        self.assertIsNone(result)
        self.assertEqual(selected, [])
        self.assertEqual(diagnostic['status'], 'model_refinement_failed')

    def test_geometrically_rejected_refined_best_mode_still_fails(self):
        nodes = cloud_nodes(3)
        observed = records_for([0., 1., 2.], [(0, 1), (1, 2), (0, 2)])
        mode = {i: pose(i) for i in range(3)}
        with contextlib.redirect_stdout(io.StringIO()):
            result, selected, diagnostic = run_with_modes(nodes, observed, [mode],
                make_model_refiner(reg, nodes, settings()),
                lambda poses: {'accepted': False, 'status': 'independent_ray_contradiction'})
        self.assertIsNone(result)
        self.assertEqual(selected, [])
        self.assertEqual(diagnostic['status'], 'best_pose_geometry_rejected')

    @unittest.skipUnless(os.environ.get('STOP_GO_REAL_33_REGISTRATION_DIR'),
                         'explicit local real-data fixture not configured')
    def test_real_33_station_component_remains_rejected_after_refining_every_mode(self):
        directory = Path(os.environ['STOP_GO_REAL_33_REGISTRATION_DIR'])
        audit_path = directory / 'joint_candidates.json'
        failure = json.loads((directory / 'registration_failure.json').read_text())
        self.assertEqual(hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                         failure['joint_selection']['candidate_audit_sha256'])
        audit = json.loads(audit_path.read_text())
        args = SimpleNamespace(**audit['parameters'])
        args.session = [(name, Path(path)) for name, path in args.session]
        self.assertEqual(args.resume_component, 'run01/S0000')
        nodes, sessions, physical = reg.load_nodes(args.session)
        self.assertEqual(len(nodes), 33)
        labels = {node.index: node.session + '/' + node.station_id for node in nodes}
        state = {'attempts': []}
        with tempfile.TemporaryDirectory(prefix='real_joint_refinement_33_') as temporary:
            args.output_dir = Path(temporary)
            with contextlib.redirect_stdout(io.StringIO()):
                poses, edges = collect_and_select(reg, nodes, sessions, physical,
                    reg.CloudCache(args.coarse_voxel, args.fine_voxel, args.cache_size),
                    {}, labels, args, state)
        diagnostic = state['joint_selection']
        self.assertIsNone(poses)
        self.assertEqual(edges, [])
        self.assertEqual(diagnostic['status'], 'best_pose_geometry_rejected')
        self.assertEqual(len(diagnostic['model_refinement']['checked']), 2)
        self.assertTrue(all(item['status'] == 'refined' for item in diagnostic['model_refinement']['checked']))
        self.assertEqual(diagnostic['model_refinement']['equivalent_modes_merged'], 1)
        self.assertFalse(diagnostic['pose_validation']['checked'][0]['result']['accepted'])
        if os.environ.get('STOP_GO_REFINE_TEST_REPORT'):
            evidence = {'status': 'real_33_station_negative_regression_passed',
                        'input_candidate_audit': str(audit_path),
                        'input_candidate_sha256': hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                        'numerical_source_sha256': {name: hashlib.sha256(
                            (Path(__file__).resolve().parents[1] / name).read_bytes()).hexdigest()
                            for name in ['joint_hypotheses.py', 'joint_registration.py',
                                         'candidate_recovery.py', 'pose_graph_optimizer.py']},
                        'station_count': 33, 'poses_exported': False, 'geometry_recomputed': False,
                        'model_refinement': diagnostic['model_refinement'],
                        'pose_validation': diagnostic['pose_validation'],
                        'selection_status': diagnostic['status']}
            Path(os.environ['STOP_GO_REFINE_TEST_REPORT']).write_text(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    unittest.main()
