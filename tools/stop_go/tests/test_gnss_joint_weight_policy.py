"""Bounded weight selection never relaxes geometry or consults holdout data."""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from scipy.optimize import OptimizeResult
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gnss_joint_weight_policy import (
    WeightSelectionError, audit_original_edges, select_joint_solution, weight_schedule,
)


def pose(translation=(0., 0., 0.), angles=(0., 0., 0.)):
    value = np.eye(4)
    value[:3, :3] = Rotation.from_euler('xyz', angles).as_matrix()
    value[:3, 3] = translation
    return value


def edge(target, source, transform):
    return SimpleNamespace(target=target, source=source, transform=transform.copy(),
                           information=np.eye(6), uncertain=True,
                           post_translation=123., post_rotation_deg=456.)


def result_for(poses, transform):
    return OptimizeResult(success=True, status=1, nfev=3, message='controlled converged solve',
                          x=np.zeros(6 * len(poses)), fun=np.zeros(12), grad=np.zeros(6 * len(poses)),
                          cost=0., optimality=0., T_enu_from_map=transform.copy())


class WeightScheduleTests(unittest.TestCase):
    def test_fixed_default_and_bounded_half_schedule(self):
        self.assertEqual(weight_schedule(2.), [2.])
        self.assertEqual(weight_schedule(2., 'fixed', 4), [2.])
        self.assertEqual(weight_schedule(2., 'geometry-backoff', 4), [2., 1., .5, .25])
        self.assertEqual(weight_schedule(.8, 'geometry-backoff', 3), [.8, .4, .2])
        self.assertEqual(weight_schedule(1., 'geometry-backoff', 1), [1.])
        self.assertEqual(weight_schedule(np.float64(1.), 'geometry-backoff', np.int64(2)), [1., .5])

    def test_invalid_policy_attempt_limits_or_nonpositive_weight_fail(self):
        for value in (0., -1., np.nan, np.inf, -np.inf, True, np.bool_(True), '1', None):
            with self.subTest(weight=value), self.assertRaises(ValueError):
                weight_schedule(value)
        for value in (0, -1, 5, 1.0, 2.5, True, None):
            with self.subTest(attempts=value), self.assertRaises(ValueError):
                weight_schedule(1., 'geometry-backoff', value)
        for value in ('backoff', '', None):
            with self.subTest(policy=value), self.assertRaises(ValueError):
                weight_schedule(1., value)
        with self.assertRaisesRegex(ValueError, 'underflows'):
            weight_schedule(np.nextafter(0., 1.), 'geometry-backoff', 2)


class OriginalEdgeAuditTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(maximum_post_translation=.3, maximum_post_rotation=1.5)

    def test_every_edge_and_both_residual_components_are_checked_without_mutation(self):
        poses = [pose(), pose((1., 0., 0.)), pose((2., 0., 0.)), pose((3., 0., 0.))]
        edges = [edge(0, 1, pose((.693756, 0., 0.))),
                 edge(1, 2, pose((1., 0., 0.))),
                 edge(2, 3, pose((1., 0., 0.), (0., 0., np.deg2rad(2.))))]
        before = copy.deepcopy(edges)
        audit = audit_original_edges(poses, edges, self.args)
        self.assertEqual((audit['count'], audit['violation_count']), (3, 2))
        self.assertFalse(audit['passed'])
        self.assertEqual([(r['target'], r['source']) for r in audit['violations']], [(0, 1), (2, 3)])
        self.assertAlmostEqual(audit['max_translation_m'], .306244, delta=1e-12)
        self.assertAlmostEqual(audit['max_rotation_deg'], 2., delta=1e-12)
        self.assertEqual(audit['thresholds'], {'maximum_post_translation_m': .3, 'maximum_post_rotation_deg': 1.5})
        for actual, expected in zip(edges, before):
            np.testing.assert_array_equal(actual.transform, expected.transform)
            np.testing.assert_array_equal(actual.information, expected.information)
            self.assertEqual(actual.post_translation, 123.)
            self.assertEqual(actual.post_rotation_deg, 456.)

    def test_threshold_comparison_uses_strict_greater_than_without_extra_allowance(self):
        edges = [edge(0, 1, np.eye(4))]
        exact = audit_original_edges([pose(), pose((.3, 0., 0.))], edges, self.args)
        over = audit_original_edges([pose(), pose((np.nextafter(.3, np.inf), 0., 0.))], edges, self.args)
        self.assertTrue(exact['passed'])
        self.assertFalse(over['passed'])

    def test_full_inverse_convention_is_retained_for_legal_rotation_roundoff(self):
        target = pose((4., -3., 2.), (.2, -.1, .7))
        source = pose((12., 8., -1.), (-.3, .15, -.2))
        predicted = np.linalg.inv(target) @ source
        measured = predicted.copy()
        measured[:3, :3] = predicted[:3, :3] @ np.diag([1. + 4e-6, 1., 1.])
        measured[:3, 3] += predicted[:3, :3] @ [.15, 0., 0.]
        expected = np.linalg.inv(measured) @ np.linalg.inv(target) @ source
        transposed = measured[:3, :3].T @ (target[:3, :3].T @ (source[:3, 3] - target[:3, 3]) - measured[:3, 3])
        actual = audit_original_edges([target, source], [edge(0, 1, measured)], self.args)['edges'][0]
        self.assertEqual(actual['translation_m'], float(np.linalg.norm(expected[:3, 3])))
        self.assertEqual(actual['rotation_deg'], float(np.degrees(Rotation.from_matrix(expected[:3, :3]).magnitude())))
        self.assertGreater(abs(actual['translation_m'] - np.linalg.norm(transposed)), 1e-7)

    def test_invalid_edges_or_thresholds_are_not_geometry_rejections(self):
        poses = [pose(), pose((1., 0., 0.))]
        for edges in ([], [edge(-1, 1, np.eye(4))], [edge(0, 0, np.eye(4))], [edge(True, 0, np.eye(4))]):
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                audit_original_edges(poses, edges, self.args)
        for threshold in (-.1, np.nan, np.inf):
            args = SimpleNamespace(maximum_post_translation=threshold, maximum_post_rotation=1.5)
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                audit_original_edges(poses, [edge(0, 1, np.eye(4))], args)


class JointWeightSelectionTests(unittest.TestCase):
    def setUp(self):
        root = pose((3., -2., 1.), (.15, -.2, .3))
        self.initial = np.asarray([root @ pose(point) for point in
                                   [(0., 0., 0.), (2., 0., .1), (2., 3., .2), (0., 3., -.1)]])
        self.edges = [edge(a, b, np.linalg.inv(self.initial[a]) @ self.initial[b])
                      for a, b in [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)]]
        self.args = SimpleNamespace(maximum_post_translation=.3, maximum_post_rotation=1.5,
                                    level_prior_deg=0., robust_loss_scale=.35, nested={'setting': [1, 2]})
        self.global_initial = pose((20., -40., 3.), (.2, -.1, .7))
        self.lever = [-2.046, -.365, .03]
        self.factors = [dict(node=i, position_enu_m=(self.global_initial @ self.initial[i] @
                            np.r_[self.lever, 1.])[:3].tolist(),
                            covariance_enu_m2=np.diag([.05, .05, .15]).tolist()) for i in (0, 1, 2)]
        self.surfaces = [dict(target=1, source=3, source_points=np.array([[1., 2., 3.]]),
                              target_points=np.array([[.4, .5, .6]]), target_normals=np.array([[0., 0., 1.]]),
                              weights=np.ones(1), sigma_m=.05)]

    def run_policy(self, optimizer, **changes):
        values = dict(gnss_constraints=self.factors, initial_enu_from_map=self.global_initial,
                      gnss_lever_arm_lidar_m=self.lever, requested_weight=1.,
                      surface_constraints=self.surfaces, optimizer=optimizer)
        values.update(changes)
        return select_joint_solution(self.initial, self.edges, self.args, **values)

    def solver_output(self, translation=0.):
        values = self.initial.copy()
        values[3, :3, 3] += [translation, 0., 0.]
        return values, result_for(values, self.global_initial)

    def test_default_fixed_selects_once_and_callback_sees_completed_selection(self):
        solver = Mock(return_value=self.solver_output())
        callbacks = []
        poses, result, audit = self.run_policy(solver, on_attempt=lambda *items: callbacks.append(items))
        self.assertEqual(solver.call_count, 1)
        self.assertEqual(audit['policy'], 'fixed')
        self.assertEqual(audit['schedule'], [1.])
        self.assertTrue(audit['selected'])
        self.assertEqual(audit['selected_attempt'], 1)
        self.assertEqual(audit['selected_gnss_weight'], 1.)
        record, seen_result, snapshot = callbacks[0]
        self.assertIs(seen_result, result)
        self.assertEqual(record['status'], 'selected')
        self.assertTrue(record['edge_audit']['passed'])
        self.assertTrue(snapshot['selected'])
        np.testing.assert_array_equal(poses[0], self.initial[0])
        self.assertFalse(audit['check_observations_used_for_weight_selection'])
        self.assertFalse(audit['surface_holdouts_used_for_weight_selection'])
        self.assertFalse(audit['raw_ray_validation_used_for_weight_selection'])

    def test_only_geometry_failure_retries_and_first_passing_weight_is_selected(self):
        first, second = self.solver_output(.4), self.solver_output(.1)
        second[1].T_enu_from_map = pose((18., -38., 4.), (.1, -.2, .6))
        solver = Mock(side_effect=[first, second, self.solver_output()])
        callbacks = []
        poses, result, audit = self.run_policy(solver, weight_policy='geometry-backoff',
                                               on_attempt=lambda *items: callbacks.append(items))
        self.assertEqual(solver.call_count, 2)
        self.assertEqual([call.kwargs['gnss_weight'] for call in solver.call_args_list], [1., .5])
        self.assertEqual([row['status'] for row in audit['attempts']], ['geometry_rejected', 'selected'])
        self.assertEqual(audit['selected_attempt'], 2)
        self.assertEqual(audit['selected_gnss_weight'], .5)
        self.assertIs(result, second[1])
        np.testing.assert_array_equal(poses, second[0])
        self.assertFalse(callbacks[0][2]['selected'])
        self.assertTrue(callbacks[1][2]['selected'])
        self.assertEqual(len(callbacks[0][2]['attempts']), 1)

    def test_fixed_and_exhausted_schedules_never_use_zero_or_relax_thresholds(self):
        for policy, weights in [('fixed', [1.]), ('geometry-backoff', [1., .5, .25, .125])]:
            with self.subTest(policy=policy):
                solver = Mock(side_effect=lambda *a, **kw: self.solver_output(.4))
                callbacks = []
                with self.assertRaisesRegex(WeightSelectionError, 'violates original edge.*all weight attempts exhausted') as caught:
                    self.run_policy(solver, weight_policy=policy, on_attempt=lambda *items: callbacks.append(items))
                audit = caught.exception.audit
                self.assertEqual([call.kwargs['gnss_weight'] for call in solver.call_args_list], weights)
                self.assertEqual(len(callbacks), len(weights))
                self.assertFalse(audit['selected'])
                self.assertIsNone(audit['selected_gnss_weight'])
                self.assertIsNone(audit['selected_attempt'])
                self.assertEqual(audit['stop_reason'], 'all_weight_attempts_exhausted')
                self.assertFalse(audit['zero_weight_fallback_allowed'])
                self.assertIn('no threshold relaxed and no edge removed', str(caught.exception))
                for attempt in audit['attempts']:
                    self.assertEqual(attempt['status'], 'geometry_rejected')
                    self.assertEqual(attempt['edge_audit']['thresholds']['maximum_post_translation_m'], .3)
                    self.assertEqual(attempt['edge_audit']['count'], len(self.edges))

    def test_all_inputs_are_independently_copied_and_audit_uses_frozen_measurements(self):
        expected = copy.deepcopy((self.initial, self.edges, self.args, self.factors,
                                  self.global_initial, self.lever, self.surfaces))
        calls = []
        def solver(initial, edges, args, **kwargs):
            np.testing.assert_array_equal(initial, expected[0])
            np.testing.assert_array_equal(kwargs['initial_enu_from_map'], expected[4])
            self.assertEqual(kwargs['gnss_constraints'], expected[3])
            self.assertEqual(kwargs['gnss_lever_arm_lidar_m'], expected[5])
            self.assertEqual(vars(args), vars(expected[2]))
            np.testing.assert_array_equal(kwargs['surface_constraints'][0]['source_points'],
                                          expected[6][0]['source_points'])
            for actual, old in zip(edges, expected[1]):
                np.testing.assert_array_equal(actual.transform, old.transform)
                np.testing.assert_array_equal(actual.information, old.information)
                self.assertEqual((actual.target, actual.source), (old.target, old.source))
            calls.append(kwargs['gnss_weight'])
            # Malicious/unintended mutations in a rejected solver invocation
            # must neither change the next initial state nor relax its gate.
            initial[0, 0, 3] += 99.
            kwargs['initial_enu_from_map'][0, 3] += 99.
            kwargs['gnss_constraints'][0]['position_enu_m'][0] += 99.
            kwargs['gnss_lever_arm_lidar_m'][0] += 99.
            kwargs['surface_constraints'][0]['source_points'][0, 0] += 99.
            args.maximum_post_translation = 1000.
            args.nested['setting'][0] = 99
            edges[0].transform[:] = np.eye(4)
            edges[0].information[:] = np.eye(6) * 99.
            edges[0].target = 3
            return self.solver_output(.4 if len(calls) == 1 else .1)
        _, _, audit = self.run_policy(solver, weight_policy='geometry-backoff')
        self.assertEqual(calls, [1., .5])
        self.assertEqual(audit['selected_attempt'], 2)
        np.testing.assert_array_equal(self.initial, expected[0])
        np.testing.assert_array_equal(self.global_initial, expected[4])
        self.assertEqual(self.factors, expected[3])
        self.assertEqual(self.lever, expected[5])
        self.assertEqual(vars(self.args), vars(expected[2]))
        np.testing.assert_array_equal(self.surfaces[0]['source_points'], expected[6][0]['source_points'])
        for actual, old in zip(self.edges, expected[1]):
            np.testing.assert_array_equal(actual.transform, old.transform)
            np.testing.assert_array_equal(actual.information, old.information)
            self.assertEqual((actual.target, actual.source), (old.target, old.source))

    def test_numerical_invalid_pose_global_or_root_failures_stop_after_one_attempt(self):
        cases = ('not converged', 'nan x', 'nan fun', 'nan cost', 'negative optimality',
                 'nan pose', 'pose shear', 'missing pose', 'nan G', 'scaled G', 'moved root')
        for case in cases:
            with self.subTest(case=case):
                poses, result = self.solver_output()
                expected_status = 'invalid_solution'
                if case == 'not converged':
                    result.success = False; result.message = 'iteration budget exhausted'
                    expected_status = 'numerical_failure'
                elif case == 'nan x':
                    result.x[0] = np.nan; expected_status = 'numerical_failure'
                elif case == 'nan fun':
                    result.fun[0] = np.nan; expected_status = 'numerical_failure'
                elif case == 'nan cost':
                    result.cost = np.nan; expected_status = 'numerical_failure'
                elif case == 'negative optimality':
                    result.optimality = -1.; expected_status = 'numerical_failure'
                elif case == 'nan pose':
                    poses[2, 0, 3] = np.nan
                elif case == 'pose shear':
                    poses[2, :3, :3] = np.eye(3); poses[2, 0, 1] = .03
                elif case == 'missing pose':
                    poses = poses[:-1]
                elif case == 'nan G':
                    result.T_enu_from_map[0, 3] = np.nan
                elif case == 'scaled G':
                    result.T_enu_from_map[:3, :3] *= 1.01
                elif case == 'moved root':
                    poses[0, 0, 3] += 1e-12
                solver = Mock(return_value=(poses, result)); callbacks = []
                with self.assertRaises(WeightSelectionError) as caught:
                    self.run_policy(solver, weight_policy='geometry-backoff',
                                    on_attempt=lambda *items: callbacks.append(items))
                self.assertEqual(solver.call_count, 1)
                self.assertEqual(len(callbacks), 1)
                audit = caught.exception.audit
                self.assertFalse(audit['selected'])
                self.assertEqual(audit['attempts'][0]['status'], expected_status)
                self.assertTrue(audit['attempts'][0]['failure_reasons'])
                self.assertIsNone(audit['attempts'][0]['edge_audit'])

    def test_callback_cannot_mutate_policy_record_or_selection(self):
        solver = Mock(side_effect=[self.solver_output(.4), self.solver_output(.1)])
        def observe(record, result, audit):
            record['gnss_weight'] = 999.
            record['edge_audit']['passed'] = True
            audit['selected'] = True
            audit['selected_gnss_weight'] = 999.
            audit['attempts'].clear()
        _, _, audit = self.run_policy(solver, weight_policy='geometry-backoff', on_attempt=observe)
        self.assertEqual(solver.call_count, 2)
        self.assertEqual(audit['selected_gnss_weight'], .5)
        self.assertEqual([r['gnss_weight'] for r in audit['attempts']], [1., .5])
        self.assertFalse(audit['attempts'][0]['edge_audit']['passed'])

    def test_solver_or_callback_exceptions_are_not_swallowed_as_geometry_rejections(self):
        solver_error = RuntimeError('unexpected solver backend failure')
        solver = Mock(side_effect=solver_error); callback = Mock()
        with self.assertRaises(RuntimeError) as caught:
            self.run_policy(solver, weight_policy='geometry-backoff', on_attempt=callback)
        self.assertIs(caught.exception, solver_error)
        self.assertEqual(solver.call_count, 1)
        callback.assert_not_called()
        observer_error = OSError('cannot persist weight attempt receipt')
        solver = Mock(return_value=self.solver_output(.4))
        with self.assertRaises(OSError) as caught:
            self.run_policy(solver, weight_policy='geometry-backoff', on_attempt=Mock(side_effect=observer_error))
        self.assertIs(caught.exception, observer_error)
        self.assertEqual(solver.call_count, 1)

    def test_no_empty_gnss_success_path_or_invalid_policy_input_calls_solver(self):
        for changes in (dict(gnss_constraints=[]), dict(maximum_weight_attempts=5),
                        dict(requested_weight=0.), dict(weight_policy='unknown')):
            solver = Mock()
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_policy(solver, **changes)
            solver.assert_not_called()


if __name__ == '__main__':
    unittest.main()
