"""Fixed-lever GNSS factors: frames, gauge, robustness and sparse dependencies.

Synthetic observations exercise numerical behavior; they do not certify a real
map. Independent map/ray/held-out GNSS acceptance belongs to the caller.
"""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pose_graph_optimizer as graph


LEVER = np.array([-2.046, -.365, .03])


def pose(translation=(0., 0., 0.), angles=(0., 0., 0.)):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler('xyz', angles).as_matrix()
    result[:3, 3] = translation
    return result


def fixture():
    root = pose((3., -2., 1.5), (.12, -.18, .31))
    local = [pose(), pose((5., 0., .3), (.05, .08, .2)),
             pose((10., 1., .7), (-.07, .11, .65)),
             pose((12., 6., 1.), (.17, -.03, 1.3)),
             pose((7., 11., .2), (-.09, -.13, 2.1)),
             pose((1., 8., -.4), (.12, .04, 2.8))]
    values = np.asarray([root @ value for value in local])
    transform = pose((82., -130., 19.), (.24, -.32, -1.17))
    return values, transform


def edges_for(poses, *, information=None, extra=True):
    pairs = [(i, i + 1) for i in range(len(poses) - 1)]
    if extra:
        pairs += [(i, i + 2) for i in range(len(poses) - 2)]
    return [SimpleNamespace(target=a, source=b,
                transform=np.linalg.inv(poses[a]) @ poses[b],
                information=np.eye(6) if information is None else np.asarray(information).copy(),
                uncertain=False) for a, b in pairs]


def observations(poses, transform, *, covariance=None, nodes=None):
    covariance = np.diag([.05 ** 2, .05 ** 2, .15 ** 2]) if covariance is None else covariance
    nodes = range(len(poses)) if nodes is None else nodes
    return [dict(node=i, position_enu_m=(transform @ poses[i] @ np.r_[LEVER, 1.])[:3],
                 covariance_enu_m2=np.asarray(covariance).copy(), station_key=['run', f'S{i:04d}'])
            for i in nodes]


def pair_distances(poses):
    xyz = np.asarray(poses)[:, :3, 3]
    return np.array([np.linalg.norm(xyz[b] - xyz[a])
                     for a in range(len(xyz)) for b in range(a + 1, len(xyz))])


def inspected_result(fun, x0):
    return OptimizeResult(x=x0.copy(), fun=fun(x0), success=True, status=1,
                          nfev=1, cost=0., optimality=0., message='objective inspected')


class GnssJointOptimizerTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(level_prior_deg=0., robust_loss_scale=.35)
        self.poses, self.transform = fixture()
        self.edges = edges_for(self.poses)
        self.factors = observations(self.poses, self.transform)

    def solve(self, initial=None, edges=None, factors=None, **kwargs):
        return graph.optimize(self.poses if initial is None else initial,
            self.edges if edges is None else edges, self.args,
            gnss_constraints=self.factors if factors is None else factors,
            initial_enu_from_map=kwargs.pop('initial_enu_from_map', self.transform),
            gnss_lever_arm_lidar_m=kwargs.pop('gnss_lever_arm_lidar_m', LEVER), **kwargs)

    def test_full_se3_and_fixed_lever_recover_unknown_global_transform_without_moving_root(self):
        initial = self.poses.copy()
        for i in range(1, len(initial)):
            initial[i, :3, 3] += [.12 * i, -.07 * i, .04 * i]
            initial[i, :3, :3] = Rotation.from_rotvec([.02, -.015, .01 * i]).as_matrix() @ initial[i, :3, :3]
        global_initial = pose((.8, -.6, .5), (.04, -.03, .05)) @ self.transform
        before = copy.deepcopy((initial, self.edges, self.factors, global_initial, LEVER))
        optimized, result = self.solve(initial=initial, initial_enu_from_map=global_initial)
        self.assertTrue(result.success, result.message)
        np.testing.assert_array_equal(optimized[0], initial[0])
        np.testing.assert_allclose(optimized, self.poses, atol=3e-5, rtol=0.)
        np.testing.assert_allclose(result.T_enu_from_map, self.transform, atol=3e-5, rtol=0.)
        audit = result.diagnostics['gnss_joint']
        self.assertTrue(audit['fixed_node_unchanged'])
        self.assertFalse(audit['lever_arm_optimized'])
        self.assertFalse(audit['absolute_accuracy_certified'])
        self.assertFalse(audit['check_observations_consumed'])
        self.assertLess(audit['final_residuals']['position_rmse_m'], 3e-6)
        # Observation covariance/coordinates, lever and input poses are immutable.
        np.testing.assert_array_equal(initial, before[0])
        np.testing.assert_array_equal(global_initial, before[3])
        np.testing.assert_array_equal(LEVER, before[4])
        for actual, expected in zip(self.edges, before[1]):
            np.testing.assert_array_equal(actual.transform, expected.transform)
            np.testing.assert_array_equal(actual.information, expected.information)
        for actual, expected in zip(self.factors, before[2]):
            np.testing.assert_array_equal(actual['position_enu_m'], expected['position_enu_m'])
            np.testing.assert_array_equal(actual['covariance_enu_m2'], expected['covariance_enu_m2'])

    def test_position_factors_correct_nonrigid_drift_and_keep_lidar_edges_in_objective(self):
        drifted = self.poses.copy()
        for i in range(1, len(drifted)):
            drifted[i, :3, 3] += [.08 * i * i, -.025 * i * i, .015 * i * i]
        measured = edges_for(drifted, extra=False)
        baseline, baseline_result = graph.optimize(drifted, measured, self.args)
        self.assertTrue(baseline_result.success)
        np.testing.assert_allclose(baseline, drifted, atol=1e-10)
        factors = observations(self.poses, self.transform, covariance=np.diag([.03, .03, .08]) ** 2)
        optimized, result = self.solve(initial=drifted, edges=measured, factors=factors)
        self.assertTrue(result.success, result.message)
        before = np.sqrt(np.mean((pair_distances(baseline) - pair_distances(self.poses)) ** 2))
        after = np.sqrt(np.mean((pair_distances(optimized) - pair_distances(self.poses)) ** 2))
        self.assertLess(after, .7 * before)
        self.assertGreater(after, 1e-4)  # No wholesale replacement by GNSS positions.
        audit = result.diagnostics['gnss_joint']
        self.assertLess(audit['final_residuals']['horizontal_rmse_m'],
                        .4 * audit['initial_residuals']['horizontal_rmse_m'])
        self.assertEqual(len(result.diagnostics['final_edge_residuals']['edges']), len(measured))
        np.testing.assert_array_equal(optimized[0], drifted[0])

    def test_residual_frames_correlated_covariance_and_sparse_dependencies(self):
        nodes = [0, 2, 5]
        covariance = np.array([[.0064, .0012, -.0008], [.0012, .01, .0015], [-.0008, .0015, .0256]])
        factors = observations(self.poses, self.transform, covariance=covariance, nodes=nodes)
        offsets = np.array([[.04, -.06, .02], [-.08, .03, .05], [.02, .09, -.07]])
        for factor, delta in zip(factors, offsets):
            factor['position_enu_m'] -= delta
        # Both a surface row and level-prior rows precede GNSS; their sparsity
        # must not accidentally acquire the shared global transform columns.
        surface = dict(target=1, source=4, source_points=np.array([[.2, -.3, .8]]),
                       target_points=np.array([[1., 2., 3.]]), target_normals=np.array([[0., 0., 1.]]),
                       weights=np.array([.4]), sigma_m=.05)
        args = SimpleNamespace(level_prior_deg=.5, robust_loss_scale=.35)
        base_rows = 6 * len(self.edges) + 2 * (len(self.poses) - 1) + 1
        map_columns = 6 * (len(self.poses) - 1)
        captures = []

        def inspect(fun, x0, **options):
            residual = fun(x0)
            pattern = options['jac_sparsity'].toarray()
            self.assertEqual(pattern.shape, (base_rows + 9, map_columns + 6))
            self.assertFalse(pattern[:base_rows, map_columns:].any())
            for index, node in enumerate(nodes):
                expected = np.zeros(map_columns + 6, dtype=np.int8)
                if node:
                    expected[6 * (node - 1):6 * node] = 1
                expected[map_columns:] = 1
                np.testing.assert_array_equal(pattern[base_rows + 3 * index:base_rows + 3 * (index + 1)],
                                              np.tile(expected, (3, 1)))
            # Perturb every parameter: no real dependency may lie outside the
            # sparsity declared to scipy's grouped finite differences.
            for column in range(len(x0)):
                changed = x0.copy(); changed[column] += 2e-6
                derivative = (fun(changed) - residual) / 2e-6
                self.assertLess(np.max(np.abs(derivative[pattern[:, column] == 0])), 1e-8)
            # Changing source roll with a nonzero fixed lever changes antenna
            # position even when the source translation is unchanged.
            rotated = x0.copy(); rotated[6 * (2 - 1) + 3] += .1
            self.assertGreater(np.linalg.norm(fun(rotated)[base_rows + 3:base_rows + 6] -
                                              residual[base_rows + 3:base_rows + 6]), 1e-4)
            captures.append(residual[base_rows:].reshape(-1, 3).copy())
            return inspected_result(fun, x0)

        with patch.object(graph, 'least_squares', side_effect=inspect):
            _, result = graph.optimize(self.poses, self.edges, args, [surface],
                gnss_constraints=factors, initial_enu_from_map=self.transform,
                gnss_lever_arm_lidar_m=LEVER, gnss_weight=2.)
        audit = result.diagnostics['gnss_joint']
        np.testing.assert_allclose([row['error_enu_m'] for row in audit['initial_residuals']['stations']],
                                   offsets, atol=1e-12)
        normalized = audit['weight_normalization']['factors']
        for index, row in enumerate(normalized):
            whitening = np.asarray(row['symmetric_covariance_whitening'])
            np.testing.assert_allclose(whitening.T @ whitening, np.linalg.inv(covariance), atol=1e-10)
            # Identity full-edge information has unit directional curvature
            # in any frame. The off-diagonal covariance must still whiten.
            np.testing.assert_allclose(row['reference_directional_curvatures'], 1., atol=1e-12)
            alpha = np.asarray(row['residual_multipliers'])
            np.testing.assert_allclose(alpha, .05 * np.sqrt(2.), atol=1e-12)
            whitened = captures[0][index] / alpha
            self.assertAlmostEqual(whitened @ whitened,
                offsets[index] @ np.linalg.solve(covariance, offsets[index]), delta=1e-10)

    def test_common_lidar_information_rescaling_does_not_change_gnss_balance(self):
        saved = []
        information = np.diag([2.e9, 1.e10, 1.5e10, 5.e6, 1.2e7, 2.e7])
        factors = copy.deepcopy(self.factors)
        for factor in factors:
            factor['position_enu_m'] += [.08, -.04, .13]
        for scale in (1e-6, 1., 1e6):
            edges = edges_for(self.poses, information=information * scale)
            for edge in edges:
                edge.uncertain = True
            def inspect(fun, x0, **options):
                residual = fun(x0)
                saved.append((residual, options['loss']((residual / options['f_scale']) ** 2)))
                return inspected_result(fun, x0)
            with patch.object(graph, 'least_squares', side_effect=inspect):
                _, result = self.solve(edges=edges, factors=factors)
            weight = result.diagnostics['gnss_joint']['weight_normalization']
            self.assertTrue(weight['full_edge_information_includes_uncertainty_and_common_scale'])
        for residual, loss in saved[1:]:
            np.testing.assert_allclose(residual, saved[0][0], atol=1e-15, rtol=1e-12)
            np.testing.assert_allclose(loss, saved[0][1], atol=1e-12, rtol=1e-12)

    def test_outlier_is_robustly_downweighted_without_treating_small_covariance_as_truth(self):
        factors = observations(self.poses, self.transform, covariance=np.eye(3) * .05 ** 2)
        factors[-1]['position_enu_m'] += [25., -18., 12.]
        optimized, result = self.solve(factors=factors)
        self.assertTrue(result.success, result.message)
        rows = result.diagnostics['gnss_joint']['final_residuals']['stations']
        self.assertLess(max(rows[-1]['robust_component_weights']), .02)
        self.assertGreater(rows[-1]['horizontal_error_m'], 20.)
        self.assertEqual(len(rows), len(factors))  # No silent observation deletion.
        # Controlled ablation: a width of 1e9 sigma is quadratic at these
        # errors. Compare the same data/weights without effective GNSS
        # robustness instead of inventing a real-map centimetre guarantee.
        with patch.object(graph, 'GNSS_ROBUST_SIGMA', 1e9):
            quadratic, quadratic_result = self.solve(factors=factors)
        self.assertTrue(quadratic_result.success, quadratic_result.message)
        quadratic_rows = quadratic_result.diagnostics['gnss_joint']['final_residuals']['stations']
        inlier_rmse = np.sqrt(np.mean([row['horizontal_error_m'] ** 2 for row in rows[:-1]]))
        quadratic_rmse = np.sqrt(np.mean([row['horizontal_error_m'] ** 2 for row in quadratic_rows[:-1]]))
        self.assertLess(inlier_rmse, .5 * quadratic_rmse)
        self.assertLess(np.max(np.abs(pair_distances(optimized) - pair_distances(self.poses))),
                        .1 * np.max(np.abs(pair_distances(quadratic) - pair_distances(self.poses))))

    def test_no_gnss_keeps_legacy_loss_parameters_and_result(self):
        initial = self.poses.copy()
        initial[3, :3, 3] += [.3, -.2, .1]
        expected, baseline = graph.optimize(initial, self.edges, self.args)
        with patch.object(graph, 'least_squares', wraps=graph.least_squares) as solver:
            actual, result = graph.optimize(initial, self.edges, self.args, gnss_constraints=())
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(result.x, baseline.x)
        np.testing.assert_array_equal(result.fun, baseline.fun)
        self.assertEqual(result.cost, baseline.cost)
        self.assertEqual(result.diagnostics, baseline.diagnostics)
        self.assertNotIn('gnss_joint', result.diagnostics)
        self.assertFalse(hasattr(result, 'T_enu_from_map'))
        self.assertEqual(len(result.x), 6 * (len(initial) - 1))
        self.assertEqual(solver.call_args.kwargs['loss'], 'soft_l1')
        self.assertEqual(solver.call_args.kwargs['f_scale'], .35)
        self.assertEqual(solver.call_args.kwargs['jac_sparsity'].shape,
                         (6 * len(self.edges), 6 * (len(initial) - 1)))

    def test_invalid_factors_and_transforms_are_rejected_before_solver(self):
        changes = []
        for name, value in [('node', -1), ('node', len(self.poses)), ('node', True), ('node', 1.),
                            ('position_enu_m', [1., 2.]), ('position_enu_m', [np.nan, 0., 0.]),
                            ('covariance_enu_m2', np.zeros((3, 3))),
                            ('covariance_enu_m2', np.diag([.01, .02, -.03])),
                            ('covariance_enu_m2', np.array([[1., .2, 0.], [.1, 1., 0.], [0., 0., 1.]])),
                            ('covariance_enu_m2', np.full((3, 3), np.inf)),
                            ('covariance_enu_m2', np.eye(2)), ('station_key', ['run'])]:
            factors = copy.deepcopy(self.factors); factors[0][name] = value
            changes.append((name, dict(factors=factors)))
        duplicate = copy.deepcopy(self.factors); duplicate[1]['node'] = duplicate[0]['node']
        changes.append(('duplicate node', dict(factors=duplicate)))
        duplicate = copy.deepcopy(self.factors); duplicate[1]['station_key'] = duplicate[0]['station_key']
        changes.append(('duplicate key', dict(factors=duplicate)))
        changes.append(('too few', dict(factors=self.factors[:2])))
        malformed = copy.deepcopy(self.factors); del malformed[0]['covariance_enu_m2']
        changes.append(('missing covariance', dict(factors=malformed)))
        for key, values in {
            'initial_enu_from_map': [None, np.eye(3), np.diag([-1., 1., 1., 1.]), np.full((4, 4), np.nan)],
            'gnss_lever_arm_lidar_m': [None, [0., 0.], [0., 0., np.inf]],
            'gnss_weight': [0., -1., np.nan, np.inf],
            'gnss_reference_sigma_m': [0., -1., np.nan, np.inf],
        }.items():
            changes.extend((key, {key: value}) for value in values)
        for description, kwargs in changes:
            with self.subTest(description=description), patch.object(graph, 'least_squares') as solver:
                with self.assertRaises(ValueError):
                    self.solve(**kwargs)
                solver.assert_not_called()

    def test_collinear_observations_or_initial_antennas_are_rejected_but_planar_are_valid(self):
        straight = copy.deepcopy(self.factors)
        for index, row in enumerate(straight):
            row['position_enu_m'] = [index, 2 * index, -index]
        with self.assertRaisesRegex(ValueError, 'noncollinear'):
            self.solve(factors=straight)
        initial = np.asarray([pose((float(i), 0., 0.)) for i in range(len(self.poses))])
        with self.assertRaisesRegex(ValueError, 'noncollinear'):
            self.solve(initial=initial, edges=edges_for(initial))
        planar = np.asarray([pose((0., 0., 0.)), pose((5., 0., 0.)), pose((2., 4., 0.))])
        _, result = self.solve(initial=planar, edges=edges_for(planar),
                              factors=observations(planar, self.transform))
        self.assertTrue(result.success, result.message)

    def test_gnss_cannot_replace_geometric_connectivity(self):
        with self.assertRaisesRegex(ValueError, 'disconnected'):
            self.solve(edges=self.edges[:2])


class GnssRobustLossTests(unittest.TestCase):
    def test_callable_derivatives_match_finite_differences(self):
        loss = graph._gnss_soft_l1_loss(2, np.array([.003, .02, .2]), .35)
        z = np.array([.02, 3., .0003, .08, 12.])
        actual = loss(z)
        for index in range(len(z)):
            step = 1e-5 * z[index]
            plus, minus = z.copy(), z.copy()
            plus[index] += step; minus[index] -= step
            numeric_first = (loss(plus)[0, index] - loss(minus)[0, index]) / (2 * step)
            numeric_second = (loss(plus)[1, index] - loss(minus)[1, index]) / (2 * step)
            self.assertAlmostEqual(numeric_first, actual[1, index], delta=2e-8)
            self.assertAlmostEqual(numeric_second, actual[2, index], delta=2e-7 * max(1., abs(actual[2, index])))

    def test_gnss_cost_gradient_and_transition_are_independent_of_lidar_width(self):
        # Evaluate the actual scipy cost contract, not merely the loss helper's
        # internal formula, and differentiate with respect to a whitened error.
        for lidar_scale in (.03, .35, 4.):
            for alpha in (.002, .05, 1.7):
                loss = graph._gnss_soft_l1_loss(0, [alpha], lidar_scale)
                def cost(u):
                    return .5 * lidar_scale ** 2 * loss(np.array([(alpha * u / lidar_scale) ** 2]))[0, 0]
                for u in (0., .1, 2.5 - 1e-6, 2.5, 2.5 + 1e-6, 20.):
                    step = 1e-5
                    derivative = (cost(u + step) - cost(u - step)) / (2 * step)
                    expected = alpha ** 2 * u / np.sqrt(1. + (u / 2.5) ** 2)
                    self.assertAlmostEqual(derivative, expected, delta=1e-8 * max(1., alpha ** 2))
                z = (alpha * 2.5 / lidar_scale) ** 2
                self.assertAlmostEqual(loss(np.array([z]))[1, 0], 1. / np.sqrt(2.), delta=1e-14)
                self.assertEqual(cost(0.), 0.)


if __name__ == '__main__':
    unittest.main()
