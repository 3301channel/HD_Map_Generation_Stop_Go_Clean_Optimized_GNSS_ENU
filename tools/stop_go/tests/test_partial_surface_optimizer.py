"""Independent checks for partial surface factors alongside a full pose graph."""

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult, brentq
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose_graph_optimizer import optimize


def pose(translation=(0., 0., 0.), angles=(0., 0., 0.)):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler('xyz', angles).as_matrix()
    result[:3, 3] = translation
    return result


def edge(target, source, measurement):
    return SimpleNamespace(target=target, source=source, transform=measurement,
                           information=np.eye(6), uncertain=False)


def planar_factor(target=0, source=1):
    x, y = np.meshgrid(np.linspace(-2., 2., 5), np.linspace(-2., 2., 5))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    return dict(target=target, source=source, source_points=points,
                target_points=points.copy(),
                target_normals=np.tile([0., 0., 1.], (len(points), 1)),
                weights=np.full(len(points), .1), sigma_m=.05)


class PartialSurfaceOptimizerTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(level_prior_deg=0., robust_loss_scale=.35)

    def test_plane_corrects_normal_without_inventing_tangential_or_yaw_measurement(self):
        # The full graph deliberately anchors nonzero x/y/yaw. The new plane
        # only disagrees in height, and has no evidence about in-plane motion.
        measurement = pose((2.5, -1.7, .4), (0., 0., .35))
        initial = [np.eye(4), measurement.copy()]
        edges = [edge(0, 1, measurement)]
        baseline, baseline_result = optimize(initial, edges, self.args)
        self.assertTrue(baseline_result.success, baseline_result.message)
        np.testing.assert_allclose(baseline[1], measurement, atol=1e-9)
        # The plane now contributes 25 * .1**2 = .25 of a typical full
        # edge's normal translation curvature. Solve the scalar soft-L1
        # balance independently; neither observation should erase the other.
        loss_scale = self.args.robust_loss_scale
        expected_z = brentq(lambda z:
            (z - .4) / np.sqrt(1. + ((z - .4) / loss_scale) ** 2) +
            .25 * z / np.sqrt(1. + (.1 * z / loss_scale) ** 2), 0., .4)

        solutions = []
        for tangential_shift in ([0., 0., 0.], [100., -80., 0.]):
            factor = planar_factor()
            factor['target_points'] += tangential_shift
            result_poses, result = optimize(initial, edges, self.args,
                                            surface_constraints=[factor])
            self.assertTrue(result.success, result.message)
            np.testing.assert_array_equal(result_poses[0], initial[0])
            self.assertAlmostEqual(result_poses[1][2, 3], expected_z, delta=2e-5)
            np.testing.assert_allclose(result_poses[1][:2, 3], measurement[:2, 3], atol=2e-5)
            angular_error = Rotation.from_matrix(
                measurement[:3, :3].T @ result_poses[1][:3, :3]).magnitude()
            self.assertLess(angular_error, 2e-5)
            solutions.append(result_poses)
        np.testing.assert_allclose(solutions[0], solutions[1], atol=2e-5)

    def test_surface_residual_uses_target_frame_and_is_world_frame_invariant(self):
        target = pose((13., -8., 4.), (.17, -.23, .61))
        relative = pose((1.2, -.3, .4), (-.19, .31, -.27))
        source = target @ relative
        points = np.array([[1., 2., 3.], [-2., 1., .5], [.7, -1.3, 2.],
                           [3., .4, -1.], [-.2, -2., 1.5]])
        normals = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                            [1., 2., -1.], [-2., 1., 3.]])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        offsets = np.array([.08, -.05, .13, -.09, .03])
        weights = np.array([.1, .2, .15, .3, .25])
        sigma = .07
        factor = dict(target=0, source=1, source_points=points,
                      target_points=points @ relative[:3, :3].T + relative[:3, 3] +
                                    offsets[:, None] * normals,
                      target_normals=normals, weights=weights, sigma_m=sigma)
        expected = -weights * offsets * (.05 / sigma)
        seen = []

        def inspect_objective(fun, x0, **kwargs):
            # Inspect an analytic configuration before numerical optimization
            # can accidentally hide a target/source or normal-frame mistake.
            residual = np.asarray(fun(x0))
            self.assertEqual(residual.shape, (6 + len(points),))
            np.testing.assert_allclose(residual[:6], 0., atol=1e-12)
            np.testing.assert_allclose(residual[6:], expected, atol=1e-12)
            self.assertEqual(kwargs['jac_sparsity'].shape, (6 + len(points), 6))
            seen.append(residual)
            return OptimizeResult(x=x0.copy(), fun=residual, success=True,
                                  message='objective inspected', nfev=1, cost=0.)

        frame = pose((-40., 7., 23.), (-.48, .29, 1.1))
        with patch('pose_graph_optimizer.least_squares', side_effect=inspect_objective):
            for world in (np.eye(4), frame):
                initial = [world @ target, world @ source]
                poses, _ = optimize(initial, [edge(0, 1, relative)], self.args,
                                    surface_constraints=[factor])
                np.testing.assert_allclose(poses, initial, atol=1e-12)
        self.assertEqual(len(seen), 2)
        np.testing.assert_allclose(seen[0], seen[1], atol=1e-12)

    def test_real_scale_information_preserves_full_edge_tangential_authority(self):
        # Approximate the old real-33 spectrum without depending on /data:
        # rotation information ~1e9..1e10, translation ~1e7, common scale 1.5e10.
        # With uncertain=True the full translation curvatures are about
        # 8.3e-5 / 2.0e-4 / 3.3e-4. The old sigma=.05, sum(w^2)=1 plane
        # had curvature 400 (1.2e6..4.8e6 times a full edge). The new factor
        # has normal curvature 3.3e-4. Large point lever arms still couple
        # roll/pitch and height; this is not a claim of real-map accuracy.
        information = np.diag([2.e9, 1.e10, 1.5e10, 5.e6, 1.2e7, 2.e7])
        x, y = np.meshgrid(np.linspace(30., 70., 7), np.linspace(-8., 8., 7))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        factor = dict(target=0, source=1, source_points=points,
                      # In-plane correspondence coordinates carry no evidence.
                      target_points=points + [123., -47., 0.],
                      target_normals=np.tile([0., 0., 1.], (len(points), 1)),
                      weights=np.full(len(points), 1. / np.sqrt(len(points))), sigma_m=.05)
        solutions = []
        anchors = [((2.5, -1.7, .1), .35), ((-1.25, .8, .1), -.2)]
        for translation, yaw in anchors:
            with self.subTest(translation=translation, yaw=yaw):
                measurement = pose(translation, (0., 0., yaw))
                measured_edge = edge(0, 1, measurement)
                measured_edge.information = information.copy()
                measured_edge.uncertain = True
                # Start off the full edge in tangential coordinates and yaw:
                # a plane-only solve would not recover these errors.
                initial = [np.eye(4), pose(np.asarray(translation) + [.12, -.08, .06],
                                           (.003, -.004, yaw + .04))]
                optimized, result = optimize(initial, [measured_edge], self.args,
                                              surface_constraints=[factor])
                details = f'{result.message}; nfev={result.nfev}; pose={optimized[1].tolist()}'
                self.assertTrue(result.success, details)
                np.testing.assert_array_equal(optimized[0], initial[0])
                self.assertGreater(optimized[1][2, 3], 0., details)
                self.assertLess(optimized[1][2, 3], .1, details)
                np.testing.assert_allclose(optimized[1][:2, 3], measurement[:2, 3],
                                           atol=.005, rtol=0., err_msg=details)
                yaw_error = Rotation.from_matrix(optimized[1][:3, :3]).as_euler('xyz')[2] - yaw
                self.assertLess(abs(np.degrees(yaw_error)), .02, details)
                surface_error = (points @ optimized[1][:3, :3].T + optimized[1][:3, 3])[:, 2]
                self.assertLess(float(np.mean(np.abs(surface_error))), .1, details)
                audit = result.diagnostics['surface_weight_normalization']
                self.assertEqual(audit['reference_poses'], 'initial_poses_fixed_during_optimization')
                self.assertAlmostEqual(audit['factors'][0]['translation_curvature_trace'],
                                       .25 * 2.e7 / 1.5e10, delta=1e-8)
                # The normal correction must also fit the existing full-edge
                # acceptance bounds; no threshold is relaxed for the new test.
                error = np.linalg.inv(measurement) @ optimized[1]
                self.assertLess(np.linalg.norm(error[:3, 3]), .3, details)
                self.assertLess(np.degrees(Rotation.from_matrix(error[:3, :3]).magnitude()), 1.5, details)
                solutions.append(optimized[1])
        # Both solves saw exactly the same plane evidence. Distinct final x/y
        # therefore have to follow the independently changed full-edge anchor.
        np.testing.assert_allclose(solutions[0][:2, 3] - solutions[1][:2, 3],
                                   np.asarray(anchors[0][0][:2]) - anchors[1][0][:2],
                                   atol=.01, rtol=0.)

    def test_uniform_full_information_rescaling_keeps_the_same_surface_balance(self):
        measurement = pose((2.5, -1.7, .1), (0., 0., .35))
        initial = [np.eye(4), pose((2.62, -1.78, .16), (.003, -.004, .39))]
        factor = planar_factor()
        factor['weights'][:] = 1. / np.sqrt(len(factor['weights']))
        results, curvatures = [], []
        for multiplier in (1.e-6, 1., 1.e6):
            full_edge = edge(0, 1, measurement)
            full_edge.information = multiplier * np.diag([2.e9, 1.e10, 1.5e10, 5.e6, 1.2e7, 2.e7])
            full_edge.uncertain = True
            optimized, result = optimize(initial, [full_edge], self.args,
                                         surface_constraints=[factor])
            self.assertTrue(result.success, result.message)
            results.append(optimized)
            curvatures.append(result.diagnostics['surface_weight_normalization']['factors'][0]
                              ['translation_curvature_trace'])
        np.testing.assert_allclose(results[0], results[1], atol=2e-5, rtol=0.)
        np.testing.assert_allclose(results[1], results[2], atol=2e-5, rtol=0.)
        np.testing.assert_allclose(curvatures, curvatures[0], atol=1e-15, rtol=1e-12)

    def test_directional_scale_uses_fixed_initial_frames_and_sigma(self):
        # Target-local x is world y. Source initially has world-aligned axes,
        # so the reference is its y curvature: .25 * 9 / common_scale(16).
        # Rotating the trial source pose must not rotate this frozen weight.
        target = pose(angles=(0., 0., np.pi / 2.))
        source = np.eye(4)
        full_edge = edge(0, 1, np.linalg.inv(target) @ source)
        full_edge.information = np.diag([1., 2., 3., 4., 9., 16.])
        full_edge.uncertain = True
        for sigma in (.05, .1):
            with self.subTest(sigma=sigma):
                factor = dict(target=0, source=1, source_points=np.zeros((1, 3)),
                              target_points=np.array([[-.1, 0., 0.]]),
                              target_normals=np.array([[1., 0., 0.]]),
                              weights=np.ones(1), sigma_m=sigma)
                expected = .1 * np.sqrt(.25 * 9. / 16.) * (.05 / sigma)

                def inspect_objective(fun, x0, **kwargs):
                    residual = np.asarray(fun(x0))
                    self.assertAlmostEqual(residual[-1], expected, delta=1e-12)
                    rotated_trial = x0.copy()
                    rotated_trial[3:6] = [0., 0., np.pi / 2.]
                    self.assertAlmostEqual(fun(rotated_trial)[-1], expected, delta=1e-12)
                    return OptimizeResult(x=x0.copy(), fun=residual, success=True,
                                          message='fixed directional scale inspected', nfev=1, cost=0.)

                with patch('pose_graph_optimizer.least_squares', side_effect=inspect_objective):
                    _, result = optimize([target, source], [full_edge], self.args,
                                         surface_constraints=[factor])
                audit = result.diagnostics['surface_weight_normalization']['factors'][0]
                self.assertAlmostEqual(audit['reference_directional_curvature_median'],
                                       .25 * 9. / 16., delta=1e-12)

    def test_replicated_points_with_preserved_patch_weight_do_not_add_information(self):
        # Small residuals avoid a material row-wise robust-loss difference
        # when splitting a row; duplicated samples must not multiply its
        # local quadratic information or change the geometric balance.
        measurement = pose((.2, -.1, .02))
        initial = [np.eye(4), measurement.copy()]
        base = planar_factor()
        base['weights'][:] = 1. / np.sqrt(len(base['weights']))
        repeated = {key: np.repeat(value, 4, axis=0) if isinstance(value, np.ndarray) else value
                    for key, value in base.items()}
        repeated['weights'] /= np.sqrt(4.)
        outputs, traces = [], []
        for factor in (base, repeated):
            optimized, result = optimize(initial, [edge(0, 1, measurement)], self.args,
                                         surface_constraints=[factor])
            self.assertTrue(result.success, result.message)
            outputs.append(optimized)
            traces.append(result.diagnostics['surface_weight_normalization']['factors'][0]
                          ['translation_curvature_trace'])
            self.assertAlmostEqual(optimized[1][2, 3], .01, delta=1e-5)
        np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-5, rtol=0.)
        np.testing.assert_allclose(traces, [1., 1.], atol=1e-12)

    def test_zero_weights_do_not_create_a_surface_constraint(self):
        measurement = pose((2., -3., .4), (.1, -.2, .3))
        initial = [np.eye(4), measurement.copy()]
        factor = planar_factor()
        factor['weights'][:] = 0.
        poses, result = optimize(initial, [edge(0, 1, measurement)], self.args,
                                 surface_constraints=[factor])
        self.assertTrue(result.success, result.message)
        np.testing.assert_allclose(poses, initial, atol=1e-9)

    def test_partial_factor_cannot_connect_a_disconnected_full_graph(self):
        initial = [np.eye(4), pose((1., 0., 0.)), pose((2., 0., 0.))]
        with self.assertRaisesRegex(ValueError, 'disconnected'):
            optimize(initial, [edge(0, 1, initial[1])], self.args,
                     surface_constraints=[planar_factor(target=1, source=2)])
        with self.assertRaises(ValueError):
            optimize(initial[:2], [], self.args,
                     surface_constraints=[planar_factor()])

    def test_invalid_partial_factor_inputs_fail_before_solving(self):
        base = planar_factor()
        invalid = []
        for field, values in {
            'target': [-1, 2, .5], 'source': [-1, 2, .5, 0],
            'sigma_m': [0., -.1, np.nan, np.inf],
        }.items():
            invalid.extend((f'{field}={value}', field, value) for value in values)
        invalid.extend([
            ('source point shape', 'source_points', np.zeros((25, 2))),
            ('target point count', 'target_points', np.zeros((24, 3))),
            ('normal count', 'target_normals', np.tile([0., 0., 1.], (24, 1))),
            ('zero normals', 'target_normals', np.zeros((25, 3))),
            ('nonunit normals', 'target_normals', 2. * base['target_normals']),
            ('weight shape', 'weights', np.full((25, 1), .1)),
            ('negative weights', 'weights', np.full(25, -.1)),
            ('excess total weight', 'weights', np.full(25, .21)),
        ])
        for field in ('source_points', 'target_points', 'target_normals', 'weights'):
            for nonfinite in (np.nan, np.inf):
                values = base[field].copy()
                values.flat[0] = nonfinite
                invalid.append((f'{field} contains {nonfinite}', field, values))
        for description, field, values in invalid:
            with self.subTest(description=description):
                factor = copy.deepcopy(base)
                factor[field] = values
                with patch('pose_graph_optimizer.least_squares') as solver:
                    with self.assertRaises(ValueError):
                        optimize([np.eye(4), np.eye(4)], [edge(0, 1, np.eye(4))],
                                 self.args, surface_constraints=[factor])
                    solver.assert_not_called()


if __name__ == '__main__':
    unittest.main()
