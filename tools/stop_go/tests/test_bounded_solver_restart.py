"""A numerical budget may be extended once; neither objective nor gates change."""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult, least_squares
from scipy.sparse import eye

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pose_graph_optimizer as graph


def result(x, *, success=False, status=0, nfev=400, cost=1., optimality=.1, fun=None):
    return OptimizeResult(x=np.asarray(x).copy(), success=success, status=status,
        nfev=nfev, cost=cost, optimality=optimality,
        fun=np.ones_like(x) if fun is None else np.asarray(fun).copy(), message='test solver result')


class BoundedSolverRestartTests(unittest.TestCase):
    def test_already_converged_real_solve_is_bitwise_unchanged(self):
        fun = lambda x: np.array([x[0] ** 2 - 4., x[1] - 3.])
        x0 = np.array([1.7, -2.])
        options = dict(loss='soft_l1', f_scale=.35, jac_sparsity=eye(2, format='csr'),
                       x_scale='jac', verbose=0)
        expected = least_squares(fun, x0, max_nfev=400, **options)
        actual, audit = graph._solve_with_bounded_restart(fun, x0, **options)
        self.assertTrue(expected.success)
        for field in ('x', 'fun', 'grad', 'active_mask'):
            np.testing.assert_array_equal(actual[field], expected[field])
        for field in ('status', 'message', 'nfev', 'njev', 'cost', 'optimality'):
            self.assertEqual(actual[field], expected[field])
        self.assertFalse(audit['retry_performed'])
        self.assertEqual(len(audit['attempts']), 1)

    def test_one_restart_uses_same_objective_options_and_previous_x(self):
        start = np.array([5., 7.]); warm = np.array([2., 3.])
        fun = lambda x: x - 1.
        sparsity = eye(2, format='csr')
        first = result(warm)
        second = result([1., 1.], success=True, status=1, nfev=7, cost=0., optimality=0.)
        with patch.object(graph, 'least_squares', side_effect=[first, second]) as solve:
            actual, audit = graph._solve_with_bounded_restart(fun, start,
                loss='soft_l1', f_scale=.35, jac_sparsity=sparsity, x_scale='jac', verbose=0)
        self.assertIs(actual, second)
        self.assertEqual(solve.call_count, 2)
        first_call, second_call = solve.call_args_list
        self.assertIs(first_call.args[0], second_call.args[0])
        self.assertIs(first_call.args[0], fun)
        np.testing.assert_array_equal(first_call.args[1], start)
        np.testing.assert_array_equal(second_call.args[1], warm)
        self.assertIsNot(second_call.args[1], first.x)
        self.assertEqual(first_call.kwargs, {k: v for k, v in second_call.kwargs.items() if k != 'tr_options'})
        self.assertEqual(second_call.kwargs['tr_options'], {'atol': 1e-10, 'btol': 1e-10})
        self.assertIs(second_call.kwargs['jac_sparsity'], sparsity)
        self.assertEqual(first_call.kwargs['max_nfev'], 400)
        self.assertEqual(first.nfev, 400)
        self.assertEqual(actual.nfev, 407)
        self.assertEqual([entry['function_evaluations'] for entry in audit['attempts']], [400, 7])
        self.assertEqual(audit['maximum_total_function_evaluations'], 2400)
        self.assertFalse(audit['solver_internal_state_reused'])

    def test_stagnant_attempts_still_fail_even_with_zero_residual(self):
        capped = lambda: result([1., 1.], fun=[0., 0.], cost=0.)
        with patch.object(graph, 'least_squares', side_effect=[capped(), capped(), capped()]) as solve:
            actual, audit = graph._solve_with_bounded_restart(lambda x: x - 1., np.zeros(2))
        self.assertFalse(actual.success)
        self.assertEqual(actual.status, 0)
        self.assertEqual(actual.nfev, 1200)
        self.assertEqual(solve.call_count, 3)
        self.assertEqual(len(audit['attempts']), 3)
        self.assertEqual(audit['stop_reason'], 'no_cost_or_optimality_progress')

    def test_only_finite_budget_exhaustion_is_retryable(self):
        cases = {
            'solver failure': result([1., 1.], status=-1),
            'early stop': result([1., 1.], nfev=12),
            'nonfinite parameters': result([np.nan, 1.]),
            'nonfinite residuals': result([1., 1.], fun=[np.inf, 1.]),
            'nonfinite cost': result([1., 1.], cost=np.nan),
            'nonfinite optimality': result([1., 1.], optimality=np.inf),
            'negative cost': result([1., 1.], cost=-1.),
            'parameter shape changed': result([1., 1., 1.]),
        }
        for name, failed in cases.items():
            with self.subTest(name=name), patch.object(graph, 'least_squares', return_value=failed) as solve:
                actual, audit = graph._solve_with_bounded_restart(lambda x: x, np.zeros(2))
                self.assertIs(actual, failed)
                self.assertEqual(solve.call_count, 1)
                self.assertFalse(audit['retry_performed'])
                self.assertFalse(actual.success)

    def test_solver_exception_is_not_retried(self):
        with patch.object(graph, 'least_squares', side_effect=ValueError('invalid evidence')) as solve:
            with self.assertRaisesRegex(ValueError, 'invalid evidence'):
                graph._solve_with_bounded_restart(lambda x: x, np.zeros(2))
            self.assertEqual(solve.call_count, 1)

    def test_surface_weights_reference_and_measurements_stay_frozen_across_restart(self):
        root = np.eye(4); root[:3, 3] = [3., 4., 5.]
        source = root.copy(); source[:3, 3] += [.2, .3, .4]
        measured = np.linalg.inv(root) @ source
        edge = SimpleNamespace(target=0, source=1, transform=measured,
                               information=np.diag([1., 2., 3., 4., 9., 16.]), uncertain=True)
        factor = dict(target=0, source=1, source_points=np.zeros((1, 3)),
                      target_points=np.array([[0., 0., .2]]),
                      target_normals=np.array([[0., 0., 1.]]), weights=np.ones(1), sigma_m=.05)
        snapshots = copy.deepcopy((root, source, measured, edge.information, factor))
        calls, probes = [], []
        def inspect(fun, x0, **kwargs):
            calls.append((fun, x0.copy(), kwargs))
            probe = np.array([3.3, 4.4, 5.5, .1, -.2, .3])
            probes.append(fun(probe).copy())
            if len(calls) == 1:
                warm = x0.copy(); warm[:3] += [.01, -.02, .03]
                return result(warm, fun=fun(warm))
            return result(x0, success=True, status=1, nfev=3, fun=fun(x0))
        with patch.object(graph, '_normalize_surface_factors', wraps=graph._normalize_surface_factors) as weight:
            with patch.object(graph, 'least_squares', side_effect=inspect):
                poses, actual = graph.optimize([root, source], [edge],
                    SimpleNamespace(level_prior_deg=0., robust_loss_scale=.35), [factor])
        self.assertEqual(weight.call_count, 1)
        self.assertIs(calls[0][0], calls[1][0])
        self.assertIs(calls[0][2]['jac_sparsity'], calls[1][2]['jac_sparsity'])
        np.testing.assert_array_equal(probes[0], probes[1])
        np.testing.assert_array_equal(poses[0], root)
        for actual_value, expected in zip((root, source, measured, edge.information), snapshots[:4]):
            np.testing.assert_array_equal(actual_value, expected)
        for key, value in factor.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, snapshots[4][key])
            else:
                self.assertEqual(value, snapshots[4][key])
        self.assertEqual(actual.nfev, 403)
        self.assertTrue(actual.diagnostics['bounded_solver_restart']['retry_performed'])
        self.assertEqual(actual.diagnostics['surface_weight_normalization']['reference_poses'],
                         'initial_poses_fixed_during_optimization')


if __name__ == '__main__':
    unittest.main()
