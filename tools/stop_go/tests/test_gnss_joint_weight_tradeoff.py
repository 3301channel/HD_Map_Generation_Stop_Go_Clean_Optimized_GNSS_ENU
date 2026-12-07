"""Real numerical GNSS/geometry tradeoff, with no mocked solver or holdout tuning.

Two internally connected groups have opposite GNSS position biases. Their one
measured connecting edge must retain the fixed 0.3 m / 1.5 degree gates. This
deliberately small graph tests the policy, not a production map's redundancy.
"""

import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pose_graph_optimizer as graph
from gnss_joint_weight_policy import WeightSelectionError, select_joint_solution


LEVER = np.array([-2.046, -.365, .03])
HOLDOUT_NODES = frozenset({8, 9})


def tradeoff_fixture():
    coordinates = np.array([
        [0., 0., 0.], [0., 2., 0.], [2., 0., 0.], [2., 2., 0.],
        [6., 0., 0.], [6., 2., 0.], [8., 0., 0.], [8., 2., 0.],
        [1., 1., 1.], [7., 1., 1.],
    ])
    poses = np.repeat(np.eye(4)[None], len(coordinates), axis=0)
    poses[:, :3, 3] = coordinates
    pairs = [(a, b) for group in (range(4), range(4, 8))
             for a in group for b in group if a < b]
    pairs += [(3, 4), (0, 8), (4, 9)]
    # Rotation is well measured; translation still has finite information in
    # every direction. All 15 edges remain in the original objective.
    edges = [SimpleNamespace(target=a, source=b,
        transform=np.linalg.inv(poses[a]) @ poses[b],
        information=np.diag([100., 100., 100., 1., 1., 1.]), uncertain=False)
        for a, b in pairs]
    factors = []
    for i in range(8):
        antenna = (poses[i] @ np.r_[LEVER, 1.])[:3]
        # Opposite group displacements cannot be absorbed by a rigid global G.
        antenna += [-.8 if i < 4 else .8, 0., 0.]
        factors.append(dict(node=i, position_enu_m=antenna.tolist(),
            covariance_enu_m2=np.diag([.05**2, .05**2, .15**2]).tolist(),
            station_key=['synthetic', f'S{i:04d}']))
    # Symmetric training coordinates make identity the rigid fit-only seed.
    # No GNSS observation for either holdout node exists in these solve inputs.
    initial_global = np.eye(4)
    args = SimpleNamespace(level_prior_deg=0., robust_loss_scale=.35,
                           maximum_post_translation=.3, maximum_post_rotation=1.5)
    return poses, edges, factors, initial_global, args


def physical_edge_errors(poses, edges):
    """Independent physical gates, not the solver's weighted residuals."""
    errors = [np.linalg.inv(edge.transform) @ np.linalg.inv(poses[edge.target]) @ poses[edge.source]
              for edge in edges]
    return (np.array([np.linalg.norm(delta[:3, 3]) for delta in errors]),
            np.array([np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()) for delta in errors]))


class GNSSJointWeightTradeoffTests(unittest.TestCase):
    def setUp(self):
        self.poses, self.edges, self.factors, self.initial_global, self.args = tradeoff_fixture()
        self.original = copy.deepcopy((self.poses, self.edges, self.factors, self.initial_global, self.args))

    def assert_original_evidence_unchanged(self):
        poses, edges, factors, initial_global, args = self.original
        np.testing.assert_array_equal(self.poses, poses)
        np.testing.assert_array_equal(self.initial_global, initial_global)
        self.assertEqual(self.factors, factors)
        self.assertEqual(vars(self.args), vars(args))
        self.assertEqual(len(self.edges), 15)
        for actual, expected in zip(self.edges, edges):
            self.assertEqual((actual.target, actual.source, actual.uncertain),
                             (expected.target, expected.source, expected.uncertain))
            np.testing.assert_array_equal(actual.transform, expected.transform)
            np.testing.assert_array_equal(actual.information, expected.information)

    def assert_training_only(self, result):
        audit = result.diagnostics['gnss_joint']
        actual = {row['node'] for row in audit['weight_normalization']['factors']}
        self.assertEqual(actual, set(range(8)))
        self.assertFalse(actual & HOLDOUT_NODES)
        self.assertEqual(audit['position_factors'], 8)
        self.assertFalse(audit['check_observations_consumed'])

    def test_real_optimizer_crosses_the_predefined_gate_when_weight_is_halved(self):
        solutions = {}
        for weight in (1., .5):
            poses, result = graph.optimize(self.poses, self.edges, self.args,
                gnss_constraints=self.factors, initial_enu_from_map=self.initial_global,
                gnss_lever_arm_lidar_m=LEVER, gnss_weight=weight)
            self.assertTrue(result.success, result.message)
            np.testing.assert_array_equal(poses[0], self.poses[0])
            translations, rotations = physical_edge_errors(poses, self.edges)
            self.assertTrue(np.all(rotations < self.args.maximum_post_rotation))
            self.assertEqual(len(translations), len(self.edges))
            self.assert_training_only(result)
            self.assert_original_evidence_unchanged()
            solutions[weight] = np.asarray(poses), translations
        # Wide margins make this a reproducible numerical tradeoff, not a gate
        # chosen between two nearly identical floating-point results.
        self.assertGreater(solutions[1.][1].max(), .4)
        self.assertGreater(solutions[1.][1].max(), self.args.maximum_post_translation)
        self.assertLess(solutions[.5][1].max(), .28)
        self.assertLess(solutions[.5][1].max(), self.args.maximum_post_translation)
        before = np.linalg.inv(self.poses[3]) @ self.poses[4]
        after = np.linalg.inv(solutions[.5][0][3]) @ solutions[.5][0][4]
        self.assertGreater(np.linalg.norm(after[:3, 3] - before[:3, 3]), .1)

    def test_real_fixed_policy_rejects_and_backoff_selects_the_first_feasible_weight(self):
        kwargs = dict(gnss_constraints=self.factors, initial_enu_from_map=self.initial_global,
                      gnss_lever_arm_lidar_m=LEVER, requested_weight=1., maximum_weight_attempts=4)
        with self.assertRaises(WeightSelectionError) as caught:
            select_joint_solution(self.poses, self.edges, self.args, weight_policy='fixed', **kwargs)
        failed = caught.exception.audit
        self.assertFalse(failed['selected'])
        self.assertEqual(failed['schedule'], [1.])
        self.assertEqual(len(failed['attempts']), 1)
        self.assertTrue(failed['attempts'][0]['numerically_converged'])
        self.assertEqual(failed['attempts'][0]['status'], 'geometry_rejected')
        self.assert_original_evidence_unchanged()

        poses, result, audit = select_joint_solution(self.poses, self.edges, self.args,
            weight_policy='geometry-backoff', **kwargs)
        self.assertTrue(audit['selected'])
        self.assertEqual(audit['requested_gnss_weight'], 1.)
        self.assertEqual(audit['schedule'], [1., .5, .25, .125])
        self.assertEqual(audit['selected_gnss_weight'], .5)
        self.assertEqual(audit['selected_attempt'], 2)
        self.assertEqual([row['gnss_weight'] for row in audit['attempts']], [1., .5])
        self.assertEqual([row['status'] for row in audit['attempts']], ['geometry_rejected', 'selected'])
        self.assertTrue(all(row['numerically_converged'] for row in audit['attempts']))
        self.assertTrue(result.success)
        self.assertEqual(result.diagnostics['gnss_joint']['weight_normalization']['weight'], .5)
        translations, rotations = physical_edge_errors(poses, self.edges)
        self.assertTrue(np.all(translations <= self.args.maximum_post_translation))
        self.assertTrue(np.all(rotations <= self.args.maximum_post_rotation))
        np.testing.assert_array_equal(poses[0], self.poses[0])
        self.assertEqual(len(poses), len(self.poses))
        self.assertGreater(np.max(np.linalg.norm(np.asarray(poses)[:, :3, 3] - self.poses[:, :3, 3], axis=1)), .1)
        self.assert_training_only(result)
        self.assert_original_evidence_unchanged()


if __name__ == '__main__':
    unittest.main()
