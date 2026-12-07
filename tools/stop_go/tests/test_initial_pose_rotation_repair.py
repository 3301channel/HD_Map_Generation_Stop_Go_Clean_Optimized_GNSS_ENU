"""Starting-pose roundoff is repairable; measured evidence is immutable."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose_graph_optimizer import (
    MAX_INITIAL_ROTATION_SINGULAR_VALUE_ERROR, _prepare_graph, _validate, optimize,
)


def pose(translation=(0., 0., 0.), yaw=0.):
    value = np.eye(4)
    value[:3, :3] = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
    value[:3, 3] = translation
    return value


def edge(target, source, transform):
    return SimpleNamespace(target=target, source=source, transform=transform,
                           information=np.eye(6), uncertain=False)


def float32_chain(count=890):
    # A single GPU-like measurement is within the original rigid tolerance.
    step = pose((1., .25, -.1), .1).astype(np.float32).astype(np.float64)
    values = [np.eye(4)]
    for _ in range(count - 1):
        values.append(values[-1] @ step)
    return np.asarray(values), step


class InitialPoseRotationRepairTests(unittest.TestCase):
    def test_valid_initials_are_bitwise_unchanged(self):
        values = np.asarray([pose((4., 5., 6.), 31.), pose((8., 2., -3.), 55.)])
        # Preserve even a small original deviation which already passes.
        values[1, :3, :3] *= 1. + 1e-7
        measured = np.linalg.inv(values[0]) @ pose((8., 2., -3.), 55.)
        observations = [edge(0, 1, measured)]
        original, original_edge = values.tobytes(), measured.tobytes()
        prepared, measurements, audit = _prepare_graph(values, observations, repair_initial=True)
        self.assertEqual(prepared.tobytes(), original)
        self.assertEqual(measurements[0].tobytes(), original_edge)
        self.assertEqual(values.tobytes(), original)
        self.assertEqual(audit['corrected_count'], 0)
        self.assertFalse(np.shares_memory(prepared, values))

    def test_long_chain_repairs_only_starting_rotations(self):
        values, step = float32_chain()
        observations = [edge(i, i + 1, step.copy()) for i in range(len(values) - 1)]
        before = values.tobytes()
        edge_bytes = [e.transform.tobytes() for e in observations]
        with self.assertRaisesRegex(ValueError, 'initial pose .*rigid SE'):
            _validate(values, observations)
        prepared, measured, audit = _prepare_graph(values, observations, repair_initial=True)
        self.assertGreater(audit['corrected_count'], 0)
        self.assertLess(audit['corrected_count'], len(values))
        self.assertEqual(values.tobytes(), before)
        self.assertEqual([e.transform.tobytes() for e in observations], edge_bytes)
        self.assertEqual([r.tobytes() for r in measured], edge_bytes)
        np.testing.assert_array_equal(prepared[:, :3, 3], values[:, :3, 3])
        np.testing.assert_array_equal(prepared[:, 3], values[:, 3])
        np.testing.assert_array_equal(prepared[0], values[0])
        _validate(prepared, observations)
        for correction in audit['corrections']:
            self.assertLessEqual(correction['singular_value_error'],
                                 MAX_INITIAL_ROTATION_SINGULAR_VALUE_ERROR)
            self.assertLess(correction['after']['orthogonality_max_abs'], 1e-12)
            self.assertNotEqual(correction['index'], 0)

    def test_invalid_measurement_is_never_repaired_or_masked(self):
        values, _ = float32_chain()
        bad = values[-1].copy()
        before = bad.tobytes()
        with self.assertRaisesRegex(ValueError, r'measurement edge 0 \(0->1\).*rigid SE'):
            _prepare_graph(values[[0, -1]], [edge(0, 1, bad)], repair_initial=True)
        self.assertEqual(bad.tobytes(), before)

    def test_fixed_root_with_small_drift_is_rejected(self):
        values = np.asarray([np.eye(4), pose((1., 0., 0.))])
        values[0, 0, 0] += 4e-5
        original = values.tobytes()
        with self.assertRaisesRegex(ValueError, 'initial pose 0.*rigid SE'):
            _prepare_graph(values, [edge(0, 1, np.eye(4))], repair_initial=True)
        self.assertEqual(values.tobytes(), original)

    def test_nonfinite_reflection_scale_shear_and_last_row_rejected(self):
        damaged = {}
        for name, index, value in (
                ('nan', (0, 0), np.nan), ('inf', (0, 3), np.inf),
                ('reflection', (0, 0), -1.), ('scale', (0, 0), 1.01),
                ('shear', (0, 1), .01), ('last_row', (3, 0), 1e-6),
                ('singular', (0, 0), 0.)):
            matrix = np.eye(4); matrix[index] = value; damaged[name] = matrix
        for name, matrix in damaged.items():
            with self.subTest(name=name):
                before = matrix.tobytes()
                with self.assertRaisesRegex(ValueError, 'initial pose 1'):
                    _prepare_graph([np.eye(4), matrix], [edge(0, 1, np.eye(4))],
                                   repair_initial=True)
                self.assertEqual(matrix.tobytes(), before)

    def test_projection_bound_does_not_expand_with_graph_size(self):
        matrix = np.eye(4)
        matrix[0, 0] += 2 * MAX_INITIAL_ROTATION_SINGULAR_VALUE_ERROR
        with self.assertRaisesRegex(ValueError, 'outside the bounded initial-pose repair'):
            _prepare_graph([np.eye(4), matrix], [edge(0, 1, np.eye(4))], repair_initial=True)

    def test_invalid_measurement_shape_and_last_row_identify_edge(self):
        bad_row = np.eye(4); bad_row[3, 1] = 1e-6
        for matrix in (np.eye(3), bad_row):
            with self.subTest(shape=matrix.shape):
                with self.assertRaisesRegex(ValueError, 'measurement edge 0'):
                    _prepare_graph([np.eye(4), np.eye(4)], [edge(0, 1, matrix)],
                                   repair_initial=True)

    def test_optimizer_uses_repair_and_exports_audit(self):
        chain, _ = float32_chain()
        initial = chain[[0, -1]].copy()
        expected = initial[1].copy()
        expected[:3, :3] = Rotation.from_matrix(expected[:3, :3]).as_matrix()
        observation = edge(0, 1, expected.copy())
        before = initial.tobytes(), observation.transform.tobytes()
        values, result = optimize(initial, [observation],
                                  SimpleNamespace(level_prior_deg=0., robust_loss_scale=1.))
        self.assertTrue(result.success)
        audit = result.diagnostics['initial_pose_rotation_repair']
        self.assertEqual(audit['corrected_count'], 1)
        self.assertEqual(audit['corrections'][0]['index'], 1)
        np.testing.assert_allclose(values[1], expected, atol=1e-8)
        self.assertEqual(initial.tobytes(), before[0])
        self.assertEqual(observation.transform.tobytes(), before[1])

    def test_exact_graph_result_and_fixed_reference_remain_unchanged(self):
        root = pose((3., -2., 9.), 25.)
        measured = pose((2., .3, -1.), 18.)
        expected = root @ measured
        initial = np.asarray([root, expected])
        values, result = optimize(initial, [edge(0, 1, measured)],
                                  SimpleNamespace(level_prior_deg=0., robust_loss_scale=1.))
        self.assertTrue(result.success)
        self.assertEqual(result.diagnostics['initial_pose_rotation_repair']['corrected_count'], 0)
        np.testing.assert_array_equal(values[0], root)
        np.testing.assert_allclose(values[1], expected, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
